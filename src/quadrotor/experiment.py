"""Deterministic L1–L4 PID experiment definitions and execution."""

from dataclasses import asdict, dataclass
import json
import hashlib
import os
from pathlib import Path
import tempfile
from importlib.metadata import version
from numbers import Integral

import numpy as np

from . import Simulation, State
from .closed_loop import ClosedLoop
from .record_checks import LoadChecks, check_delay, check_initial, check_mass
from .control import CascadedController, ControlState, Reference
from .sensors import SensorConfig, StateSensor
from .uncertainty import Uncertainty


@dataclass(frozen=True)
class Experiment:
    dt: float
    steps: int
    initial: State
    references: tuple
    level: str = "L1"
    motor_tau: float = .05
    motor_initial: tuple = (0., 0., 0., 0.)
    drag_coefficient: float = .1
    wind: tuple = (0., 0., 0.)
    sensor: SensorConfig | None = None
    uncertainty: Uncertainty | None = None

    def __post_init__(self):
        if isinstance(self.dt, (bool, np.bool_)):
            raise ValueError("dt must be numeric")
        object.__setattr__(self, "dt", float(self.dt))
        if isinstance(self.motor_tau, (bool, np.bool_)):
            raise ValueError("motor_tau must be numeric")
        object.__setattr__(self, "motor_tau", float(self.motor_tau))
        if isinstance(self.drag_coefficient, (bool, np.bool_)):
            raise ValueError("drag_coefficient must be numeric")
        object.__setattr__(self, "drag_coefficient", float(self.drag_coefficient))
        if isinstance(self.steps, bool) or not isinstance(self.steps, Integral) or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        object.__setattr__(self, "steps", int(self.steps))
        CascadedController(dt=self.dt)  # Also checks the controller period ratios.
        if self.sensor is not None:
            if not isinstance(self.sensor, SensorConfig):
                raise TypeError("sensor must be SensorConfig or None")
            StateSensor(self.dt, self.sensor)
        if self.level not in ("L1", "L2", "L3", "L4"):
            raise ValueError("experiment level must be L1 through L4")
        if self.uncertainty is not None and (self.level != "L4" or not isinstance(self.uncertainty, Uncertainty)):
            raise ValueError("uncertainty requires L4")
        from .aerodynamics import _vector3, drag_force
        wind = _vector3(self.wind, "wind")
        drag_force((0, 0, 0), wind, self.drag_coefficient)
        object.__setattr__(self, "wind", tuple(wind))
        from .motors import MotorDynamics
        settings = self.uncertainty or Uncertainty()
        maximum = 3000 * (settings.voltage_scale if self.level == "L4" else 1)
        motor = MotorDynamics(self.dt, self.motor_tau, maximum=maximum, initial=self.motor_initial)
        object.__setattr__(self, "motor_initial", tuple(motor.speeds))
        state = ControlState.from_state(self.initial)
        if not np.isfinite(self.initial.time) or self.initial.time != 0:
            raise ValueError("initial time must be zero")
        object.__setattr__(self, "initial", State(0., state.position, state.quaternion,
                                                 state.velocity, state.rates))
        entries = []
        for step, reference in self.references:
            if isinstance(step, bool) or not isinstance(step, Integral) or not 0 <= step < self.steps:
                raise ValueError("reference step must be an integer within the experiment")
            entries.append((int(step), Reference(reference.position, reference.yaw)))
        if not entries or entries[0][0] != 0 or any(a[0] >= b[0] for a, b in zip(entries, entries[1:])):
            raise ValueError("references must start at zero and increase strictly")
        object.__setattr__(self, "references", tuple(entries))


def run_experiment(experiment):
    """Run validated experiment and return one pre-step sample per physical step."""
    if not isinstance(experiment, Experiment):
        raise TypeError("expected Experiment")
    sim = Simulation(dt=experiment.dt, level=experiment.level, motor_tau=experiment.motor_tau,
                     drag_coefficient=experiment.drag_coefficient, wind=experiment.wind,
                     uncertainty=experiment.uncertainty)
    sensor = StateSensor(experiment.dt, experiment.sensor) if experiment.sensor else None
    loop = ClosedLoop(sim, sensor=sensor)
    sim.reset(experiment.initial, motor_speeds=experiment.motor_initial if sim.motors is not None else None)
    loop.controller.reset()
    samples = []
    index = 0
    for step in range(experiment.steps):
        if index + 1 < len(experiment.references) and step == experiment.references[index + 1][0]:
            index += 1
        reference = experiment.references[index][1]
        state = sim.state
        motor_before = sim.motors.speeds.tolist() if sim.motors is not None else None
        loop.step(reference)
        command = loop.controller.output
        intervals = loop.controller.intervals
        layers = {name: loop.last_sample_step if sensor is not None and step % interval == 0 else None
                  for name, interval in (("position", intervals[0]), ("altitude", intervals[0]),
                                         ("attitude", intervals[1]), ("rate", intervals[2]))}
        rotor = sim.last_rotors
        samples.append(dict(step=step, state=asdict(state) | {"time": step * experiment.dt}, reference=asdict(reference),
                            requested=list(command), allocated=list(rotor.allocated if sim.motors else rotor.actual),
                            applied=sim.data.ctrl.tolist(), saturated=list(rotor.saturated),
                            motor_before=motor_before, motor_target=list(rotor.target_speeds) if sim.motors else None,
                            motor_after=list(rotor.speeds) if sim.motors else None,
                            com_velocity=list(sim.last_air_velocity) if sim.aerodynamics else None,
                            drag=list(sim.last_drag) if sim.aerodynamics else None,
                            measurement=asdict(loop.last_measurement) if loop.last_measurement else None,
                            estimate=asdict(loop.last_estimate) if loop.last_estimate else None,
                            sample_step=loop.last_sample_step, control_samples=layers if sensor else None,
                            delayed_command=sim.last_command if sim.uncertainty else None,
                            nominal_target=list(rotor.nominal_target) if sim.uncertainty else None,
                            voltage_limited=list(rotor.voltage_limited) if sim.uncertainty else None,
                            residual=list(rotor.residual) if sim.uncertainty and rotor.residual is not None else None))
    controller = loop.controller
    return dict(format_version=5, scenario=dict(dt=experiment.dt, steps=experiment.steps,
                initial=asdict(experiment.initial), references=[dict(step=i, **asdict(r)) for i, r in experiment.references]),
                metadata=dict(model=experiment.level, motor_tau=experiment.motor_tau if sim.motors else None,
                motor_initial=list(experiment.motor_initial) if sim.motors else None,
                drag_coefficient=experiment.drag_coefficient if sim.aerodynamics else None,
                wind=list(experiment.wind) if sim.aerodynamics else None,
                uncertainty=asdict(sim.uncertainty) if sim.uncertainty else None,
                actual_mass=float(sim.model.body("quad").mass[0]),
                actual_inertia=sim.model.body("quad").inertia.tolist(),
                sensor=asdict(experiment.sensor) if sensor else None,
                sensor_rng=type(sensor.rng.bit_generator).__name__ if sensor else None,
                model_version=hashlib.sha256(Path(__file__).with_name("l0.xml").read_bytes()).hexdigest(), rotor_parameters=asdict(sim.rotors.params),
                controller="CascadedController", controller_version=hashlib.sha256(Path(__file__).with_name("control.py").read_bytes()).hexdigest(), controller_parameters=asdict(controller.rate.parameters),
                gains=dict(position=[controller.position.kp, controller.position.kd],
                           altitude=[controller.altitude.kp, controller.altitude.kd, controller.altitude.ki, controller.altitude.integral_limit],
                           attitude=controller.attitude.kp.tolist(), rate=[controller.rate.kp.tolist(), controller.rate.ki.tolist(), controller.rate.kd.tolist()]),
                periods=list(controller.periods), random_seed=None,
                software=dict(mujoco=version("mujoco"), numpy=np.__version__,
                              source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                             for name in ("__init__.py", "rotors.py", "motors.py", "aerodynamics.py", "sensors.py", "uncertainty.py", "closed_loop.py", "control.py", "experiment.py")}),
                frames="world Z up; body X forward Y left Z up; quaternion wxyz body to world",
                units=dict(time="s", position="m", velocity="m/s", rates="rad/s", yaw="rad", thrust="N", torque="N m")),
                samples=samples, final_state=asdict(sim.state) | {"time": experiment.steps * experiment.dt})


def save_result(result, path):
    """Validate and serialize before opening the destination."""
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))
    validated = json.loads(text)
    _validate_result(validated)
    destination = Path(path)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as file:
            name = file.name
            file.write(text)
        os.replace(name, destination)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


def load_result(path):
    def reject_constant(value):
        raise ValueError(f"non-finite JSON value: {value}")
    with open(path, encoding="utf-8") as file:
        result = json.load(file, parse_constant=reject_constant)
    _validate_result(result)
    return result


def _check_time(value, step, dt, accumulated):
    """Accept canonical step times and the clock used by older MuJoCo logs."""
    tolerance = min(1e-12, dt / 4)
    if not np.isfinite(value) or min(abs(value - step * dt), abs(value - accumulated)) > tolerance:
        raise ValueError(f"step {step}: incorrect time")


def _validate_result(result):
    """Reject malformed or inconsistent experiment results."""
    if not isinstance(result, dict) or type(result.get("format_version")) is not int or result["format_version"] not in (1, 2, 3, 4, 5):
        raise ValueError("unsupported result version")
    i = None
    try:
        json.dumps(result, allow_nan=False)
        scenario = result["scenario"]
        initial = State(**scenario["initial"])
        references = tuple((r["step"], Reference(r["position"], r["yaw"])) for r in scenario["references"])
        experiment = Experiment(scenario["dt"], scenario["steps"], initial, references)
        meta = result["metadata"]
        if result["format_version"] >= 2:
            allowed = ("L1", "L2", "L3", "L4") if result["format_version"] >= 5 else (("L1", "L2", "L3") if result["format_version"] >= 3 else ("L1", "L2"))
            if meta["model"] not in allowed:
                raise ValueError("invalid model")
            if meta["model"] in ("L2", "L3", "L4"):
                from .motors import MotorDynamics
                scale = Uncertainty(**meta["uncertainty"]).voltage_scale if meta["model"] == "L4" else 1
                MotorDynamics(experiment.dt, meta["motor_tau"], maximum=3000*scale, initial=meta["motor_initial"])
            elif meta["motor_tau"] is not None or meta["motor_initial"] is not None:
                raise ValueError("L1 has no motor state")
        if result["format_version"] >= 3:
            if meta["model"] in ("L3", "L4"):
                from .aerodynamics import drag_force
                drag_force((0, 0, 0), meta["wind"], meta["drag_coefficient"])
            elif meta["wind"] is not None or meta["drag_coefficient"] is not None:
                raise ValueError("model has no aerodynamics")
        sensor = None
        if result["format_version"] >= 4:
            if meta["sensor"] is not None:
                sensor = StateSensor(experiment.dt, SensorConfig(**meta["sensor"]))
                if meta["sensor_rng"] != type(sensor.rng.bit_generator).__name__:
                    raise ValueError("unsupported sensor RNG")
            elif meta["sensor_rng"] is not None:
                raise ValueError("unexpected sensor RNG")
        settings = None
        if result["format_version"] == 5:
            if meta["model"] == "L4":
                settings = Uncertainty(**meta["uncertainty"])
            elif meta["uncertainty"] is not None:
                raise ValueError("unexpected uncertainty configuration")
            if not np.isfinite(meta["actual_mass"]) or meta["actual_mass"] <= 0:
                raise ValueError("invalid actual_mass")
            inertia = np.asarray(meta["actual_inertia"], dtype=float)
            if inertia.shape != (3,) or not np.isfinite(inertia).all() or np.any(inertia <= 0):
                raise ValueError("invalid actual_inertia")
        for key in ("model", "model_version", "rotor_parameters", "controller", "controller_version",
                    "controller_parameters", "gains", "periods", "random_seed", "software", "frames", "units"):
            if key not in meta:
                raise ValueError(f"missing metadata: {key}")
        if not all(isinstance(meta[key], str) and meta[key] for key in
                   ("model", "model_version", "controller", "controller_version", "frames")):
            raise ValueError("invalid metadata identifiers")
        if not all(isinstance(meta[key], dict) and meta[key] for key in
                   ("rotor_parameters", "controller_parameters", "gains", "software", "units")):
            raise ValueError("invalid metadata mappings")
        periods = np.asarray(meta["periods"], dtype=float)
        if periods.shape != (3,) or not np.isfinite(periods).all() or np.any(periods <= 0):
            raise ValueError("invalid controller periods")
        from .rotors import RotorParameters
        from .control import ControlParameters
        params = RotorParameters(**meta["rotor_parameters"])
        ControlParameters(**meta["controller_parameters"])
        if not isinstance(meta["software"].get("source_sha256"), dict) or not meta["software"]["source_sha256"]:
            raise ValueError("missing source hashes")
        rows = result["samples"]
        if not isinstance(rows, list) or len(rows) != experiment.steps:
            raise ValueError("sample count differs from steps")
        index = 0
        previous_motor = meta.get("motor_initial") if result["format_version"] >= 2 else None
        intervals = CascadedController(dt=experiment.dt).intervals
        last_estimate = None
        if result["format_version"] == 5:
            check_mass(meta, settings)
        loads = LoadChecks(meta, params, settings, experiment.dt)
        accumulated = 0.0
        for i, row in enumerate(rows):
            if type(row["step"]) is not int or row["step"] != i:
                raise ValueError("non-contiguous sample steps")
            if index + 1 < len(references) and i == references[index + 1][0]:
                index += 1
            state = State(**row["state"])
            ControlState.from_state(state)
            if i == 0:
                check_initial(state, initial)
            _check_time(state.time, i, experiment.dt, accumulated)
            accumulated += experiment.dt
            reference = Reference(**row["reference"])
            if reference != references[index][1]:
                raise ValueError("sample reference differs from scenario")
            for key in ("requested", "allocated", "applied"):
                value = np.asarray(row[key], dtype=float)
                if value.shape != (4,) or not np.isfinite(value).all():
                    raise ValueError(f"step {i}: invalid {key}")
            if len(row["saturated"]) != 4 or any(type(x) is not bool for x in row["saturated"]):
                raise ValueError("invalid saturation flags")
            if result["format_version"] >= 2:
                for key in ("motor_before", "motor_target", "motor_after"):
                    value = row[key]
                    if meta["model"] == "L1":
                        if value is not None:
                            raise ValueError("L1 has no motor state")
                    elif np.asarray(value, dtype=float).shape != (4,) or not np.isfinite(value).all():
                        raise ValueError(f"step {i}: invalid {key}")
                    elif np.any(np.asarray(value) < meta["rotor_parameters"]["omega_min"]) or np.any(np.asarray(value) > meta["rotor_parameters"]["omega_max"]):
                        raise ValueError(f"step {i}: {key} outside motor limits")
                if meta["model"] in ("L2", "L3", "L4"):
                    if not np.allclose(row["motor_before"], previous_motor, rtol=0, atol=1e-9):
                        raise ValueError(f"step {i}: motor_before differs from previous motor_after")
                    previous_motor = row["motor_after"]
            if result["format_version"] >= 3:
                if meta["model"] in ("L3", "L4"):
                    from .aerodynamics import drag_force
                    expected = drag_force(row["com_velocity"], meta["wind"], meta["drag_coefficient"])
                    if np.asarray(row["drag"]).shape != (3,) or not np.allclose(row["drag"], expected, rtol=1e-12, atol=1e-12):
                        raise ValueError("invalid drag sample")
                elif row["com_velocity"] is not None or row["drag"] is not None:
                    raise ValueError("model has no drag sample")
            if result["format_version"] >= 4:
                if sensor is None:
                    if any(row[key] is not None for key in ("measurement", "estimate", "sample_step", "control_samples")):
                        raise ValueError("truth feedback has no measurement")
                else:
                    sample_step = i - i % sensor.interval
                    if row["sample_step"] != sample_step:
                        raise ValueError("invalid sample step")
                    if i % sensor.interval == 0:
                        measurement = row["measurement"]
                        if measurement is None:
                            raise ValueError("missing sensor measurement")
                        ControlState(**measurement)
                        last_estimate = measurement
                    elif row["measurement"] is not None:
                        raise ValueError("unexpected sensor measurement")
                    if row["estimate"] != last_estimate:
                        raise ValueError("invalid held estimate")
                    expected_layers = {name: sample_step if i % interval == 0 else None
                                       for name, interval in (("position", intervals[0]), ("altitude", intervals[0]),
                                                              ("attitude", intervals[1]), ("rate", intervals[2]))}
                    if row["control_samples"] != expected_layers:
                        raise ValueError("invalid control sampling")
            if result["format_version"] == 5:
                if settings is None:
                    if any(row[key] is not None for key in ("delayed_command", "nominal_target", "voltage_limited", "residual")):
                        raise ValueError("unexpected uncertainty data")
                else:
                    check_delay(rows, i, settings.delay_steps)
                    nominal = np.asarray(row["nominal_target"], dtype=float)
                    flags = row["voltage_limited"]
                    if nominal.shape != (4,) or not np.isfinite(nominal).all() or len(flags) != 4 or any(type(x) is not bool for x in flags):
                        raise ValueError(f"step {i}: invalid nominal_target or voltage_limited")
                    if row["residual"] is not None and (np.asarray(row["residual"]).shape != (4,) or not np.isfinite(row["residual"]).all()):
                        raise ValueError(f"step {i}: invalid residual")
            loads.check(row)
        i = None
        final = State(**result["final_state"])
        ControlState.from_state(final)
        _check_time(final.time, experiment.steps, experiment.dt, accumulated)
    except (KeyError, TypeError, OverflowError) as error:
        location = f"step {i}" if i is not None else "experiment"
        raise ValueError(f"{location}: invalid result ({error})") from error


def evaluate(result, axis=2, band=.05, dwell=1.):
    """Evaluate pre-step samples; settling is limited to the observed window."""
    if isinstance(axis, bool) or not isinstance(axis, Integral) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    if not np.isfinite([band, dwell]).all() or band <= 0 or dwell <= 0:
        raise ValueError("band and dwell must be finite and positive")
    rows = result["samples"]
    if not rows:
        raise ValueError("at least one sample required")
    dt = float(result["scenario"]["dt"])
    position = np.asarray([r["state"]["position"] for r in rows], dtype=float)
    target = np.asarray([r["reference"]["position"] for r in rows], dtype=float)
    loads = np.asarray([r["applied"] for r in rows], dtype=float)
    if (position.shape != (len(rows), 3) or target.shape != (len(rows), 3) or loads.shape != (len(rows), 4)
            or not np.isfinite(dt) or dt <= 0 or not all(np.isfinite(x).all() for x in (position, target, loads))):
        raise ValueError("invalid samples")
    rms = float(np.sqrt(np.mean(np.sum((position - target)**2, axis=1))))
    usage = (np.abs(loads).sum(axis=0) * dt).tolist()
    changes = np.flatnonzero(np.diff(target[:, axis]) != 0) + 1
    overshoot = settling = None
    reason = None
    if len(changes) == 0:
        reason = "no_step"
    elif len(changes) > 1:
        reason = "multiple_steps"
    elif changes[0] == len(rows) - 1:
        reason = "insufficient_samples"
    else:
        start = int(changes[0])
        goal = target[start, axis]
        direction = np.sign(goal - target[start-1, axis])
        overshoot = max(0., float(np.max(direction * (position[start:, axis] - goal))))
        within = np.abs(position[start:, axis] - goal) <= band
        if not within[-1]:
            reason = "not_settled"
        else:
            outside = np.flatnonzero(~within)
            first = start + (int(outside[-1]) + 1 if len(outside) else 0)
            if (len(rows) - 1 - first) * dt + 1e-12 < dwell:
                reason = "insufficient_window"
            else:
                settling = float((first - start) * dt)
    return dict(position_rms_m=rms, applied_abs_integral=usage,
                overshoot_m=overshoot, settling_time_s=settling, reason=reason)
