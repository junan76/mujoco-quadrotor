"""L0–L4 quadrotor simulation."""

from contextlib import contextmanager

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .rotors import RotorModel, RotorParameters, RotorResult, vector4
from .motors import MotorDynamics
from .aerodynamics import _vector3, drag_force
from .uncertainty import Uncertainty


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("l0.xml")))


@dataclass(frozen=True)
class State:
    """SI units. World position/velocity, body-to-world wxyz, body rates."""

    time: float = 0.0
    position: tuple = (0., 0., 2.)
    quaternion: tuple = (1., 0., 0., 0.)
    velocity: tuple = (0., 0., 0.)
    rates: tuple = (0., 0., 0.)


@dataclass(frozen=True)
class MotorResult:
    target_speeds: tuple
    speeds: tuple
    saturated: tuple
    allocated: tuple
    actual: tuple
    residual: tuple | None
    nominal_target: tuple | None = None
    voltage_limited: tuple | None = None
    thrusts: tuple | None = None


class Simulation:
    def __init__(self, dt: float = .0005, *, level="L0",
                 rotor_params: RotorParameters | None = None, motor_tau=.05,
                 drag_coefficient=.1, wind=(0., 0., 0.), uncertainty=None):
        if level not in ("L0", "L1", "L2", "L3", "L4"):
            raise ValueError("level must be L0 through L4")
        if uncertainty is not None and (level != "L4" or not isinstance(uncertainty, Uncertainty)):
            raise ValueError("uncertainty requires L4 and an Uncertainty configuration")
        self.uncertainty = (uncertainty or Uncertainty()) if level == "L4" else None
        if level == "L0" and rotor_params is not None:
            raise ValueError("rotor_params requires L1")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.model = load_model()
        self.rotors = None
        if level in ("L1", "L2", "L3", "L4"):
            self.rotors = RotorModel.from_model(self.model, rotor_params or RotorParameters())
        self.motors = None
        if level in ("L2", "L3", "L4"):
            p = self.rotors.params
            maximum = p.omega_max * (self.uncertainty.voltage_scale if self.uncertainty else 1.)
            self.motors = MotorDynamics(dt, motor_tau, p.omega_min, maximum,
                                        (p.omega_min,)*4)
        self.aerodynamics = level in ("L3", "L4")
        self.wind = _vector3(wind, "wind").copy()
        drag_force((0, 0, 0), self.wind, drag_coefficient)
        self.drag_coefficient = float(drag_coefficient)
        self.model.opt.timestep = dt
        self.data = mujoco.MjData(self.model)
        if self.uncertainty:
            body = self.model.body("quad").id
            with np.errstate(over="ignore", invalid="ignore"):
                mass = self.model.body_mass[body] * self.uncertainty.mass_scale
                inertia = self.model.body_inertia[body] * self.uncertainty.mass_scale
                coefficients = np.asarray(self.uncertainty.motor_scales) * max(self.rotors.params.k_f, self.rotors.params.k_m)
                max_square = np.square(self.motors.maximum)
                max_thrust = self.rotors.params.k_f * max_square * np.asarray(self.uncertainty.motor_scales)
                max_yaw = self.rotors.params.k_m * max_square * np.asarray(self.uncertainty.motor_scales)
                load_bounds = (max_thrust.sum(), np.dot(np.abs(self.rotors.positions[:, 1]), max_thrust),
                               np.dot(np.abs(self.rotors.positions[:, 0]), max_thrust), max_yaw.sum())
            if (not np.isfinite(mass) or not np.isfinite(inertia).all() or not np.isfinite(coefficients).all()
                    or not np.isfinite(load_bounds).all() or mass <= 0 or np.any(inertia <= 0)):
                raise ValueError("scaled physical parameters are invalid")
            self.model.body_mass[body] = mass
            self.model.body_inertia[body] = inertia
            mujoco.mj_setConst(self.model, self.data)
        self.reset()

    def reset(self, initial: State = State(), *, motor_speeds=None) -> State:
        """Restore pose and velocities at t=0, clearing all prior inputs."""
        from .control import ControlState

        ControlState.from_state(initial)
        if not np.isfinite(initial.time):
            raise ValueError("initial time must be finite")
        q = np.asarray(initial.quaternion, dtype=float)
        norm = np.linalg.norm(q)
        if q.shape != (4,) or not np.isfinite(norm) or norm == 0:
            raise ValueError("expected a nonzero finite wxyz quaternion")
        if motor_speeds is not None and self.motors is None:
            raise ValueError("motor_speeds requires L2")
        if self.motors is not None:
            speeds = self.motors.validate_initial(motor_speeds if motor_speeds is not None
                                                   else (self.motors.minimum,)*4)
        d = self.data
        self.last_rotors: RotorResult | None = None
        self.last_drag = None
        self.last_air_velocity = None
        self.command_step = 0
        self.last_command = None
        self._delay_queue = ([('rotors', (0.,)*4, None)] * self.uncertainty.delay_steps
                             if self.uncertainty else [])
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = initial.position
        d.qpos[3:] = q / norm
        d.qvel[:3] = initial.velocity
        d.qvel[3:] = initial.rates
        mujoco.mj_forward(self.model, d)
        if self.motors is not None:
            self.motors.reset(speeds)
        return self.state

    @property
    def state(self) -> State:
        d = self.data
        return State(d.time, tuple(d.qpos[:3]), tuple(d.qpos[3:]),
                     tuple(d.qvel[:3]), tuple(d.qvel[3:]))

    @contextmanager
    def _rollback_on_failure(self):
        """Checkpoint integration inputs; ancillary snapshots are replaced, not mutated."""
        fields = mujoco.mjtState.mjSTATE_INTEGRATION
        saved = np.empty(mujoco.mj_stateSize(self.model, fields))
        mujoco.mj_getState(self.model, self.data, saved, fields)
        history = (self.last_rotors, self.last_drag, self.last_air_velocity,
                   self.command_step, self.last_command, self._delay_queue)
        speeds = self.motors.speeds if self.motors is not None else None
        try:
            yield
        except Exception:
            (self.last_rotors, self.last_drag, self.last_air_velocity,
             self.command_step, self.last_command, self._delay_queue) = history
            if self.motors is not None:
                self.motors.speeds = speeds
            mujoco.mj_setState(self.model, self.data, saved, fields)
            # Refresh transforms without evaluating the external force that failed.
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            raise

    def step(self, command) -> State:
        """Advance one step with [thrust, roll, pitch, yaw] in N and N m."""
        if self.uncertainty is not None:
            return self._delayed_step("load", command)
        if self.rotors is None:
            return self._advance(vector4(command))
        if self.motors is not None:
            allocated = self.rotors.allocate(command)
            return self._advance_motors(allocated)
        result = self.rotors.allocate(command)
        state = self._advance(result.actual)
        self.last_rotors = result
        return state

    def step_rotors(self, speeds) -> State:
        """Drive L1 directly with FL, FR, RL, RR speed magnitudes in rad/s."""
        if self.uncertainty is not None:
            return self._delayed_step("rotors", speeds)
        if self.rotors is None:
            raise ValueError("step_rotors requires L1")
        if self.motors is not None:
            return self._advance_motors(self.rotors.forward(speeds))
        result = self.rotors.forward(speeds)
        state = self._advance(result.actual)
        self.last_rotors = result
        return state

    def _delayed_step(self, mode, values):
        incoming = (mode, tuple(vector4(values)), self.command_step)
        # Reject non-representable nominal allocations before they enter the queue.
        self._checked_allocation(incoming)
        if self.uncertainty.delay_steps:
            executed = self._delay_queue[0]
            next_queue = self._delay_queue[1:] + [incoming]
        else:
            executed, next_queue = incoming, []
        allocated = self._checked_allocation(executed)
        state = self._advance_motors(allocated)
        self._delay_queue = next_queue
        self.last_command = dict(received_mode=mode, received=incoming[1], received_step=incoming[2],
                                 executed_mode=executed[0], executed=executed[1], source_step=executed[2])
        self.command_step += 1
        return state

    def _checked_allocation(self, command):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            allocated = (self.rotors.allocate(command[1]) if command[0] == "load"
                         else self.rotors.forward(command[1]))
        for value in (allocated.speeds, allocated.thrusts, allocated.actual, allocated.residual):
            if value is not None and not np.isfinite(value).all():
                raise ValueError("command produces non-finite allocation")
        return allocated

    def _advance_motors(self, allocated):
        target, next_speed, voltage_flags = self.motors.candidate(allocated.speeds)
        scales = self.uncertainty.motor_scales if self.uncertainty else (1.,)*4
        with np.errstate(over="ignore", invalid="ignore"):
            thrusts, load = self.rotors.scaled_load(next_speed, scales)
        if not np.isfinite(load).all():
            raise ValueError("actual rotor load is not representable")
        snapshot = MotorResult(tuple(target), tuple(next_speed), allocated.saturated,
                               allocated.actual, tuple(load), allocated.residual,
                               tuple(allocated.speeds), tuple(bool(x) for x in voltage_flags), tuple(thrusts))
        state = self._advance(snapshot.actual)
        self.motors.speeds = next_speed
        self.last_rotors = snapshot
        return state

    def _advance(self, load) -> State:
        if not self.aerodynamics:
            self.data.ctrl[:] = load
            mujoco.mj_step(self.model, self.data)
            return self.state
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        body_id = self.model.body("quad").id
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacBodyCom(self.model, self.data, jacobian, None, body_id)
        velocity = jacobian @ self.data.qvel
        force = drag_force(velocity, self.wind, self.drag_coefficient)
        slot = self.data.xfrc_applied[body_id]
        previous = slot.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            combined = previous[:3] + force
        if not np.isfinite(previous).all() or not np.isfinite(combined).all():
            raise ValueError("combined external force is not representable")
        try:
            slot[:3] = combined
            self.data.ctrl[:] = load
            mujoco.mj_step(self.model, self.data)
        finally:
            slot[:] = previous
        self.last_drag = tuple(force)
        self.last_air_velocity = tuple(velocity)
        return self.state
