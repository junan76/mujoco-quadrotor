"""Cross-field checks for experiment logs, independent of the installed MJCF."""

import numpy as np

# Frozen calibration of the L0 asset shipped with the original v1–v5 logs.
L0_VERSION = "025bf71882eecba456336a4ccf5041ad6d2a1c7fc5368e70b6dbbe9dec9933c6"
INERTIA = np.array([.000985518333333333, .001943851666666667, .002689786666666667])


def check_value(field, value, expected, step=None):
    prefix = "metadata" if step is None else f"step {step}"
    a, b = np.asarray(value), np.asarray(expected)
    if (a.shape != b.shape or a.dtype.kind not in "iuf" or
            not np.allclose(a, b, atol=1e-9, rtol=1e-9)):
        raise ValueError(f"{prefix}: inconsistent {field}")


def check_initial(state, initial):
    for key in ("position", "velocity", "rates"):
        check_value(key, getattr(state, key), getattr(initial, key), 0)
    q = np.asarray(initial.quaternion, dtype=float)
    q = q / np.linalg.norm(q)
    if np.dot(q, state.quaternion) < 0:
        q = -q
    check_value("quaternion", state.quaternion, q, 0)


def check_mass(meta, settings):
    if meta["model_version"] == L0_VERSION:
        scale = settings.mass_scale if settings else 1.
        check_value("actual_mass", meta["actual_mass"], .695 * scale)
        check_value("actual_inertia", meta["actual_inertia"], INERTIA * scale)


def check_delay(rows, i, delay):
    """Experiments submit loads; startup padding alone uses direct rotor commands."""
    row = rows[i]
    record = row["delayed_command"]
    if (record["received_mode"] != "load" or type(record["received_step"]) is not int
            or record["received_step"] != i):
        raise ValueError(f"step {i}: invalid received_mode or received_step")
    check_value("requested vs received", record["received"], row["requested"], i)
    source = i - delay
    mode, command = ("rotors", [0.]*4) if source < 0 else ("load", rows[source]["requested"])
    origin = record["source_step"]
    if ((source < 0 and origin is not None) or
            (source >= 0 and (type(origin) is not int or origin != source))):
        raise ValueError(f"step {i}: invalid source_step")
    if record["executed_mode"] != mode:
        raise ValueError(f"step {i}: invalid executed_mode")
    check_value("executed", record["executed"], command, i)


class LoadChecks:
    """Check actuator equations without replaying the controller or rigid body."""

    def __init__(self, meta, params, settings, dt):
        from .motors import MotorDynamics
        from .rotors import RotorModel

        self.settings = settings
        self.rotors = None
        self.motor = None
        if meta["model_version"] == L0_VERSION:
            a = .0788424061
            self.rotors = RotorModel([(a, a, .012), (a, -a, .012),
                                      (-a, a, .012), (-a, -a, .012)], params)
        if meta["model"] in ("L2", "L3", "L4"):
            maximum = params.omega_max * (settings.voltage_scale if settings else 1.)
            self.motor = MotorDynamics(dt, meta["motor_tau"], params.omega_min,
                                       maximum, meta["motor_initial"])

    def check(self, row):
        i = row["step"]
        target = row.get("motor_target")
        if self.rotors is not None:
            if self.settings:
                record = row["delayed_command"]
                if record["executed_mode"] == "rotors":
                    result = self.rotors.forward(record["executed"])
                else:
                    result = self.rotors.allocate(record["executed"])
                check_value("nominal_target", row["nominal_target"], result.speeds, i)
                if result.residual is None:
                    if row["residual"] is not None:
                        raise ValueError(f"step {i}: unexpected residual")
                else:
                    check_value("residual", row["residual"], result.residual, i)
            else:
                result = self.rotors.allocate(row["requested"])
            check_value("allocated", row["allocated"], result.actual, i)
            if tuple(row["saturated"]) != result.saturated:
                raise ValueError(f"step {i}: inconsistent saturated")
            target = result.speeds

        if self.motor is None:
            check_value("applied", row["applied"], row["allocated"], i)
            return

        if self.settings:
            target = row["nominal_target"]
        limited, speeds, flags = self.motor.candidate(target)
        if self.settings and not np.array_equal(flags, row["voltage_limited"]):
            raise ValueError(f"step {i}: inconsistent voltage_limited")
        check_value("motor_target", row["motor_target"], limited, i)
        check_value("motor_after", row["motor_after"], speeds, i)
        self.motor.speeds = speeds
        if self.rotors is not None:
            scales = self.settings.motor_scales if self.settings else (1.,)*4
            _, actual = self.rotors.scaled_load(speeds, scales)
            check_value("applied", row["applied"], actual, i)
