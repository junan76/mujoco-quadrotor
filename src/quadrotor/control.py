"""Engine-independent flight-control primitives; all quantities use SI units."""

from dataclasses import dataclass
from copy import deepcopy

import numpy as np


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return result.copy()


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class ControlState:
    """World position/velocity, body-to-world wxyz, body rates, SI units."""
    position: tuple
    quaternion: tuple
    velocity: tuple
    rates: tuple

    def __post_init__(self):
        for name, size in (("position", 3), ("quaternion", 4),
                           ("velocity", 3), ("rates", 3)):
            object.__setattr__(self, name, tuple(_vector(getattr(self, name), size, name)))
        if np.linalg.norm(self.quaternion) < 1e-12:
            raise ValueError("quaternion must be nonzero")

    @classmethod
    def from_state(cls, state):
        return cls(state.position, state.quaternion, state.velocity, state.rates)


@dataclass(frozen=True)
class Reference:
    """World position in m and yaw in radians."""
    position: tuple = (0., 0., 2.)
    yaw: float = 0.

    def __post_init__(self):
        if isinstance(self.yaw, (bool, np.bool_)):
            raise ValueError("yaw must be numeric")
        object.__setattr__(self, "yaw", float(self.yaw))
        object.__setattr__(self, "position", tuple(_vector(self.position, 3, "position")))
        if not np.isfinite(self.yaw):
            raise ValueError("yaw must be finite")


@dataclass(frozen=True)
class ControlParameters:
    """Simulation-tuned defaults; not calibrated flight hardware parameters."""
    mass: float = .695
    gravity: float = 9.81
    max_tilt: float = .5
    max_rate: tuple = (3., 3., 2.)
    max_torque: tuple = (.35, .35, .08)
    max_thrust: float = 15.
    rate_integral_limit: tuple = (.1, .1, .04)

    def __post_init__(self):
        for name in ("mass", "gravity", "max_tilt", "max_thrust"):
            _positive(getattr(self, name), name)
        if self.max_tilt >= np.pi / 2:
            raise ValueError("max_tilt must be less than pi/2")
        for name in ("max_rate", "max_torque", "rate_integral_limit"):
            v = _vector(getattr(self, name), 3, name)
            if np.any(v <= 0):
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, tuple(v))


class RateController:
    """Body-rate PID. Integral stores its torque contribution in N m."""

    def __init__(self, parameters=ControlParameters(), kp=(.025, .025, .015),
                 ki=(.004, .004, .002), kd=(0., 0., 0.)):
        self.parameters = parameters
        self.kp = _vector(kp, 3, "kp")
        self.ki = _vector(ki, 3, "ki")
        self.kd = _vector(kd, 3, "kd")
        if any(np.any(v < 0) for v in (self.kp, self.ki, self.kd)):
            raise ValueError("PID gains must be nonnegative")
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.previous = None
        self.output = np.zeros(3)

    def snapshot(self):
        return deepcopy(self.__dict__)

    def restore(self, snapshot):
        self.__dict__.clear()
        self.__dict__.update(deepcopy(snapshot))

    def update(self, rates, target, dt, residual=(0., 0., 0.)):
        rates = _vector(rates, 3, "rates")
        target = _vector(target, 3, "target")
        residual = _vector(residual, 3, "residual")
        dt = _positive(dt, "dt")
        error = target - rates
        derivative = np.zeros(3) if self.previous is None else -(rates - self.previous) / dt
        delta = self.ki * error * dt
        candidate = np.clip(self.integral + delta, -np.asarray(self.parameters.rate_integral_limit),
                            self.parameters.rate_integral_limit)
        raw = self.kp * error + candidate + self.kd * derivative
        limit = np.asarray(self.parameters.max_torque)
        blocked = ((raw > limit) & (delta > 0)) | ((raw < -limit) & (delta < 0))
        blocked |= residual * delta > 1e-12
        self.integral = np.where(blocked, self.integral, candidate)
        self.output = np.clip(self.kp * error + self.integral + self.kd * derivative, -limit, limit)
        self.previous = rates
        return tuple(self.output)


def _quaternion(q):
    q = _vector(q, 4, "quaternion")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("quaternion must be nonzero")
    return q / norm


def _multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw))


class AttitudeController:
    """Shortest-rotation attitude feedback to body-frame rate target."""

    def __init__(self, parameters=ControlParameters(), kp=(5., 5., 3.)):
        self.parameters = parameters
        self.kp = _vector(kp, 3, "kp")
        if np.any(self.kp < 0):
            raise ValueError("kp must be nonnegative")

    def reset(self):
        pass

    def update(self, quaternion, target, dt):
        q, desired = _quaternion(quaternion), _quaternion(target)
        _positive(dt, "dt")
        error = _multiply(q * (1, -1, -1, -1), desired)
        if error[0] < 0:
            error = -error
        return tuple(np.clip(2 * self.kp * error[1:], -np.asarray(self.parameters.max_rate),
                             self.parameters.max_rate))


class AltitudeController:
    """World vertical position and velocity feedback to body thrust."""

    def __init__(self, parameters=ControlParameters(), kp=4., kd=3., ki=.2,
                 integral_limit=2.):
        self.parameters = parameters
        self.kp, self.kd, self.ki = (float(x) for x in (kp, kd, ki))
        if not np.isfinite((kp, kd, ki)).all() or min(kp, kd, ki) < 0:
            raise ValueError("gains must be finite and nonnegative")
        self.integral_limit = _positive(integral_limit, "integral_limit")
        self.reset()

    def reset(self):
        self.integral = 0.
        self.output = 0.

    def update(self, height, velocity, quaternion, target, dt, residual=0.):
        values = np.asarray((height, velocity, target, residual), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("height, velocity, target and residual must be finite")
        q = _quaternion(quaternion)
        dt = _positive(dt, "dt")
        error = target - height
        z_alignment = max(0.2, 1 - 2*(q[1]**2 + q[2]**2))
        delta = self.ki * error * dt
        candidate = np.clip(self.integral + delta, -self.integral_limit, self.integral_limit)
        p = self.parameters
        raw = (p.mass * (p.gravity + self.kp * error - self.kd * velocity) + candidate) / z_alignment
        if (raw > p.max_thrust and delta > 0) or (raw < 0 and delta < 0) or residual * delta > 1e-12:
            candidate = self.integral
        self.integral = float(candidate)
        raw = (p.mass * (p.gravity + self.kp * error - self.kd * velocity) + self.integral) / z_alignment
        self.output = float(np.clip(raw, 0, p.max_thrust))
        return self.output


class PositionController:
    """World horizontal position feedback to body-to-world attitude target."""

    def __init__(self, parameters=ControlParameters(), kp=2., kd=2.5):
        self.parameters = parameters
        self.kp, self.kd = float(kp), float(kd)
        if not np.isfinite((kp, kd)).all() or min(kp, kd) < 0:
            raise ValueError("gains must be finite and nonnegative")

    def reset(self):
        pass

    def update(self, position, velocity, target, yaw, dt):
        position = _vector(position, 3, "position")
        velocity = _vector(velocity, 3, "velocity")
        target = _vector(target, 3, "target")
        if not np.isfinite(yaw):
            raise ValueError("yaw must be finite")
        _positive(dt, "dt")
        acceleration = self.kp * (target[:2] - position[:2]) - self.kd * velocity[:2]
        magnitude = np.linalg.norm(acceleration)
        limit = self.parameters.gravity * np.tan(self.parameters.max_tilt)
        if magnitude > limit:
            acceleration *= limit / magnitude
        z = np.array((acceleration[0], acceleration[1], self.parameters.gravity))
        z /= np.linalg.norm(z)
        w = np.sqrt((1 + z[2]) / 2)
        tilt = np.array((w, -z[1]/(2*w), z[0]/(2*w), 0.))
        heading = np.array((np.cos(yaw/2), 0., 0., np.sin(yaw/2)))
        return tuple(_multiply(tilt, heading))


class CascadedController:
    """Integer-step scheduler. Call once before each physics step."""

    def __init__(self, dt=.0005, parameters=ControlParameters(),
                 position_period=.01, attitude_period=.004, rate_period=.001,
                 rate_controller=None):
        self.dt = _positive(dt, "dt")
        self.periods = tuple(_positive(p, "period") for p in
                             (position_period, attitude_period, rate_period))
        ratios = [p / self.dt for p in self.periods]
        if any(round(r) < 1 or not np.isclose(r, round(r), rtol=1e-9, atol=0) for r in ratios):
            raise ValueError("control periods must be integer multiples of dt")
        self.intervals = tuple(round(r) for r in ratios)
        self.position = PositionController(parameters)
        self.altitude = AltitudeController(parameters)
        self.attitude = AttitudeController(parameters)
        self.rate = RateController(parameters) if rate_controller is None else rate_controller
        if not all(callable(getattr(self.rate, name, None)) for name in ('update', 'reset', 'snapshot', 'restore')):
            raise TypeError('rate controller must implement update, reset, snapshot and restore')
        self.reset()

    def snapshot(self):
        return (deepcopy({k: v for k, v in self.__dict__.items() if k != 'rate'}),
                self.rate.snapshot())

    def restore(self, snapshot):
        values, rate_state = snapshot
        self.rate.restore(rate_state)
        rate = self.rate
        self.__dict__.clear()
        self.__dict__.update(deepcopy(values))
        self.rate = rate

    def reset(self):
        for layer in (self.position, self.altitude, self.attitude, self.rate):
            layer.reset()
        self.step_index = 0
        self.desired_attitude = (1., 0., 0., 0.)
        self.desired_rates = (0., 0., 0.)
        self.thrust = 0.
        self.torque = (0., 0., 0.)
        self.output = (0., 0., 0., 0.)

    def update(self, state, reference, residual=(0., 0., 0., 0.)):
        # Validate the complete input before changing any layer's state.
        state = ControlState(state.position, state.quaternion, state.velocity, state.rates)
        reference = Reference(reference.position, reference.yaw)
        residual = _vector(residual, 4, "residual")
        i = self.step_index
        if i % self.intervals[0] == 0:
            self.desired_attitude = self.position.update(state.position, state.velocity,
                reference.position, reference.yaw, self.periods[0])
            self.thrust = self.altitude.update(state.position[2], state.velocity[2],
                state.quaternion, reference.position[2], self.periods[0], residual[0])
        if i % self.intervals[1] == 0:
            self.desired_rates = self.attitude.update(state.quaternion, self.desired_attitude, self.periods[1])
        if i % self.intervals[2] == 0:
            self.torque = self.rate.update(state.rates, self.desired_rates, self.periods[2], residual[1:])
        self.output = (self.thrust, *self.torque)
        self.step_index += 1
        return self.output
