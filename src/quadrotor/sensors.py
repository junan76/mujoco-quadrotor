"""Idealized direct state measurements and zero-order-hold estimates."""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
import math

import numpy as np

from .control import ControlState, _multiply, _quaternion, _vector


@dataclass(frozen=True)
class SensorConfig:
    period: float = .01
    seed: int = 0
    position_bias: tuple = (0., 0., 0.)
    velocity_bias: tuple = (0., 0., 0.)
    attitude_bias: tuple = (0., 0., 0.)
    rates_bias: tuple = (0., 0., 0.)
    position_std: tuple = (0., 0., 0.)
    velocity_std: tuple = (0., 0., 0.)
    attitude_std: tuple = (0., 0., 0.)
    rates_std: tuple = (0., 0., 0.)

    def __post_init__(self):
        if isinstance(self.period, (bool, np.bool_)):
            raise ValueError("period must be numeric")
        object.__setattr__(self, "period", float(self.period))
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError("period must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        object.__setattr__(self, "seed", int(self.seed))
        for name in ("position_bias", "velocity_bias", "attitude_bias", "rates_bias",
                     "position_std", "velocity_std", "attitude_std", "rates_std"):
            value = _vector(getattr(self, name), 3, name)
            if name.endswith("_std") and np.any(value < 0):
                raise ValueError("standard deviation must be nonnegative")
            object.__setattr__(self, name, tuple(value))


class StateSensor:
    """Sample a numerical state; latest measurement is the held estimate."""

    def __init__(self, dt, config=SensorConfig()):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        ratio = config.period / dt
        if not np.isfinite(ratio) or round(ratio) < 1 or not np.isclose(ratio, round(ratio), rtol=1e-9, atol=0):
            raise ValueError("sensor period must be an integer multiple of dt")
        self.dt, self.config, self.interval = float(dt), config, round(ratio)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.config.seed)
        self.step_index = 0
        self.estimate = None
        self.sample_step = None

    def snapshot(self):
        return (self.step_index, self.estimate, self.sample_step,
                deepcopy(self.rng.bit_generator.state))

    def restore(self, snapshot):
        self.step_index, self.estimate, self.sample_step, rng_state = snapshot
        self.rng.bit_generator.state = rng_state

    def update(self, state):
        state = ControlState(state.position, state.quaternion, state.velocity, state.rates)
        measurement = None
        if self.step_index % self.interval == 0:
            candidate = np.random.default_rng()
            candidate.bit_generator.state = deepcopy(self.rng.bit_generator.state)
            values = {}
            with np.errstate(over="ignore", invalid="ignore"):
                for name in ("position", "velocity", "attitude", "rates"):
                    perturbation = np.asarray(getattr(self.config, name + "_bias")) + candidate.normal(
                        size=3) * np.asarray(getattr(self.config, name + "_std"))
                    if not np.isfinite(perturbation).all():
                        raise ValueError("measurement perturbation is not representable")
                    values[name] = perturbation
                angle = math.hypot(*values["attitude"])
                if not math.isfinite(angle):
                    raise ValueError("attitude error is not representable")
                delta = np.r_[math.cos(angle/2), values["attitude"] * (math.sin(angle/2)/angle if angle else .5)]
                q = _quaternion(_multiply(_quaternion(state.quaternion), delta))
                measurement = ControlState(tuple(np.asarray(state.position) + values["position"]), tuple(q),
                                           tuple(np.asarray(state.velocity) + values["velocity"]),
                                           tuple(np.asarray(state.rates) + values["rates"]))
            self.rng.bit_generator.state = deepcopy(candidate.bit_generator.state)
            self.estimate, self.sample_step = measurement, self.step_index
        if self.estimate is None:
            raise RuntimeError("no measurement available")
        self.step_index += 1
        return self.estimate, measurement, self.sample_step
