"""Fixed, explicitly simplified L4 uncertainty parameters."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .rotors import vector4


@dataclass(frozen=True)
class Uncertainty:
    mass_scale: float = 1.
    voltage_scale: float = 1.
    motor_scales: tuple = (1., 1., 1., 1.)
    delay_steps: int = 0

    def __post_init__(self):
        if isinstance(self.mass_scale, (bool, np.bool_)):
            raise ValueError("mass_scale must be numeric")
        object.__setattr__(self, "mass_scale", float(self.mass_scale))
        if isinstance(self.voltage_scale, (bool, np.bool_)):
            raise ValueError("voltage_scale must be numeric")
        object.__setattr__(self, "voltage_scale", float(self.voltage_scale))
        if not np.isfinite([self.mass_scale, self.voltage_scale]).all() or self.mass_scale <= 0 or not 0 < self.voltage_scale <= 1:
            raise ValueError("invalid mass or voltage scale")
        scales = vector4(self.motor_scales)
        if np.any(scales <= 0):
            raise ValueError("motor scales must be positive")
        if isinstance(self.delay_steps, bool) or not isinstance(self.delay_steps, Integral) or not 0 <= self.delay_steps <= 20000:
            raise ValueError("delay_steps must be an integer from 0 to 20000")
        object.__setattr__(self, "delay_steps", int(self.delay_steps))
        object.__setattr__(self, "motor_scales", tuple(scales))
