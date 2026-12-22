"""First-order rotor-speed state with exact zero-order-hold update."""

import numpy as np

from .rotors import vector4


class MotorDynamics:
    def __init__(self, dt, tau=.05, minimum=0., maximum=3000., initial=(0.,)*4):
        if not np.isfinite([dt, tau, minimum, maximum]).all() or dt <= 0 or tau <= 0 or minimum < 0 or minimum >= maximum:
            raise ValueError("invalid motor parameters")
        self.dt, self.tau, self.minimum, self.maximum = dt, tau, minimum, maximum
        self.reset(initial)

    def validate_initial(self, speeds):
        value = vector4(speeds).copy()
        if np.any(value < self.minimum) or np.any(value > self.maximum):
            raise ValueError("initial speeds outside motor limits")
        return value

    def reset(self, speeds=(0.,)*4):
        self.speeds = self.validate_initial(speeds)

    def candidate(self, target):
        requested = vector4(target)
        limited = np.clip(requested, self.minimum, self.maximum)
        next_speed = limited + (self.speeds - limited) * np.exp(-self.dt / self.tau)
        return limited, next_speed, limited != requested
