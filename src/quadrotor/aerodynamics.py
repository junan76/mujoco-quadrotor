"""World-frame quadratic drag for a constant wind."""

import math
import numpy as np


def _vector3(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be three finite values")
    return vector


def drag_force(velocity, wind, coefficient):
    velocity = _vector3(velocity, "velocity")
    wind = _vector3(wind, "wind")
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError("drag coefficient must be finite and nonnegative")
    if coefficient == 0:
        return np.zeros(3)
    with np.errstate(over="ignore", invalid="ignore"):
        relative = velocity - wind
        if not np.isfinite(relative).all():
            raise ValueError("relative velocity is not representable")
        speed = math.hypot(*relative)
        force = -coefficient * speed * relative
    if not np.isfinite(force).all():
        raise ValueError("drag force is not representable")
    return force
