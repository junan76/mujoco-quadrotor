"""Instantaneous rotor loads and bounded allocation in body coordinates."""

from dataclasses import dataclass

import numpy as np

ORDER = ("fl", "fr", "rl", "rr")
REACTION = (-1, 1, 1, -1)  # Body torque, opposite to propeller rotation.


@dataclass(frozen=True)
class RotorParameters:
    """Synthetic coefficients (N, N m per squared rad/s) and speeds (rad/s)."""

    k_f: float = 1e-6
    k_m: float = 1e-8
    omega_min: float = 0
    omega_max: float = 3000

    def __post_init__(self):
        if not np.isfinite([self.k_f, self.k_m, self.omega_min, self.omega_max]).all():
            raise ValueError("rotor parameters must be finite")
        if self.k_f <= 0 or self.k_m <= 0:
            raise ValueError("rotor coefficients must be positive")
        if not 0 <= self.omega_min < self.omega_max:
            raise ValueError("expected 0 <= omega_min < omega_max")


@dataclass(frozen=True)
class RotorResult:
    speeds: tuple
    thrusts: tuple
    saturated: tuple
    actual: tuple
    residual: tuple | None = None


def vector4(values):
    u = np.asarray(values, dtype=float)
    if u.shape != (4,) or not np.isfinite(u).all():
        raise ValueError("expected four finite command components")
    return u


class RotorModel:
    def __init__(self, positions, params=RotorParameters()):
        self.params = params
        self.positions = np.array(positions, dtype=float, copy=True)
        if self.positions.shape != (4, 3) or not np.isfinite(self.positions).all():
            raise ValueError("expected four finite body-frame rotor positions")
        self.positions.setflags(write=False)
        x, y = self.positions[:, :2].T
        yaw = np.array(REACTION) * (params.k_m / params.k_f)
        self._matrix = np.vstack((np.ones(4), y, -x, yaw))
        if np.linalg.matrix_rank(self._matrix) != 4:
            raise ValueError("singular rotor allocation matrix")

    @classmethod
    def from_model(cls, model, params=RotorParameters()):
        center = model.body("quad").ipos
        return cls([model.site(name).pos - center for name in ORDER], params)

    def forward(self, speeds) -> RotorResult:
        requested = vector4(speeds)
        p = self.params
        omega = np.clip(requested, p.omega_min, p.omega_max)
        return self._loads(omega, omega != requested)

    def scaled_load(self, omega, scales=1.):
        """Compute body load from bounded speeds and per-rotor force factors."""
        squared = np.square(omega)
        thrusts = self.params.k_f * squared * scales
        forces = np.zeros((4, 3))
        forces[:, 2] = thrusts
        torque = np.cross(self.positions, forces).sum(axis=0)
        torque[2] += self.params.k_m * np.dot(REACTION, squared * scales)
        actual = np.array([thrusts.sum(), *torque])
        return thrusts, actual

    def _loads(self, omega, saturated, target=None):
        thrusts, actual = self.scaled_load(omega)
        residual = None if target is None else tuple((target - actual).tolist())
        return RotorResult(tuple(omega.tolist()), tuple(thrusts.tolist()),
                           tuple(saturated.tolist()), tuple(actual.tolist()), residual)

    def allocate(self, command) -> RotorResult:
        """Clip individual thrusts and report target minus achieved load."""
        target = vector4(command)
        p = self.params
        requested = np.linalg.solve(self._matrix, target)
        low = p.k_f * p.omega_min**2
        high = p.k_f * p.omega_max**2
        thrusts = np.clip(requested, low, high)
        # Ignore roundoff from solving at a physical bound.
        saturated = np.abs(thrusts - requested) > 64 * np.spacing(high)
        omega = np.clip(np.sqrt(thrusts / p.k_f), p.omega_min, p.omega_max)
        return self._loads(omega, saturated, target)
