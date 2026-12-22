"""L0 and L1 quadrotor simulation."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .rotors import RotorModel, RotorParameters, RotorResult, vector4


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


class Simulation:
    def __init__(self, dt: float = .0005, *, level="L0",
                 rotor_params: RotorParameters | None = None):
        if level not in ("L0", "L1"):
            raise ValueError("level must be L0 or L1")
        if level == "L0" and rotor_params is not None:
            raise ValueError("rotor_params requires L1")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.model = load_model()
        self.rotors = None
        if level == "L1":
            self.rotors = RotorModel.from_model(self.model, rotor_params or RotorParameters())
        self.model.opt.timestep = dt
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self, initial: State = State()) -> State:
        """Restore pose and velocities at t=0, clearing all prior inputs."""
        q = np.asarray(initial.quaternion, dtype=float)
        norm = np.linalg.norm(q)
        if q.shape != (4,) or not np.isfinite(norm) or norm == 0:
            raise ValueError("expected a nonzero finite wxyz quaternion")
        d = self.data
        self.last_rotors: RotorResult | None = None
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = initial.position
        d.qpos[3:] = q / norm
        d.qvel[:3] = initial.velocity
        d.qvel[3:] = initial.rates
        mujoco.mj_forward(self.model, d)
        return self.state

    @property
    def state(self) -> State:
        d = self.data
        return State(d.time, tuple(d.qpos[:3]), tuple(d.qpos[3:]),
                     tuple(d.qvel[:3]), tuple(d.qvel[3:]))

    def step(self, command) -> State:
        """Advance one step with [thrust, roll, pitch, yaw] in N and N m."""
        if self.rotors is None:
            return self._advance(vector4(command))
        self.last_rotors = self.rotors.allocate(command)
        return self._advance(self.last_rotors.actual)

    def step_rotors(self, speeds) -> State:
        """Drive L1 directly with FL, FR, RL, RR speed magnitudes in rad/s."""
        if self.rotors is None:
            raise ValueError("step_rotors requires L1")
        self.last_rotors = self.rotors.forward(speeds)
        return self._advance(self.last_rotors.actual)

    def _advance(self, load) -> State:
        self.data.ctrl[:] = load
        mujoco.mj_step(self.model, self.data)
        return self.state
