"""Adapter between numerical control and a simulation instance."""

import numpy as np

from .control import CascadedController, ControlState


class ClosedLoop:
    def __init__(self, simulation, controller=None):
        self.simulation = simulation
        self.controller = controller or CascadedController(dt=simulation.model.opt.timestep)
        if not np.isclose(self.controller.dt, simulation.model.opt.timestep, rtol=1e-12, atol=0):
            raise ValueError("controller and simulation timesteps must match")

    def reset(self, initial=None):
        state = self.simulation.reset() if initial is None else self.simulation.reset(initial)
        self.controller.reset()
        return state

    def command(self, reference):
        """Calculate the command for the next physics step."""
        result = self.simulation.last_rotors
        residual = result.residual if result is not None and result.residual is not None else (0.,)*4
        return self.controller.update(ControlState.from_state(self.simulation.state), reference, residual)

    def step(self, reference):
        return self.simulation.step(self.command(reference))
