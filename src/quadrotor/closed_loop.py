"""Adapter between numerical control and a simulation instance."""

import numpy as np
from contextlib import contextmanager

from .control import CascadedController, ControlState


class ClosedLoop:
    def __init__(self, simulation, controller=None, sensor=None):
        self.simulation = simulation
        self.controller = controller or CascadedController(dt=simulation.model.opt.timestep)
        self.sensor = sensor
        if not np.isclose(self.controller.dt, simulation.model.opt.timestep, rtol=1e-12, atol=0):
            raise ValueError("controller and simulation timesteps must match")
        if sensor is not None and not np.isclose(sensor.dt, self.controller.dt, rtol=1e-12, atol=0):
            raise ValueError("sensor and simulation timesteps must match")
        self.last_measurement = None
        self.last_estimate = None
        self.last_sample_step = None

    def reset(self, initial=None):
        state = self.simulation.reset() if initial is None else self.simulation.reset(initial)
        self.controller.reset()
        if self.sensor is not None:
            self.sensor.reset()
        self.last_measurement = self.last_estimate = self.last_sample_step = None
        return state

    def _command(self, reference):
        """Calculate the command for the next physics step."""
        result = self.simulation.last_rotors
        residual = result.residual if result is not None and result.residual is not None else (0.,)*4
        state = ControlState.from_state(self.simulation.state)
        if self.sensor is not None:
            state, self.last_measurement, self.last_sample_step = self.sensor.update(state)
            self.last_estimate = state
        return self.controller.update(state, reference, residual)

    @contextmanager
    def _rollback_on_failure(self):
        sensor_snapshot = self.sensor.snapshot() if self.sensor is not None else None
        controller_snapshot = self.controller.snapshot()
        previous = (self.last_measurement, self.last_estimate, self.last_sample_step)
        try:
            yield
        except Exception:
            self.controller.restore(controller_snapshot)
            if self.sensor is not None:
                self.sensor.restore(sensor_snapshot)
            self.last_measurement, self.last_estimate, self.last_sample_step = previous
            raise

    def command(self, reference):
        """Advance only the sensor and controller, for standalone use."""
        with self._rollback_on_failure():
            return self._command(reference)

    def step(self, reference):
        """Commit one complete closed-loop step, or restore its entry state."""
        with self._rollback_on_failure(), self.simulation._rollback_on_failure():
            return self.simulation.step(self._command(reference))
