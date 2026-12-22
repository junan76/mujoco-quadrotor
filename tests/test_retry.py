import mujoco
import numpy as np
import pytest

from quadrotor import Simulation
from quadrotor.closed_loop import ClosedLoop
from quadrotor.control import Reference
from quadrotor.sensors import SensorConfig, StateSensor
from quadrotor.uncertainty import Uncertainty


@pytest.mark.parametrize("level,fail_at", [("L3", 0), ("L4", 20)])
def test_retry(level, fail_at, monkeypatch):
    def make():
        settings = Uncertainty(delay_steps=4) if level == "L4" else None
        sensor = StateSensor(.0005, SensorConfig(seed=3, position_std=(.01,)*3))
        return ClosedLoop(Simulation(level=level, uncertainty=settings), sensor=sensor)

    loop, baseline = make(), make()
    sim = loop.simulation
    for i in range(100):
        if i == fail_at:
            before = sim.state
            ctrl = sim.data.ctrl.copy()
            original = mujoco.mj_step

            def fail_after_write(*args):
                original(*args)
                raise ValueError("injected engine error")

            with monkeypatch.context() as patch:
                if level == "L3":
                    sim.data.xfrc_applied[1, 0] = np.nan
                else:
                    patch.setattr(mujoco, "mj_step", fail_after_write)
                with pytest.raises(ValueError):
                    loop.step(Reference())
                sim.data.xfrc_applied[1, 0] = 0
            assert sim.state == before
            np.testing.assert_array_equal(sim.data.ctrl, ctrl)
            assert loop.controller.step_index == loop.sensor.step_index == i
        ref = Reference((0, 0, 3)) if level == "L3" else Reference()
        assert loop.step(ref) == baseline.step(ref)
        assert loop.controller.output == baseline.controller.output
        assert loop.last_estimate == baseline.last_estimate
        assert loop.last_sample_step == baseline.last_sample_step
        assert sim.last_command == baseline.simulation.last_command
        assert sim.last_rotors == baseline.simulation.last_rotors


def test_failed_step_not_observed(monkeypatch):
    from quadrotor.runtime import run_closed_loop

    loop = ClosedLoop(Simulation(level="L1"))
    observed = []
    original = loop.simulation.step

    def fail_second(command):
        state = original(command)
        if state.time > .0005:
            raise RuntimeError("second step")
        return state

    monkeypatch.setattr(loop.simulation, "step", fail_second)
    with pytest.raises(RuntimeError, match="second step"):
        run_closed_loop(loop, [Reference()]*2, observe=observed.append)
    assert observed == [loop.simulation.state]
    assert loop.controller.step_index == 1
