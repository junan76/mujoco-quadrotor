import numpy as np
import pytest

from quadrotor.control import ControlState
from quadrotor.sensors import SensorConfig, StateSensor


def state(position=(0, 0, 2), quaternion=(1, 0, 0, 0)):
    return ControlState(position, quaternion, (1, 0, 0), (0, 0, 0))


def test_bias_rotation_and_hold():
    config = SensorConfig(period=.01, position_bias=(.1, 0, 0), attitude_bias=(np.pi/2, 0, 0))
    sensor = StateSensor(.0005, config)
    q = (2*np.cos(np.pi/4), 0, 0, 2*np.sin(np.pi/4))
    estimate, measurement, step = sensor.update(state(quaternion=q))
    assert step == 0 and estimate == measurement
    np.testing.assert_allclose(estimate.position, (.1, 0, 2), atol=1e-12)
    np.testing.assert_allclose(estimate.quaternion, (.5, .5, .5, .5), atol=1e-12)
    for _ in range(19):
        estimate, measurement, step = sensor.update(state((1, 0, 2)))
        assert measurement is None and step == 0 and estimate.position[0] == .1
    assert sensor.update(state((1, 0, 2)))[0].position[0] == 1.1
    sensor.reset()
    assert sensor.estimate is None and sensor.sample_step is None


def test_rng_replay_and_atomic_failure():
    cfg = SensorConfig(period=.001, seed=7, position_std=(.1, .1, .1))
    a, b = StateSensor(.001, cfg), StateSensor(.001, cfg)
    for _ in range(100):
        assert a.update(state()) == b.update(state())
    a.reset(); b.reset()
    with pytest.raises(ValueError):
        a.update(state((float("nan"), 0, 0)))
    assert a.update(state()) == b.update(state())
    overflowing = StateSensor(.001, SensorConfig(period=.001, position_bias=(1e308, 0, 0), seed=3))
    snapshot = overflowing.rng.bit_generator.state
    with pytest.raises(ValueError):
        overflowing.update(state((1e308, 0, 0)))
    assert overflowing.rng.bit_generator.state == snapshot and overflowing.step_index == 0
    for bad in (0, -.01, .0007):
        with pytest.raises(ValueError):
            StateSensor(.0005, SensorConfig(period=bad))


def test_closed_loop_truth_and_estimate_replay():
    from quadrotor import Simulation, State
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.control import Reference
    histories = []
    for sensor in (None, StateSensor(.0005, SensorConfig(period=.0005))):
        loop = ClosedLoop(Simulation(level="L1"), sensor=sensor)
        loop.reset(State(position=(.3, -.3, 2.2)))
        rows = []
        for _ in range(2000):
            state_value = loop.step(Reference())
            rows.append((*state_value.position, *state_value.velocity, *loop.controller.output))
        histories.append(rows)
    np.testing.assert_allclose(*histories, atol=1e-9, rtol=0)


def test_sensor_seed_closed_loop_replay():
    from quadrotor import Simulation
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.control import Reference
    sensor = StateSensor(.0005, SensorConfig(seed=4, position_std=(.01,)*3))
    loop = ClosedLoop(Simulation(level="L1"), sensor=sensor)
    runs = []
    for _ in range(2):
        loop.reset()
        rows = []
        for _ in range(100):
            s = loop.step(Reference())
            rows.append((s.position, loop.last_estimate.position, loop.last_sample_step))
        runs.append(rows)
    assert runs[0] == runs[1]


def test_failed_controller_update_restores_sensor_and_controller(monkeypatch):
    from quadrotor import Simulation
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.control import Reference
    config = SensorConfig(period=.001, seed=3, position_std=(.1,)*3)
    loop = ClosedLoop(Simulation(level="L1"), sensor=StateSensor(.0005, config))
    baseline = ClosedLoop(Simulation(level="L1"), sensor=StateSensor(.0005, config))
    original = loop.controller.rate.update
    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise ValueError("failed control")
    monkeypatch.setattr(loop.controller.rate, "update", fail)
    with pytest.raises(ValueError):
        loop.command(Reference())
    monkeypatch.undo()
    assert loop.sensor.step_index == 0 and loop.controller.step_index == 0
    np.testing.assert_allclose(loop.command(Reference()), baseline.command(Reference()), atol=1e-12)
    assert loop.last_estimate == baseline.last_estimate
