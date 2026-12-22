import numpy as np
import pytest

from quadrotor.motors import MotorDynamics


def test_motor_step_and_validation():
    motor = MotorDynamics(.0005, .05)
    for _ in range(100):
        target, motor.speeds, flags = motor.candidate((1000,)*4)
    np.testing.assert_allclose(motor.speeds, [1000*(1-np.exp(-1))]*4, atol=1e-8)
    motor.reset((1000,)*4)
    for _ in range(100):
        target, motor.speeds, flags = motor.candidate((-100,)*4)
    np.testing.assert_allclose(motor.speeds, [1000*np.exp(-1)]*4, atol=1e-8)
    assert flags.all()
    before = motor.speeds.copy()
    for invalid in ((np.nan,)*4, (0,)*3):
        with pytest.raises(ValueError):
            motor.candidate(invalid)
        np.testing.assert_array_equal(before, motor.speeds)
    for bad in (0, -1, np.inf):
        with pytest.raises(ValueError):
            MotorDynamics(.0005, bad)
    with pytest.raises(ValueError):
        motor.reset((3001,)*4)


def test_l2_simulation_reset_feedback_and_failure(monkeypatch):
    from quadrotor import Simulation
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.control import Reference
    sim = Simulation(level="L2")
    for _ in range(100):
        sim.step_rotors((1000,)*4)
    np.testing.assert_allclose(sim.motors.speeds, [1000*(1-np.exp(-1))]*4, atol=1e-8)
    sim.reset(motor_speeds=(500,)*4)
    sim.step((6.81795, 0, 0, 0))
    assert max(abs(x) for x in sim.last_rotors.residual) < 1e-9
    np.testing.assert_allclose(sim.rotors.forward(sim.last_rotors.target_speeds).actual,
                               sim.last_rotors.allocated, atol=1e-9)
    sim.step((-4, 0, 0, 0))
    assert any(abs(x) > 1 for x in sim.last_rotors.residual)
    sim.step_rotors((4000,)*4)
    assert sim.last_rotors.residual is None and all(sim.last_rotors.saturated)
    loop = ClosedLoop(sim)
    captured = []
    original = loop.controller.update
    def capture(state, reference, residual):
        captured.append(residual)
        return original(state, reference, residual)
    monkeypatch.setattr(loop.controller, "update", capture)
    loop.command(Reference())
    assert captured[-1] == (0, 0, 0, 0)
    before = sim.motors.speeds.copy()
    monkeypatch.setattr(sim, "_advance", lambda load: (_ for _ in ()).throw(RuntimeError("failed")))
    with pytest.raises(RuntimeError):
        sim.step_rotors((1000,)*4)
    np.testing.assert_array_equal(sim.motors.speeds, before)


def test_l2_replay_and_invalid_atomicity():
    from quadrotor import Simulation
    sim = Simulation(level="L2")
    histories = []
    for _ in range(2):
        sim.reset(motor_speeds=(500,)*4)
        rows = []
        for i in range(200):
            state = sim.step_rotors((1000+i,)*4)
            rows.append((*state.position, *state.quaternion, *state.velocity, *state.rates, *sim.motors.speeds))
        histories.append(rows)
    np.testing.assert_allclose(*histories, rtol=0, atol=1e-9)
    before, motor, snapshot = sim.state, sim.motors.speeds.copy(), sim.last_rotors
    for command in ((0,)*3, (float("nan"),)*4):
        with pytest.raises(ValueError):
            sim.step(command)
        assert sim.state == before and sim.last_rotors is snapshot
        np.testing.assert_array_equal(sim.motors.speeds, motor)
    from quadrotor import State
    for bad in (State(position=(0, float("nan"), 2)), State(rates=(0, 0)), State(time=float("nan"))):
        with pytest.raises(ValueError):
            sim.reset(bad, motor_speeds=(0,)*4)
        assert sim.state == before and sim.last_rotors is snapshot
        np.testing.assert_array_equal(sim.motors.speeds, motor)
