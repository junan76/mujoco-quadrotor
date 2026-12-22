import numpy as np
import pytest

from quadrotor.uncertainty import Uncertainty


def test_uncertainty_config_validation():
    for kwargs in (dict(mass_scale=0), dict(mass_scale=np.inf), dict(voltage_scale=0),
                   dict(voltage_scale=1.1), dict(motor_scales=(1, 1, -1, 1)),
                   dict(delay_steps=-1), dict(delay_steps=True), dict(delay_steps=20001)):
        with pytest.raises(ValueError):
            Uncertainty(**kwargs)
    from quadrotor import Simulation
    with pytest.raises(ValueError):
        Simulation(level="L4", uncertainty=Uncertainty(motor_scales=(1e308,)*4, delay_steps=2))


def test_l4_mass_voltage_and_rotor_factors():
    from quadrotor import Simulation
    params = Uncertainty(mass_scale=2, voltage_scale=.5, motor_scales=(2, 1, 1, 1))
    sim = Simulation(level="L4", uncertainty=params)
    other = Simulation(level="L3")
    assert sim.model.body("quad").mass[0] == pytest.approx(1.39)
    assert other.model.body("quad").mass[0] == pytest.approx(.695)
    sim.reset(motor_speeds=(1500,)*4)
    sim.step_rotors((1500,)*4)
    assert sim.last_rotors.thrusts == pytest.approx((4.5, 2.25, 2.25, 2.25), abs=1e-9)
    sim.step_rotors((2000,)*4)
    assert all(sim.last_rotors.voltage_limited)
    sim.reset()
    assert sim.model.body("quad").mass[0] == pytest.approx(1.39)
    with pytest.raises(ValueError):
        sim.reset(motor_speeds=(2000,)*4)
    state = sim.step_rotors((0,)*4)
    assert state.velocity[2] == pytest.approx(-9.81*.0005, abs=1e-9)


def test_delay_queue_reset_copy_and_failure(monkeypatch):
    from quadrotor import Simulation
    sim = Simulation(level="L4", uncertainty=Uncertainty(delay_steps=2))
    values = np.array([1000.]*4)
    sim.step_rotors(values)
    values[:] = 2000
    assert sim.last_command["source_step"] is None
    assert sim.last_rotors.target_speeds == (0, 0, 0, 0)
    sim.step((6.81795, 0, 0, 0))
    sim.step_rotors((500,)*4)
    assert sim.last_command["source_step"] == 0
    assert sim.last_rotors.target_speeds == (1000,)*4
    sim.step_rotors((0,)*4)
    assert sim.last_command["executed_mode"] == "load"
    assert sim.last_rotors.residual is not None
    sim.step_rotors((0,)*4)
    assert sim.last_rotors.residual is None
    before = (sim.state, sim.motors.speeds.copy(), list(sim._delay_queue), sim.command_step)
    with pytest.raises(ValueError):
        sim.step((np.nan,)*4)
    assert sim.state == before[0] and sim._delay_queue == before[2] and sim.command_step == before[3]
    np.testing.assert_array_equal(sim.motors.speeds, before[1])
    with pytest.raises(ValueError):
        sim.step((1e308, 1e308, 1e308, 1e308))
    assert sim.state == before[0] and sim._delay_queue == before[2] and sim.command_step == before[3]
    np.testing.assert_array_equal(sim.motors.speeds, before[1])
    monkeypatch.setattr(sim, "_advance", lambda load: (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(RuntimeError):
        sim.step_rotors((1000,)*4)
    assert sim._delay_queue == before[2] and sim.command_step == before[3]
    np.testing.assert_array_equal(sim.motors.speeds, before[1])
    sim.reset()
    assert sim.command_step == 0 and all(item[2] is None for item in sim._delay_queue)


def test_l4_neutral_matches_l3():
    from quadrotor import Simulation, State
    a, b = Simulation(level="L3"), Simulation(level="L4")
    for sim in (a, b):
        sim.reset(State(velocity=(1, 0, 0)), motor_speeds=(1000,)*4)
    for _ in range(2000):
        x, y = a.step((6.81795, .01, 0, 0)), b.step((6.81795, .01, 0, 0))
        np.testing.assert_allclose(x.position, y.position, atol=1e-9)
        np.testing.assert_allclose(x.quaternion, y.quaternion, atol=1e-9)
        np.testing.assert_allclose(a.motors.speeds, b.motors.speeds, atol=1e-9)
        np.testing.assert_allclose(a.last_rotors.actual, b.last_rotors.actual, atol=1e-9)
