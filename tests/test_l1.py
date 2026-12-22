import numpy as np
import pytest

from quadrotor import RotorParameters, Simulation, State


def test_single_rotor_matches_l0():
    a = .223 / np.sqrt(8)
    ideal = Simulation()
    direct = Simulation(level="L1")
    for _ in range(20):
        expected = ideal.step([1, a, -a, -.01])
        actual = direct.step_rotors([1000, 0, 0, 0])
        assert actual.time == expected.time
        for key in ("position", "quaternion", "velocity", "rates"):
            assert getattr(actual, key) == pytest.approx(getattr(expected, key), abs=1e-8)


def test_limited_load_drives_body():
    sim = Simulation(level="L1", rotor_params=RotorParameters(omega_max=1000))
    state = sim.step([6.81795, 0, 0, 0])
    assert state.velocity[2] == pytest.approx((4/.695 - 9.81)*.0005)
    snapshot = sim.last_rotors
    sim.step_rotors([0]*4)
    assert all(snapshot.saturated)
    assert snapshot.residual == pytest.approx([2.81795, 0, 0, 0])
    assert sim.last_rotors.residual is None


def test_reset():
    sim = Simulation(level="L1")
    sim.step_rotors([4000, 0, 0, 0])
    assert sim.reset() == State()
    assert sim.last_rotors is None
    state = sim.step_rotors([0]*4)
    assert not any(sim.last_rotors.saturated)
    assert np.linalg.norm(state.rates) < 1e-9
    assert state.velocity[2] == pytest.approx(-.004905, abs=1e-9)


def test_invalid_input_preserves_state():
    sim = Simulation(level="L1")
    before = sim.step([6, 0, 0, 0])
    result = sim.last_rotors
    for method in (sim.step, sim.step_rotors):
        for bad in ([0]*3, [np.nan]*4):
            with pytest.raises(ValueError):
                method(bad)
            assert sim.state == before
            assert sim.last_rotors is result


def test_explicit_level():
    with pytest.raises(ValueError):
        Simulation(level="L5")
    with pytest.raises(ValueError):
        Simulation().step_rotors([0]*4)
