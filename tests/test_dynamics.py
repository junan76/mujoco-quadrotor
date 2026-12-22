import numpy as np
import pytest

from quadrotor import Simulation, State

ZERO = (0, 0, 0, 0)
HOVER = (6.81795, 0, 0, 0)


def test_snapshot():
    sim = Simulation()
    c = np.sqrt(.5)
    initial = State(quaternion=(c, 0, 0, c), velocity=(1, 0, 0), rates=(2, 0, 0))
    snapshot = sim.reset(initial)
    rotation = sim.data.body("quad").xmat.reshape(3, 3)
    np.testing.assert_allclose(rotation[:, 0], (0, 1, 0), atol=1e-14)
    sim.step(ZERO)
    assert snapshot == initial
    assert sim.state != snapshot


def test_fall_and_hover():
    sim = Simulation()
    for _ in range(400):
        s = sim.step(ZERO)
    assert s.position[2] == pytest.approx(1.8038, abs=.001)
    assert s.velocity[2] == pytest.approx(-1.962, abs=1e-6)
    sim.reset()
    for _ in range(2000):
        s = sim.step(HOVER)
    assert np.linalg.norm(np.subtract(s.position, State().position)) <= 1e-6
    assert np.linalg.norm(s.velocity) <= 1e-6
    np.testing.assert_allclose(s.quaternion, State().quaternion, atol=1e-10)


def test_tilt():
    sim = Simulation()
    a = np.pi / 12
    sim.reset(State(quaternion=(np.cos(a), 0, np.sin(a), 0)))
    for _ in range(200):
        s = sim.step(HOVER)
    assert s.velocity[0] == pytest.approx(.4905, abs=1e-6)
    assert np.linalg.norm(s.rates) < 1e-8


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("torque", [-.01, .01])
def test_torque(axis, torque):
    sim = Simulation()
    cmd = np.zeros(4)
    cmd[1 + axis] = torque
    for _ in range(20):
        s = sim.step(cmd)
    expected = torque * .01 / sim.model.body("quad").inertia[axis]
    assert s.rates[axis] == pytest.approx(expected, abs=1e-6)
    assert max(abs(np.delete(s.rates, axis))) < 1e-8


@pytest.mark.parametrize("dt", [0, -.1, np.inf, np.nan])
def test_invalid_dt(dt):
    with pytest.raises(ValueError, match="dt"):
        Simulation(dt)


def test_replay():
    sim = Simulation()

    def replay():
        assert sim.reset() == State()
        states = [sim.step((6, .001, 0, .002)) for _ in range(400)]
        assert states[-1].time == pytest.approx(.2, abs=1e-12)
        return states

    assert replay() == replay()
    sim.reset()
    assert sim.step(ZERO).rates == (0, 0, 0)
