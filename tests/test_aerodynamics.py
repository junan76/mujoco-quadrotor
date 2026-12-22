import numpy as np
import pytest

from quadrotor.aerodynamics import drag_force


def test_drag_analytic_and_validation():
    force = drag_force((3, 4, 0), (1, 0, 0), .1)
    np.testing.assert_allclose(force, (-.2*np.sqrt(20), -.4*np.sqrt(20), 0), atol=1e-12)
    assert np.dot(force, (2, 4, 0)) < 0
    np.testing.assert_array_equal(drag_force((2, -1, 0), (2, -1, 0), .1), (0, 0, 0))
    np.testing.assert_array_equal(drag_force((1e308, 0, 0), (-1e308, 0, 0), 0), (0, 0, 0))
    for velocity, wind, coefficient in (((1e308, 0, 0), (-1e308, 0, 0), .1),
                                         ((1, 0, 0), (0, 0, 0), -1),
                                         ((1, 0, 0), (0, np.nan, 0), .1)):
        with pytest.raises(ValueError):
            drag_force(velocity, wind, coefficient)


def test_l3_zero_drag_matches_l2_and_slot_restore(monkeypatch):
    from quadrotor import Simulation, State
    a, b = Simulation(level="L2"), Simulation(level="L3", drag_coefficient=0)
    initial = State(position=(0, 0, 2), velocity=(3, 0, 0))
    for sim in (a, b):
        sim.reset(initial, motor_speeds=(1000,)*4)
    for _ in range(2000):
        left = a.step((6.81795, 0, 0, 0))
        right = b.step((6.81795, 0, 0, 0))
        np.testing.assert_allclose(left.position, right.position, atol=1e-9)
        np.testing.assert_allclose(left.rates, right.rates, atol=1e-9)
        np.testing.assert_allclose(a.motors.speeds, b.motors.speeds, atol=1e-9)
    body = b.model.body("quad").id
    b.data.xfrc_applied[body] = (1, 2, 3, 4, 5, 6)
    b.step_rotors((0,)*4)
    np.testing.assert_array_equal(b.data.xfrc_applied[body], (1, 2, 3, 4, 5, 6))
    import mujoco
    def fail(*args):
        raise RuntimeError("physics failed")
    monkeypatch.setattr(mujoco, "mj_step", fail)
    with pytest.raises(RuntimeError):
        b.step_rotors((0,)*4)
    np.testing.assert_array_equal(b.data.xfrc_applied[body], (1, 2, 3, 4, 5, 6))


def test_l3_preserves_existing_external_force():
    from quadrotor import Simulation, State
    l2, l3 = Simulation(level="L2"), Simulation(level="L3", drag_coefficient=0)
    for sim in (l2, l3):
        sim.data.xfrc_applied[sim.model.body("quad").id] = (1, 2, 3, .01, .02, .03)
    for _ in range(30):
        a, b = l2.step_rotors((1000,)*4), l3.step_rotors((1000,)*4)
        np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-10)
        np.testing.assert_allclose(a.rates, b.rates, atol=1e-10)
    l2, l3 = Simulation(level="L2"), Simulation(level="L3", wind=(0, 2, 0))
    for sim in (l2, l3):
        sim.reset(State(velocity=(3, 0, 0)))
    force = drag_force((3, 0, 0), (0, 2, 0), .1)
    l2.data.xfrc_applied[l2.model.body("quad").id] = (*((1, 2, 3) + force), .01, .02, .03)
    l3.data.xfrc_applied[l3.model.body("quad").id] = (1, 2, 3, .01, .02, .03)
    a, b = l2.step_rotors((1000,)*4), l3.step_rotors((1000,)*4)
    np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-10)
    np.testing.assert_allclose(a.rates, b.rates, atol=1e-10)


def test_l3_com_velocity_tracks_current_pose():
    import mujoco
    from quadrotor import Simulation, State
    sim = Simulation(level="L3", wind=(0, 2, 0))
    body = sim.model.body("quad").id
    sim.model.body_ipos[body] = (.02, .03, 0)
    sim.model.body_sameframe[body] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    sim.reset(State(quaternion=(np.cos(.3), 0, 0, np.sin(.3)), velocity=(3, 0, 0), rates=(0, 0, 2)))
    for _ in range(20):
        mujoco.mj_kinematics(sim.model, sim.data)
        rotation = sim.data.xmat[body].reshape(3, 3).copy()
        expected = sim.data.qvel[:3] + np.cross(rotation @ sim.data.qvel[3:], rotation @ sim.model.body_ipos[body])
        sim.step_rotors((1000,)*4)
        np.testing.assert_allclose(sim.last_air_velocity, expected, atol=1e-10)
        np.testing.assert_allclose(sim.last_drag, drag_force(expected, (0, 2, 0), .1), atol=1e-10)


def test_l3_convergence():
    from quadrotor import Simulation, State
    velocities = []
    for dt in (.001, .0005):
        sim = Simulation(dt=dt, level="L3")
        sim.reset(State(velocity=(3, 0, 0)))
        for _ in range(round(.1 / dt)):
            state = sim.step_rotors((0,)*4)
        velocities.append(state.velocity)
    assert np.linalg.norm(np.subtract(*velocities)) < .01


def test_l3_replay_reset_and_overflow():
    from quadrotor import Simulation, State
    sim = Simulation(level="L3", wind=(0, 2, 0))
    histories = []
    for _ in range(2):
        sim.reset(State(velocity=(3, 0, 0)))
        assert sim.last_drag is None
        history = []
        for _ in range(100):
            state = sim.step_rotors((1000,)*4)
            history.append((*state.position, *state.velocity, *sim.last_drag))
        histories.append(history)
    np.testing.assert_allclose(*histories, rtol=0, atol=1e-9)
    sim.wind = np.array((-1e308, 0, 0))
    sim.data.qvel[0] = 1e308
    before = sim.state
    speeds, snapshot = sim.motors.speeds.copy(), sim.last_rotors
    with pytest.raises(ValueError):
        sim.step_rotors((1000,)*4)
    assert sim.state == before and sim.last_rotors is snapshot
    np.testing.assert_array_equal(sim.motors.speeds, speeds)
