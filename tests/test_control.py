import numpy as np
import pytest

from quadrotor.control import (AltitudeController, AttitudeController, CascadedController, ControlParameters, ControlState,
                               PositionController, RateController, Reference)


def test_numeric_interface_validation():
    state = ControlState((0, 0, 2), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
    assert state.position == (0, 0, 2)
    assert Reference().position == state.position
    assert ControlParameters().mass == .695
    for bad in ((0, 0), (0, np.nan, 0)):
        with pytest.raises(ValueError):
            Reference(bad)
    with pytest.raises(ValueError):
        ControlState((0, 0, 2), (0, 0, 0, 0), (0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        ControlParameters(max_thrust=0)


def test_rate_validation_and_anti_windup():
    controller = RateController()
    for sign in (-1, 1):
        controller.reset()
        output = controller.update((0, 0, 0), (sign, 0, 0), .001)
        assert sign * output[0] > 0
        before = (controller.integral.copy(), controller.output.copy(), controller.previous.copy())
        with pytest.raises(ValueError):
            controller.update((0, 0, 0), (1, 0, 0), 0)
        for a, b in zip(before, (controller.integral, controller.output, controller.previous)):
            np.testing.assert_array_equal(a, b)
        controller.reset()
        for _ in range(100):
            controller.update((0, 0, 0), (sign * 100, 0, 0), .001, (sign, 0, 0))
        assert controller.integral[0] == 0
        assert abs(controller.output[0]) <= controller.parameters.max_torque[0]
    controller.reset()
    assert controller.previous is None and not controller.integral.any()


def test_rate_recovers_on_l1():
    from quadrotor import Simulation, State
    sim = Simulation(level="L1")
    sim.reset(State(rates=(.5, 0, 0)))
    controller = RateController()
    torque = (0, 0, 0)
    for step in range(4000):
        if step % 2 == 0:
            torque = controller.update(sim.state.rates, (0, 0, 0), .001,
                                       sim.last_rotors.residual[1:] if sim.last_rotors else (0, 0, 0))
        state = sim.step((6.81795, *torque))
        if step >= 3000:
            assert np.linalg.norm(state.rates) < .05


def test_attitude_wrap_and_sign():
    c = AttitudeController()
    q = (np.cos(np.deg2rad(179)/2), 0, 0, np.sin(np.deg2rad(179)/2))
    target = (np.cos(np.deg2rad(-179)/2), 0, 0, np.sin(np.deg2rad(-179)/2))
    out = c.update(q, target, .004)
    assert 0 < out[2] < .2
    np.testing.assert_allclose(out, c.update(-np.array(q), target, .004))


def test_attitude_recovers_on_l1():
    from quadrotor import Simulation, State
    sim = Simulation(level="L1")
    sim.reset(State(quaternion=(np.cos(np.pi/36), np.sin(np.pi/36), 0, 0)))
    rate, attitude = RateController(), AttitudeController()
    target = (0, 0, 0)
    torque = (0, 0, 0)
    for step in range(6000):
        if step % 8 == 0:
            target = attitude.update(sim.state.quaternion, (1, 0, 0, 0), .004)
        if step % 2 == 0:
            torque = rate.update(sim.state.rates, target, .001)
        state = sim.step((6.81795, *torque))
        if step >= 5000:
            assert 2*np.arccos(min(1, abs(state.quaternion[0]))) < np.deg2rad(3)
            assert np.linalg.norm(state.rates) < .1


def test_altitude_hover_and_recovery():
    from quadrotor import Simulation, State
    c = AltitudeController()
    assert c.update(2, 0, (1, 0, 0, 0), 2, .01) == pytest.approx(6.81795)
    for initial, high in ((2.2, False), (2., True)):
        sim = Simulation(level="L1")
        sim.reset(State(position=(0, 0, initial)))
        c = AltitudeController(ControlParameters(max_thrust=8 if high else 15))
        thrust = 0.
        for step in range(20000 if high else 12000):
            if step % 20 == 0:
                state = sim.state
                target = 20 if high and step < 4000 else 2
                thrust = c.update(state.position[2], state.velocity[2], state.quaternion, target, .01)
            state = sim.step((thrust, 0, 0, 0))
            if not high and step >= 10000:
                assert abs(state.position[2]-2) < .1 and abs(state.velocity[2]) < .1
        if high:
            assert abs(state.position[2]-2) < .5 and abs(state.velocity[2]) < .3


def test_position_direction_and_yaw():
    c = PositionController()
    plus = c.update((0, 0, 2), (0, 0, 0), (1, 0, 2), 0, .01)
    minus = c.update((0, 0, 2), (0, 0, 0), (-1, 0, 2), 0, .01)
    turned = c.update((0, 0, 2), (0, 0, 0), (1, 0, 2), np.pi/2, .01)
    assert plus[2] > 0 and minus[2] < 0
    # The world-frame body Z direction is independent of the commanded yaw.
    def body_z(q):
        w, x, y, z = q
        return (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y))
    np.testing.assert_allclose(body_z(plus), body_z(turned), atol=1e-12)


def test_position_recovers_on_l1():
    from quadrotor import Simulation, State
    sim = Simulation(level="L1")
    sim.reset(State(position=(.3, -.3, 2.2)))
    position, altitude, attitude, rate = PositionController(), AltitudeController(), AttitudeController(), RateController()
    desired, rates, torque, thrust = (1, 0, 0, 0), (0, 0, 0), (0, 0, 0), 0
    for step in range(20000):
        state = sim.state
        if step % 20 == 0:
            desired = position.update(state.position, state.velocity, (0, 0, 2), 0, .01)
            thrust = altitude.update(state.position[2], state.velocity[2], state.quaternion, 2, .01)
        if step % 8 == 0:
            rates = attitude.update(state.quaternion, desired, .004)
        if step % 2 == 0:
            torque = rate.update(state.rates, rates, .001)
        state = sim.step((thrust, *torque))
        if step >= 18000:
            assert np.linalg.norm(np.array(state.position) - (0, 0, 2)) < .15
            assert np.linalg.norm(state.velocity) < .15
            assert 2*np.arccos(min(1, abs(state.quaternion[0]))) < np.deg2rad(5)


def test_scheduler_order_period_and_hold():
    c = CascadedController()
    calls = []
    for name in ("position", "altitude", "attitude", "rate"):
        layer = getattr(c, name)
        original = layer.update
        def record(*args, _name=name, _original=original, **kwargs):
            calls.append((c.step_index, _name, args[-2] if _name in ("altitude", "rate") else args[-1]))
            return _original(*args, **kwargs)
        layer.update = record
    state = ControlState((0, 0, 2), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
    for i in range(40):
        assert c.update(state, Reference()) == pytest.approx((6.81795, 0, 0, 0))
    assert [(i, n) for i, n, _ in calls if i == 0] == [(0, n) for n in ("position", "altitude", "attitude", "rate")]
    for name, interval, period in (("position", 20, .01), ("altitude", 20, .01), ("attitude", 8, .004), ("rate", 2, .001)):
        assert [(i, d) for i, n, d in calls if n == name] == [(i, period) for i in range(0, 40, interval)]
    with pytest.raises(ValueError):
        CascadedController(dt=.0007)


def test_residual_feedback_and_replay():
    from quadrotor import Simulation, State
    from quadrotor.closed_loop import ClosedLoop
    controller = CascadedController()
    state = ControlState((0, 0, 0), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
    controller.update(state, Reference((0, 0, 20)), (1, .1, -.1, .1))
    assert controller.altitude.integral == 0
    rate = RateController()
    rate.update((0, 0, 0), (1, -1, 1), .001, (.1, -.1, .1))
    np.testing.assert_array_equal(rate.integral, (0, 0, 0))
    sim = Simulation(level="L1")
    loop = ClosedLoop(sim)
    initial = State(position=(.3, -.3, 2.2))
    histories = []
    for _ in range(2):
        loop.reset(initial)
        history = []
        for step in range(8000):
            result = loop.step(Reference())
            history.append((*loop.controller.output, *result.position, *result.quaternion,
                            *result.velocity, *result.rates))
        histories.append(history)
    np.testing.assert_allclose(histories[0], histories[1], rtol=0, atol=1e-9)


def test_closed_loop_rejects_invalid_input_without_mutation():
    c = CascadedController()
    state = ControlState((0, 0, 2), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
    c.update(state, Reference())
    before = (c.step_index, c.output, c.rate.integral.copy(), c.altitude.integral)
    with pytest.raises(ValueError):
        c.update(state, Reference(), (0, 0, np.nan, 0))
    assert c.step_index == before[0] and c.output == before[1] and c.altitude.integral == before[3]
    np.testing.assert_array_equal(c.rate.integral, before[2])
