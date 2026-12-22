import subprocess
from pathlib import Path

import numpy as np
import pytest

from quadrotor.control import CascadedController, RateController, Reference
from quadrotor.native_controller import NativeRateController


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    source = Path(__file__).resolve().parents[1] / 'src/quadrotor/native/rate_controller.cpp'
    library = tmp_path_factory.mktemp('native') / 'rate.so'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fPIC', '-shared', '-fno-fast-math',
                    str(source), '-o', str(library)], check=True)
    return library


@pytest.mark.parametrize("kwargs", [{}, dict(kp=(.3, .4, .2), ki=(.1, .2, .15), kd=(.01, .02, .03))])
def test_rate_comparison_and_lifecycle(library, kwargs):
    python = RateController(**kwargs)
    with NativeRateController(library, **kwargs) as native:
        rng = np.random.default_rng(44)
        for i in range(1000):
            rates = rng.normal(0, 2, 3)
            target = rng.normal(0, 3, 3)
            residual = rng.choice([-.2, 0, .2], 3)
            dt = (.001, .003, .01)[i % 3]
            np.testing.assert_allclose(native.update(rates, target, dt, residual),
                                       python.update(rates, target, dt, residual), atol=1e-12, rtol=0)
            np.testing.assert_allclose(native.integral, python.integral, atol=1e-12, rtol=0)
        snapshot = native.snapshot()
        with pytest.raises(ValueError):
            native.update((1e308, 0, 0), (-1e308, 0, 0), .001)
        assert native.snapshot() == snapshot
        with pytest.raises(ValueError):
            native.restore((1.,) * 10)
        assert native.snapshot() == snapshot
        with pytest.raises(ValueError):
            native.update((0, 0), (0, 0, 0), .001)
        native.reset()
        assert native.previous is None
        native.restore(snapshot)
        assert native.snapshot() == snapshot
        with NativeRateController(library) as other:
            assert other.previous is None
    native.close()
    with pytest.raises(RuntimeError):
        native.update((0,)*3, (0,)*3, .001)


def test_closed_loop_comparison(library):
    from quadrotor import Simulation, State
    from quadrotor.closed_loop import ClosedLoop
    a = ClosedLoop(Simulation(level='L1'))
    with NativeRateController(library) as native:
        b = ClosedLoop(Simulation(level='L1'), CascadedController(rate_controller=native))
        for loop in (a, b):
            loop.reset(State(position=(.3, -.3, 2.2)))
        for i in range(4100):
            if i == 100:
                for loop in (a, b):
                    loop.reset(State(position=(.3, -.3, 2.2)))
            reference = Reference((0, 0, 20) if i < 100 else (0, 0, 2))
            x, y = a.step(reference), b.step(reference)
            np.testing.assert_allclose(a.controller.output, b.controller.output, atol=1e-8, rtol=0)
            np.testing.assert_allclose(a.controller.rate.integral, native.integral, atol=1e-8, rtol=0)
            for key in ('position', 'quaternion', 'velocity', 'rates'):
                np.testing.assert_allclose(getattr(x, key), getattr(y, key), atol=1e-8, rtol=0)


def test_native_failure_rolls_back_retry(library, monkeypatch):
    from quadrotor import Simulation
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.sensors import SensorConfig, StateSensor
    config = SensorConfig(seed=3, position_std=(.1,)*3)
    with NativeRateController(library) as native:
        a = ClosedLoop(Simulation(level='L1'), CascadedController(rate_controller=native), StateSensor(.0005, config))
        b = ClosedLoop(Simulation(level='L1'), sensor=StateSensor(.0005, config))
        original = native.update
        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise ValueError('injected failure')
        monkeypatch.setattr(native, 'update', fail)
        with pytest.raises(ValueError):
            a.command(Reference())
        monkeypatch.undo()
        assert a.controller.step_index == a.sensor.step_index == 0
        np.testing.assert_allclose(a.command(Reference()), b.command(Reference()), atol=1e-12)
        assert a.last_estimate == b.last_estimate


def test_abi_version_rejected(tmp_path):
    source = tmp_path / 'wrong.cpp'
    library = tmp_path / 'wrong.so'
    source.write_text('extern "C" int qr_version() { return 2; }')
    subprocess.run(['c++', '-shared', '-fPIC', str(source), '-o', str(library)], check=True)
    with pytest.raises(RuntimeError, match='ABI'):
        NativeRateController(library)


def test_nonzero_derivative_sensor_and_saturation(library):
    from quadrotor import Simulation, State
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.sensors import SensorConfig, StateSensor
    from quadrotor.rotors import RotorParameters
    cfg = SensorConfig(period=.001, seed=7, position_std=(.001,)*3)
    kwargs = dict(kd=(.002, .002, .001))
    with NativeRateController(library, **kwargs) as native:
        a = ClosedLoop(Simulation(level='L1', rotor_params=RotorParameters(omega_max=1500)), CascadedController(rate_controller=RateController(**kwargs)), StateSensor(.0005, cfg))
        b = ClosedLoop(Simulation(level='L1', rotor_params=RotorParameters(omega_max=1500)), CascadedController(rate_controller=native), StateSensor(.0005, cfg))
        for loop in (a, b):
            loop.reset(State(position=(.3, -.3, 2.2)))
        saw_residual = False
        for _ in range(400):
            x, y = a.step(Reference((1, -1, 20))), b.step(Reference((1, -1, 20)))
            saw_residual |= np.linalg.norm(a.simulation.last_rotors.residual) > 1e-9
            np.testing.assert_allclose(a.controller.output, b.controller.output, atol=1e-8, rtol=0)
            np.testing.assert_allclose(x.position, y.position, atol=1e-8, rtol=0)
        assert saw_residual
    for action in (native.snapshot, native.reset, lambda: native.restore((0.,)*10)):
        with pytest.raises(RuntimeError, match='closed'):
            action()


def test_native_physics_retry(library, monkeypatch):
    from quadrotor import Simulation
    from quadrotor.closed_loop import ClosedLoop

    with NativeRateController(library) as native:
        sim = Simulation(level="L1")
        loop = ClosedLoop(sim, CascadedController(rate_controller=native))
        original = sim.step
        before = native.snapshot()

        def fail(command):
            original(command)
            raise RuntimeError("post-step failure")

        ref = Reference((1, 0, 2))
        with monkeypatch.context() as patch:
            patch.setattr(sim, "step", fail)
            with pytest.raises(RuntimeError, match="post-step"):
                loop.step(ref)
        assert native.snapshot() == before
        assert sim.last_rotors is None
        assert loop.step(ref) == ClosedLoop(Simulation(level="L1")).step(ref)
