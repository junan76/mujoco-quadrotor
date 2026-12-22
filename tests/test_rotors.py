import numpy as np
import pytest

from quadrotor import load_model
from quadrotor.rotors import RotorModel, RotorParameters

A = .223 / np.sqrt(8)
XY = [(A, A), (A, -A), (-A, A), (-A, -A)]


@pytest.fixture
def rotors():
    return RotorModel.from_model(load_model())


def test_positions(rotors):
    np.testing.assert_allclose(rotors.positions[:, :2], XY, rtol=0, atol=1e-10)


def test_custom_parameters():
    model = RotorModel.from_model(load_model(), RotorParameters(2e-6, 3e-8, 500, 1000))
    result = model.forward([0, 500, 500, 2000])
    assert result.thrusts == pytest.approx([.5, .5, .5, 2])
    assert result.actual[3] == pytest.approx(-.0225)


@pytest.mark.parametrize("kwargs", [
    dict(k_f=0), dict(k_m=-1), dict(omega_min=-1), dict(omega_max=0),
    dict(omega_max=np.inf), dict(k_f=np.nan),
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        RotorParameters(**kwargs)


@pytest.mark.parametrize("i,sign", list(enumerate([-1, 1, 1, -1])))
def test_single_rotor(rotors, i, sign):
    x, y = XY[i]
    result = rotors.forward(1000 * np.eye(4)[i])
    assert result.actual == pytest.approx([1, y, -x, .01*sign], abs=1e-9)
    assert result.residual is None


def test_speed_clipping(rotors):
    result = rotors.forward([-100, 1000, 2000, 3500])
    assert result.speeds == (0, 1000, 2000, 3000)
    assert result.thrusts == pytest.approx([0, 1, 4, 9], abs=1e-9)
    assert result.saturated == (True, False, False, True)


def test_singular_geometry():
    with pytest.raises(ValueError, match="singular"):
        RotorModel(np.zeros((4, 3)))


def test_asymmetric_target(rotors):
    result = rotors.allocate([10, -2*A, 4*A, 0])
    assert result.speeds == pytest.approx(1000*np.sqrt([1, 2, 3, 4]), abs=1e-6)
    assert not any(result.saturated)
    assert result.residual == pytest.approx([0]*4, abs=1e-9)


@pytest.mark.parametrize("total", [0, 6.81795, 36])
def test_collective(rotors, total):
    result = rotors.allocate([total, 0, 0, 0])
    assert result.thrusts == pytest.approx([total/4]*4, abs=1e-9)
    assert not any(result.saturated)


def test_single_clip(rotors):
    result = rotors.allocate([13, 9*A, -9*A, -.09])
    assert result.thrusts == pytest.approx([9, 1, 1, 1], abs=1e-9)
    assert result.saturated == (True, False, False, False)
    assert result.residual == pytest.approx([1, A, -A, -.01], abs=1e-9)
    assert result.actual == rotors.forward(result.speeds).actual


def test_negative_collective(rotors):
    result = rotors.allocate([-4, 0, 0, 0])
    assert all(result.saturated)
    assert result.actual == result.speeds == (0, 0, 0, 0)
    assert result.residual == (-4, 0, 0, 0)


@pytest.mark.parametrize("invalid", [[1], [0, 0, np.nan, 0], [np.inf]*4])
def test_invalid_command(rotors, invalid):
    for method in (rotors.forward, rotors.allocate):
        with pytest.raises(ValueError):
            method(invalid)
