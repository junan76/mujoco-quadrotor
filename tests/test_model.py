import numpy as np
import pytest

from quadrotor import load_model


def test_geometry():
    model = load_model()
    assert model.nv == 6
    assert model.body("quad").mass.item() == pytest.approx(.695)
    np.testing.assert_allclose(model.body("quad").ipos, 0)
    for left, right in [("fl", "rr"), ("fr", "rl")]:
        distance = np.linalg.norm(model.site(left).pos - model.site(right).pos)
        assert distance == pytest.approx(.223)


def test_inertia():
    sides = np.array([.15, .05, .05])
    arm = .223 / np.sqrt(8)
    inertia = .575 / 12 * (sides @ sides * np.eye(3) - np.diag(sides**2))
    for x in (-arm, arm):
        for y in (-arm, arm):
            r = np.array([x, y, 0])
            inertia += .03 * (r @ r * np.eye(3) - np.outer(r, r))
    principal = load_model().body("quad").inertia
    np.testing.assert_allclose(np.diag(principal), inertia, atol=1e-14)
    assert np.all(principal > 0)
    assert 2 * max(principal) < sum(principal)
