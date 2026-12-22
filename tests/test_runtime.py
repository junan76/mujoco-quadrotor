import json
import os
import subprocess
import sys

import pytest

from quadrotor import Simulation
from quadrotor.runtime import run, run_closed_loop


@pytest.mark.parametrize("options", [[], ["--model", "L1"]])
def test_headless(options):
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY"):
        env.pop(key, None)
    env["MUJOCO_GL"] = "disable"
    output = subprocess.check_output(
        [sys.executable, "-m", "quadrotor", *options, "--headless", "--steps", "2000"], env=env
    )
    state = json.loads(output)
    assert state["time"] == pytest.approx(1, abs=1e-12)
    assert state["position"] == pytest.approx([0, 0, 2])
    assert state["quaternion"] == pytest.approx([1, 0, 0, 0], abs=1e-9)
    assert state["velocity"] == pytest.approx([0, 0, 0], abs=1e-6)


def test_cli_options():
    cmd = [sys.executable, "-m", "quadrotor"]
    assert subprocess.run(cmd + ["--headless", "--viewer"]).returncode == 2
    result = subprocess.check_output(cmd + ["--dt", ".001", "--steps", "10"])
    assert json.loads(result)["time"] == pytest.approx(.01)


desktop = pytest.mark.skipif(
    os.getenv("QUADROTOR_DESKTOP") != "1", reason="requires a desktop display"
)


@desktop
@pytest.mark.parametrize("level,hover", [("L0", False), ("L1", True), ("L1", False)])
def test_desktop_replay(level, hover):
    commands = [(6.8 + .3 * (i % 100) / 100, .001 if i < 1000 else -.001,
                 .0002, .0003) for i in range(2000)]
    if hover:
        commands = [(6.81795, 0, 0, 0)] * 2000
    reference, actual = [], []
    run(Simulation(level=level), commands, observe=reference.append)
    final = run(Simulation(level=level), commands, viewer=True, observe=actual.append)
    assert len(actual) == len(reference) == 2000
    assert final == actual[-1]
    if hover:
        from math import dist

        assert dist(final.position, (0, 0, 2)) <= 1e-6
        assert dist(final.velocity, (0, 0, 0)) <= 1e-6
    for expected, observed in zip(reference, actual):
        assert observed.time == pytest.approx(expected.time, abs=1e-9)
        for key in ("position", "velocity", "rates", "quaternion"):
            a, b = getattr(expected, key), getattr(observed, key)
            if key == "quaternion" and sum(x*y for x, y in zip(a, b)) < 0:
                b = tuple(-v for v in b)
            assert b == pytest.approx(a, abs=1e-9)


@desktop
def test_desktop_pid_matches_headless():
    from quadrotor import State
    from quadrotor.closed_loop import ClosedLoop
    from quadrotor.control import Reference

    histories = []
    for viewer in (False, True):
        sim = Simulation(level="L1")
        loop = ClosedLoop(sim)
        loop.reset(State(position=(.3, -.3, 2.2)))
        reference = Reference()
        history = []
        run_closed_loop(loop, [reference] * 2000,
            viewer=viewer, observe=history.append)
        histories.append(history)
    assert len(histories[0]) == len(histories[1]) == 2000
    for expected, actual in zip(*histories):
        for name in ("position", "quaternion", "velocity", "rates"):
            assert getattr(actual, name) == pytest.approx(getattr(expected, name), abs=1e-9)


@desktop
def test_desktop_close():
    import glfw

    samples = []

    def stop(state):
        samples.append(state)
        if len(samples) == 200:
            glfw.set_window_should_close(glfw.get_current_context(), True)

    final = run(Simulation(), [(0, 0, 0, 0)] * 400, viewer=True, observe=stop)
    assert len(samples) == 200
    assert final == samples[-1]


@desktop
def test_desktop_process_exit():
    output = subprocess.check_output(
        [sys.executable, "-m", "quadrotor", "--viewer", "--steps", "200"], timeout=30
    )
    assert json.loads(output)["time"] == pytest.approx(.1)


@desktop
def test_desktop_nose_visible(monkeypatch):
    import glfw
    import mujoco
    import numpy as np

    from quadrotor.display import open_window

    sim = Simulation()
    with open_window(sim.model) as display:
        monkeypatch.setattr(glfw, "swap_buffers", lambda window: None)
        display.draw(sim.data)
        w, h = glfw.get_framebuffer_size(display.window)
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, w, h), display.context)
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        assert np.count_nonzero((r > 100) & (r > 2*g) & (g > b)) > 50
