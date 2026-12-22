"""Run a fixed input sequence with an optional real-time display."""

from contextlib import nullcontext
from time import perf_counter, sleep

from . import Simulation, State


def run(sim: Simulation, commands, *, viewer=False, observe=None) -> State:
    """Apply one command per step. Pass observe(state) to record each step."""
    return _run(sim, commands, sim.step, viewer, observe)


def run_closed_loop(loop, references, *, viewer=False, observe=None) -> State:
    """Apply each reference as one complete closed-loop step."""
    return _run(loop.simulation, references, loop.step, viewer, observe)


def _run(sim, inputs, advance, viewer, observe):
    if viewer:
        from .display import open_window

        display = open_window(sim.model)
    else:
        display = nullcontext()

    state = sim.state
    initial_time = state.time
    with display as window:
        start = next_frame = perf_counter()
        for value in inputs:
            if window is not None and not window.is_running():
                break
            state = advance(value)
            if observe is not None:
                observe(state)
            if window is not None:
                now = perf_counter()
                if now >= next_frame:
                    window.draw(sim.data)
                    next_frame = perf_counter() + 1 / 60
                delay = start + state.time - initial_time - perf_counter()
                if delay > 0:
                    sleep(delay)
    return state
