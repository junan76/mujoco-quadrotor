"""Run an L1 position recovery, optionally with a desktop viewer."""

import argparse

from quadrotor import Simulation, State
from quadrotor.closed_loop import ClosedLoop
from quadrotor.control import Reference
from quadrotor.runtime import run_closed_loop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="display the flight in real time")
    parser.add_argument("--steps", type=int, default=20000, help="number of 0.0005 s steps")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    sim = Simulation(level="L1")
    loop = ClosedLoop(sim)
    loop.reset(State(position=(.3, -.3, 2.2)))
    reference = Reference()
    references = (reference for _ in range(args.steps))
    print("PID target: (0, 0, 2) m; initial position: (0.3, -0.3, 2.2) m", flush=True)
    state = run_closed_loop(loop, references, viewer=args.viewer)
    print(f"time={state.time:.3f} s position={state.position} m velocity={state.velocity} m/s")


if __name__ == "__main__":
    main()
