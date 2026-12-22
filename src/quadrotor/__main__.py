import argparse
import json
from dataclasses import asdict
from itertools import repeat

from . import Simulation
from .runtime import run


def main():
    parser = argparse.ArgumentParser(description="Quadrotor open-loop hover")
    parser.add_argument("--model", choices=("L0", "L1"), default="L0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="no display (default)")
    mode.add_argument("--viewer", action="store_true", help="show real-time viewer")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dt", type=float, default=.0005, help="seconds per step")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    try:
        sim = Simulation(args.dt, level=args.model)
    except ValueError as exc:
        parser.error(str(exc))
    weight = -sim.model.body("quad").mass.item() * sim.model.opt.gravity[2]
    final = run(sim, repeat((weight, 0, 0, 0), args.steps), viewer=args.viewer)
    print(json.dumps(asdict(final)))


if __name__ == "__main__":
    main()
