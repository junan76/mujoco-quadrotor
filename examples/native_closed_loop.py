"""Run the Python cascade with an explicitly built C++ rate controller."""
import argparse

from quadrotor import Simulation, State
from quadrotor.closed_loop import ClosedLoop
from quadrotor.control import CascadedController, Reference
from quadrotor.native_controller import NativeRateController

parser = argparse.ArgumentParser()
parser.add_argument('library', help='path to the compiled native shared library')
args = parser.parse_args()
with NativeRateController(args.library) as rate:
    loop = ClosedLoop(Simulation(level='L1'), CascadedController(rate_controller=rate))
    loop.reset(State(position=(.3, -.3, 2.2)))
    for _ in range(4000):
        state = loop.step(Reference())
    print('position (m):', state.position)
    print('last command (N, N m):', loop.controller.output)
