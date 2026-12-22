"""Compare L2 with L3 in still air and crosswind."""

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, run_experiment

hover_speed = (6.81795 / (4e-6))**.5
for level, wind in (("L2", (0, 0, 0)), ("L3", (0, 0, 0)), ("L3", (0, 2, 0))):
    scenario = Experiment(.0005, 2000, State(velocity=(3, 0, 0)), ((0, Reference()),),
                          level=level, motor_initial=(hover_speed,)*4, wind=wind)
    print(level, wind, evaluate(run_experiment(scenario)))
