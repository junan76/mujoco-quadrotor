"""Compare L1 and L2 on the same 0.2 m altitude step."""

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, run_experiment

hover_speed = (6.81795 / (4e-6))**.5
references = ((0, Reference()), (2000, Reference((0, 0, 2.2))))
for level in ("L1", "L2"):
    scenario = Experiment(.0005, 10000, State(), references, level=level,
                          motor_initial=(hover_speed,)*4)
    print(level, evaluate(run_experiment(scenario), axis=2))
