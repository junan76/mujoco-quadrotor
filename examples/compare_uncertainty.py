"""Compare a nominal L3 and an L4 mass/command-delay scenario."""

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, run_experiment
from quadrotor.uncertainty import Uncertainty

speed = (6.81795 / (4e-6))**.5
references = ((0, Reference()), (2000, Reference((0, 0, 2.2))))
for level, uncertainty in (("L3", None), ("L4", Uncertainty(mass_scale=1.1, delay_steps=4))):
    scenario = Experiment(.0005, 10000, State(), references, level=level,
                          motor_initial=(speed,)*4, uncertainty=uncertainty)
    print(level, evaluate(run_experiment(scenario)))
