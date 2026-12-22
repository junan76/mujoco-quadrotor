"""Compare truth feedback against an idealized noisy state sensor."""

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, run_experiment
from quadrotor.sensors import SensorConfig

for sensor in (None, SensorConfig(period=.01, seed=42, position_std=(.01,)*3)):
    scenario = Experiment(.0005, 4000, State(position=(.3, -.3, 2.2)), ((0, Reference()),), sensor=sensor)
    print("truth" if sensor is None else "idealized sensor", evaluate(run_experiment(scenario)))
