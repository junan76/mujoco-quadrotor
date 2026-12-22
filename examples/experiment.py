"""Run and save a deterministic L1 position-step experiment."""

import argparse
import json

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, run_experiment, save_result

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", help="result JSON path")
args = parser.parse_args()
experiment = Experiment(.0005, 20000, State(),
                        ((0, Reference()), (2000, Reference((.3, 0, 2)))))
result = run_experiment(experiment)
save_result(result, args.output)
print(json.dumps(evaluate(result, axis=0), indent=2))
