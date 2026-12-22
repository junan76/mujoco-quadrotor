import json

import numpy as np
import pytest

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, _check_time, load_result, run_experiment, save_result
from quadrotor.sensors import SensorConfig
from quadrotor.uncertainty import Uncertainty


def test_long_clocks():
    dt = .0005
    accumulated = 0.
    for step in range(400000):
        _check_time(accumulated, step, dt, accumulated)
        accumulated += dt
    assert abs(accumulated - 200) > 1e-9
    for t in (200., 199.99999999872657):
        _check_time(t, 400000, dt, accumulated)
    with pytest.raises(ValueError, match="time"):
        _check_time(200 + dt, 400000, dt, accumulated)


def test_canonical_times(tmp_path):
    result = run_experiment(Experiment(.0005, 100, State(), ((0, Reference()),)))
    assert result["final_state"]["time"] == .05
    for i, row in enumerate(result["samples"]):
        assert row["state"]["time"] == i * .0005
    for state in (result["samples"][30]["state"], result["final_state"]):
        state["time"] += .0005
        with pytest.raises(ValueError, match="time"):
            save_result(result, tmp_path / "bad.json")
        state["time"] -= .0005


def test_numpy_round_trip(tmp_path):
    exp = Experiment(np.float64(.0005), np.int64(20), State(),
                     ((np.int64(0), Reference(yaw=np.float32(.1))),), level="L4",
                     motor_tau=np.float32(.05), drag_coefficient=np.float32(.1),
                     sensor=SensorConfig(seed=np.int64(3)),
                     uncertainty=Uncertainty(delay_steps=np.int32(2), mass_scale=np.float32(1.1)))
    path = tmp_path / "result.json"
    save_result(run_experiment(exp), path)
    result = load_result(path)
    meta = result["metadata"]
    numbers = (result["scenario"]["steps"], meta["sensor"]["seed"],
               meta["uncertainty"]["delay_steps"])
    assert numbers == (20, 3, 2)
    assert all(type(n) is int for n in numbers)
    assert result["final_state"]["time"] == pytest.approx(.01, abs=1e-12)


@pytest.mark.parametrize("bad", [True, np.bool_(False), np.inf, np.nan])
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        Experiment(.0005, bad, State(), ((0, Reference()),))
    with pytest.raises(ValueError):
        SensorConfig(seed=bad)
    with pytest.raises(ValueError):
        Uncertainty(delay_steps=bad)


@pytest.fixture
def record():
    settings = Uncertainty(delay_steps=2, voltage_scale=.3, mass_scale=1.1)
    exp = Experiment(.0005, 20, State(), ((0, Reference()),), level="L4", uncertainty=settings)
    return json.loads(json.dumps(run_experiment(exp)))


@pytest.mark.parametrize("field,path_parts,replacement", [
    ("voltage_limited", ("samples", 5, "voltage_limited", 0), False),
    ("motor_after", ("samples", -1, "motor_after", 1), 10),
    ("applied", ("samples", -1, "applied", 0), .1),
    ("motor_target", ("samples", 4, "motor_target", 1), 899),
    ("allocated", ("samples", 4, "allocated", 0), 1),
    ("residual", ("samples", 4, "residual", 0), 1),
    ("position", ("samples", 0, "state", "position", 2), 2.1),
    ("actual_mass", ("metadata", "actual_mass"), .695),
    ("actual_inertia", ("metadata", "actual_inertia", 1), .002),
    ("requested", ("samples", 0, "requested", 0), 0),
    ("source_step", ("samples", 2, "delayed_command", "source_step"), 1),
])
def test_inconsistent_record(record, tmp_path, field, path_parts, replacement):
    path = tmp_path / "valid.json"
    save_result(record, path)
    before = path.read_bytes()
    parent = record
    for key in path_parts[:-1]:
        parent = parent[key]
    parent[path_parts[-1]] = replacement
    with pytest.raises(ValueError, match=field):
        save_result(record, path)
    assert path.read_bytes() == before
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=field):
        load_result(bad)


def test_equivalent_initial_rotation(record, tmp_path):
    record["scenario"]["initial"]["quaternion"] = [-2, 0, 0, 0]
    save_result(record, tmp_path / "same.json")


@pytest.mark.parametrize("version,level", [(1, "L1"), (2, "L2"), (3, "L3"), (4, "L3"), (5, "L4")])
def test_historical_layouts(tmp_path, version, level):
    exp = Experiment(.0005, 5, State(), ((0, Reference()),), level=level,
                     sensor=SensorConfig() if version >= 4 else None)
    record = run_experiment(exp)
    record["format_version"] = version
    for since, metadata, fields in [
        (5, "actual_mass actual_inertia uncertainty", "delayed_command nominal_target voltage_limited residual"),
        (4, "sensor sensor_rng", "measurement estimate sample_step control_samples"),
        (3, "wind drag_coefficient", "drag com_velocity"),
        (2, "motor_tau motor_initial", "motor_before motor_target motor_after"),
    ]:
        if version < since:
            for key in metadata.split():
                del record["metadata"][key]
            for row in record["samples"]:
                for key in fields.split():
                    del row[key]
    path = tmp_path / "historical.json"
    path.write_text(json.dumps(record))
    assert load_result(path) == json.loads(path.read_text())
