import json
import pytest

from quadrotor import State
from quadrotor.control import Reference
from quadrotor.experiment import Experiment, evaluate, load_result, run_experiment, save_result


def test_experiment_validation():
    good = dict(dt=.0005, steps=10, initial=State(), references=((0, Reference()),))
    assert Experiment(**good).steps == 10
    for changes in (dict(dt=0), dict(dt=float("nan")), dict(dt=.0007), dict(steps=0),
                    dict(steps=1.5), dict(steps=True), dict(references=()),
                    dict(references=((1, Reference()),)),
                    dict(references=((0, Reference()), (0, Reference()))),
                    dict(references=((0, Reference()), (10, Reference()))),
                    dict(references=((0, Reference()), (1.5, Reference()))),
                    dict(initial=State(position=(0, float("nan"), 2))),
                    dict(initial=State(time=1)),
                    dict(initial=State(quaternion=(0, 0, 0, 0)))):
        with pytest.raises(ValueError):
            Experiment(**(good | changes))


def test_replay_and_alignment():
    exp = Experiment(.0005, 2000, State(position=(.3, -.3, 2.2)),
                     ((0, Reference()), (1000, Reference((.1, 0, 2)))))
    first, second = run_experiment(exp), run_experiment(exp)
    assert first == second
    assert first["samples"][999]["reference"]["position"] == (0, 0, 2)
    assert first["samples"][1000]["reference"]["position"] == (.1, 0, 2)
    assert all(sample["allocated"] == sample["applied"] for sample in first["samples"])
    hover = run_experiment(Experiment(.0005, 1, State(), ((0, Reference()),)))
    row = hover["samples"][0]
    assert row["step"] == row["state"]["time"] == 0
    assert row["requested"][0] == pytest.approx(6.81795, abs=1e-6)
    assert row["applied"][0] == pytest.approx(6.81795, abs=1e-6)
    assert hover["final_state"]["time"] == pytest.approx(.0005, abs=1e-12)


def test_json_round_trip_and_rejection(tmp_path):
    result = run_experiment(Experiment(.0005, 1, State(), ((0, Reference()),)))
    path = tmp_path / "result.json"
    save_result(result, path)
    assert load_result(path) == json.loads(json.dumps(result, allow_nan=False))
    assert load_result(path)["metadata"]["periods"] == [.01, .004, .001]
    with pytest.raises(ValueError):
        save_result(result | {"bad": float("nan")}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
    path.write_text('{"format_version":6}')
    with pytest.raises(ValueError):
        load_result(path)
    path.write_text('{"format_version":true}')
    with pytest.raises(ValueError):
        load_result(path)
    saved = json.loads(json.dumps(result))
    saved["samples"][0]["step"] = 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        load_result(path)
    saved = json.loads(json.dumps(result))
    saved["samples"][0]["requested"] = [1, 2]
    with pytest.raises(ValueError):
        save_result(saved, tmp_path / "bad-load.json")
    saved = json.loads(json.dumps(result))
    saved["metadata"]["periods"] = [0, .004, .001]
    with pytest.raises(ValueError):
        save_result(saved, tmp_path / "bad-metadata.json")


def test_l1_l2_comparison_and_v1_compatibility(tmp_path):
    initial = (6.81795/(4e-6))**.5
    args = (.0005, 10000, State(), ((0, Reference()), (2000, Reference((0, 0, 2.2)))))
    l1 = run_experiment(Experiment(*args))
    l2 = run_experiment(Experiment(*args, level="L2", motor_initial=(initial,)*4))
    assert l2 == run_experiment(Experiment(*args, level="L2", motor_initial=(initial,)*4))
    assert len(l1["samples"]) == len(l2["samples"]) == 10000
    assert evaluate(l1)["position_rms_m"] >= 0 and evaluate(l2)["position_rms_m"] >= 0
    assert l2["samples"][0]["motor_before"] == pytest.approx([initial]*4)
    assert l2["samples"][2000]["allocated"] != l2["samples"][2000]["applied"]
    path = tmp_path / "l2.json"
    save_result(l2, path)
    assert load_result(path)["format_version"] == 5
    old_v2 = json.loads(json.dumps(l2))
    old_v2["format_version"] = 2
    old_v2["metadata"].pop("wind")
    old_v2["metadata"].pop("drag_coefficient")
    for row in old_v2["samples"]:
        row.pop("com_velocity")
        row.pop("drag")
    path.write_text(json.dumps(old_v2))
    assert load_result(path) == old_v2
    old = json.loads(json.dumps(l1))
    old["format_version"] = 1
    old["metadata"].pop("motor_tau")
    old["metadata"].pop("motor_initial")
    for row in old["samples"]:
        for key in ("motor_before", "motor_target", "motor_after"):
            row.pop(key)
    path.write_text(json.dumps(old))
    assert load_result(path) == old


def test_l3_experiment_replay_and_roundtrip(tmp_path):
    initial = (6.81795/(4e-6))**.5
    scenario = Experiment(.0005, 2000, State(velocity=(3, 0, 0)), ((0, Reference()),),
                          level="L3", motor_initial=(initial,)*4, wind=(0, 2, 0))
    result = run_experiment(scenario)
    assert result == run_experiment(scenario)
    assert result["samples"][0]["drag"] == pytest.approx((-.3*13**.5, .2*13**.5, 0), abs=1e-12)
    assert evaluate(result)["position_rms_m"] >= 0
    path = tmp_path / "l3.json"
    save_result(result, path)
    assert load_result(path)["metadata"]["wind"] == [0, 2, 0]


def test_sensor_sampling_and_result_roundtrip(tmp_path):
    from quadrotor.sensors import SensorConfig
    scenario = Experiment(.0005, 100, State(), ((0, Reference()),),
                          sensor=SensorConfig(period=.003, seed=5, position_std=(.01,)*3))
    result = run_experiment(scenario)
    assert result == run_experiment(scenario)
    assert result["samples"][8]["sample_step"] == 6
    assert result["samples"][8]["control_samples"]["attitude"] == 6
    assert result["samples"][8]["measurement"] is None
    assert result["samples"][8]["control_samples"]["position"] is None
    path = tmp_path / "sensor.json"
    save_result(result, path)
    assert load_result(path)["samples"][8]["sample_step"] == 6


def test_l4_experiment_compare_and_roundtrip(tmp_path):
    from quadrotor.uncertainty import Uncertainty
    speed = (6.81795/(4e-6))**.5
    args = (.0005, 10000, State(), ((0, Reference()), (2000, Reference((0, 0, 2.2)))))
    l3 = run_experiment(Experiment(*args, level="L3", motor_initial=(speed,)*4))
    settings = Uncertainty(mass_scale=1.1, delay_steps=4)
    l4 = run_experiment(Experiment(*args, level="L4", motor_initial=(speed,)*4, uncertainty=settings))
    assert l4 == run_experiment(Experiment(*args, level="L4", motor_initial=(speed,)*4, uncertainty=settings))
    assert len(l3["samples"]) == len(l4["samples"]) == 10000
    assert evaluate(l3)["position_rms_m"] >= 0 and evaluate(l4)["position_rms_m"] >= 0
    assert l4["samples"][0]["delayed_command"]["source_step"] is None
    assert l4["samples"][4]["delayed_command"]["source_step"] == 0
    path = tmp_path / "l4.json"
    save_result(l4, path)
    assert load_result(path)["metadata"]["uncertainty"]["delay_steps"] == 4


def metric_data(values, refs, dt=1.):
    return {"scenario": {"dt": dt}, "samples": [
        {"state": {"position": [x, 0, 0]}, "reference": {"position": [r, 0, 0]},
         "applied": [2, 1, 0, 0]} for x, r in zip(values, refs)]}


def test_metrics_step_boundaries():
    data = metric_data([0, 1.2, 1.01, 1], [0, 1, 1, 1])
    result = evaluate(data, axis=0, band=.05, dwell=1)
    assert result["overshoot_m"] == pytest.approx(.2)
    assert result["settling_time_s"] == 1
    assert evaluate(metric_data([0, -1.2, -.99, -1], [0, -1, -1, -1]), 0)["overshoot_m"] == pytest.approx(.2)
    assert evaluate(metric_data([0, 1, 1], [0, 1, 1]), 0)["settling_time_s"] == 0
    assert evaluate(metric_data([0, 1], [0, 1]), 0)["reason"] == "insufficient_samples"
    assert evaluate(metric_data([0, 0, 1], [0, 1, 1]), 0)["reason"] == "insufficient_window"
    assert evaluate(metric_data([0, 1, 0], [0, 1, 1]), 0)["reason"] == "not_settled"
    assert evaluate(metric_data([0, 0], [0, 0]), 0)["reason"] == "no_step"
    assert evaluate(metric_data([0, 1, 2], [0, 1, 2]), 0)["reason"] == "multiple_steps"
    assert evaluate(metric_data([0, 0], [0, 0], .5), 0)["applied_abs_integral"] == [2, 1, 0, 0]
    with pytest.raises(ValueError):
        evaluate(data, 0, dwell=0)
    with pytest.raises(ValueError):
        evaluate(data, 0.0)
    assert evaluate(metric_data([0, 1, 1], [0, 1, 1]), 0, dwell=1)["settling_time_s"] == 0
    assert evaluate(metric_data([0, 1, 1], [0, 1, 1]), 0, dwell=1.1)["reason"] == "insufficient_window"
