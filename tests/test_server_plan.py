import copy
import json

import pytest

from scripts.plan_server_jobs import ROOT, analyze_p0, make_jobs, read_json


def fake_runs(tmp_path, plan):
    for variant in plan["variants"]:
        path = tmp_path / variant
        path.mkdir()
        config = {key: plan[key] for key in ("device", "channels", "p", "seed", "lr")}
        config.update(plan["phases"]["p0"])
        config.update(variant=variant, data=plan["dataset"])
        files = {
            "config.json": config,
            "summary.json": {"steps": 60, "requested_steps": 60, "device": "cuda", "test_set_evaluated": False},
            "source_hashes.json": {"biofmm/fmm.py": "same"},
            "training.json": [{"step": i, "original_frame": i, "step_s": 100 if i < 10 else 1,
                               "loss": 1., "energy_error_eV": 1., "force_rmse_eV_A": 1.} for i in range(60)]}
        for name, data in files.items():
            (path / name).write_text(json.dumps(data), encoding="utf-8")


def test_jobs_use_existing_cli():
    plan = read_json(ROOT / "configs/server_experiment_plan.json")
    jobs = make_jobs(plan, "p0")["jobs"]
    assert len(jobs) == 4
    for job in jobs:
        assert job["argv"][job["argv"].index("--steps") + 1] == "60"
        assert "--resume" not in job["argv"]


def test_forecast_discards_warmup_and_rejects_mismatches(tmp_path):
    plan = read_json(ROOT / "configs/server_experiment_plan.json")
    fake_runs(tmp_path, plan)
    result = analyze_p0(plan, tmp_path)
    assert all(r["timed_steps"] == 50 and r["median_step_s"] == 1 for r in result["rows"])
    assert result["p1_all_within_caps"]
    altered = copy.deepcopy(plan)
    altered["channels"] = 32
    with pytest.raises(ValueError, match="channels"):
        analyze_p0(altered, tmp_path)
    path = tmp_path / "hard" / "summary.json"
    data = read_json(path)
    data["steps"] = 59
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        analyze_p0(plan, tmp_path)


def test_forecast_rejects_changed_sources_and_frames(tmp_path):
    plan = read_json(ROOT / "configs/server_experiment_plan.json")
    fake_runs(tmp_path, plan)
    path = tmp_path / "hard" / "source_hashes.json"
    path.write_text(json.dumps({"biofmm/fmm.py": "changed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="source hashes"):
        analyze_p0(plan, tmp_path)
    path.write_text(json.dumps({"biofmm/fmm.py": "same"}), encoding="utf-8")
    path = tmp_path / "hard" / "training.json"
    records = read_json(path)
    records[0]["original_frame"] = -1
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="frame sequence"):
        analyze_p0(plan, tmp_path)
