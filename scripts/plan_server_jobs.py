"""Prepare commands or audit measured P0 logs. Never launches training jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_jobs(plan, phase):
    cfg = plan["phases"][phase]
    jobs = []
    for variant in plan["variants"]:
        argv = ["python", "scripts/train_md22.py", "--data", plan["dataset"],
                "--variant", variant, "--device", plan["device"],
                "--channels", str(plan["channels"]), "--p", str(plan["p"]),
                "--seed", str(plan["seed"]), "--lr", str(plan["lr"]),
                "--steps", str(cfg["steps"]), "--validation-frames", str(cfg["validation_frames"]),
                "--max-seconds", str(cfg["max_seconds"]),
                "--output", f'{plan["output_root"]}/{phase}/{variant}']
        jobs.append({"id": f"{phase}_{variant}_{plan['seed']}", "variant": variant,
                     "argv": argv, "posix_command": shlex.join(argv)})
    return {"phase": phase, "status": "commands_only_not_executed", "jobs": jobs}


def quantile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def analyze_p0(plan, root):
    """Reject partial, mismatched, duplicate or nonfinite runs before forecasting."""
    p0, p1 = plan["phases"]["p0"], plan["phases"]["p1"]
    candidates = {}
    for path in sorted(Path(root).rglob("summary.json")):
        config = read_json(path.parent / "config.json")
        variant = config.get("variant")
        if variant in plan["variants"]:
            candidates.setdefault(variant, []).append(path.parent)
    rows = []
    source_reference = None
    frame_reference = None
    for variant in plan["variants"]:
        paths = candidates.get(variant, [])
        if len(paths) != 1:
            raise ValueError(f"{variant}: expected one run, found {len(paths)}; use a clean P0 root")
        run = paths[0]
        config, summary = read_json(run / "config.json"), read_json(run / "summary.json")
        for key in ("device", "channels", "p", "seed", "lr"):
            if config.get(key) != plan[key]:
                raise ValueError(f"{variant}: config mismatch: {key}")
        for key in ("steps", "validation_frames", "max_seconds"):
            if config.get(key) != p0[key]:
                raise ValueError(f"{variant}: P0 config mismatch: {key}")
        if config.get("data") != plan["dataset"]:
            raise ValueError(f"{variant}: dataset path mismatch")
        if (summary.get("steps") != p0["steps"] or summary.get("requested_steps") != p0["steps"]
                or summary.get("test_set_evaluated") is not False or summary.get("device") != plan["device"]):
            raise ValueError(f"{variant}: incomplete or invalid P0")
        if (run / "failure.json").exists():
            raise ValueError(f"{variant}: failure artifact exists")
        sources = {key.replace("\\", "/"): value for key, value in read_json(run / "source_hashes.json").items()}
        if not sources or (source_reference is not None and sources != source_reference):
            raise ValueError(f"{variant}: inconsistent source hashes")
        source_reference = sources
        records = read_json(run / "training.json")
        if [r["step"] for r in records] != list(range(p0["steps"])):
            raise ValueError(f"{variant}: missing or duplicated training steps")
        frames = [r["original_frame"] for r in records]
        if frame_reference is not None and frames != frame_reference:
            raise ValueError(f"{variant}: training frame sequence mismatch")
        frame_reference = frames
        for record in records:
            for key in ("step_s", "loss", "energy_error_eV", "force_rmse_eV_A"):
                if not math.isfinite(record[key]) or (key == "step_s" and record[key] <= 0):
                    raise ValueError(f"{variant}: invalid {key}")
        timed = [r["step_s"] for r in records[p0["discard_steps"]:]]
        q = quantile(timed, plan["forecast"]["step_quantile"])
        forecast = q * p1["steps"] * plan["forecast"]["multiplier"] + plan["forecast"]["fixed_overhead_seconds"]
        rows.append({"variant": variant, "run": str(run), "timed_steps": len(timed),
                     "median_step_s": statistics.median(timed), "mean_step_s": statistics.mean(timed),
                     "p95_step_s": q, "mean_frames_per_s": 1 / statistics.mean(timed),
                     "peak_allocated_bytes_including_initialization": summary.get("peak_allocated_bytes"),
                     "p1_forecast_seconds": forecast, "p1_within_training_cap": forecast <= p1["max_seconds"]})
    return {"status": "measured_p0_complete", "dataset_sha256_expected": plan["dataset_sha256"],
            "note": "Hash the server input before running. Logs do not independently attest input bytes. Forecast is not a hard wall-clock bound.",
            "rows": rows, "p1_forecast_gpu_hours": sum(r["p1_forecast_seconds"] for r in rows) / 3600,
            "p1_all_within_caps": all(r["p1_within_training_cap"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/server_experiment_plan.json")
    parser.add_argument("--phase", choices=["p0", "p1"], default="p0")
    parser.add_argument("--analyze-p0", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = read_json(ROOT / args.plan)
    data = ROOT / plan["dataset"]
    if hashlib.sha256(data.read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("Prepared dataset hash mismatch")
    result = analyze_p0(plan, args.analyze_p0) if args.analyze_p0 else make_jobs(plan, args.phase)
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
