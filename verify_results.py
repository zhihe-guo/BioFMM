"""Reconstruct summary metrics from the archived numerical records."""
import csv
import json
import math
from pathlib import Path
from hashlib import sha256
from statistics import median
from zipfile import ZipFile

root = Path(__file__).resolve().parent
for line in (root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
    checksum, name = line.split("  ", 1)
    assert sha256((root / name).read_bytes()).hexdigest() == checksum, name
with ZipFile(root / "data" / "Source_data.zip") as data:
    for line in data.read("SHA256SUMS.txt").decode().splitlines():
        checksum, name = line.split("  ", 1)
        assert sha256(data.read(name)).hexdigest() == checksum, name
    rows = list(csv.DictReader(data.read("Data1_prediction_metrics.csv").decode().splitlines()))
    groups = json.loads(data.read("Figure4.json"))["groups"]
    memory = json.loads(data.read("Figure5.json"))["recomputation"]

def rms(values):
    return math.sqrt(math.fsum(v * v for v in values) / len(values))

reference = {(r["system"], r["seed"], r["arm"]): float(r["QR_RMSE_meV_A"]) for r in rows}
assert len(reference) == 30 and len(groups) == 6
seen, gains, frames, ratios = set(), {}, {}, []
for group in groups:
    system, seed = group["system"], str(group["seed"])
    ids = group["original_frames"]
    assert frames.setdefault(system, ids) == ids and len(ids) == len(set(ids)) == 256
    arms = group["arms"]
    residuals, errors = {}, {}
    for name, arm in arms.items():
        values = arm["qr_error_meV_A"]
        assert len(values) == 256 and all(len(q) == 3 for q in values)
        residuals[name] = [v for q in values for v in q]
        errors[name] = rms(residuals[name])
        key = (system, seed, name)
        assert abs(errors[name] - reference[key]) < 1e-8, key
        seen.add(key)
    change = rms([a - b for a, b in zip(residuals["energy"], residuals["soft_energy"])])
    for name in ("local", "local_quadratic", "local_mlp"):
        margin = errors[name] - errors["energy"]
        assert margin > 0
        ratios.append(100 * change / margin)
    gains.setdefault(system, []).append(100 * (1 - errors["soft_energy"] / errors["local_mlp"]))
assert seen == set(reference) and len(ratios) == 18
assert max(ratios) < 0.0029
for system, target in (("bucky", 18.46), ("tube", 1.22)):
    gain = median(gains[system])
    assert len(gains[system]) == 3 and round(gain, 2) == target
    print(f"{system} median paired gain: {gain:.4f}%")
assert len(memory) == 3 and all(int(r["N"]) == 512 for r in memory)
saving = 100 * (1 - float(memory[-1]["peak_GiB"]) / float(memory[0]["peak_GiB"]))
assert round(saving, 1) == 77.4
print(f"Maximum discrepancy / gain: {max(ratios):.6f}%")
print(f"512-atom peak memory decrease: {saving:.3f}%")
print("Verified data checksums and all 30 collective-force results.")
