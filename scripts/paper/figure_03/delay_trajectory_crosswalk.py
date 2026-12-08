"""Recount operational Delay flags on each method's own and shared fish."""
import argparse
import csv
import hashlib
import json
import math
import warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


OLD = "delay-methods-comparison-20261207-v1/integration"
METHODS = {
    "Repeated Test": "Early Test",
    "Repeated Test + training blocks": "Test + blocks",
    "Exact stratum / wip / day": "WIP",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def classify(assessable, flag):
    if str(assessable).lower() in {"false", "0"}:
        return "open"
    if str(assessable).lower() not in {"true", "1"}:
        raise ValueError(f"Unknown assessability {assessable!r}")
    return {"true": "flag", "false": "below", "1": "flag", "0": "below"}[str(flag).lower()]


def calibration_day_checks(run, band):
    """Keep the original center-fit day fixed and remove one calibration day at a time."""
    donor_scores = defaultdict(dict)
    for row in read(run / "calibration.csv"):
        if row["method"] != "split" or not row["max_deviation"]:
            continue
        score = float(row["max_deviation"])
        if math.isfinite(score):
            scores = donor_scores[row["fish"]]
            if row["donor"] in scores:
                raise ValueError("Repeated calibration fish")
            scores[row["donor"]] = (row["donor_day"], score)
    results = []
    for row in band:
        if classify(row["training_assessable"], row["training_flag"]) == "open":
            continue
        scores = donor_scores[row["fish"]]
        assert len(scores) == int(row["reference_n"])
        maximum = float(row["focal_max_suppression_deviation"] or "-inf")
        for day in ["all"] + sorted({day for day, value in scores.values()}):
            retained = sorted(value for other_day, value in scores.values() if other_day != day)
            rank = math.ceil(9 * (len(retained) + 1) / 10)
            cutoff = max(0., retained[rank - 1]) if rank <= len(retained) else None
            call = "open" if cutoff is None else "flag" if maximum > cutoff else "below"
            if day == "all":
                assert math.isclose(cutoff, float(row["q"]), abs_tol=1e-10)
                assert call == classify(row["training_assessable"], row["training_flag"])
            results.append({"fish": row["fish"], "condition": row["condition"], "omitted_calibration_day": day,
                            "retained": len(retained), "cutoff": cutoff, "training_call": call})
    return results


def alternative_center_days(run, band):
    """Audit the arbitrary fit/calibration split without selecting a day by its yield."""
    data = read(run / "points.csv")
    index = {row["fish"]: i for i, row in enumerate(band)}
    paths = np.full((len(index), 49), np.nan)
    for row in data:
        t = int(row["trial"])
        if 16 <= t <= 64 and row["smooth"]:
            paths[index[row["fish"]], t - 16] = float(row["smooth"])
    has_curve = np.isfinite(paths).any(axis=1)
    results = []
    for i, focal in enumerate(band):
        controls = [j for j, r in enumerate(band) if has_curve[j] and r["condition"] == "Control"
                    and r["day"] != focal["day"] and r["stratum"] == focal["stratum"]]
        for day in sorted({band[j]["day"] for j in controls}):
            fit = [j for j in controls if band[j]["day"] == day]
            calibration = [j for j in controls if band[j]["day"] != day]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                center = np.nanmedian(paths[fit], axis=0)
                maxima = np.nanmax(center - paths[calibration], axis=1)
            scores = np.sort(maxima[np.isfinite(maxima)])
            rank = math.ceil(9 * (len(scores) + 1) / 10)
            cutoff = max(0., scores[rank - 1]) if rank <= len(scores) else np.nan
            overlap = np.isfinite(center) & np.isfinite(paths[i])
            call = "open"
            if np.isfinite(cutoff) and overlap.any():
                crossing = (paths[i] < center - cutoff) & (paths[i] < 0)
                call = "flag" if crossing.any() else "below"
            if day == focal["center_day"]:
                assert call == classify(focal["training_assessable"], focal["training_flag"])
                assert len(scores) == int(focal["reference_n"])
            results.append({"fish": focal["fish"], "condition": focal["condition"], "center_day": day,
                            "primary_center": day == focal["center_day"], "calibration_fish": len(scores),
                            "searchable_centers": int(overlap.sum()), "training_call": call})
    return results


def build(run, train, joint):
    old = run.parent / OLD
    trajectory_manifest = json.loads((run / "manifest.json").read_text())
    for member in ("fish.csv", "calibration.csv", "points.csv"):
        if digest(run / member) != trajectory_manifest["files"][member]:
            raise ValueError(f"Trajectory source changed: {member}")
    registry = json.loads((old / "manifest.json").read_text())
    if digest(old / "decisions.csv") != registry["files"]["decisions.csv"]:
        raise ValueError("Historical decision table changed")
    methods = {name: {} for name in METHODS.values()}
    for row in read(old / "decisions.csv"):
        if row["method"] in METHODS:
            target = methods[METHODS[row["method"]]]
            key = row["condition"], row["fish"]
            if key in target:
                raise ValueError(f"Duplicate fish {key}")
            target[key] = classify(row["assessable"], row["flag"])
    band = read(run / "fish.csv")
    for label, (eligible, flag) in [("Training trajectory", train), ("Test + trajectory", joint)]:
        methods[label] = {(r["condition"], r["fish"]): classify(r[eligible], r[flag]) for r in band}
    keys = sorted(methods["Early Test"])
    if len(keys) != len(band) or any(set(keys) != set(group) for group in methods.values()):
        raise ValueError("Inventories disagree")
    roster = [{"condition": arm, "fish": fish, **{name: data[arm, fish] for name, data in methods.items()}}
              for arm, fish in keys]
    cross = []
    for first, second in combinations(methods, 2):
        for arm in sorted({k[0] for k in keys}):
            shared = [r for r in roster if r["condition"] == arm and "open" not in (r[first], r[second])]
            counts = {"both": [], "first_only": [], "second_only": [], "neither": []}
            groups = {("flag", "flag"): "both", ("below", "below"): "neither",
                      ("flag", "below"): "first_only", ("below", "flag"): "second_only"}
            for r in shared:
                counts[groups[r[first], r[second]]].append(r["fish"])
            cross.append({"first": first, "second": second, "condition": arm, "shared": len(shared),
                          **{k: len(v) for k, v in counts.items()},
                          **{k + "_fish": "|".join(v) for k, v in counts.items()}})
    dest = run / "crosswalk"
    dest.mkdir(exist_ok=True)
    save(dest / "fish.csv", roster)
    save(dest / "comparison.csv", cross)
    files = ["fish.csv", "comparison.csv"]
    checks = calibration_day_checks(run, band)
    if checks:
        save(dest / "calibration-day-deletions.csv", checks)
        files.append("calibration-day-deletions.csv")
    save(dest / "alternative-center-days.csv", alternative_center_days(run, band))
    files.append("alternative-center-days.csv")
    manifest = {"producer": digest(Path(__file__)), "inputs": {str(p): digest(p) for p in
                [old / "manifest.json", old / "decisions.csv", run / "manifest.json",
                 run / "fish.csv", run / "calibration.csv", run / "points.csv"]},
                "files": {p: digest(dest / p) for p in files},
                "columns": {"training": train, "joint": joint}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--train", nargs=2, required=True, metavar=("ASSESSABLE", "FLAG"))
    parser.add_argument("--joint", nargs=2, required=True, metavar=("ASSESSABLE", "FLAG"))
    args = parser.parse_args()
    build(args.run, args.train, args.joint)
