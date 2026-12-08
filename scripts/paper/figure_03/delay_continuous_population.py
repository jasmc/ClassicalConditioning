"""Describe observable Delay trajectories without assigning learner classes."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(fish, name, phase, quantity, col):
    rows = []
    for (series, arm), group in fish.groupby(["series", "condition"]):
        x = group[col].dropna()
        rows.append(dict(series=series, condition=arm, endpoint=name, phase=phase, quantity=quantity,
                         inventory=len(group), n=len(x), median=x.median(), q25=x.quantile(.25),
                         q75=x.quantile(.75), positive=x.gt(0).sum(), negative=x.lt(0).sum(), zero=x.eq(0).sum()))
    return rows


def paired_dates(fish, col, endpoint, phase, quantity):
    """Same series, dose, schedule and recording day, with equal fish weight per arm."""
    data = fish.dropna(subset=[col])
    keys = ["series", "day", "stratum"]
    table = data.groupby(keys + ["condition"])[col].agg(["mean", "count"]).unstack()
    if "Delay" not in table["mean"] or "Control" not in table["mean"]:
        return []
    shared = table.dropna(subset=[("mean", "Delay"), ("mean", "Control")])
    return [dict(series=series, day=day, stratum=stratum, endpoint=endpoint, phase=phase,
                 quantity=quantity, n_paired=int(row["count", "Delay"]), n_control=int(row["count", "Control"]),
                 paired_mean=row["mean", "Delay"], control_mean=row["mean", "Control"],
                 difference=row["mean", "Delay"] - row["mean", "Control"])
            for (series, day, stratum), row in shared.iterrows()]


def build(run):
    record = json.loads((run / "manifest.json").read_text())
    paths = [run / "fish.csv", run / "points.csv"]
    for path in paths:
        if digest(path) != record["files"][path.name]:
            raise ValueError(f"Unverified input {path}")
    fish = pd.read_csv(paths[0], dtype={"series": str, "day": str}).set_index("fish", verify_integrity=True)
    points = pd.read_csv(paths[1], dtype={"series": str, "day": str})
    assert set(fish.index) == set(points.fish) and not points.duplicated(["fish", "trial"]).any()
    phases = {"pre": points.trial.between(10, 14), "train": points.trial.between(16, 64) & points.post_pairing.eq(True),
              "test": points.trial.between(65, 69)}
    by_arm, by_date = [], []
    for name, curve in [("immobility", "immobility_smooth_pp"), ("vigor", "vigor_smooth_log")]:
        for phase, mask in phases.items():
            idx = f"{name}_{phase}"
            medians = points.loc[mask].groupby("fish")[curve].median()
            fish[idx + "_curve"] = medians
            fish[idx + "_curve_n"] = points.loc[mask].groupby("fish")[curve].count()
            columns = {"phase_median": idx + "_median", "smooth_phase_median": idx + "_curve"}
            if phase != "pre":
                fish[idx + "_curve_change"] = medians - fish[name + "_pre_curve"]
                columns.update(change_from_pre=idx + "_change", smooth_change_from_pre=idx + "_curve_change")
            for quantity, col in columns.items():
                for roster in [fish, fish.assign(series="all")]:
                    by_arm.extend(describe(roster, name, phase, quantity, col))
                if phase != "pre" and quantity.endswith("change_from_pre"):
                    by_date.extend(paired_dates(fish, col, name, phase, quantity))
    dates = pd.DataFrame(by_date)
    silence = []
    for phase, mask in phases.items():
        subset = points.loc[mask & points.immobility_pp.notna()]
        for series_frame in (subset, subset.assign(series="all")):
            for (series, arm), group in series_frame.groupby(["series", "condition"]):
                baseline_quiet = group.baseline_still_fraction.eq(1.)
                cue_quiet = group.cue_still_fraction.eq(1.)
                stop = ~baseline_quiet & cue_quiet
                still = baseline_quiet & cue_quiet
                silence.append(dict(phase=phase, series=series, condition=arm, fish=group.fish.nunique(),
                                    trials=len(group), baseline_motion_trials=(~baseline_quiet).sum(),
                                    baseline_quiet_trials=baseline_quiet.sum(), cue_quiet=cue_quiet.sum(),
                                    baseline_motion_then_cue_quiet=stop.sum(), baseline_and_cue_quiet=still.sum(),
                                    fish_with_baseline_motion_then_cue_quiet=group.loc[stop, "fish"].nunique(),
                                    baseline_quiet_then_cue_motion=(baseline_quiet & ~cue_quiet).sum(),
                                    baseline_and_cue_motion=(~baseline_quiet & ~cue_quiet).sum()))
    comparisons = []
    for roster in [dates, dates.assign(series="all")]:
        for keys, group in roster.groupby(["series", "endpoint", "phase", "quantity"]):
            per_day = group.groupby("day").difference.mean()
            omitted = (per_day.sum() - per_day) / (len(per_day) - 1) if len(per_day) > 1 else pd.Series(dtype=float)
            comparisons.append(dict(zip(["series", "endpoint", "phase", "quantity"], keys), days=len(per_day),
                                fish_paired=group.n_paired.sum(), fish_control=group.n_control.sum(),
                                mean_day_difference=per_day.mean(), omit_one_day_low=omitted.min(),
                                omit_one_day_high=omitted.max()))
    root = run / "population"
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=run) as tmp:
        dest = Path(tmp) / "population"
        dest.mkdir()
        for filename, table in [("arm-summary", pd.DataFrame(by_arm)), ("day-contrasts", dates),
                                ("contrasts", pd.DataFrame(comparisons)), ("silence", pd.DataFrame(silence)),
                                ("fish", fish.reset_index())]:
            table.to_csv(dest / (filename + ".csv"), index=False)
        shutil.copyfile(__file__, dest / "producer.py")
        manifest = {"inputs": {str(p): digest(p) for p in paths + [run / "manifest.json"]},
                    "files": {p.name: digest(p) for p in dest.iterdir()},
                    "comparison": "Descriptive paired minus unpaired difference in phase-minus-late-Pre change. Mean of fish within each arm and exact stratum on shared dates; equal weight to strata within date, then equal weight to dates. Leave-one-date range is sensitivity, not a confidence interval. Smooth summaries use only the locally supported curve; raw summaries retain isolated measurements. No learner cutoff."}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        dest.rename(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run)
