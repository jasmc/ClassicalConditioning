"""Fit phase-separated descriptive curves to observed Delay swimming vigor."""
import argparse
import json
import math
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import PchipInterpolator

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_training_comparison import digest, load_trials

DATA = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
NAME = "delay-interpolated-vigor-20261207-v1"
SHARD = "delay-cs-us-event-window-shard-20261207-v1"
QUANTITIES = ("pre_curve", "train_curve", "test_curve", "train_change", "test_change")


def measurements(data):
    roster, train, hashes = load_trials(data)
    df = pd.read_parquet(data / SHARD / "trials.parquet")
    windows = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, 100) for r in df.itertuples()]
    tracked = ~df.shock_overlap_100ms
    floor = np.ones(len(df), dtype=bool)
    positive = np.ones(len(df), dtype=bool)
    for pos, side in enumerate(("baseline", "response")):
        expected = np.array([np.diff(grid_edges(epoch, w[pos]))[0] if pd.notna(epoch)
                             else math.ceil((w[pos][1] - w[pos][0]) * .7)
                             for epoch, w in zip(df.capture_epoch_ms, windows, strict=True)])
        valid = df[side + "_valid_nodes_100ms"]
        moving = df[side + "_moving_nodes_100ms"]
        tracked = tracked & valid.ge(.9 * expected)
        floor &= moving.ge(.1 * valid)
        positive &= moving.gt(0)
    value = df.response_vigor_log_median_100ms - df.baseline_vigor_log_median_100ms
    df["raw"] = value.where(tracked & positive & np.isfinite(value))
    df["strict_raw"] = df.raw.where(floor & df.log_difference_screened_100ms.notna())
    frame = df.set_index(["fish", "trial"], verify_integrity=True)[["raw", "strict_raw"]]
    original = train.set_index(["fish", "trial"], verify_integrity=True)
    compare = original.loc[(original.index.get_level_values("trial") < 15) | original.post_pairing]
    np.testing.assert_allclose(frame.loc[compare.index, "strict_raw"], compare.value, equal_nan=True)
    index = pd.MultiIndex.from_product([roster.index, range(5, 95)], names=["fish", "trial"])
    points = frame.reindex(index)
    points["post_pairing"] = original.post_pairing.reindex(index).eq(True)
    points = points.reset_index().join(roster[["condition", "series", "stratum", "day"]], on="fish")
    points["segment"] = np.select(
        [points.trial < 15, (points.trial < 65) & ~points.post_pairing, points.trial < 65, points.trial < 70],
        ["Pre", "Before pairing/opportunity", "Post-pairing training", "Early Test"], default="Later Test")
    for p in (data / SHARD / "input-provenance.json", data / (SHARD + "-replay.json")):
        hashes[str(p)] = digest(p)
    return roster, points, hashes


def fit_segment(x, raw):
    measured = np.isfinite(raw)
    anchors = x[measured]
    values = raw[measured]
    curve = np.full(len(x), np.nan)
    left = np.full(len(x), np.nan)
    right = left.copy()
    if len(anchors):
        smoothed = values.copy()
        for i, t in enumerate(anchors):
            neighbors = values[np.abs(anchors - t) <= 2]
            if len(neighbors) >= 3:
                smoothed[i] = np.median(neighbors)
        ix = (x >= anchors[0]) & (x <= anchors[-1])
        left[ix] = anchors[np.searchsorted(anchors, x[ix], side="right") - 1]
        right[ix] = anchors[np.searchsorted(anchors, x[ix], side="left")]
        if len(anchors) >= 3:
            curve[ix] = PchipInterpolator(anchors, smoothed, extrapolate=False)(x[ix])
        else:
            curve[ix] = np.interp(x[ix], anchors, smoothed)
        np.testing.assert_allclose(curve[measured], smoothed, atol=1e-12)
        assert np.isfinite(curve).sum() == anchors[-1] - anchors[0] + 1
    status = np.select([measured, np.isfinite(curve)], ["observed", "interpolated"], default="unavailable")
    return pd.DataFrame(dict(curve=curve, status=status, left_anchor=left, right_anchor=right))


def fit_curves(points):
    for prefix in ("", "strict_"):
        fragments = []
        for _, group in points.groupby(["fish", "segment"], sort=False):
            fit = fit_segment(group.trial.to_numpy(), group[prefix + "raw"].to_numpy())
            fragments.append(fit.set_axis(group.index))
        points = points.join(pd.concat(fragments).add_prefix(prefix))
    return points


def summarize(roster, points):
    fish = roster[["condition", "series", "day", "stratum"]].copy()
    phases = {"pre": points.trial.between(10, 14), "train": points.segment.eq("Post-pairing training"),
              "test": points.segment.eq("Early Test")}
    summaries, contrasts = [], []
    for prefix, rule in [("", "primary"), ("strict_", "strict")]:
        for phase, mask in phases.items():
            groups = points[mask].groupby("fish")
            stem = prefix + phase
            fish[stem + "_curve"] = groups[prefix + "curve"].median()
            fish[stem + "_raw_n"] = groups[prefix + "raw"].count().reindex(fish.index, fill_value=0)
            fish[stem + "_curve_n"] = groups[prefix + "curve"].count().reindex(fish.index, fill_value=0)
            fish[stem + "_interpolated_n"] = fish[stem + "_curve_n"] - fish[stem + "_raw_n"]
            if phase != "pre":
                fish[stem + "_change"] = fish[stem + "_curve"] - fish[prefix + "pre_curve"]
                column = prefix + phase + "_change"
                keys = ["series", "day", "stratum", "condition"]
                grouped = fish.dropna(subset=[column]).groupby(keys)[column].agg(["count", "mean"]).unstack()
                for (series, day, stratum), r in grouped.dropna().iterrows():
                    contrasts.append(dict(rule=rule, phase=phase, series=series, day=day, stratum=stratum,
                        paired_n=int(r["count", "Delay"]), control_n=int(r["count", "Control"]),
                        paired_mean=r["mean", "Delay"], control_mean=r["mean", "Control"],
                        difference=r["mean", "Delay"] - r["mean", "Control"]))
        for all_series in [fish, fish.assign(series="all")]:
            for (series, arm), group in all_series.groupby(["series", "condition"]):
                for quantity in QUANTITIES:
                    x = group[prefix + quantity].dropna()
                    summaries.append(dict(rule=rule, series=series, condition=arm, quantity=quantity,
                        inventory=len(group), n=len(x), median=x.median(), q25=x.quantile(.25),
                        q75=x.quantile(.75), negative=x.lt(0).sum(), zero=x.eq(0).sum(), positive=x.gt(0).sum()))
    days = pd.DataFrame(contrasts)
    pooled = []
    for all_days in [days, days.assign(series="all")]:
        for (rule, series, phase), group in all_days.groupby(["rule", "series", "phase"]):
            per_day = group.groupby("day").difference.mean()
            deleted = (per_day.sum() - per_day) / (len(per_day) - 1) if len(per_day) > 1 else pd.Series(dtype=float)
            pooled.append(dict(rule=rule, series=series, phase=phase, days=len(per_day), paired_n=group.paired_n.sum(),
                control_n=group.control_n.sum(), mean_day_difference=per_day.mean(),
                omit_one_day_low=deleted.min(), omit_one_day_high=deleted.max()))
    return {"fish.csv": fish.reset_index(), "arm-summary.csv": pd.DataFrame(summaries),
            "day-contrasts.csv": days, "contrasts.csv": pd.DataFrame(pooled)}


def run(data, out):
    if out.exists():
        raise FileExistsError(out)
    roster, observations, hashes = measurements(data)
    points = fit_curves(observations)
    early = observations[observations.trial <= 69]
    rerun = fit_curves(early)
    pd.testing.assert_frame_equal(rerun, points.loc[early.index])
    assert len(points) == 90 * len(roster) and not points.duplicated(["fish", "trial"]).any()
    assert (points.strict_raw.isna() | points.raw.notna()).all()
    results = summarize(roster, points)
    results["points.csv"] = points
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "bundle"
        dest.mkdir()
        for name, table in results.items():
            table.to_csv(dest / name, index=False)
        shutil.copyfile(__file__, dest / "producer.py")
        record = {"inputs": hashes, "files": {p.name: digest(p) for p in dest.iterdir()},
            "python": platform.python_version(), "scipy": scipy.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "command": sys.orig_argv, "dependencies": {
                str(Path(__file__).with_name("delay_training_comparison.py")):
                    digest(Path(__file__).with_name("delay_training_comparison.py"))},
            "outcome": "Cue minus immediately preceding baseline median log positive swimming speed. Primary uses any measurable finite contrast with positive moving exposure in both windows, the existing 100-ms margin, >=90% valid tracking per window and no overlapping shock. Strict sensitivity additionally applies the historical >=10% moving exposure floor to both windows and requires the screened log contrast.",
            "method": "Each fish independently. Median-smooth each observed anchor if at least three observed anchors fall within +/-2 scheduled cues in its segment; otherwise retain raw. Within bracketing anchors across any gap, shape-preserving cubic Hermite interpolation (linear for two anchors). No extrapolation. One anchor gives one point. No anchors gives no numerical curve. Raw and fitted values both saved, positions marked observed, interpolated or unavailable. Interpolation describes a latent trajectory of conditional vigor and does not establish movement during the interval.",
            "segments": "Pre CS5-14, training before and after the first actual pairing or control opportunity, early Test CS65-69, later Test CS70-94, fitted separately. Truncating at CS69 replayed every preceding raw, fitted and availability row identically.",
            "summaries": "Within each fish: median supported curve value among late Pre CS10-14, post-pairing training, and early Test CS65-69, including isolated observations. Phase change subtracts late Pre. Arm summaries weight each fish equally. Matched comparisons use group means among paired and unpaired fish in the same stratum/day, average differences across matched strata per day, then equal-weight dates. No fish-level cutoff, pooled reference or learner classifications."}
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.rename(dest, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DATA / NAME)
    args = parser.parse_args()
    run(args.data, args.output)
