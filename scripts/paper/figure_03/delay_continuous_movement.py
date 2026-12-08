"""Describe Delay stillness and swimming vigor through all 90 scheduled cues."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_training_comparison import load_trials
from scripts.paper.figure_03.delay_trajectory_bands import DATA, TRIALS, digest, smooth_path


NAME = "delay-continuous-movement-20261207-v1"
SHARD = "delay-cs-us-event-window-shard-20261207-v1"
MEASURES = {"immobility": "immobility_pp", "vigor": "vigor_log"}


def measurements(raw):
    """Derive both-window measures and their separate observation masks."""
    df = raw.sort_values(["fish", "trial"]).copy()
    intervals = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, 100)
                 for r in df.itertuples()]
    for j, (side, label) in enumerate([("baseline", "baseline"), ("response", "cue")]):
        valid = df[f"{side}_valid_nodes_100ms"]
        moving = df[f"{side}_moving_nodes_100ms"]
        if (moving > valid).any() or (moving < 0).any() or (valid < 0).any():
            raise ValueError(f"Inconsistent {side} movement exposure")
        scheduled = np.array([np.diff(grid_edges(epoch, w[j]))[0] if pd.notna(epoch)
                              else np.ceil((w[j][1] - w[j][0]) * .7)
                              for epoch, w in zip(df.capture_epoch_ms, intervals, strict=True)])
        df[f"{label}_tracking"] = valid / scheduled
        df[f"{label}_moving"] = moving / valid.where(valid > 0)
    tracking = df.baseline_tracking.ge(.90) & df.cue_tracking.ge(.90)
    use = tracking & ~df.shock_overlap_100ms
    moving = df.baseline_moving.ge(.10) & df.cue_moving.ge(.10)
    df["baseline_still_fraction"] = (1 - df.baseline_moving).where(use)
    df["cue_still_fraction"] = (1 - df.cue_moving).where(use)
    df["immobility_pp"] = 100 * (df.cue_still_fraction - df.baseline_still_fraction)
    df["vigor_log"] = df.log_difference_screened_100ms.where(use & moving)
    difference = df.response_vigor_log_median_100ms - df.baseline_vigor_log_median_100ms
    np.testing.assert_allclose(df.vigor_log.dropna(), difference[df.vigor_log.notna()])
    base_still = df.baseline_moving.eq(0)
    cue_still = df.cue_moving.eq(0)
    for name, flag in {"baseline_fully_still": base_still, "cue_fully_still": cue_still,
                       "stop_after_swimming": ~base_still & cue_still,
                       "already_still": base_still & cue_still}.items():
        df[name] = flag.astype("Int8").where(use)
    df["tracking_reason"] = np.select(
        [df.shock_overlap_100ms, ~tracking], ["overlapping shock", "insufficient tracking"],
        default="measured")
    df["vigor_reason"] = np.select(
        [~use, cue_still, base_still, ~moving, df.vigor_log.isna()],
        [df.tracking_reason, "still during cue", "still during baseline", "below moving floor",
         "undefined vigor"], default="measured")
    return df.set_index(["fish", "trial"], verify_integrity=True)


def curves(data):
    inv, train, bindings = load_trials(data)
    for path in (data / SHARD / "input-provenance.json", data / (SHARD + "-replay.json")):
        bindings[str(path)] = digest(path)
    df = measurements(pd.read_parquet(data / SHARD / "trials.parquet"))
    train = train.set_index(["fish", "trial"], verify_integrity=True)
    # Confirm the existing numerical producer's trial-level values on its post-pairing scope.
    compare = train.trial if "trial" in train else train.index.get_level_values("trial")
    include = (compare < 15) | train.post_pairing
    np.testing.assert_allclose(df.loc[train.index[include], "vigor_log"], train.loc[include, "value"],
                               equal_nan=True)
    df["post_pairing"] = train.post_pairing.reindex(df.index).astype("boolean")
    grid = pd.MultiIndex.from_product([inv.index, TRIALS], names=["fish", "trial"])
    columns = ["post_pairing", "immobility_pp", "vigor_log", "baseline_still_fraction",
               "cue_still_fraction", "baseline_fully_still", "cue_fully_still", "stop_after_swimming",
               "already_still", "tracking_reason", "vigor_reason", "baseline_tracking", "cue_tracking"]
    points = df[columns].reindex(grid).reset_index().merge(
        inv[["condition", "series", "day", "stratum", "status"]], left_on="fish", right_index=True,
        validate="many_to_one")
    for col in ("tracking_reason", "vigor_reason"):
        points[col] = points[col].fillna("outside observational pool")
    points["phase"] = np.select([points.trial < 15, points.trial < 65], ["Pre", "Train"], default="Test")
    post = points.post_pairing.fillna(False)
    points["smooth_segment"] = np.select(
        [points.trial < 15, points.trial.lt(65) & ~post, points.trial < 65, points.trial < 70],
        ["Pre", "Before pairing/opportunity", "Post-pairing training", "Early Test"], default="Later Test")
    groups = points.groupby(["fish", "smooth_segment"], sort=False)
    for field, column in MEASURES.items():
        smooth = "immobility_smooth_pp" if field == "immobility" else "vigor_smooth_log"
        points[smooth] = groups[column].transform(lambda s: smooth_path(s.to_numpy()))
    fish = inv[["condition", "series", "day", "stratum", "status"]].copy()
    epochs = {"pre": points.trial.between(10, 14), "train": points.trial.between(16, 64) & post,
              "test": points.trial.between(65, 69)}
    for field, column in MEASURES.items():
        for epoch, mask in epochs.items():
            values = points[mask].groupby("fish")[column]
            fish[f"{field}_{epoch}_median"] = values.median()
            fish[f"{field}_{epoch}_n"] = values.count().reindex(fish.index, fill_value=0)
            if epoch != "pre":
                fish[f"{field}_{epoch}_change"] = fish[f"{field}_{epoch}_median"] - fish[f"{field}_pre_median"]
    indicators = ["cue_fully_still", "stop_after_swimming", "already_still", "baseline_fully_still"]
    for epoch, mask in epochs.items():
        for col in indicators:
            fish[f"{col}_{epoch}_count"] = points[mask].groupby("fish")[col].sum(min_count=1)
    return points, fish.reset_index(), bindings


def publish(data, output):
    if output.exists():
        raise FileExistsError(output)
    points, fish, bindings = curves(data)
    expected = len(fish) * len(TRIALS)
    assert len(points) == expected and not points.duplicated(["fish", "trial"]).any()
    assert ((points.stop_after_swimming + points.already_still) == points.cue_fully_still).dropna().all()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        points.to_csv(stage / "points.csv", index=False)
        fish.to_csv(stage / "fish.csv", index=False)
        shutil.copyfile(__file__, stage / "producer.py")
        manifest = {
            "status": "executed exploratory continuous estimates",
            "command": sys.orig_argv, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "inputs": bindings,
            "dependencies": {str(p): digest(p) for p in (Path(__file__).with_name("delay_training_comparison.py"),
                Path(__file__).with_name("delay_trajectory_bands.py"))},
            "files": {p.name: digest(p) for p in stage.iterdir()},
            "unit": "individual acquisition; complete inventory, one row per scheduled cue even outside observed pool",
            "windows": "December corrected event windows, 100 ms margins; >=90% tracked in both, no unrelated shock overlap.",
            "stillness": "1 - detected moving nodes / valid nodes; positive 100*(cue minus baseline still fraction) means greater cue stillness. Moving-time floor absent. Stop after swimming means any baseline movement and zero cue movement; already still means both zero. Missing tracking is undefined.",
            "vigor": "cue minus baseline median log positive speed, same trials and >=10% moving nodes in each window; a negative value means less vigorous swimming during cue",
            "smooth": "unweighted local median of measured points within two cue positions and same contiguous observed run, >=3; no imputation. Pre, initial training before first prior pairing or unpaired opportunity, post-pair training, Test 1-5 and later Test are separate segments. Curves require neither within-fish Pre nor other fish.",
            "fish_change": "median raw contrast during selected phase minus median raw contrast during late Pre (CS10-14); one or more measured trials in each suffices; training uses all post-pair trials through CS64, early Test CS65-69. Values and counts retained. Unsigned binary learner thresholds absent.",
            "inventory": len(fish), "scheduled_rows": len(points),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.rename(stage, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DATA / NAME)
    args = parser.parse_args()
    publish(args.data, args.output)
