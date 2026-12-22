"""Rebuild Delay stillness directly from tracked and moving frame counts."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.pc_working_storage import DIGESTED, data_root, canonical_pc_reference
from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges


DATA = data_root(DIGESTED) / "paper-behavioral-reanalysis"
RUN = DATA / "delay-stillness-20261207-v1"
SHARD = DATA / "delay-cs-us-event-window-shard-20261207-v1"
SOURCE_SHA = "5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767"
REPLAY_SHA = "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
POOL_SHA = "9d5f961462f6e60f6353688fe166da1ce1ee3f63783c2cff12e387ff8862ab4e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observed_inputs(shard):
    provenance = shard / "input-provenance.json"
    replay = shard.with_name(shard.name + "-replay.json")
    if digest(provenance) != SOURCE_SHA or digest(replay) != REPLAY_SHA:
        raise ValueError("The corrected event-window source or replay record has changed")
    manifest = json.loads(provenance.read_text())
    exact = json.loads(replay.read_text())
    if manifest["manifest_sha256"] != POOL_SHA or exact["verified_shard_sha256"] != SOURCE_SHA:
        raise ValueError("Incorrect December source lineage")
    inputs = {str(provenance): SOURCE_SHA, str(replay): REPLAY_SHA}
    for name in ("inventory.csv", "trials.parquet"):
        path = shard / name
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != manifest["shard_sha256"][name]:
            raise ValueError(f"Digest mismatch: {path}")
    inv = pd.read_csv(shard / "inventory.csv").set_index("fish", verify_integrity=True)
    inv["series"] = inv.source_experiment.str[:4]
    inv["stratum"] = (inv.source_experiment + "|" + inv.resolved_dose.fillna("unspecified").astype(str)
                      + "|" + inv.schedule)
    columns = ["fish", "trial", "paired_us_ordinal", "cue_ms", "capture_epoch_ms",
               "endpoint_relative_ms", "shock_overlap_100ms"]
    columns += [f"{side}_{value}_nodes_100ms" for side in ("baseline", "response")
                for value in ("valid", "moving")]
    trial = pd.read_parquet(shard / "trials.parquet", columns=columns).sort_values(["fish", "trial"])
    if len(inv) != exact["inventory_identical"] or len(trial) != exact["trials_identical"]:
        raise ValueError("Ledger or inventory size differs from the verified replay")
    return inv[["series", "condition", "status", "stratum"]], trial, inputs


def measurements(inv, trial):
    windows = [event_windows(t.cue_ms, t.cue_ms + t.endpoint_relative_ms, 100)
               for t in trial.itertuples()]
    measured = ~trial.shock_overlap_100ms
    for i, (side, label) in enumerate([("baseline", "baseline"), ("response", "cue")]):
        nominal = [np.diff(grid_edges(epoch, w[i]))[0] if pd.notna(epoch)
                   else int(np.ceil((w[i][1] - w[i][0]) * .7))
                   for epoch, w in zip(trial.capture_epoch_ms, windows, strict=True)]
        valid = trial[f"{side}_valid_nodes_100ms"]
        moving = trial[f"{side}_moving_nodes_100ms"]
        assert ((moving >= 0) & (moving <= valid)).all()
        measured &= valid.ge(.9 * np.array(nominal))
        trial[label + "_still_pct"] = 100 * (1 - moving / valid.where(valid > 0))
    for name in ("baseline_still_pct", "cue_still_pct"):
        trial[name] = trial[name].where(measured)
    trial["shift_pp"] = trial.cue_still_pct - trial.baseline_still_pct
    trial["state"] = np.select(
        [~measured, trial.baseline_still_pct.eq(100) & trial.cue_still_pct.eq(100),
         trial.cue_still_pct.eq(100), trial.baseline_still_pct.eq(100)],
        ["window missing", "still in both windows", "baseline movement then fully still",
         "baseline fully still then cue movement"], default="movement in both windows")
    pairing = trial.paired_us_ordinal.notna() & trial.trial.between(15, 64)
    n_prior = pairing.groupby(trial.fish).cumsum() - pairing.astype(int)
    trial["post_pairing"] = (trial.trial.between(16, 64)
                             & (n_prior.gt(0) | trial.fish.map(inv.condition).eq("Control")))
    fields = ["post_pairing", "cue_still_pct", "baseline_still_pct", "shift_pp", "state"]
    idx = pd.MultiIndex.from_product([inv.index, range(5, 95)], names=["fish", "trial"])
    points = trial.set_index(["fish", "trial"], verify_integrity=True)[fields].reindex(idx).reset_index()
    points = points.join(inv, on="fish")
    points["state"] = points.state.fillna("outside observational pool")
    points["segment"] = np.select(
        [points.trial < 15, (points.trial <= 64) & points.post_pairing.ne(True), points.trial <= 64,
         points.trial <= 69], ["Pre", "Before first pairing opportunity", "Training", "Early Test"], default="Later Test")
    measured = points.shift_pp.notna()
    breaks = (points.fish.ne(points.fish.shift()) | points.segment.ne(points.segment.shift())
              | measured.ne(measured.shift())).cumsum()
    points["smooth_pp"] = points.groupby(breaks).shift_pp.transform(
        lambda s: s.rolling(5, center=True, min_periods=3).median())
    return points


def summarize(inv, points):
    fish = inv.copy()
    periods = {"pre": points.trial.between(10, 14), "train": points.segment.eq("Training"),
               "test": points.segment.eq("Early Test")}
    for phase, mask in periods.items():
        group = points.loc[mask].groupby("fish")
        for field in ("shift_pp", "smooth_pp"):
            fish[f"{phase}_{field}"] = group[field].median()
            fish[f"{phase}_{field}_n"] = group[field].count().reindex(fish.index, fill_value=0)
            if phase != "pre":
                fish[f"{phase}_{field}_change"] = fish[f"{phase}_{field}"] - fish[f"pre_{field}"]
    early = points.loc[periods["test"] & points.shift_pp.notna()]
    summary = []
    for frame in (fish, fish.assign(series="all")):
        for (series, arm), individuals in frame.groupby(["series", "condition"]):
            trial = early[early.fish.isin(individuals.index)]
            stop = trial.state.eq("baseline movement then fully still")
            for phase in ("train", "test"):
                change = individuals[f"{phase}_smooth_pp_change"].dropna()
                summary.append(dict(series=series, condition=arm, phase=phase, inventory=len(individuals),
                                    fish_with_change=len(change), median_change_pp=change.median(),
                                    q25_change_pp=change.quantile(.25), q75_change_pp=change.quantile(.75),
                                    early_test_measured=len(trial), early_test_baseline_motion=trial.baseline_still_pct.lt(100).sum(),
                                    early_test_cue_quiet=trial.cue_still_pct.eq(100).sum(),
                                    early_test_baseline_motion_then_quiet=stop.sum(),
                                    early_test_fish_with_transition=trial[stop].fish.nunique(),
                                    early_test_quiet_in_both=trial.state.eq("still in both windows").sum()))
    return fish, pd.DataFrame(summary)


def run(shard, target):
    if target.exists():
        raise FileExistsError(target)
    inv, trial, inputs = observed_inputs(shard)
    points = measurements(inv, trial)
    fish, summary = summarize(inv, points)
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        points.to_csv(dest / "points.csv", index=False)
        fish.to_csv(dest / "fish.csv")
        summary.to_csv(dest / "summary.csv", index=False)
        shutil.copyfile(__file__, dest / "producer.py")
        record = {"inputs": inputs, "files": {p.name: digest(p) for p in dest.iterdir()},
                  "command": sys.orig_argv, "python": sys.version, "status": "executed exploratory",
                  "endpoint": "Cue minus baseline percentage of valid tracked time with zero detected tail movement. Windows trimmed by 100 ms; both require 90% of expected valid nodes and no unrelated shock overlap.",
                  "smoother": "Centered five-cue local median with three observed values minimum, evaluated within contiguous observations and separately in Pre, before pairing, post-pairing Train, early and later Test.",
                  "change": "Each fish's median smoothed contrast during training or Test cues 1–5 minus its median smoothed contrast at late Pre cues 10–14."}
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        dest.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, default=SHARD)
    parser.add_argument("--output", type=Path, default=RUN)
    args = parser.parse_args()
    run(canonical_pc_reference(args.shard), canonical_pc_reference(args.output))
