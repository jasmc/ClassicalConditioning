"""Exploratory Delay classification of early Test vigor. Run as a module with SHARD OUTPUT."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges


# Pilot choices fixed before inspecting yields. The biological margin is provisional.
DROP = -np.log(0.8)
ALPHA = 0.10
MIN_TRACKED = 0.9
MIN_MOVING = 0.1
MIN_PRE, MIN_TEST, MIN_LATE = 6, 3, 10
EXPRESSED = "vigor suppression expressed"
SMALL = "little or no vigor suppression on observed Test cues"
PROVENANCE = "5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_inputs(shard):
    provenance = shard / "input-provenance.json"
    replay = shard.with_name(shard.name + "-replay.json")
    record = json.loads(replay.read_text())
    if digest(provenance) != PROVENANCE or record["verified_shard_sha256"] != PROVENANCE:
        raise ValueError("Unexpected Delay shard or replay")
    hashes = json.loads(provenance.read_text())["shard_sha256"]
    for name in ("trials.parquet", "inventory.csv"):
        if digest(shard / name) != hashes[name]:
            raise ValueError(f"Unverified {name}")
    roster = pd.read_csv(shard / "inventory.csv")
    trials = pd.read_parquet(shard / "trials.parquet")
    if len(trials) != record["trials_identical"] or len(roster) != record["inventory_identical"]:
        raise ValueError("Replay counts disagree")
    if roster.fish.duplicated().any() or trials.duplicated(["fish", "trial"]).any():
        raise ValueError("Duplicate recording or trial")
    return roster, trials


def select_trials(trials):
    selected = trials.trial.between(5, 14) | trials.trial.between(40, 69)
    t = trials.loc[selected].copy()
    windows = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, 100)
               for r in t.itertuples()]
    for idx, part in enumerate(("baseline", "response")):
        # Some compact exports lack the grid epoch. The ceiling of duration
        # times frequency is the conservative upper bound (within one node).
        expected = [np.diff(grid_edges(epoch, w[idx]))[0] if pd.notna(epoch)
                    else int(np.ceil((w[idx][1] - w[idx][0]) * 0.7))
                    for epoch, w in zip(t.capture_epoch_ms, windows, strict=True)]
        valid = t[f"{part}_valid_nodes_100ms"]
        moving = t[f"{part}_moving_nodes_100ms"]
        t[f"{part}_tracked"] = valid / expected
        t[f"{part}_moving_fraction"] = moving.div(valid.where(valid > 0))
    clean = ~t.shock_overlap_100ms
    base = t.baseline_tracked.ge(MIN_TRACKED)
    cue = t.response_tracked.ge(MIN_TRACKED)
    enough_movement = t.baseline_moving_fraction.ge(MIN_MOVING) & t.response_moving_fraction.ge(MIN_MOVING)
    t["vigor"] = t.log_difference_screened_100ms.where(base & cue & enough_movement)
    t["reason"] = np.select(
        [~clean, ~(base & cue), ~enough_movement, t.vigor.isna()],
        ["shock overlap", "insufficient tracking", "insufficient time moving", "undefined vigor"],
        default="measured")
    t["immobile"] = t.response_moving_fraction.eq(0).where(clean & cue)
    t["stopped"] = t.response_moving_fraction.eq(0).where(clean & cue & base & t.baseline_moving_fraction.gt(0))
    t["movement_change_pp"] = t.movement_difference_screened_100ms.where(base & cue)
    return t


def repeated_score(drops):
    ordered = np.sort(drops[drops >= DROP])[::-1]
    return max((k * d for k, d in enumerate(ordered, 1) if k >= 2), default=0.0)


def summarize(t):
    pre = t.loc[t.trial.between(5, 14), "vigor"].dropna()
    late = t.loc[t.trial.between(40, 64), "vigor"].dropna()
    test = t.loc[t.trial.between(65, 69)].sort_values("trial")
    obs = test.vigor.dropna()
    center = pre.median() if len(pre) >= MIN_PRE else np.nan
    drops = center - obs.to_numpy()
    assess = np.isfinite(center) and len(obs) >= MIN_TEST
    row = dict(n_pre=len(pre), n_test=len(obs), n_late=len(late), pre_center=center,
               score=repeated_score(drops) if assess else np.nan,
               # Observed-cue bound: even the largest eligible Pre value yields <20% on every cue.
               observed_small=bool(assess and len(obs) == 5 and pre.max() - obs.min() < DROP),
               late_drop=center - late.median() if len(late) >= MIN_LATE else np.nan,
               immobile_n=test.immobile.sum(), immobile_den=test.immobile.count(),
               stopped_n=test.stopped.sum(), stopped_den=test.stopped.count(),
               movement_change_pp=test.movement_change_pp.median() if test.movement_change_pp.count() else np.nan)
    for r in test.itertuples():
        row[f"test_{r.trial - 64}_drop_log"] = center - r.vigor
    return row


def rank_tail(reference, value):
    return (1 + (reference >= value).sum()) / (1 + len(reference))


def classify(fish):
    # Deterministic, outcome-blind balanced folds within series, dose and condition.
    fish["split_key"] = fish.fish.map(lambda fid: hashlib.sha256(("delay-v1:" + fid).encode()).hexdigest())
    keys = ["source_experiment", "resolved_dose"]
    ordered = fish.sort_values("split_key")
    fish["fold"] = ordered.groupby(keys + ["condition"], dropna=False).cumcount() % 4
    for _, group in fish.groupby(keys, dropna=False):
        for i, r in group.iterrows():
            pool = group.loc[group.condition.eq("Control") & group.fold.ne(r.fold)]
            ref = pool.score.dropna()
            p = rank_tail(ref, r.score) if pd.notna(r.score) else np.nan
            fish.loc[i, ["n_reference", "control_tail"]] = [len(ref), p]
            label, why = "open", "measured, inconclusive"
            if pd.isna(r.score):
                why = "insufficient Pre or Test vigor" if pd.notna(r.n_pre) else "outside processed pool"
            elif (len(ref) + 1) * ALPHA < 1:
                why = "insufficient matched controls"
            elif r.score > 0 and p <= ALPHA:
                label, why = EXPRESSED, "repeated drop clears control cutoff"
            elif r.observed_small:
                label, why = SMALL, "all five small across observed Pre range"
            fish.loc[i, ["classification", "reason"]] = [label, why]
            late = pool.late_drop.dropna()
            train = "unresolved"
            if pd.notna(r.late_drop) and len(late):
                if r.late_drop >= DROP and rank_tail(late, r.late_drop) <= ALPHA:
                    train = "corroborating late suppression"
                elif r.late_drop <= -DROP and rank_tail(-late, -r.late_drop) <= ALPHA:
                    train = "opposing late increase"
                else:
                    train = "measured, inconclusive"
            fish.loc[i, "late_training"] = train
    return fish.drop(columns="split_key")


def tally(fish):
    rows = []
    for split, data in [("all cross-fitted folds", fish), ("held-out fold 0", fish.loc[fish.fold.eq(0)])]:
        for series, subset in [("all", data), *data.groupby("source_experiment")]:
            for arm, g in subset.groupby("condition"):
                pos = g.classification.eq(EXPRESSED).sum()
                small = g.classification.eq(SMALL).sum()
                eligible = (g.score.notna() & g.n_reference.ge(9)).sum()
                row = dict(split=split, series=series, condition=arm, total=len(g), assessable=eligible,
                           expressed=pos, observed_small=small, open=len(g)-pos-small)
                if split == "held-out fold 0" and series != "all" and eligible:
                    ci = binomtest(pos, eligible).proportion_ci()
                    row.update(assessable_ci_low=ci.low, assessable_ci_high=ci.high)
                rows.append(row)
    return pd.DataFrame(rows)


def run(shard, output):
    if output.exists():
        raise FileExistsError(output)
    roster, trials = read_inputs(shard)
    t = select_trials(trials)
    rows = [dict(fish=fid, **summarize(g)) for fid, g in t.groupby("fish")]
    fields = ["fish", "condition", "source_experiment", "resolved_dose", "status"]
    fish = classify(roster[fields].merge(pd.DataFrame(rows), how="left", validate="one_to_one", on="fish"))
    counts = tally(fish)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        fish.to_csv(stage / "fish.csv", index=False)
        t.to_csv(stage / "trials.csv", index=False)
        counts.to_csv(stage / "tally.csv", index=False)
        shutil.copyfile(__file__, stage / "classify_delay_vigor.py")
        manifest = dict(status="exploratory", shard=str(shard.resolve()), provenance_sha256=PROVENANCE,
                        replay_sha256=digest(shard.with_name(shard.name + "-replay.json")),
                        command=sys.argv, python=sys.version, git_head=subprocess.check_output(
                            ["git", "rev-parse", "HEAD"], text=True).strip(),
                        lock_sha256=digest(Path(__file__).resolve().parents[3] / "uv.lock"),
                        files={p.name: digest(p) for p in stage.iterdir()})
        (stage / "run.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(output)
    print(counts.loc[counts.series.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.shard, args.output)
