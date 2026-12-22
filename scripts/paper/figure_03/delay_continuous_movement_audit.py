"""Rebuild Delay smooths, stillness events and phase changes from the authenticated window counts."""
import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
SHARD = "delay-cs-us-event-window-shard-20261207-v1"
RUN = "delay-continuous-movement-20261207-v1"
INDEX = ["fish", "trial"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_source(root):
    folder = root / SHARD
    files = [folder / "inventory.csv", folder / "trials.parquet"]
    provenance = folder / "input-provenance.json"
    replay = root / (SHARD + "-replay.json")
    assert sha(provenance) == "5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767"
    assert sha(replay) == "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
    record = json.loads(provenance.read_text())
    for path in files:
        assert sha(path) == record["shard_sha256"][path.name], path
    inventory = pd.read_csv(files[0], index_col="fish")
    trial = pd.read_parquet(files[1]).sort_values(INDEX).copy()
    assert inventory.index.is_unique and not trial.duplicated(INDEX).any()
    assert set(trial.fish) == set(inventory.index[inventory.status.eq("passed and analyzed")])
    return inventory, trial, files + [provenance, replay]


def expected_nodes(a, b, epoch):
    """Count 700 Hz nodes inside a half-open logged window via its ceiling endpoints."""
    fallback = np.ceil((b - a) * .7)
    return np.where(epoch.isna(), fallback,
                    np.ceil((b - epoch) * 7 / 10) - np.ceil((a - epoch) * 7 / 10))


def reconstruct(trial):
    use = ~trial.shock_overlap_100ms
    ex = pd.DataFrame(index=trial.index)
    for side in ["baseline", "response"]:
        a = trial.cue_ms - 15000 if side == "baseline" else trial.cue_ms + 100
        b = trial.cue_ms - 100 if side == "baseline" else trial.cue_ms + trial.endpoint_relative_ms - 100
        n = expected_nodes(a, b, trial.capture_epoch_ms)
        seen = trial[side + "_valid_nodes_100ms"]
        moving = trial[side + "_moving_nodes_100ms"]
        assert (moving.between(0, seen)).all()
        qualified = use & (10 * seen >= 9 * n)
        ex[side + "_visible"] = qualified
        ex[side + "_still"] = ((seen-moving) / seen.where(seen > 0)).where(qualified)
    both = ex.baseline_visible & ex.response_visible
    immob = 100 * (ex.response_still - ex.baseline_still)
    ex["immobility_pp"] = immob
    observed_speed = trial.response_vigor_log_median_100ms - trial.baseline_vigor_log_median_100ms
    moving_floor = np.logical_and.reduce([
        10 * trial[s+"_moving_nodes_100ms"] >= trial[s+"_valid_nodes_100ms"] for s in ("baseline", "response")])
    ex["vigor_log"] = observed_speed.where(both & moving_floor)
    base_zero = trial.baseline_moving_nodes_100ms.eq(0)
    cue_zero = trial.response_moving_nodes_100ms.eq(0)
    ex["stop_after_swimming"] = (cue_zero & ~base_zero).where(both)
    ex["already_still"] = (cue_zero & base_zero).where(both)
    ex["both_observed"] = both
    ex["post_pairing"] = trial.trial.between(16, 64) & (
        trial.condition.eq("Control") | (trial.paired_us_ordinal.notna().groupby(trial.fish).cumsum()
        > trial.paired_us_ordinal.notna().astype(int)))
    ex["fish"] = trial.fish
    ex["trial"] = trial.trial
    return ex.set_index(INDEX)


def independent_smooth(values, post):
    # Treat a gap or change of phase as a new sequence before applying a centered median.
    cue = values.index.get_level_values("trial")
    phase = np.select([cue < 15, (cue <= 64) & ~post, cue <= 64, cue < 70], [0, 1, 2, 3], 4)
    sequence = np.cumsum(
        values.isna().to_numpy() | np.r_[True, phase[:-1] != phase[1:]]
        | np.r_[True, cue[1:] <= cue[:-1]])
    return values.groupby(sequence, sort=False).transform(
        lambda s: s.rolling(5, center=True, min_periods=3).median()).where(values.notna())


def same(left, right, name):
    np.testing.assert_allclose(pd.to_numeric(left).to_numpy(dtype=float, na_value=np.nan),
                               pd.to_numeric(right).to_numpy(dtype=float, na_value=np.nan),
                               atol=1e-10, rtol=1e-10, equal_nan=True, err_msg=name)


def run(root):
    inv, trial, inputs = verified_source(root)
    run_dir = root / RUN
    points = pd.read_csv(run_dir / "points.csv").set_index(INDEX, verify_integrity=True).sort_index()
    fish = pd.read_csv(run_dir / "fish.csv").set_index("fish", verify_integrity=True).sort_index()
    inputs += [run_dir / n for n in ("points.csv", "fish.csv", "manifest.json")]
    assert set(fish.index) == set(inv.index)
    full = pd.MultiIndex.from_product([sorted(inv.index), range(5,95)], names=INDEX)
    assert points.index.equals(full)
    rec = reconstruct(trial).reindex(full)
    post = rec.post_pairing.eq(True)
    for name in ["immobility_pp", "vigor_log", "stop_after_swimming", "already_still"]:
        same(rec[name], points[name], name)
    complete = rec.response_still.eq(1).where(rec.both_observed.eq(True))
    for source, target in [("baseline_still", "baseline_still_fraction"),
                           ("response_still", "cue_still_fraction")]:
        same(rec[source].where(rec.both_observed.eq(True)), points[target], target)
    same(complete, points.cue_fully_still, "Complete cue stillness on valid nodes")
    same(rec.baseline_still.eq(1).where(rec.both_observed.eq(True)), points.baseline_fully_still,
         "Baseline already fully still")
    same(rec.stop_after_swimming + rec.already_still, complete, "Two mutually exclusive ways to observe cue stillness")
    cue = full.get_level_values("trial")
    phases = {"pre": (cue>=10)&(cue<=14), "train": post, "test": (cue>=65)&(cue<=69)}
    for endpoint, name, smooth in [("immobility", "immobility_pp", "immobility_smooth_pp"),
                                    ("vigor", "vigor_log", "vigor_smooth_log")]:
        clean = rec[name]
        same(independent_smooth(clean, post), points[smooth], smooth)
        # A separate computation with all later Test data erased must reproduce early Test exactly.
        early = phases["test"]
        same(independent_smooth(clean.where(cue < 70), post)[early], points[smooth][early], smooth+" truncated")
        medians = {}
        for phase, mask in phases.items():
            groups = clean.where(mask).groupby("fish")
            medians[phase] = groups.median()
            same(groups.count(), fish[endpoint+"_"+phase+"_n"], name+" counts "+phase)
            same(medians[phase], fish[endpoint+"_"+phase+"_median"], name+" median "+phase)
        for phase in ["train", "test"]:
            same(medians[phase]-medians["pre"], fish[endpoint+"_"+phase+"_change"], name+" change "+phase)
    audits = []
    for arm, members in inv.groupby("condition"):
        select = phases["test"] & full.get_level_values("fish").isin(members.index)
        xx = rec[select]
        audited = {"arm":arm, "inventory":len(members), "early_test_measured_trials":int(xx.immobility_pp.count()),
                   "early_test_with_any_precue_motion":int((xx.baseline_still.lt(1)&xx.response_visible.eq(True)).sum()),
                   "early_test_stops":int(xx.stop_after_swimming.eq(True).sum()),
                   "early_test_already_still":int(xx.already_still.eq(True).sum()),
                   "early_test_complete_still_both_windows_observed":int(complete[select].eq(True).sum())}
        for measure in ["immobility", "vigor"]:
            change = fish.loc[members.index, measure+"_test_change"]
            audited[measure+"_fish_with_test_change"] = int(change.count())
            audited[measure+"_median_test_change"] = float(change.median())
        audits.append(audited)
    dest = run_dir / "validation"
    dest.mkdir(exist_ok=True)
    if (dest / "manifest.json").exists():
        raise FileExistsError(dest / "manifest.json")
    table = dest / "counts.csv"
    pd.DataFrame(audits).to_csv(table, index=False)
    script = dest / "audit-source.py"
    shutil.copyfile(__file__, script)
    record = {"independent": "Decoded 100-ms half-open 700 Hz windows from the authenticated event shard; reconstructed every trial contrast, gap-preserving median, phase median, count, early Test change and both types of cue stillness.",
              "n_fish":len(fish), "n_trial_rows":len(points), "actual_trial_rows":len(trial),
              "command":sys.orig_argv, "python":platform.python_version(), "inputs":{str(p):sha(p) for p in inputs},
              "files":{p.name:sha(p) for p in [table,script]}, "checks":"Whole inventory including missing windows, early Test re-smoothing with later Test removed, mutually exclusive origin of complete cue stillness; numerical comparisons to 1e-10."}
    (dest/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(pd.DataFrame(audits).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
