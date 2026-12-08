"""Reproduce the two candidate early-Test scores on a common December Delay inventory."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03 import classify_delay_vigor as pilot


SHARD = "delay-cs-us-event-window-shard-20261207-v1"
REPLAY_SHA = "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
P20 = -np.log(0.8)
ALPHA = 0.1
KEYS = ["source_experiment", "resolved_dose", "schedule"]
RULE = ("Primary: median across blinded fish of within-fish median absolute deviations "
        "of the 100-ms Pre trial cue-minus-baseline log contrasts (at least 6/10). "
        "Recalculate within series, dose and schedule excluding the focal recording day; "
        "all conditions contribute equally per fish. This provisional measurement-scale "
        "margin has no established biological interpretation. Reference controls and focal fish "
        "use that same margin. Repeated score = max(k * kth largest shift for k >= 2 "
        "and kth shift >= margin), or zero. Median score = median observed shift. "
        "Require >=3/5 Test and >=3/5 late Pre (>=6/10 all-Pre sensitivity), "
        "positive score clearing the magnitude requirement, and conservative control "
        "rank (1 + number >= focal)/(1 + n) <= 0.10. All scheduled gaps persist. "
        "An inadequate rank resolution produces an open assessment.")


def trials_at_margin(data, margin):
    part = data.loc[data.trial.between(5, 14) | data.trial.between(65, 69)].copy()
    if not (part.groupby("fish").size() == 15).all():
        raise ValueError("Scheduled Pre or Test position absent")
    suffix = f"_{margin}ms"
    out = part[["fish", "trial"]].copy()
    windows = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, margin)
               for r in part.itertuples()]
    for pos, side in enumerate(("baseline", "response")):
        count = np.array([np.diff(grid_edges(epoch, w[pos]))[0] if pd.notna(epoch)
                          else np.ceil((w[pos][1] - w[pos][0]) * 0.7)
                          for epoch, w in zip(part.capture_epoch_ms, windows, strict=True)])
        valid = part[side + "_valid_nodes" + suffix]
        moving = part[side + "_moving_nodes" + suffix]
        out[side + "_tracking"] = valid / count
        out[side + "_moving_fraction"] = moving / valid.replace(0, np.nan)
        out[side + "_log_median"] = part[side + "_vigor_log_median" + suffix]
    out["margin_ms"] = margin
    clean = ~part["shock_overlap" + suffix]
    tracked = out.baseline_tracking.ge(.9) & out.response_tracking.ge(.9)
    movement_ok = out.baseline_moving_fraction.ge(.1) & out.response_moving_fraction.ge(.1)
    out["raw_contrast"] = out.response_log_median - out.baseline_log_median
    np.testing.assert_allclose(out.raw_contrast, part["log_difference" + suffix], equal_nan=True)
    out["vigor"] = out.raw_contrast.where(clean & tracked & movement_ok)
    out["reason"] = np.select(
        [~clean, ~tracked, out.response_moving_fraction.eq(0),
         out.baseline_moving_fraction.eq(0), ~movement_ok, out.vigor.isna()],
        ["unrelated shock", "tracking", "cue immobility", "baseline immobility",
         "below moving floor", "undefined positive speed"], default="measured")
    # Silence is observable on valid frames only. Also expose exact valid fractions.
    out["immobile"] = out.response_moving_fraction.eq(0).where(clean & out.response_tracking.ge(.9))
    out["stopped"] = out.response_moving_fraction.eq(0).where(
        clean & tracked & out.baseline_moving_fraction.gt(0))
    out["movement_change_pp"] = part["movement_difference" + suffix].where(clean & tracked)
    return out


def blinded_pre(t):
    records = []
    for fish, g in t.loc[t.trial.between(5, 14)].groupby("fish"):
        x = g.sort_values("trial").vigor.to_numpy()
        obs = x[np.isfinite(x)]
        center = np.median(obs) if len(obs) else np.nan
        mad = np.median(np.abs(obs - center)) if len(obs) >= 6 else np.nan
        record = {"fish": fish, "blind_id": hashlib.sha256(("delay-pre-v1/" + fish).encode()).hexdigest()[:14],
                  "n": len(obs), "pre_median": center, "pre_mad": mad}
        record.update({f"pre_{5+i}": value for i, value in enumerate(x)})
        records.append(record)
    return pd.DataFrame(records)


def build_profiles(roster, t, first_pre):
    rows = []
    for fish, g in t.groupby("fish"):
        pre = g.loc[g.trial.between(first_pre, 14), "vigor"].dropna().to_numpy()
        test = g.loc[g.trial.between(65, 69)].sort_values("trial")
        center = np.median(pre) if len(pre) >= (3 if first_pre == 10 else 6) else np.nan
        drops = center - test.vigor.to_numpy()
        observed = test.vigor.dropna().to_numpy()
        record = {"fish": fish, "n_pre": len(pre), "n_test": len(observed), "pre_center": center,
                  "pre_first": first_pre, "n_immobile": test.immobile.sum(), "den_immobile": test.immobile.count(),
                  "n_stopped": test.stopped.sum(), "den_stopped": test.stopped.count()}
        changes = test.movement_change_pp.dropna()
        record["movement_change_pp"] = changes.median() if len(changes) else np.nan
        for i, row in enumerate(test.itertuples(), 1):
            for name in ("baseline_log_median", "response_log_median", "baseline_moving_fraction",
                         "response_moving_fraction", "immobile", "stopped", "reason"):
                record[f"test_{i}_{name}"] = getattr(row, name)
            record[f"test_{i}_drop"] = drops[i - 1]
        if np.isfinite(center) and len(observed) >= 3:
            shifts = center - observed
            record["median_shift"] = np.median(shifts)
            # Recompute after deleting each eligible cue or Pre trial separately. These
            # ranges measure finite-observation leverage; they are not sampling CIs.
            loo = [center - np.median(np.delete(observed, k)) for k in range(len(observed))]
            loo += [np.median(np.delete(pre, k)) - np.median(observed) for k in range(len(pre))]
            record["median_delete_one_low"], record["median_delete_one_high"] = min(loo), max(loo)
        rows.append(record)
    ids = ["fish", "condition", "source_experiment", "resolved_dose", "schedule", "status"]
    profiles = roster[ids].merge(pd.DataFrame(rows), how="left", on="fish", validate="one_to_one")
    profiles["day"] = profiles.fish.str[:8]
    return profiles


def repeat_scores(drops, margin):
    """Score each row of scheduled shifts, allowing any eligible pair or larger set."""
    ranked = np.sort(np.where(np.isfinite(drops), drops, -np.inf), axis=1)[:, ::-1]
    counts = np.arange(2, ranked.shape[1] + 1)
    return np.max(np.where(ranked[:, 1:] >= margin, ranked[:, 1:] * counts, 0), axis=1)


def classify(profiles, scale, *, holdout="day", margin_kind="pre_mad", excluded_day=None,
             match_test_count=False):
    subset = profiles.loc[profiles.day.ne(excluded_day)].copy().reset_index(drop=True)
    subset["pre_mad"] = subset.fish.map(scale)
    out = []
    for _, group in subset.groupby(KEYS, dropna=False):
        drops = group[[f"test_{i}_drop" for i in range(1, 6)]].to_numpy(dtype=float)
        medians = group.median_shift.to_numpy()
        controls = group.condition.eq("Control").to_numpy()
        evaluable = np.isfinite(medians)
        ids = group.fish.to_numpy()
        fold = group[holdout].to_numpy()
        mads = group.pre_mad.to_numpy()
        n_test = group.n_test.to_numpy()
        for key in sorted(set(fold)):
            outside = fold != key
            scale_ok = outside & np.isfinite(mads)
            margin = P20 if margin_kind == "20pct" else (
                np.median(mads[scale_ok]) if scale_ok.any() else np.nan)
            repeats = repeat_scores(drops, margin)
            for j in np.flatnonzero(~outside):
                refs = outside & controls & evaluable
                if match_test_count:
                    refs &= n_test == n_test[j]
                nref = int(refs.sum())
                row = {"fish": ids[j], "margin_log": margin, "n_margin_fish": int(scale_ok.sum()),
                       "margin_source_ids": "|".join(ids[scale_ok]) if margin_kind == "pre_mad" else "",
                       "reference_ids": "|".join(ids[refs]), "n_reference": nref,
                       "repeat_score": repeats[j] if evaluable[j] and np.isfinite(margin) else np.nan,
                       "tail_resolution": 1 / (1 + nref)}
                for method, scores in (("repeat", repeats), ("median", medians)):
                    rank = (1 + np.count_nonzero(scores[refs] >= scores[j])) / (1 + nref)
                    enough = bool(evaluable[j] and np.isfinite(margin) and nref >= 9)
                    meaningful = scores[j] > 0 if method == "repeat" else scores[j] >= margin and scores[j] > 0
                    flag = enough and meaningful and rank <= ALPHA
                    reason = "flagged" if flag else "measured, inconclusive"
                    if not evaluable[j]:
                        reason = ("outside processed pool" if pd.isna(n_test[j]) else
                                  "insufficient Pre and/or Test vigor")
                    elif not np.isfinite(margin):
                        reason = "no matched blinded Pre scale"
                    elif nref < 9:
                        reason = "insufficient control resolution"
                    row.update({method + "_assessable": enough, method + "_flag": bool(flag),
                                method + "_tail": rank if evaluable[j] and np.isfinite(margin) and nref else np.nan,
                                method + "_reason": reason})
                out.append(row)
    return subset.drop(columns="pre_mad").merge(pd.DataFrame(out), on="fish", validate="one_to_one")


def edge_checks():
    cases = {"isolated": [1., 0, 0, 0, 0], "two_strong": [1., 1., 0, 0, 0],
             "moderate_repeated": [.4, .4, .4, .4, 0], "two_observed": [1., 1., np.nan, np.nan, np.nan]}
    results = {}
    for name, shifts in cases.items():
        a = np.array(shifts, dtype=float)
        eligible = np.isfinite(a).sum() >= 3
        score = repeat_scores(a[None, :], .25)[0] if eligible else None
        results[name] = dict(eligible=bool(eligible), repeat_score=score,
                             median=float(np.nanmedian(a)) if eligible else None)
    assert results["isolated"]["repeat_score"] == 0
    assert results["two_strong"]["repeat_score"] == 2 and results["two_strong"]["median"] == 0
    assert results["moderate_repeated"]["repeat_score"] == 1.6
    assert not results["two_observed"]["eligible"]
    return results


def validate(t, later_altered, primary, source):
    pd.testing.assert_frame_equal(t, later_altered)
    stops = t.stopped.eq(True)
    assert t.loc[stops, "vigor"].isna().all()
    day_map = source.set_index("fish").day.to_dict()
    for row in primary.itertuples():
        refs = set(filter(None, row.reference_ids.split("|")))
        scale_ids = set(filter(None, row.margin_source_ids.split("|")))
        assert all(day_map[i] != row.day for i in refs | scale_ids)
    return dict(synthetic=edge_checks(), real_stop_trials=int(stops.sum()),
                stops_have_undefined_vigor=True, later_test_perturbation_identical=True,
                entire_focal_day_absent_from_reference_and_margin=True)


def produce(data, output):
    shard = data / SHARD
    replay = data / (SHARD + "-replay.json")
    if pilot.digest(replay) != REPLAY_SHA:
        raise ValueError("Unexpected Delay replay")
    roster, raw = pilot.read_inputs(shard)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        timing = {ms: trials_at_margin(raw, ms) for ms in (100, 0)}
        pre = blinded_pre(timing[100])
        pre.drop(columns="fish").sort_values("blind_id").to_csv(stage / "test-blinded-pre.csv", index=False)
        qs = pre.pre_mad.dropna().quantile([0, .25, .5, .75, 1]).to_dict()
        (stage / "test-margin-rule.json").write_text(json.dumps(dict(rule=RULE, blinded_pre_mad_quantiles=qs), indent=2))
        scale = pre.set_index("fish").pre_mad
        primary_profiles = build_profiles(roster, timing[100], 10)
        primary = classify(primary_profiles, scale)
        primary.to_csv(stage / "test-fish.csv", index=False)
        pd.concat(timing.values()).to_csv(stage / "test-trials.csv", index=False)
        # A perturbation to every post-Test-5 contrast must leave actual classification inputs invariant.
        altered = raw.copy()
        altered.loc[altered.trial > 69, "log_difference_100ms"] = 1e6
        checks = validate(timing[100], trials_at_margin(altered, 100), primary, primary_profiles)
        (stage / "test-validation.json").write_text(json.dumps(checks, indent=2))
        pieces = []
        fields = ["fish", "condition", *KEYS, "n_test", "n_pre", "n_reference", "median_shift",
                  "median_delete_one_low", "median_delete_one_high", "margin_log", "repeat_score",
                  "repeat_tail", "median_tail", "repeat_assessable", "repeat_flag", "median_flag",
                  "repeat_reason", "median_reason"]
        for ms in (100, 0):
            for first_pre in (10, 5):
                profiles = build_profiles(roster, timing[ms], first_pre)
                for kind in ("pre_mad", "20pct"):
                    for holdout, match_n in (("day", False), ("fish", False), ("day", True)):
                        scored = classify(profiles, scale, holdout=holdout, margin_kind=kind, match_test_count=match_n)
                        pieces.append(scored[fields].assign(margin_ms=ms, first_pre=first_pre,
                                                            threshold=kind, holdout=holdout,
                                                            match_test_count=match_n))
        pd.concat(pieces).to_csv(stage / "test-sensitivity.csv", index=False)
        deletions = []
        for day in sorted(primary_profiles.loc[primary_profiles.n_test.notna(), "day"].unique()):
            sub = classify(primary_profiles, scale, excluded_day=day)
            deletions.append(sub[["fish", "repeat_flag", "repeat_assessable", "median_flag",
                                  "median_assessable", "margin_log", "n_reference"]].assign(excluded_day=day))
        pd.concat(deletions).to_csv(stage / "test-day-deletions.csv", index=False)
        # Store the exact source bytes in the bundle, including the separately maintained shard reader.
        shutil.copyfile(__file__, stage / "test-producer.py")
        shutil.copyfile(pilot.__file__, stage / "test-pilot-reader.py")
        root = Path(__file__).resolve().parents[3]
        input_paths = [replay, shard / "input-provenance.json", shard / "inventory.csv", shard / "trials.parquet",
                       root / "src/classical_conditioning/analysis/cs_us_windows.py", root / "uv.lock"]
        record = dict(status="retrospective exploratory", command=sys.argv, python=sys.version, rule=RULE,
                      head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      files={p.name: pilot.digest(p) for p in sorted(stage.iterdir())},
                      inputs={str(p.resolve()): pilot.digest(p) for p in input_paths})
        (stage / "test-manifest.json").write_text(json.dumps(record, indent=2))
        # Windows rename is no-replace. Publish the scoped manifest last.
        members = sorted(stage.iterdir(), key=lambda p: p.name == "test-manifest.json")
        if any((output / p.name).exists() for p in members):
            raise FileExistsError("Test component already published or partial at " + str(output))
        for p in members:
            p.rename(output / p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    produce(args.data, args.output)
