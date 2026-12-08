"""Exploratory Delay early-Test expression rule. Run as a module with --help."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.paper.figure_03.build_delay_scores import binding, canonical_inputs
from scripts.paper.figure_03.delay_score_inputs import MANIFEST_SHA


def observed_median(values):
    observed = values.dropna()
    return observed.median() if len(observed) else np.nan


def assess(trials, inventory, margin, tail):
    """Assess scheduled Test 1–5. Positive differences indicate suppression."""
    data = trials.loc[trials.trial.between(5, 69)].copy()
    data["baseline_pp"] = 100 * data.baseline_moving_nodes_100ms.div(
        data.baseline_valid_nodes_100ms.replace(0, np.nan))
    # The event ledger uses a 700 Hz grid and 100 ms margins at the cue and endpoint.
    exposure = ((data.baseline_valid_nodes_100ms >= .8 * 14.9 * 700)
                & (data.response_valid_nodes_100ms >= .8 * (data.endpoint_relative_ms - 200) * .7))
    data["exposure_ok"] = exposure
    data["opportunity_ok"] = data.baseline_pp.ge(margin)
    data["movement_eligible"] = exposure & data.opportunity_ok & ~data.shock_overlap_100ms
    data["cue_drop_pp"] = -data.movement.where(data.movement_eligible)
    data["vigor_drop_log"] = -data.primary_outcome.where(exposure)
    records = []
    for (condition, fish), rows in data.groupby(["condition", "fish"]):
        pre = rows.loc[rows.trial.between(5, 14)]
        train = rows.loc[rows.trial.between(40, 64)]
        test = rows.loc[rows.trial.between(65, 69)].sort_values("trial")
        for block, expected in ((pre, range(5, 15)), (train, range(40, 65)), (test, range(65, 70))):
            if sorted(block.trial) != list(expected):
                raise ValueError(f"{fish}: incomplete or duplicate scheduled trials")
        baseline = observed_median(pre.cue_drop_pp)
        # A qualifying cue has both an absolute drop and excess over the fish's Pre drop.
        strength = test.cue_drop_pp - max(0., baseline)
        usable = strength.dropna().nlargest(3)
        score = usable.iloc[2] if len(usable) == 3 and pre.cue_drop_pp.count() >= 5 else np.nan
        record = dict(fish=fish, condition=condition, n_pre=pre.cue_drop_pp.count(),
                      n_train=train.cue_drop_pp.count(), n_test=test.cue_drop_pp.count(),
                      pre_drop_pp=baseline, train_excess_pp=observed_median(train.cue_drop_pp) - baseline,
                      test_score_pp=score)
        for phase, block in (("pre", pre), ("train", train), ("test", test)):
            record[f"{phase}_vigor_n"] = block.vigor_drop_log.count()
            record[f"{phase}_vigor_drop_log"] = observed_median(block.vigor_drop_log)
        for ordinal, value in enumerate(strength, 1):
            record[f"test_{ordinal}_strength_pp"] = value if pd.notna(baseline) else np.nan
        records.append(record)
    fish = pd.DataFrame(records).merge(inventory[["fish", "condition", "source_experiment", "resolved_dose"]],
                                       on=["fish", "condition"], how="left", validate="one_to_one")
    if fish.source_experiment.isna().any() or not fish.fish.str.fullmatch(r"\d{8}_\d+").all():
        raise ValueError("Missing experimental series or recording day")
    fish["day"] = fish.fish.str[:8]
    fish["decision"] = "insufficient trials"
    for i, row in fish.iterrows():
        matched_dose = fish.resolved_dose.fillna("unspecified").eq(
            row.resolved_dose if pd.notna(row.resolved_dose) else "unspecified")
        ref = fish.loc[fish.condition.eq("Control") & fish.source_experiment.eq(row.source_experiment)
                       & matched_dose & fish.day.ne(row.day), "test_score_pp"].dropna()
        fish.loc[i, "control_reference_n"] = len(ref)
        if pd.isna(row.test_score_pp):
            continue
        if 1 / (len(ref) + 1) > tail:
            fish.loc[i, "decision"] = "insufficient control resolution"
            continue
        rank = (1 + ref.ge(row.test_score_pp).sum()) / (1 + len(ref))
        fish.loc[i, "control_tail_fraction"] = rank
        fish.loc[i, "decision"] = ("flagged" if rank <= tail and row.test_score_pp >= margin
                                    else "below rule")
    return fish, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("output", type=Path, help="Fresh output directory in the analysis data project")
    parser.add_argument("--margin-pp", type=float, default=5)
    parser.add_argument("--tail", type=float, default=.10)
    args = parser.parse_args()
    if not (0 < args.margin_pp <= 100 and 0 < args.tail < 1):
        parser.error("Expected a positive percentage-point margin and a tail fraction in (0, 1)")
    if args.output.exists():
        raise FileExistsError(args.output)
    _, trials, _, inventory, meta = canonical_inputs(args.shard.resolve(), args.canonical.resolve())
    if meta["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Unexpected Delay pool generation")
    fish, trial_rows = assess(trials, inventory, args.margin_pp, args.tail)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp) / args.output.name
        bundle.mkdir()
        fish.to_csv(bundle / "fish.csv", index=False)
        inventory.to_csv(bundle / "inventory.csv", index=False)
        trial_rows.to_parquet(bundle / "trials.parquet", index=False)
        counts = fish.groupby(["source_experiment", "condition", "decision"]).size().rename("fish")
        counts.to_csv(bundle / "counts.csv")
        shutil.copyfile(__file__, bundle / "early_test.py")
        manifest = dict(status="exploratory Delay movement-only candidate", command=sys.argv,
                        margin_pp=args.margin_pp, tail=args.tail, pool_sha256=MANIFEST_SHA,
                        inputs={k: meta[k] for k in ("canonical_manifest", "canonical_trial_ledger",
                                "delay_shard_manifest", "delay_exact_replay")},
                        files={p.name: binding(p)["sha256"] for p in bundle.iterdir()})
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        bundle.rename(args.output)
    print(f"Published {len(fish)} fish to {args.output}")


if __name__ == "__main__":
    main()
