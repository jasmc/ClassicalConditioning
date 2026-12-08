"""Late-only epoch benchmark and replicated whole-cohort timing validation."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import delay_training_comparison as training


def late_results(inv, raw):
    rows = []
    model = training.TrainingFits(raw, ["epoch_lme"])
    for r in training.evaluate(inv, model, ["epoch_lme"], ["day", "fish"], extra_endpoints=True):
        i = r["fish"]
        effect, p, n = r["curve"][-1,0], r["late_tail"][0], r["late_n"][0]
        assess = np.isfinite(p) and n >= 9
        rows.append(dict(fish=i, condition=inv.at[i,"condition"], series=inv.at[i,"series"],
                         day=inv.at[i,"day"], method="epoch_lme_late_only", holdout=r["holdout"],
                         late_score=effect, reference_n=n, tail=p, training_assessable=assess,
                         training_flag=bool(assess and p <= .10 and effect > 0),
                         n_late=model.counts[i][-1], n_pre=model.n_pre[i]))
    return pd.DataFrame(rows)


def timing_frequencies(inv, raw, replications):
    datasets = []
    for offset in range(0, replications, 128):
        size = min(128, replications-offset)
        for gap in (False, True):
            values, names = training.serial_simulations(raw, inv, size, gap, seed=918273 + offset*23)
            model = training.TrainingFits(values, training.METHODS)
            totals = defaultdict(lambda: defaultdict(lambda: np.zeros(size, dtype=int)))
            for entry in training.evaluate(inv, model, training.METHODS, ["day"], extra_endpoints=True):
                fish = entry["fish"]
                arm = inv.at[fish,"condition"]
                for j, scenario in enumerate(names):
                    ix = slice(j*size, (j+1)*size)
                    result = totals[(entry["method"],inv.at[fish,"series"],arm,scenario)]
                    assess = entry["training_assessable"][ix]
                    flag = entry["training_flag"][ix]
                    locations = entry["supported"][:,ix]
                    first = np.where(flag, training.STARTS[locations.argmax(axis=0)], -1)
                    mid = entry["middle_covered"][ix]
                    attenuation = (flag & (entry["recovery_tail"][ix] <= .10)
                                   & (entry["recovery_n"][ix] >= 9))
                    mid_drop = (flag & mid & (entry["mid_recovery_n"][ix] >= 9)
                                & (entry["mid_recovery_tail"][ix] <= .10))
                    interruption = mid_drop & entry["rebound_evidence"][ix]
                    onset = 55 if scenario == "late_only" else 25
                    result["observed"] += 1
                    for key, indicator in dict(assessable=assess, flagged=flag,
                                               any_supported_attenuation=attenuation,
                                               middle_unobservable=assess & ~mid,
                                               observed_middle_attenuation=mid_drop,
                                               interrupted_pattern=interruption).items():
                        result[key] += indicator
                    if arm == "Delay" and not scenario.startswith("null"):
                        result["first_before_onset"] += flag & (first < onset)
                        result["first_within_one_block"] += flag & (abs(first-onset) <= 5)
            for (method, series, arm, scenario), counts in totals.items():
                frame = pd.DataFrame(counts)
                frame["replicate"] = np.arange(offset,offset+size)
                frame["method"],frame["series"],frame["condition"] = method,series,arm
                frame["scenario"] = scenario.replace("null", "null_drift")
                datasets.append(frame)
        print(f"Simulated {offset + size}/{replications} complete cohort replicates.", flush=True)
    replicates = pd.concat(datasets, ignore_index=True)
    groups = ["series","condition","method","scenario"]
    summaries = []
    for key, data in replicates.groupby(groups):
        base = dict(zip(groups,key))
        for metric in ("flagged","any_supported_attenuation","middle_unobservable",
                       "observed_middle_attenuation","interrupted_pattern",
                       "first_before_onset","first_within_one_block"):
            fractions = (data[metric] / data.assessable.replace(0,np.nan)).dropna()
            if data[metric].isna().all():
                continue
            summaries.append(dict(**base, metric=metric, replicates=len(data),
                                  assessable_fish_per_replicate=data.assessable.mean(),
                                  mean_fraction=fractions.mean(),
                                  mc_se=(fractions.std(ddof=1)/np.sqrt(len(fractions))) if len(fractions)>1 else np.nan))
    return replicates, pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--replications",type=int,default=1024)
    args = parser.parse_args()
    if args.replications < 1:
        parser.error("Provide a positive number of replications")
    inv, trials, inputs = training.load_trials(args.data)
    package_manifest = args.output / "training-manifest.json"
    previous = json.loads(package_manifest.read_text())
    base_source = Path(training.__file__)
    if (previous["files"]["training-producer.py"] != training.digest(base_source)
            or previous["input_sha256"] != inputs):
        raise ValueError("Mismatch with recorded training source or data")
    matrix = trials.pivot(index="fish",columns="trial",values="value")
    raw = {fish:row.to_numpy()[:,None] for fish,row in matrix.iterrows()}
    late = late_results(inv, raw)
    summary = (late.groupby(["series","condition","holdout"]).agg(observed=("fish","size"),
               assessable=("training_assessable","sum"), flags=("training_flag","sum"),
               max_reference_n=("reference_n","max")).reset_index())
    replicate, timing = timing_frequencies(inv, raw, args.replications)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        late.to_csv(stage/"training-late-fish.csv",index=False)
        summary.to_csv(stage/"training-late-summary.csv",index=False)
        replicate.to_parquet(stage/"training-timing-replicates.parquet",index=False)
        timing.to_csv(stage/"training-timing-summary.csv",index=False)
        shutil.copyfile(__file__, stage/"training-timing-producer.py")
        manifest = dict(status="Exploratory extension", command=sys.argv, replicates=args.replications,
                      primary_manifest_sha256=training.digest(package_manifest),
                      seed="918273 + batch offset x 23 + gap indicator; batch size 128",
                      late="Late-only last ten-CS epoch LME estimate; >=3/5 observed in CS60–64. Calibrated against the matched control late-only estimate with nested fish/day removal, >=9 controls and upper rank <=0.10.",
                      timing="Dataset-level independent replications preserve the observational fish schedules, overlapping control-reference fits, common recording-day drift, serial dependence and shared Pre. Metrics count flags over all assessable fish. Monte Carlo SE reflects variation over independent simulated datasets. A 0.25 ln unit alternative and noise amplitudes are illustrative, not effect-size estimates.",
                      recovery="Global attenuation searches all earlier/later disjoint block pairs. Middle evidence compares the largest fall from an earlier supported block (CS15–39) to an observed middle block (CS40–49) against the held-out whole-search maximum decrease. The interrupted pattern additionally requires later supported suppression (CS50–64). Without middle support the gap remains unresolved regardless of a fitted curve. This operational pattern does not establish full remission.",
                      limits="Epoch and spline Gaussian models use fixed covariance ratios and smoothing. The five-basis cubic spline can smooth over brief expression. Timing inference depends on effective local coverage and effects relative to noise. Simulations hold covariance tuning fixed and do not test all forms of missingness.",
                      files={p.name:training.digest(p) for p in sorted(stage.iterdir())})
        marker = stage/"training-timing-manifest.json"
        marker.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        members = [p for p in stage.iterdir() if p != marker]+[marker]
        for p in members:
            dest = args.output/p.name
            if dest.exists() and training.digest(dest) != training.digest(p):
                raise FileExistsError(dest)
        for p in members:
            if not (args.output/p.name).exists():
                os.rename(p,args.output/p.name)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
