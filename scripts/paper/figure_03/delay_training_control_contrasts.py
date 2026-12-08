"""Export training changes relative to the focal fold's matched control reference."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import delay_training_comparison as training


def fixed_contrast(fits, method, controls):
    """Solve the same focal GLS normal equations, including supported Pre-only contributions."""
    parts = fits.parts[method]
    included = tuple(fish for fish in controls if fish in parts)
    if len(included) >= 3:
        information = sum(parts[i][0] for i in included)
        if np.linalg.matrix_rank(information) == len(information):
            rhs = sum(parts[i][1] for i in included)
            beta = np.linalg.solve(information, rhs)
            _, contrast = training.designs(method)
            return (contrast @ beta).ravel(), included
    return np.full(len(training.STARTS), np.nan), ()


def rows_for_fold(fits, inv, fish, method, holdout, controls):
    outer = training.ref_ids(inv, fish, controls, holdout)
    own = fits.curve(method, fish, outer).ravel()
    nested = [fits.curve(method, i, training.ref_ids(inv, i, outer, holdout)).ravel() for i in outer]
    reference = np.asarray(nested).reshape(len(outer),len(training.STARTS))
    if method == "block":
        fixed, fit_ids = np.full(len(training.STARTS),np.nan), ()
    else:
        fixed, fit_ids = fixed_contrast(fits, method, outer)
        for j in np.flatnonzero(np.isfinite(own)):
            # The focal empirical BLUP decomposes into the fitted control contrast
            # and the individual posterior random-effect contrast, before export.
            ids = tuple(i for i in outer if i in fits.parts[method])
            beta = fits.beta[method,ids]
            np.testing.assert_allclose((training.designs(method)[1] @ beta)[j,0],fixed[j])
    for j,start in enumerate(training.STARTS):
        finite = np.isfinite(reference[:,j])
        supported_ids = [i for i,yes in zip(outer, finite) if yes]
        values = reference[finite,j]
        quantiles = np.quantile(values,[.25,.5,.75]) if len(values) else [np.nan]*3
        typical = quantiles[1]
        comparator = typical if method == "block" else fixed[j]
        yield dict(fish=fish, series=inv.at[fish,"series"], condition=inv.at[fish,"condition"],
                   day=inv.at[fish,"day"], stratum=inv.at[fish,"stratum"], method=method,
                   holdout=holdout, start_cs=start,end_cs=start+4,
                   n_pre=fits.n_pre[fish], n_block=fits.counts[fish][j],
                   own_change=own[j], reference_change=comparator,
                   own_minus_reference=own[j]-comparator, reference_type=(
                       "matched control block median" if method=="block" else "outer-fold GLS fixed contrast"),
                   outer_controls_n=len(outer), outer_control_ids="|".join(outer),
                   gls_fit_n=len(fit_ids) if method!="block" else np.nan,
                   gls_fit_ids="|".join(fit_ids), calibration_block_n=len(values),
                   calibration_block_ids="|".join(supported_ids),
                   calibration_block_q25=quantiles[0], calibration_block_median=typical,
                   calibration_block_q75=quantiles[2],own_minus_calibration_median=own[j]-typical,
                   local_control_support=("observed control blocks" if len(values) else "no supported control block"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    out = args.output
    parent = out/"training-manifest.json"
    source = json.loads(parent.read_text())
    if source["files"]["training-producer.py"] != training.digest(Path(training.__file__)):
        raise ValueError("Current training producer differs from the published v2 source")
    saved = out/"training-estimates.csv"
    if training.digest(saved) != source["files"][saved.name]:
        raise ValueError("Training estimate table differs from v2 manifest")
    inv, trials, inputs = training.load_trials(args.data)
    if inputs != source["input_sha256"]:
        raise ValueError("Input digest mismatch")
    matrix = trials.pivot(index="fish",columns="trial",values="value")
    fits = training.TrainingFits({i:r.to_numpy()[:,None] for i,r in matrix.iterrows()}, training.METHODS)
    rows = []
    for _, stratum in inv.groupby("stratum",sort=False):
        members = [i for i in stratum.index if i in fits.values]
        controls = [i for i in members if inv.at[i,"condition"]=="Control"]
        for fish in members:
            for method in training.METHODS:
                for holdout in ("fish", "day"):
                    rows.extend(rows_for_fold(fits,inv,fish,method,holdout,controls))
    results = pd.DataFrame(rows)
    keys = ["fish","method","holdout","start_cs"]
    merged = results.merge(pd.read_csv(saved),on=keys,validate="one_to_one",how="outer",indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Different fish/block roster from the published training estimates")
    np.testing.assert_allclose(merged.own_change,merged.effect,rtol=0,atol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(merged.n_block,merged.n)
    difference = np.nanmax(abs(merged.own_change-merged.effect))
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        results.to_csv(stage/"training-control-contrasts.csv",index=False)
        shutil.copyfile(__file__,stage/"training-control-contrasts-producer.py")
        manifest = dict(status="Descriptive supplement to the exploratory training comparison",
                        command=sys.argv,parent_manifest_sha256=training.digest(parent),
                        training_estimates_sha256=training.digest(saved),source_inputs=inputs,
                        own_change="Own late Pre cue-minus-baseline median ln positive speed minus training response, in ln units. Raw method uses block medians; mixed models give fixed-plus-random estimates.",
                        reference="For blocks, median supported matched control change in this block. For mixed models, exact fixed-effect contrast from the focal outer control GLS fit. The latter can borrow support across blocks; calibration_block_n and local_control_support report local evidence.",
                        calibration="Same-block distribution of eligible matched controls; for models each control additionally excludes itself or its day from fitting, with the focal fold already excluded. Quantiles describe variation among control estimates. A positive own_minus_reference is more suppression than the chosen control reference. These signed effects are distinct from the original entire-training-search tail.",
                        verified_rows=len(merged),finite_own_estimates=int(merged.effect.notna().sum()),
                        max_abs_difference_from_existing_estimates=float(difference),
                        files={p.name:training.digest(p) for p in sorted(stage.iterdir())})
        marker = stage/"training-control-contrasts-manifest.json"
        marker.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        members = [p for p in stage.iterdir() if p!=marker]+[marker]
        for p in members:
            dest=out/p.name
            if dest.exists() and training.digest(dest)!=training.digest(p):
                raise FileExistsError(dest)
        for p in members:
            if not (out/p.name).exists():
                os.rename(p,out/p.name)
    print(json.dumps({k:manifest[k] for k in ("verified_rows","finite_own_estimates",
                                               "max_abs_difference_from_existing_estimates")}))


if __name__ == "__main__":
    main()
