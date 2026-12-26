"""Build the event-window revision of the December Delay Figure 3.

Run from the analysis checkout with python -m scripts.paper.figure_03.build_delay_scores
and a fresh external output path.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import pandas as pd

from scripts.paper.shared.frozen_style import write_preview
from classical_conditioning.figures.baseline_robust import NORMAL_MAD, RECIPE, normalize_baseline_rows
from scripts.paper.figure_03 import delay_score_inputs, render_delay_scores


ROOT = Path(__file__).resolve().parents[3]


def binding(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def contrast(trials, outcome, early, late):
    def epoch(bounds):
        selected = trials.trial.between(*bounds)
        return trials.loc[selected].groupby("fish")[outcome].median()
    return epoch(early) - epoch(late)


def sensitivity(fish, trials):
    result = fish.set_index("fish").copy()
    for label, early, late in (("first_half", (5, 9), (40, 51)),
                               ("second_half", (10, 14), (52, 64))):
        result[label] = contrast(trials, "primary_outcome", early, late)
    return result.reset_index()


def margin_summaries(trials):
    rows = []
    for (condition, epoch), group in trials.groupby(["condition", "epoch"], observed=True):
        for outcome in ("arithmetic_ratio", "log_difference", "movement_difference"):
            for screen in ("", "_screened"):
                primary = group[f"{outcome}{screen}_100ms"]
                zero = group[f"{outcome}{screen}_0ms"]
                common = primary.notna() & zero.notna()
                crossed_one = ((primary[common] - 1) * (zero[common] - 1) < 0).sum()
                rows.append(dict(
                    condition=condition, epoch=epoch, outcome=outcome, shock_screened=bool(screen),
                    scheduled=len(group), n_100ms=primary.count(), n_0ms=zero.count(), n_common=common.sum(),
                    common_median_100ms=primary[common].median(), common_median_0ms=zero[common].median(),
                    common_median_paired_difference=(primary[common] - zero[common]).median(),
                    ratio_crossed_one_on_common=crossed_one if outcome == "arithmetic_ratio" else None,
                    unrelated_shock_100ms=group.shock_overlap_100ms.sum(),
                    unrelated_shock_0ms=group.shock_overlap_0ms.sum(),
                ))
    return pd.DataFrame(rows)


def verify_fish_scores(fish, trials):
    """Reconstruct the plotted and companion fish summaries by acquisition and trial ordinal."""
    for (condition, recording), rows in trials.groupby(["condition", "fish"]):
        stored = fish.loc[fish.condition.eq(condition) & fish.fish.eq(recording)].iloc[0]
        for column, prefix in (("primary_outcome", ""), ("movement", "movement_"),
                               ("arithmetic_ratio_screened_100ms", "ratio_")):
            pre = rows.loc[rows.trial.between(5, 14), column].dropna().to_numpy()
            late = rows.loc[rows.trial.between(40, 64), column].dropna().to_numpy()
            if (len(pre), len(late)) != (stored[prefix + "n_pre"], stored[prefix + "n_late"]):
                raise ValueError(f"{recording}: incorrect defined trial count for {column}")
            estimate = np.median(pre) - np.median(late) if len(pre) and len(late) else np.nan
            np.testing.assert_allclose(estimate, stored[prefix + "score"], atol=1e-12, rtol=0, equal_nan=True)


def heatmap_bins(bins):
    """Apply the standing individual fish/trial normalization to the saved one-second bins."""
    matrix = bins.pivot(index=["fish", "trial"], columns="bin_start_s", values="bin_log_vigor")
    times = matrix.columns.to_numpy()
    normalized, counts, centers, scales = normalize_baseline_rows(matrix.to_numpy(), times)
    defined = np.isfinite(scales) & (scales > 0)
    baseline = normalized[defined][:, (times >= -15) & (times < 0)]
    np.testing.assert_allclose(np.nanmedian(baseline, axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(np.nanmedian(np.abs(baseline), axis=1) / NORMAL_MAD, 1, atol=1e-11)
    diagnostic = pd.DataFrame({"heatmap_baseline_bins": counts, "heatmap_baseline_center": centers,
                               "heatmap_baseline_scale": scales}, index=matrix.index)
    scores = (pd.DataFrame(normalized, index=matrix.index, columns=matrix.columns)
              .stack(future_stack=True).rename("robust_z"))
    return bins.join(scores, on=["fish", "trial", "bin_start_s"], validate="one_to_one").join(
        diagnostic, on=["fish", "trial"], validate="many_to_one")


def group_summaries(scores):
    tables = []
    for keys in (["condition"], ["condition", "source_series"]):
        for key, group in scores.groupby(keys):
            entry = dict(zip(keys, key))
            entry["fish"] = len(group)
            for field in ("score", "movement_score", "old_nominal_score", "log_zero_margin_score",
                          "movement_zero_margin_score", "ratio_score", "ratio_zero_margin_score"):
                entry[field + "_n"] = group[field].count()
                entry[field + "_median"] = group[field].median()
            halves = group[["first_half", "second_half"]].dropna()
            entry["both_halves_n"] = len(halves)
            entry["half_rank_correlation"] = halves.corr(method="spearman").iloc[0, 1]
            tables.append(entry)
    return pd.DataFrame(tables)


def reading_notes(summaries):
    overall = summaries.loc[summaries.source_series.isna()].set_index("condition")
    paired, control = overall.loc["Delay"], overall.loc["Control"]
    small_reference = int(summaries.loc[summaries.source_series.notna() &
                                        summaries.condition.eq("Control"), "score_n"].min())
    table = summaries[["condition", "source_series", "fish", "score_n", "score_median",
                       "movement_score_median", "both_halves_n", "half_rank_correlation"]].copy()
    table.source_series = table.source_series.fillna("Both series")
    table.columns = ["Group", "Recording series", "QC fish", "Vigor score defined",
                     "Median vigor change (ln)", "Median movement change (pp)",
                     "Both halves defined", "Rank correlation"]
    return (
        "<section><h2>How much does one score tell us?</h2>"
        f"<p>The median paired-fish score is {paired.score_median:+.3f} log units and the median "
        f"control score is {control.score_median:+.3f}. Read across the dots in panel a to see how "
        "much fish from the two protocols overlap. A fish above zero has stronger observed cue-period "
        "suppression during late training. Unpaired controls can show the same direction of change.</p>"
        "<p>The movement measure includes valid silence. It distinguishes a fish that seldom moved "
        "from a fish whose measured bouts weakened. Because the two outcomes have different denominators, "
        "each gets its own coverage count and neither is used to fill the other.</p>"
        + table.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}") +
        "<h2>When would a learner flag be defensible?</h2>"
        "<p>Use the continuous estimate in Figure 3. A zero cut, a median split, a cluster assignment "
        "or four historical classifiers agreeing would all give fish names without a known false-positive "
        "rate. Partial pooling can stabilize estimates, but sparse fish can also inherit their condition "
        "mean. The earlier 57-fish simulations establish performance under their generating scenarios. "
        "The event-timed outcome, shock exclusions and two recording series need fresh calibration.</p>"
        f"<p>The smaller series has {small_reference} controls with a defined score. Even a paired fish "
        "exceeding all of them has a smallest attainable one-sided rank-based reference probability of "
        f"1/{small_reference + 1} ({1/(small_reference + 1):.1%}), assuming exchangeability. A nominal "
        "5% tail rule cannot resolve an individual in that series. Fitting a smoother reference tail would "
        "make the result depend more strongly on model assumptions.</p>"
        "<p>Before any flag, specify the smallest biologically meaningful excess over comparable controls "
        "and the acceptable false-positive rate. Keep fish from the same recording day together when "
        "training and evaluating a reference. Check calibration separately across series, using separate "
        "fish and disjoint baseline and response trials for evaluation. Simulate serial dependence and "
        "outcome-dependent silence. Report individual interval coverage, control false-positive rates "
        "with uncertainty, and how often the procedure abstains.</p>"
        "<p>A lower uncertainty bound beyond the chosen margin could support an operational flag for "
        "expressed suppression. An interval wholly inside a prespecified equivalence band could support "
        "a small effect on this assay. Wide intervals remain inconclusive, and missing epochs remain "
        "unscorable. Neither low activity nor a failure to meet a threshold establishes absence of learning.</p></section>"
    )


def legend_text(trials, definition):
    late = trials[trials.trial.between(40, 64)]
    masked = late.groupby("condition").shock_overlap_100ms.sum()
    zero_mask = late.groupby("condition").shock_overlap_0ms.sum()
    return f"""Figure 3. Individual expression during Delay conditioning. Event-window revision of the 5 December 2026 exploratory draft.

The reprocessing inventory contains 48 paired Delay and 46 unpaired control acquisitions. Observational QC yielded 44 paired and 37 controls. Whole-fish inclusion awaits author adjudication. The 2022 basic Delay series contributed 30 paired and 25 control fish. The 2024 MK-801 series contributed 14 paired and 12 controls, all at dose zero.

a. Each dot is one fish. {definition} An empty positive-bout window leaves the trial outcome undefined. For each fish, the score is its median trial outcome in Pre (CS 5–14) minus its median in late Train (CS 40–64). A positive score means the response became more suppressive relative to its own baseline. Zero marks no observed change. Vertical black bars mark group medians. Counts are fish with a defined score over observationally eligible fish.

b. The companion score uses the same epochs and sign. Each trial contributes the response minus baseline percentage of detector-valid time spent moving. Valid silence contributes zero moving time. Windows without detector-valid exposure remain undefined. Each fish requires at least one usable trial per epoch for each score. This is a mathematical minimum, and precision varies with coverage.

An unrelated logged US overlapping either window was flagged and excluded from both displayed scores. In late training, this affected {int(masked['Delay'])}/1,100 paired-fish trials and {int(masked['Control'])}/925 control trials at 100 ms, and {int(zero_mask['Delay'])}/1,100 and {int(zero_mask['Control'])}/925 at 0 ms. The zero-margin companion uses [−15, 0) s and [0, E) s. The separate dimensionless arithmetic ratio divides the response mean by the baseline mean over finite in-bout vigor samples, including zero speed. Empty windows or a nonpositive baseline mean leave the ratio undefined. The trial and sensitivity tables report both margins and their comparison on trials defined under both.

c–e. Delay examples are the distinct observed scores closest to the 25th, 50th and 75th percentiles, with ties resolved by acquisition ID. Heatmaps show every scheduled trial from CS 5–94. Each trial's one-second log-vigor bins are centred on the median of its finite [−15, 0) s baseline bins and divided by their median absolute deviation / 0.6744897501960817. Colour saturates at ±2 dimensionless robust z units. Green marks nominal CS onset and offset. Black cells indicate missing bins or unusable baseline spread. Trial plots show the same shock-screened contrast used in panel a. Shading and black horizontal bars identify the scoring epochs and their medians. Test trials (CS 65–94) describe later behavior. They do not enter either acquisition score.

The two panels describe intensity while moving and the time spent moving separately. Each fish experienced only its assigned protocol. An individual score measures observed expression and has no calibrated learner probability or validated categorical cutoff."""


def canonical_inputs(shard, canonical):
    """Read the exact Figure 3 roster from the union trial ledger and verify its lineage."""
    shard_manifest = shard / "input-provenance.json"
    shard_binding = binding(shard_manifest)
    meta = json.loads(shard_manifest.read_bytes())
    verification_path = shard.with_name(shard.name + "-replay.json")
    verification = json.loads(verification_path.read_bytes())
    if verification["verified_shard_sha256"] != shard_binding["sha256"]:
        raise ValueError("The exact replay check describes a different Delay shard")
    for path, digest in meta["shard_sha256"].items():
        if binding(shard / path)["sha256"] != digest:
            raise ValueError(f"Figure 3 shard identity changed: {path}")
    manifest_path = canonical / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if not any(Path(path).resolve() == shard_manifest and digest == shard_binding["sha256"]
               for path, digest in manifest["inputs"].items()):
        raise ValueError("Canonical ledger provenance does not bind this Delay shard")
    table_path = canonical / "window-outcomes.parquet"
    if binding(table_path)["sha256"] != manifest["files"][table_path.name]:
        raise ValueError("Canonical trial data digest differs")
    trials = pd.read_parquet(shard / "trials.parquet").set_index(["fish", "trial"], verify_integrity=True)
    if len(trials) != verification["trials_identical"]:
        raise ValueError("The exact replay check does not cover the Figure 3 trials")
    ledger = pd.read_parquet(table_path)
    ledger = ledger.loc[ledger.figure3 & ledger.assay.eq("Delay")]
    fields = {
        "baseline_log_median": "baseline_vigor_log_median",
        "response_log_median": "response_vigor_log_median",
        "baseline_arithmetic_mean": "baseline_vigor_mean",
        "response_arithmetic_mean": "response_vigor_mean",
        "baseline_finite_vigor_samples": "baseline_finite_vigor_nodes",
        "response_finite_vigor_samples": "response_finite_vigor_nodes",
        "baseline_positive_samples": "baseline_positive_vigor_nodes",
        "response_positive_samples": "response_positive_vigor_nodes",
        "baseline_detector_valid_samples": "baseline_valid_nodes",
        "response_detector_valid_samples": "response_valid_nodes",
        "baseline_moving_samples": "baseline_moving_nodes",
        "response_moving_samples": "response_moving_nodes",
        "response_minus_baseline_log_median": "log_difference",
        "arithmetic_ratio": "arithmetic_ratio",
    }
    if set(ledger.margin_ms) != {0, 100}:
        raise ValueError("Canonical ledger must contain both margins")
    for margin, selected in ledger.groupby("margin_ms"):
        selected = selected.set_index(["fish_id", "acquisition_cs"], verify_integrity=True)
        if set(selected.index) != set(trials.index):
            raise ValueError(f"Canonical {margin} ms roster differs from the verified Delay shard")
        selected = selected.reindex(trials.index)
        if selected.group.str.lower().tolist() != trials.condition.str.lower().tolist():
            raise ValueError("Canonical and saved Figure 3 conditions differ")
        for col, target in [("cue_ms", "cue_ms"), ("paired_us", "paired_us_ordinal"),
                            ("endpoint_ms_from_cue", "endpoint_relative_ms")]:
            np.testing.assert_allclose(selected[col].to_numpy(dtype=float), trials[target].to_numpy(dtype=float),
                                       atol=0, rtol=0, equal_nan=True, err_msg=col)
        for field, name in fields.items():
            target = f"{name}_{margin}ms"
            np.testing.assert_allclose(selected[field].to_numpy(dtype=float), trials[target].to_numpy(dtype=float),
                                       atol=1e-12, rtol=0, equal_nan=True, err_msg=field)
            trials[target] = selected[field].to_numpy()
        shocks = []
        for part in ("baseline", "response"):
            ids = selected[f"{part}_unrelated_us_ids"].fillna("").map(
                lambda value: [int(item) for item in value.split(",") if item])
            target = f"{part}_unrelated_us_ordinals_{margin}ms"
            if ids.tolist() != trials[target].map(list).tolist():
                raise ValueError(f"Canonical unrelated-US identifiers differ for {part} {margin} ms")
            trials[target] = ids
            shocks.append(ids.map(bool))
        overlap = shocks[0] | shocks[1]
        trials[f"shock_overlap_{margin}ms"] = overlap
        valid_base = selected.baseline_detector_valid_samples
        valid_response = selected.response_detector_valid_samples
        movement = 100 * (selected.response_moving_samples / valid_response.where(valid_response.gt(0))
                          - selected.baseline_moving_samples / valid_base.where(valid_base.gt(0)))
        np.testing.assert_allclose(movement.to_numpy(dtype=float), trials[f"movement_difference_{margin}ms"],
                                   atol=1e-12, rtol=0, equal_nan=True)
        trials[f"movement_difference_{margin}ms"] = movement
        for outcome in ("arithmetic_ratio", "log_difference", "movement_difference"):
            trials[f"{outcome}_screened_{margin}ms"] = trials[f"{outcome}_{margin}ms"].mask(overlap)
    trials["primary_outcome"] = trials.log_difference_screened_100ms
    trials["movement"] = trials.movement_difference_screened_100ms
    trials = trials.reset_index()
    bins = pd.read_parquet(shard / "bins.parquet")
    inventory = pd.read_csv(shard / "inventory.csv")
    meta["canonical_manifest"] = binding(manifest_path)
    meta["canonical_trial_ledger"] = binding(table_path)
    meta["delay_shard_manifest"] = shard_binding
    meta["delay_exact_replay"] = binding(verification_path)
    return delay_score_inputs.fish_scores(trials), trials, bins, inventory, meta


def build(output, shard, canonical):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".delay-event-windows-", dir=output.parent) as staged:
        work = Path(staged)
        bundle = work / output.name
        build_bundle(bundle, work, shard, canonical)
        if output.exists():
            raise FileExistsError(output)
        bundle.rename(output)


def build_bundle(output, work, shard, canonical):
    fish, trials, bins, inventory, meta = canonical_inputs(shard, canonical)
    verify_fish_scores(fish, trials)
    bins = heatmap_bins(bins)
    fish = fish.copy()
    fish["score_status"] = "estimable"
    fish.loc[fish.n_pre.eq(0), "score_status"] = "undefined in Pre"
    fish.loc[fish.n_late.eq(0), "score_status"] = "undefined in late Train"
    fish.loc[fish.n_pre.eq(0) & fish.n_late.eq(0), "score_status"] = "undefined in both epochs"
    status = fish.set_index("fish").score_status
    inventory["figure3_score_status"] = inventory.fish.map(status).fillna("outside observational QC pool")
    fish.to_csv(work / "fish.csv", index=False)
    trials.to_parquet(work / "trials.parquet", index=False)
    bins.to_parquet(work / "bins.parquet", index=False)
    inventory.to_csv(work / "inventory.csv", index=False)
    scores = sensitivity(fish, trials)
    series = inventory.set_index("fish").source_experiment
    scores["source_series"] = scores.fish.map(series)
    for _, group in scores.groupby("source_series"):
        controls = group[group.condition.eq("Control")].set_index("fish").score.dropna()
        for i, row in group.iterrows():
            reference = controls.drop(row.fish, errors="ignore")
            scores.loc[i, "control_reference_n"] = len(reference)
            scores.loc[i, "series_control_median"] = reference.median()
    scores["excess_over_series_control"] = scores.score - scores.series_control_median
    scores.to_csv(work / "sensitivity.csv", index=False)
    summaries = group_summaries(scores)
    summaries.to_csv(work / "group-summaries.csv", index=False)
    margin_summaries(trials).to_csv(work / "margin-summaries.csv", index=False)
    examples = render_delay_scores.render(fish, trials, bins, work)
    meta["illustrative_fish"] = examples
    meta["heatmap"] = {
        "recipe": RECIPE, "baseline_s": [-15, 0], "colour_limits": [-2, 2],
        "scale": "dimensionless robust z of fish/trial log-vigor bins",
        "replaces_in_this_candidate": "baseline-centered log-vigor difference with limits ±0.25 ln units",
        "polarity": "positive is stronger vigor than the baseline median in both versions",
    }
    meta["render_execution"] = {
        "command": sys.orig_argv,
        "interpreter": sys.executable,
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "analysis_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "estimand": "Panel a and trial plots use log median difference. Arithmetic ratio is a separate candidate.",
        "verified_fish_scores": len(fish),
    }
    (work / "input-provenance.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    render_sources = [Path(__file__), Path(render_delay_scores.__file__),
                      ROOT / "src/classical_conditioning/figures/baseline_robust.py",
                      ROOT / "scripts/workflows/metrics/cohort_observation_review.py",
                      ROOT / "configs/paper-figures/figure-elements.json"]
    replay_check = json.loads(Path(meta["delay_exact_replay"]["path"]).read_bytes())
    sources = [binding(path) for path in render_sources]
    sources.extend({"path": path, "sha256": digest}
                   for path, digest in replay_check["sources_before_and_after"].items())
    artifacts = ["figure3.png", "atlas.pdf", "fish.csv", "sensitivity.csv", "group-summaries.csv",
                 "trials.parquet", "bins.parquet", "inventory.csv", "input-provenance.json", "margin-summaries.csv"]
    manifest_path = write_preview(
        (work / "figure3.svg").read_bytes(), legend_text(trials, meta["legend_definition"]), output,
        inputs=[binding(meta["manifest_path"]), meta["canonical_manifest"], meta["canonical_trial_ledger"],
                meta["delay_shard_manifest"], meta["delay_exact_replay"]],
        sources=sources, style_reference="3",
        command="python -m scripts.paper.figure_03.build_delay_scores <new-external-path> --delay-shard <shard> --canonical <union-ledger>",
        parameters={"examples": examples, "selection": "descriptive candidate"})
    manifest = json.loads(manifest_path.read_bytes())
    for filename in artifacts:
        shutil.copyfile(work / filename, output / filename)
        manifest["artifacts"].append({"path": filename, "sha256": binding(output / filename)["sha256"]})
    page = output / "preview.html"
    links = ('<p><a href="atlas.pdf">All 81 fish</a> · <a href="inventory.csv">94-recording inventory</a> · '
             '<a href="sensitivity.csv">Fish scores and sensitivity analyses</a> · '
             '<a href="group-summaries.csv">Group and series summaries</a> · '
             '<a href="margin-summaries.csv">Common-defined trial margin comparisons</a> · '
             '<a href="trials.parquet">Trial outcomes and shock flags</a></p>')
    methods = ('<p>The sensitivity table compares log vigor, movement and the separate arithmetic-ratio scores. '
               'It also estimates separate log-vigor scores '
               'from disjoint halves (CS 5–9 and 40–51 versus 10–14 and 52–64). Their within-condition '
               'Spearman correlation describes rank repeatability across different training times. '
               'Margin comparisons in the trial summary use the same trials and compare values where both are available. '
               'The excess-over-control column '
               'subtracts the median defined control score in the same source experiment, leaving the index '
               'fish out when it is a control. This is a descriptive reference without a decision threshold.</p>')
    content = page.read_text(encoding="utf-8").replace("</main>", links + methods + reading_notes(summaries) + "</main>")
    content = content.replace("</style>", "table{border-collapse:collapse;font-size:.88rem}th,td{padding:.35rem;text-align:left;border-bottom:1px solid #ddd}section{overflow:auto}</style>")
    page.write_text(content, encoding="utf-8")
    next(x for x in manifest["artifacts"] if x["path"] == page.name)["sha256"] = binding(page)["sha256"]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(fish)} fish and {len(trials)} trial observations to {output.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delay-shard", required=True, type=Path)
    parser.add_argument("--canonical", required=True, type=Path)
    args = parser.parse_args()
    build(args.output.resolve(), args.delay_shard.resolve(), args.canonical.resolve())
