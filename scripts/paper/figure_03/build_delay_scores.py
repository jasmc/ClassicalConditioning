"""Build the descriptive 5 December Delay Figure 3 from its pinned observation release.

Run from the analysis checkout with python -m scripts.paper.figure_03.build_delay_scores
and a fresh external output path. The sibling work directory stores intermediate tables.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import pandas as pd

from classical_conditioning.figures.preview import write_preview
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


def sensitivity(fish, trials, bins):
    result = fish.set_index("fish").copy()
    for label, early, late in (("first_half", (5, 9), (40, 51)),
                               ("second_half", (10, 14), (52, 64))):
        result[label] = contrast(trials, "primary_outcome", early, late)
    # Compare like bin-weighted estimators while changing the response end.
    # Subtracting the median of centred baseline bins gives zero when defined.
    for end, mask in ((8, "shock_overlap_8s"), (9, "shock_overlap")):
        selected = bins.bin_start_s.between(0, end - 1)
        per_trial = bins.loc[selected].groupby(["fish", "trial"]).delta_log_vigor.median()
        estimates = trials.join(per_trial.rename("bin_outcome"), on=["fish", "trial"])
        estimates.loc[estimates[mask], "bin_outcome"] = float("nan")
        result[f"bin_median_{end}s"] = contrast(estimates, "bin_outcome", (5, 14), (40, 64))
    return result.reset_index()


def group_summaries(scores):
    tables = []
    for keys in (["condition"], ["condition", "source_series"]):
        for key, group in scores.groupby(keys):
            entry = dict(zip(keys, key))
            entry["fish"] = len(group)
            for field in ("score", "movement_score", "masked_9s_score", "historical_score", "bin_median_8s", "bin_median_9s"):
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
        "The new eight-second outcome, shock exclusions and two recording series need fresh calibration.</p>"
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
    masked = late.groupby("condition").shock_overlap.sum()
    short_mask = late.groupby("condition").shock_overlap_8s.sum()
    return f"""Figure 3. Individual expression during Delay conditioning. Exploratory draft, 5 December 2026.

The reprocessing inventory contains 48 paired Delay and 46 unpaired control acquisitions. Observational QC yielded 44 paired and 37 controls. Whole-fish inclusion awaits author adjudication. The 2022 basic Delay series contributed 30 paired and 25 control fish. The 2024 MK-801 series contributed 14 paired and 12 controls, all at dose zero.

a. Each dot is one fish. {definition} An empty positive-bout window leaves the trial outcome undefined. For each fish, the score is its median trial outcome in Pre (CS 5–14) minus its median in late Train (CS 40–64). A positive score means the response became more suppressive relative to its own baseline. Zero marks no observed change. Vertical black bars mark group medians. Counts are fish with a defined score over observationally eligible fish.

b. The companion score uses the same epochs and sign. Each trial contributes the response minus baseline percentage of detector-valid time spent moving. Valid silence contributes zero moving time. Windows without detector-valid exposure remain undefined. Each fish requires at least one usable trial per epoch for each score. This is a mathematical minimum, and precision varies with coverage.

Both scores omit an entire trial outcome if a logged shock could overlap either measurement window. Using the conventional nine-second response period would remove {int(masked['Delay'])}/1,100 late paired-fish trials and {int(masked['Control'])}/925 late control trials. The eight-second window removes {int(short_mask['Delay'])}/1,100 and {int(short_mask['Control'])}/925, respectively. The unpaired controls can encounter shocks at other times, including in the baseline. Both the unmasked and shock-screened nine-second scores are retained for comparison.

c–e. Delay examples are the distinct observed scores closest to the 25th, 50th and 75th percentiles, with ties resolved by acquisition ID. Heatmaps show every scheduled trial from CS 5–94 and the median log vigor in each one-second bin, centred on the median of the available pre-CS baseline bins. Green marks nominal CS onset and offset. Black cells have undefined centred vigor, including bins lacking positive observations or a usable baseline. Colour saturates at ±0.25 natural-log units. Trial plots show the same shock-screened contrast used in panel a. Shading and black horizontal bars identify the scoring epochs and their medians. Test trials (CS 65–94) describe later behavior. They do not enter either acquisition score.

The two panels describe intensity while moving and the time spent moving separately. Each fish experienced only its assigned protocol. An individual score measures observed expression and has no calibrated learner probability or validated categorical cutoff."""


def build(output):
    work = output.with_name(output.name + "-work")
    work.mkdir(exist_ok=False)
    fish, trials, bins, inventory, meta = delay_score_inputs.load_inputs()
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
    scores = sensitivity(fish, trials, bins)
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
    examples = render_delay_scores.render(fish, trials, bins, work)
    meta["illustrative_fish"] = examples
    (work / "input-provenance.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    sources = [Path(__file__), Path(delay_score_inputs.__file__), Path(render_delay_scores.__file__),
               Path(delay_score_inputs.pool.__file__),
               ROOT / "scripts/workflows/metrics/cohort_observation_review.py",
               ROOT / "scripts/workflows/metrics/replay_stimulus_gates.py",
               ROOT / "configs/paper-figures/figure-elements.json"]
    artifacts = ["figure3.png", "atlas.pdf", "fish.csv", "sensitivity.csv", "group-summaries.csv",
                 "trials.parquet", "bins.parquet", "inventory.csv", "input-provenance.json"]
    manifest_path = write_preview(
        (work / "figure3.svg").read_bytes(), legend_text(trials, meta["legend_definition"]), output,
        inputs=[binding(work / name) for name in artifacts if not name.endswith((".png", ".pdf"))],
        sources=[binding(path) for path in sources],
        command="python -m scripts.paper.figure_03.build_delay_scores <new-external-path>",
        parameters={"examples": examples, "selection": "descriptive candidate"})
    manifest = json.loads(manifest_path.read_bytes())
    for filename in artifacts:
        shutil.copyfile(work / filename, output / filename)
        manifest["artifacts"].append({"path": filename, "sha256": binding(output / filename)["sha256"]})
    page = output / "preview.html"
    links = ('<p><a href="atlas.pdf">All 81 fish</a> · <a href="inventory.csv">94-recording inventory</a> · '
             '<a href="sensitivity.csv">Fish scores and sensitivity analyses</a> · '
             '<a href="group-summaries.csv">Group and series summaries</a></p>')
    methods = ('<p>The sensitivity table repeats G with every scheduled window, then estimates separate scores '
               'from disjoint halves (CS 5–9 and 40–51 versus 10–14 and 52–64). Their within-condition '
               'Spearman correlation describes rank repeatability across different training times. '
               'The 8 s and 9 s columns both take the median of finite one-second bin medians, weight bins equally, '
               'and omit windows overlapping logged shock. Compare these columns with each other for window sensitivity. '
               'The main G pools the eligible samples within each window. The excess-over-control column '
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
    build(parser.parse_args().output.resolve())
