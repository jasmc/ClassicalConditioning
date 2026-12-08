"""Build a condition-only Figure 4 draft from a pinned observational catalog."""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.theme import apply_theme
from scripts.paper.figure_04.exports.catch_inputs import load_bins
from scripts.paper.figure_04.exports.catch_shock_overlap import catch_shock_overlap


PROBES = (25, 39, 53, 59, 65)
ASSAYS = {"Delay": 9, "3 s trace": 13, "10 s trace": 20}
COLORS = {"Delay": "#ec008c", "3 s trace": "#f15a29", "10 s trace": "#913619"}
METRICS = ("movement", "intensity")
SEED = 20261205


def collect(catalog, lineage=None, assays=ASSAYS):
    raw = catalog.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != catalog.parent.name:
        raise ValueError("Catalog digest differs from its snapshot identity")
    roster = pd.read_csv(io.BytesIO(raw), keep_default_na=False, dtype=str)
    if roster.recording_id.duplicated().any():
        raise ValueError("Duplicate acquisition in catalog")
    bindings = {str(catalog): digest}
    tables, audit = [], []
    for row in roster.to_dict("records"):
        for assignment in row["assignments"].split(" | "):
            assay, condition = assignment.split(" / ")
            if assay not in assays:
                continue
            group = "Control" if condition == "Control" else "Conditioned"
            record = dict(fish=row["recording_id"], assay=assay, group=group,
                          schedule=row["schedule"], catalog_status=row["status"],
                          whole_fish_decision=row["whole_fish_decision"])
            audit.append(record)
            if row["current_rule_eligible"] != "true" or row["status"] != "passed and analyzed":
                record["disposition"] = "outside passing observational subset"
                continue
            if row["schedule"] == "partial-3s":
                record["disposition"] = "separate partial-reinforcement schedule"
                continue
            if lineage is not None:
                record["processing_lineage"] = lineage[row["recording_id"]]
                if record["processing_lineage"].startswith("unverified"):
                    record["disposition"] = "processing lineage unverified"
                    continue
            overlap = catch_shock_overlap(row, PROBES)
            keep = [i for i in PROBES if not overlap[i]]
            record.update(disposition="in observational roster", retained_probes=" ".join(map(str,keep)),
                          overlapping_probes=" ".join(str(i) for i in PROBES if overlap[i]))
            bindings[row["protocol_path"]] = row["protocol_sha256"]
            frames, products = load_bins(row)
            bindings.update(products)
            b = frames[frames.acquisition_cs.isin(keep)].copy()
            covered = b.detector_valid_nodes >= 630  # 90% of 700 expected grid nodes
            b["movement"] = (100 * b.moving_nodes / b.detector_valid_nodes).where(covered)
            b["intensity"] = b.bin_log_vigor.where(covered & b.positive_vigor_nodes.gt(0))
            base = b[b.bin_start_ms.between(-15000, -1000)].groupby("acquisition_cs").intensity.median()
            b["intensity"] -= b.acquisition_cs.map(base)
            tables.append(b.assign(fish=row["recording_id"], assay=assay, group=group))
    return pd.concat(tables, ignore_index=True), pd.DataFrame(audit), bindings


def summarize(trials, roster):
    fish = trials.groupby(["assay","group","fish","bin_start_ms"])[list(METRICS)].median().reset_index()
    rng = np.random.default_rng(SEED)
    summaries = []
    for (assay, group), eligible in roster.groupby(["assay","group"]):
        subset = fish[(fish.assay == assay) & (fish.group == group)]
        ids = sorted(eligible.fish)
        draws = rng.integers(len(ids), size=(2000, len(ids)))
        for metric in METRICS:
            wide = subset.pivot(index="fish", columns="bin_start_ms", values=metric).reindex(
                index=ids, columns=range(-20000,20000,1000))
            sampled = wide.to_numpy()[draws]
            count = np.isfinite(sampled).sum(axis=1)
            means = np.divide(np.nansum(sampled, axis=1), count,
                              out=np.full(count.shape, np.nan), where=count > 0)
            low, high = np.nanpercentile(means, [2.5,97.5], axis=0)
            summaries.append(pd.DataFrame(dict(assay=assay, group=group, metric=metric,
                time=wide.columns / 1000 + .5, mean=wide.mean().to_numpy(),
                n=wide.count().to_numpy(), total=len(ids), low=low, high=high,
                defined_resamples=np.isfinite(means).sum(axis=0))))
    return fish, pd.concat(summaries, ignore_index=True)


def render(summary, output, edition):
    apply_theme(profile=load_presentation_profile("nature-main"))
    matplotlib.rcParams.update({"figure.constrained_layout.use": False, "figure.autolayout": False,
                                "savefig.bbox": None, "font.size": 6, "axes.linewidth": .45})
    fig, axes = plt.subplots(3, 3, figsize=(6.75, 4.85), sharex=True, sharey="col", layout="none",
                             gridspec_kw={"width_ratios": [1, 1, .84]})
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.86, hspace=.60, wspace=.28)
    for col, title in enumerate(("Time moving (%)", "Within-bout intensity (Δ ln vigor)",
                                  "Fish with defined intensity (%)")):
        ax = axes[0, col]
        fig.text(ax.get_position().x0 + ax.get_position().width / 2, .965, title,
                 ha="center", va="center", fontsize=7.1)
    for row, (assay, us) in enumerate(ASSAYS.items()):
        sub = summary[summary.assay.eq(assay)]
        name = assay.replace("trace", "Trace")
        left = axes[row, 0].get_position()
        fig.text(.017, left.y1 + .037, "abc"[row], fontsize=9, weight="bold")
        for col, ax in enumerate(axes[row]):
            for edge in (0, 10):
                ax.axvline(edge, color="#23923e", lw=.60, zorder=1)
            ax.axvline(us, color="#9b55b9", lw=.69, ls="--", clip_on=False, zorder=1)
            if col == 1:
                ax.axhline(0, color="#6d6d6d", lw=.55, zorder=1)
            for group, color in (("Control", "#00aeef"), ("Conditioned", COLORS[assay])):
                metric = METRICS[min(col, 1)]
                d = sub[sub.group.eq(group) & sub.metric.eq(metric)]
                y = d["mean"] if col < 2 else 100 * d.n / d.total
                if col < 2:
                    ax.fill_between(d.time, d.low, d.high, color=color, alpha=.16, lw=0)
                label = name if group == "Conditioned" else group
                ax.plot(d.time, y, color=color, lw=.83, label=f"{label} (n={d.total.iloc[0]})")
            if col == 0:
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), borderaxespad=0,
                          fontsize=6.1, handlelength=1.5, labelcolor="linecolor",
                          ncol=2, frameon=False, handletextpad=.45, columnspacing=.9)
            if col == 2:
                ax.set_ylim(-2, 103)
                ax.set_yticks([0, 50, 100])
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-20, 20)
            ax.set_xticks([-20, -10, 0, 10, 20])
            ax.tick_params(labelsize=6, width=.45, length=2)
    fig.text(.52, .060, "Time from CS onset (s)", ha="center", fontsize=7)
    fig.text(.085, .012, f"Green: CS onset and offset.  Violet: expected US (9, 13 or 20 s).     Observational draft · {edition}",
             fontsize=6)
    fig.savefig(output / "response-dynamics.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--numerical-output", type=Path)
    parser.add_argument("--edition", default="5 December 2026")
    parser.add_argument("--check-december-lineage", action="store_true")
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument("--previous-sha256")
    args = parser.parse_args()
    assays = ASSAYS
    previous_values = None
    parent_bindings = {}
    if args.previous_manifest:
        def verified(path, digest):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Previous version digest mismatch: {path}")
            parent_bindings[str(path.resolve())] = digest
            return raw
        previous = json.loads(verified(args.previous_manifest, args.previous_sha256))
        numeric_path, digest = next(iter(previous["inputs"].items()))
        prior_numeric = json.loads(verified(Path(numeric_path), digest))
        if prior_numeric["inputs"].get(str(args.catalog)) != args.catalog.parent.name:
            raise ValueError("Prior panels use a different acquisition catalog")
        csv_path = args.previous_manifest.with_name("plotted-values.csv")
        previous_values = pd.read_csv(io.BytesIO(verified(csv_path, previous["outputs"][csv_path.name])),
                                      float_precision="round_trip")
        if set(previous_values.assay) != {"Delay", "3 s trace"}:
            raise ValueError("Expected the two-assay Figure 4 parent")
        assays = {"10 s trace": 20}
    lineage, evidence = None, {}
    if args.check_december_lineage:
        from scripts.paper.figure_04.exports.catch_lineage import load_lineage
        rows = pd.read_csv(args.catalog, dtype=str, keep_default_na=False)
        candidates = rows[rows.status.eq("passed and analyzed") & rows.current_rule_eligible.eq("true")
                          & rows.schedule.ne("partial-3s")
                          & rows.assignments.apply(lambda value: any(
                              x.split(" / ")[0] in assays for x in value.split(" | ")))]
        lineage, evidence = load_lineage(args.catalog, set(candidates.recording_id))
    trials, audit, bindings = collect(args.catalog, lineage, assays)
    bindings.update(evidence)
    bindings.update(parent_bindings)
    included = audit[audit.disposition.eq("in observational roster")]
    fish, summary = summarize(trials, included)
    if previous_values is not None:
        summary = pd.concat([previous_values, summary], ignore_index=True)
    out = args.output
    numeric = args.numerical_output or out
    if out.exists() or numeric.exists():
        raise FileExistsError("Choose new version directories")
    out.mkdir(parents=True,exist_ok=False)
    if numeric != out:
        numeric.mkdir(parents=True, exist_ok=False)
    prefix = "trace10-" if previous_values is not None else ""
    audit.to_csv(numeric/f"{prefix}roster.csv",index=False)
    trials.to_parquet(numeric/f"{prefix}probe-bins.parquet",index=False)
    fish.to_parquet(numeric/f"{prefix}fish-profiles.parquet",index=False)
    summary.to_csv(out/"plotted-values.csv",index=False)
    render(summary,out,args.edition)
    (out/"legend.md").write_text(
        "Figure 4 observational draft. Rows a–c show Delay, fixed 3 s Trace and fixed 10 s Trace during four training catches "
        "(acquisition CS 25, 39, 53 and 59) and the first Test cue (65). Each control uses the "
        "same CS ordinals. Probe windows with any overlapping logged shock are omitted. The cue "
        "lasts approximately 10 s. The expected training shock is absent from the plotted windows. "
        "Only current-rule passing observations in the matched schedules enter. Partial-reinforcement "
        "3 s schedules are catalogued separately. Group labels describe assignment, and whole-fish "
        "paper inclusion awaits adjudication.\n\n"
        "Each point is a 1 s bin with at least 630 of 700 detector-valid samples per contributing "
        "probe. Time moving is 100 times moving samples divided by valid samples. Within-bout "
        "intensity is the median natural log of positive tail-bend angular speed (input rad/ms) "
        "among moving samples, minus the median of available 1 s bin medians during that probe’s "
        "[−15, 0) s baseline. Empty intensity bins and unavailable baselines are undefined. A "
        "covered bin with no movement contributes zero to time moving. Within each fish we take "
        "the median across available probes per bin, then average the defined fish with equal "
        "weight. Lines join observed bin centres. Bands are descriptive pointwise 95% percentile "
        "intervals from 2,000 within-group whole-fish bootstrap draws, conditional on a defined "
        "mean. The right column gives contributors to intensity relative to the group roster. "
        "Control fish assigned to both Trace comparisons appear in both assay rows. The expected US "
        "for 10 s Trace is at the right boundary (+20 s). The final observed bin spans [19,20) s. "
        "Plotted values include contributor counts for both outcomes. The curves describe response "
        "shape in the available fish. Onset and peak latency require a separate analysis.\n"
        + ("\nDelay acquisition 20221122_03 contributes using the separately verified diagnostic "
           "clock alignment. Its population-use hold remains recorded. Times are relative to logged "
           "cue onset.\n" if previous_values is not None or "20221122_03" in set(included.fish) else ""),
        encoding="utf-8")
    sources = [Path(__file__),Path(__file__).with_name("catch_inputs.py"),
               Path(__file__).with_name("catch_shock_overlap.py")]
    if args.check_december_lineage:
        sources.append(Path(__file__).with_name("catch_lineage.py"))
    for source in sources:
        bindings[str(source.resolve())] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copyfile(source, numeric/source.name)
    repo = Path(__file__).resolve().parents[4]
    lock = repo / "uv.lock"
    bindings[str(lock)] = hashlib.sha256(lock.read_bytes()).hexdigest()
    if numeric != out:
        num_manifest = numeric/"manifest.json"
        num_manifest.write_text(json.dumps(dict(inputs=bindings,
            outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in numeric.iterdir()}),
            indent=2), encoding="utf-8")
        bindings = {str(num_manifest.resolve()):hashlib.sha256(num_manifest.read_bytes()).hexdigest()}
    (out/"manifest.json").write_text(json.dumps(dict(inputs=bindings,seed=SEED,edition=args.edition,
        style_reference={"version": "figure-02-event-windows-20261207-v1",
                         "renderer_sha256": "ac97a02ee87351b8e17800310f94c85c57d519293ad541cb04a04e3d1b0d94a9"},
        command=sys.argv, python=sys.version, checkout=subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}),
        indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
