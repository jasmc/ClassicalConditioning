"""Build a condition-only Figure 4 draft from a pinned observational catalog."""
import argparse
import hashlib
import io
import json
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
ASSAYS = {"Delay": 9, "3 s trace": 13}
COLORS = {"Conditioned": "#16668a", "Control": "#b75a20"}
METRICS = ("movement", "intensity")
SEED = 20261205


def collect(catalog):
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
            if assay not in ASSAYS:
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


def render(summary, output):
    apply_theme(profile=load_presentation_profile("nature-main"))
    matplotlib.rcParams.update({"figure.constrained_layout.use": False, "figure.autolayout": False,
                                "savefig.bbox": None})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.45), sharex=True, sharey="row", layout="none",
                             gridspec_kw={"height_ratios":[1,1,.45]})
    fig.subplots_adjust(left=.14,right=.98,top=.81,bottom=.115,wspace=.16,hspace=.22)
    fig.text(.14,.968,"Movement during unreinforced probes", fontsize=13, weight="bold")
    fig.text(.14,.929,"Reprocessed fish   /   5 December 2026   /   Observational draft", fontsize=8)
    for col,(assay,us) in enumerate(ASSAYS.items()):
        sub = summary[summary.assay.eq(assay)]
        axes[0,col].set_title(assay.replace("trace","Trace"),loc="left",weight="bold", fontsize=10,pad=21)
        for row,ax in enumerate(axes[:,col]):
            ax.axvspan(0,10,color="#cadae2",alpha=.32,lw=0)
            ax.axvline(us,color="#694162",ls=":",lw=.85)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xlim(-20,20)
            if row == 1:
                ax.axhline(0,color=".55",lw=.6)
            for group,color in COLORS.items():
                m = METRICS[min(row,1)]
                data = sub[(sub.group == group) & (sub.metric == m)]
                y = data["mean"] if row < 2 else 100 * data.n / data.total
                if row < 2:
                    ax.fill_between(data.time,data.low,data.high,color=color,alpha=.12,lw=0)
                ax.plot(data.time,y,color=color,lw=1.15,ls="-" if group=="Conditioned" else "--",
                        marker="." if row < 2 else None,ms=2.2,
                        label=f"{group} ({data.total.iloc[0]})")
            if row == 0:
                ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),frameon=False,ncol=2,
                          fontsize=6.7,handlelength=1.5,borderaxespad=0,columnspacing=.8)
            if row == 2:
                ax.set_ylim(-3,105)
                ax.set_yticks([0,50,100])
                ax.set_xticks([-20,-10,0,10,20])
                ax.set_xlabel("Time from cue onset (s)")
    for ax,label in zip(axes[:,0],["Time moving (%)","Within-bout intensity\n(change in ln vigor)",
                                  "Fish with defined\nintensity (%)"]):
        ax.set_ylabel(label)
    fig.text(.14,.024,"Shading marks the 0–10 s cue. Dotted lines mark the expected shock time (Delay 9 s, Trace 13 s).",fontsize=7)
    for ext in ("svg","png","pdf"):
        fig.savefig(output / f"response-dynamics.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    trials, audit, bindings = collect(args.catalog)
    included = audit[audit.disposition.eq("in observational roster")]
    fish, summary = summarize(trials, included)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    audit.to_csv(out/"roster.csv",index=False)
    trials.to_parquet(out/"probe-bins.parquet",index=False)
    fish.to_parquet(out/"fish-profiles.parquet",index=False)
    summary.to_csv(out/"plotted-values.csv",index=False)
    render(summary,out)
    (out/"legend.md").write_text(
        "Figure 4 observational draft. Delay and fixed 3 s Trace fish during four training catches "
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
        "mean. The bottom row gives contributors to intensity relative to the group roster. "
        "Plotted values include contributor counts for both outcomes. The curves describe response "
        "shape in the available fish. They do not estimate individual learning, onset or peak latency.\n",
        encoding="utf-8")
    for source in (Path(__file__),Path(__file__).with_name("catch_inputs.py"),
                   Path(__file__).with_name("catch_shock_overlap.py")):
        bindings[str(source.resolve())] = hashlib.sha256(source.read_bytes()).hexdigest()
    (out/"manifest.json").write_text(json.dumps(dict(inputs=bindings,seed=SEED,
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}),
        indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
