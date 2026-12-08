"""Rebuild the pooled-probe cohort's Figure 4 outcomes for the declared CS blocks."""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classical_conditioning.config.domain import Alignment, Phase
from classical_conditioning.config.experiments import get_experiment_spec
from classical_conditioning.figures.theme import apply_theme
from scripts.paper.figure_04.exports.catch_inputs import load_bins
from scripts.paper.figure_04.exports.catch_shock_overlap import logged_stimuli
from scripts.paper.figure_04.exports.reprocessed_catches import ASSAYS, COLORS, METRICS, summarize


EXPERIMENTS = {"Delay": "allDelay", "3 s trace": "all3sTrace", "10 s trace": "all10sTrace"}
PARENT_SHA = "6a17f148f075ff597f3336375a8d7e1daff707cacd53c318754ecd70153ffdb2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent_inputs(parent, catalog):
    bindings = {}

    def checked(path, expected):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Digest mismatch: {path}")
        bindings[str(path.resolve())] = expected
        return data

    figure = json.loads(checked(parent, PARENT_SHA))
    path, sha = next(iter(figure["inputs"].items()))
    addition = json.loads(checked(Path(path), sha))
    base, = (Path(p) for p in addition["inputs"] if Path(p).name == "manifest.json"
             and Path(p).parent.name.startswith("figure4-catch-profiles-"))
    original = json.loads(checked(base, addition["inputs"][str(base)]))
    tables = []
    for folder, manifest, name in [(Path(path).parent, addition, "trace10-roster.csv"),
                                   (base.parent, original, "roster.csv")]:
        if manifest["inputs"][str(catalog)] != catalog.parent.name:
            raise ValueError("Block and catch catalogs differ")
        tables.append(pd.read_csv(io.BytesIO(checked(folder/name, manifest["outputs"][name]))))
    roster = pd.concat(tables).query("disposition == 'in observational roster'")[["fish","assay","group"]]
    if roster.duplicated(["fish","assay"]).any():
        raise ValueError("Repeated fish within assay")
    rows = pd.read_csv(io.BytesIO(checked(catalog, catalog.parent.name)), dtype=str).set_index("recording_id")
    return roster, rows, {**original["inputs"], **addition["inputs"]}, bindings


def cutoff_ms(cue, pulses, training, nominal):
    # A pulse touching the left edge from before contributes only if still active.
    # Treat a zero-duration logged pulse inside the window as an event.
    start = cue - 20000
    end = cue + (nominal if training else 20000)
    hits = [lo for lo, hi in pulses if lo < end and (hi > start or lo >= start)]
    if hits and (not training or min(hits) < cue):
        return -20000
    return min([end-cue, *(lo-cue for lo in hits)])


def measure(roster, rows, prior, bindings):
    profiles, screens = [], []
    for rid, memberships in roster.groupby("fish"):
        row = dict(rows.loc[rid], recording_id=rid)
        frames, products = load_bins(row)
        cues, pulses = logged_stimuli(row)
        products[row["protocol_path"]] = row["protocol_sha256"]
        if any(prior.get(p) != sha for p, sha in products.items()):
            raise ValueError(f"{rid} changed from the lineage-verified catch input")
        bindings.update(products)
        for item in memberships.itertuples():
            spec = get_experiment_spec(EXPERIMENTS[item.assay])
            training = {t.trial_number for t in spec.analysis_trials
                        if t.alignment == Alignment.CS and t.phase == Phase.TRAIN}
            groups, limits = {}, {}
            for block, trials in spec.trial_blocks():
                for cs in trials:
                    cue = cues[cs-1][0]
                    if cue is None:
                        raise ValueError(f"{rid}: unsupported CS {cs}")
                    limits[cs] = cutoff_ms(cue, pulses, cs in training, 1000*ASSAYS[item.assay])
                    groups[cs] = block
                    screens.append((rid,item.assay,item.group,block,cs,limits[cs]))
            b = frames[frames.acquisition_cs.isin(groups)].copy()
            covered = (b.detector_valid_nodes >= 630) & (b.bin_start_ms+1000 <= b.acquisition_cs.map(limits))
            b["movement"] = (100*b.moving_nodes / b.detector_valid_nodes).where(covered)
            b["intensity"] = b.bin_log_vigor.where(covered & b.positive_vigor_nodes.gt(0))
            baseline = b[b.bin_start_ms.between(-15000,-1000)].groupby("acquisition_cs").intensity.median()
            b["intensity"] -= b.acquisition_cs.map(baseline)
            grouped = b.groupby([b.acquisition_cs.map(groups).rename("block"),"bin_start_ms"])[list(METRICS)]
            fish = grouped.median().join(grouped.count().add_suffix("_trials")).reset_index()
            profiles.append(fish.assign(fish=rid, assay=item.assay, group=item.group))
    return pd.concat(profiles, ignore_index=True), pd.DataFrame(screens, columns=[
        "fish","assay","group","block","acquisition_cs","usable_until_ms"])


def plot(summary, roster, out):
    apply_theme(profile="nature-main")
    matplotlib.rcParams.update({"figure.constrained_layout.use":False,"figure.autolayout":False,
                                "savefig.bbox":None, "axes.linewidth":.5})
    blocks = get_experiment_spec("allDelay").trial_blocks()
    fig = plt.figure(figsize=(15,9.3),layout="none")
    sections = fig.add_gridspec(3,1,left=.09,right=.985,top=.915,bottom=.07,hspace=.32)
    anchors = {}
    for i, (assay, us) in enumerate(ASSAYS.items()):
        grid = sections[i].subgridspec(3,9,height_ratios=[1,1,.45],hspace=.17,wspace=.22)
        totals = roster[roster.assay.eq(assay)].groupby("group").size()
        for j,(block, trials) in enumerate(blocks):
            part = summary[summary.assay.eq(assay) & summary.block.eq(block)]
            for k,metric in enumerate(("movement","intensity","support")):
                ax = fig.add_subplot(grid[k,j],sharey=anchors.get(k))
                anchors.setdefault(k,ax)
                ax.spines[["top","right"]].set_visible(False)
                ax.set_xlim(-20,20)
                ax.set_xticks([-20,0,20])
                ax.tick_params(labelsize=6, length=2, width=.45, pad=2,
                               labelbottom=(i==2 and k==2),labelleft=(j==0))
                if block.startswith("Train") and us < 20:
                    ax.axvspan(us,20,color=".945",lw=0)
                for edge in [0,10]:
                    ax.axvline(edge, color="#23923e",lw=.48)
                ax.axvline(us,color="#9b55b9",lw=.6,ls="--",clip_on=False)
                if k==1:
                    ax.axhline(0,color=".55",lw=.45)
                if k==2:
                    ax.set_ylim(-3,105)
                    ax.set_yticks([0,100])
                for group,color in [("Control","#00aeef"),("Conditioned",COLORS[assay])]:
                    d = part[part.group.eq(group) & part.metric.eq(METRICS[min(k,1)])]
                    y = d["mean"] if k<2 else 100*d.n/d.total
                    if block.startswith("Train"):
                        y = y.where(d.time<us)
                    if k<2:
                        ax.fill_between(d.time,d.low,d.high,color=color,alpha=.16,lw=0)
                    ax.plot(d.time,y,color=color,lw=.82)
                if j==0:
                    ax.set_ylabel(("Moving\n(%)","Intensity\n(Δ ln vigor)","Fish with\nintensity (%)")[k],
                                  fontsize=7,rotation=0,ha="right",va="center",labelpad=10)
                if k==0 and i==0:
                    ax.set_title(f"{block}\nCS {trials[0]}–{trials[-1]}",fontsize=8,pad=24)
                if j==0 and k==0:
                    pos = ax.get_position()
                    fig.text(pos.x0,pos.y1+.01,f"{'abc'[i]}   {assay.replace('trace','Trace')}  (n={totals.Conditioned})",
                             color=COLORS[assay],fontsize=8.5,weight="bold")
                    fig.text(pos.x0+.135,pos.y1+.01,f"Control  (n={totals.Control})",color="#00aeef",fontsize=8.5)
    fig.text(.53,.032,"Time from CS onset (s)",ha="center",fontsize=8)
    fig.text(.09,.008,"Green guides mark the cue. Violet marks expected shock. Grey marks the part of training trials after the analysis cutoff.",fontsize=7)
    fig.savefig(out/"block-dynamics.png",dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","catalog","numeric","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    if args.numeric.exists() or args.output.exists():
        raise FileExistsError("Choose unused version directories")
    roster, rows, prior, bindings = parent_inputs(args.parent,args.catalog)
    fish, screens = measure(roster,rows,prior,bindings)
    summaries = []
    for block, values in fish.groupby("block"):
        with warnings.catch_warnings():
            # Training bins beyond the common pre-shock cutoff are intentionally undefined.
            warnings.filterwarnings("ignore",message="All-NaN slice encountered",category=RuntimeWarning)
            _, summary = summarize(values,roster)
        for metric in METRICS:
            counts = values.groupby(["assay","group","bin_start_ms"])[metric+"_trials"].sum()
            subset = summary.metric.eq(metric)
            keys = [(r.assay,r.group,round((r.time-.5)*1000)) for r in summary[subset].itertuples()]
            summary.loc[subset,"contributing_trials"] = counts.reindex(keys).to_numpy()
        summaries.append(summary.assign(block=block))
    summary = pd.concat(summaries,ignore_index=True)
    args.numeric.mkdir(parents=True)
    args.output.mkdir(parents=True)
    fish.to_parquet(args.numeric/"fish-block-profiles.parquet",index=False)
    screens.to_csv(args.numeric/"trial-windows.csv",index=False)
    roster.to_csv(args.numeric/"roster.csv",index=False)
    summary.to_csv(args.output/"plotted-values.csv",index=False)
    plot(summary,roster,args.output)
    (args.output/"legend.md").write_text(
        "Figure 4 observational draft. Columns follow the nine experiment-defined ten-trial blocks "
        "in acquisition order. Each trial, including each catch, belongs to its scheduled block. "
        "Rows retain the condition-only catch roster and colours. The 26 fixed 10 s Trace controls "
        "also appear in fixed 3 s Trace. Paper cohort adjudication remains pending. Delay fish "
        "20221122_03 uses the reviewed diagnostic clock.\n\n"
        "Pre-training and test use [−20,+20) s around logged CS onset and omit a trial if a logged "
        "shock overlaps that window. During training both groups are censored at the nominal US "
        "time (9, 13 or 20 s), including on catch trials. A shock overlapping [−20,0) excludes "
        "that training trial. An earlier post-cue shock ends its usable window at the actual onset. "
        "Only complete 1 s bins before the cutoff enter. The last pre-shock bin can therefore have "
        "fewer contributors. Grey indicates the time beyond the nominal training cutoff.\n\n"
        "Time moving is 100 × moving / detector-valid samples. Intensity is the positive within-bout "
        "log angular-speed bin median minus the trial median of available baseline-bin medians "
        "in [−15,0) s. Each bin requires 630 of 700 valid samples. Covered quiet bins contribute "
        "zero movement and undefined intensity. Within each fish and block we take the median "
        "across available trials per bin, then average the contributing fish equally. Bands are "
        "pointwise 95% percentile intervals over 2,000 whole-fish resamples per group, conditional "
        "on a defined resample. The coverage strip shows the percentage of the group with defined "
        "intensity. The plotted table gives trial and fish counts for both outcomes.\n",encoding="utf-8")
    repo = Path(__file__).resolve().parents[4]
    for source in [Path(__file__),Path(__file__).with_name("reprocessed_catches.py"),
                   Path(__file__).with_name("catch_shock_overlap.py"),Path(__file__).with_name("catch_inputs.py"),
                   repo/"src/classical_conditioning/config/experiments.py"]:
        bindings[str(source)] = digest(source)
        shutil.copyfile(source,args.numeric/source.name)
    bindings[str(repo/"uv.lock")] = digest(repo/"uv.lock")
    for folder in (args.numeric,args.output):
        manifest = folder/"manifest.json"
        manifest.write_text(json.dumps(dict(command=sys.argv,checkout=subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),python=sys.version,inputs=bindings,
            outputs={p.name:digest(p) for p in folder.iterdir()}),indent=2),encoding="utf-8")
        bindings = {str(manifest):digest(manifest)}


if __name__ == "__main__":
    main()
