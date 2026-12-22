"""Publish individual interpolated Delay vigor curves from verified numerical outputs."""
import argparse
import hashlib
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.pc_working_storage import LOGICAL_HOME, TECHNICAL, canonical_pc_reference, DIGESTED, data_root
from classical_conditioning.figures.theme import apply_theme


NAME = "delay-interpolated-vigor-20261207-v1"
RUN = data_root(DIGESTED) / "paper-behavioral-reanalysis" / NAME
STUDY = Path(LOGICAL_HOME) / TECHNICAL / "figures/figure-03/assembly/studies/learning-performance" / NAME
ARMS = {"Delay": ("Paired Delay", "#006e60"), "Control": ("Unpaired", "#9d4418")}
STAGES = [(5, 14), (15, 15), (16, 64), (65, 69), (70, 94)]
EXAMPLE = "20221115_10"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phase_marks(ax):
    ax.set_xlim(4, 95)
    ax.axvspan(64.5, 69.5, color="#e2eff5", zorder=-5)
    for boundary in (14.5, 64.5):
        ax.axvline(boundary, color="#bec9cc", lw=.8, zorder=-3)
    ax.set_xticks([5, 15, 25, 35, 45, 55, 65, 75, 85, 94])
    ax.spines[["top", "right"]].set_visible(False)


def individual(frame, path):
    arm, color = ARMS[frame.condition.iloc[0]]
    fig, ax = plt.subplots(figsize=(11, 4))
    fig.subplots_adjust(left=.095, right=.97, top=.78, bottom=.26)
    phase_marks(ax)
    ax.axhline(0, color="#849397", lw=.8, ls=":")
    ax.scatter(frame.trial, frame.raw, s=12, color="#34444a", alpha=.7, zorder=3)
    for _, segment in frame.groupby("segment", sort=False):
        anchors = segment[segment.status.eq("observed")]
        x, y = anchors.trial.to_numpy(), anchors.curve.to_numpy()
        if len(x) == 1:
            ax.plot(x, y, marker="o", color=color, ms=4)
        if len(x) < 2:
            continue
        path_curve = PchipInterpolator(x, y)
        supported = segment[segment.curve.notna()]
        np.testing.assert_allclose(path_curve(supported.trial), supported.curve, atol=1e-10)
        for left, right in zip(x[:-1], x[1:]):
            xx = np.linspace(left, right, 1 + 8 * (right-left))
            ax.plot(xx, path_curve(xx), color=color, lw=2,
                    ls="-" if right-left == 1 else (0, (3, 2)), zorder=2)
    if not frame.raw.notna().any():
        ax.text(.5, .65, "No measured vigor values for this acquisition", ha="center",
                transform=ax.transAxes, fontsize=11, color="#34444a")
    ax.set_ylabel("Cue minus baseline\n(ln speed difference)")
    ax.set_xlabel("Scheduled cue")
    fig.text(.095, .93, f"{frame.fish.iloc[0]}   ·   {arm}   ·   {frame.series.iloc[0]}",
             fontsize=16, weight="bold", color="#273c41")
    fig.text(.095, .845, "Pre 5–14     Training 15–64     Test 65–94     Early Test shaded", fontsize=9)
    handles = [Line2D([], [], lw=0, marker=".", color="#34444a", label="Observed trial"),
               Line2D([], [], lw=2, color=color, label="Smooth between consecutive observations"),
               Line2D([], [], lw=2, ls=(0, (3, 2)), color=color, label="Interpolated gap")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.50, .015), frameon=False, fontsize=9)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def group_chart(points, out):
    group = points.groupby(["series", "condition", "trial"], as_index=False).agg(
        median=("curve", "median"), curves=("curve", "count"), observed=("raw", "count"))
    group["interpolated"] = group.curves - group.observed
    group.to_csv(out/"group-curves.csv", index=False)
    series = sorted(group.series.unique())
    fig, axes = plt.subplots(2, len(series), sharex=True, sharey="row", squeeze=False,
                             figsize=(11, 5), gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(left=.10, bottom=.17, right=.97, top=.78, hspace=.22, wspace=.12)
    fig.text(.10, .94, "Vigor during Delay conditioning", fontsize=17, weight="bold", color="#273c41")
    fig.text(.10, .865, "Median of individual curves at each cue. Blue marks the first five Test cues.", fontsize=10)
    for j, s in enumerate(series):
        upper, lower = axes[:, j]
        for ax in (upper, lower):
            phase_marks(ax)
        upper.axhline(0, color="#849397", lw=.8, ls=":")
        upper.set_title(f"{s} series", loc="left", fontsize=11.5)
        for arm, (_, color) in ARMS.items():
            values = group[group.series.eq(s) & group.condition.eq(arm)]
            for lo, hi in STAGES:
                section = values[values.trial.between(lo, hi)]
                upper.plot(section.trial, section["median"], color=color, lw=2, marker=".", ms=2)
                lower.plot(section.trial, section.curves, color=color, lw=1.3, marker=".", ms=1.8)
                lower.plot(section.trial, section.observed, color=color, lw=1, ls=":")
        lower.set_ylim(bottom=-.5)
        lower.set_xlabel("Scheduled cue")
    axes[0, 0].set_ylabel("Cue minus baseline\n(ln speed difference)")
    axes[1, 0].set_ylabel("Fish")
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=n) for n, c in ARMS.values()],
               loc="upper right", ncol=2, bbox_to_anchor=(.98, .935), frameon=False)
    fig.text(.10, .035, "Counts below each curve     Solid: curve available     Dotted: observed at this cue", fontsize=9)
    fig.savefig(out/"group-curves.png", dpi=150)
    plt.close(fig)


def article(summary, points, run):
    lines = []
    for name, phase in [("train_change", "Post-pairing training"), ("test_change", "Test cues 1–5")]:
        values = []
        for arm in ARMS:
            r = summary.loc[summary.rule.eq("primary") & summary.series.eq("all") &
                            summary.condition.eq(arm) & summary.quantity.eq(name)].iloc[0]
            values.append(f"{r['median']:+.3f} ({int(r.n)} fish)")
        lines.append("| " + " | ".join([phase, *values]) + " |")
    observed = points.status.eq("observed").sum()
    interpolated = points.status.eq("interpolated").sum()
    return f"""# Delay swimming vigor across trials

Each fish has its own curve. Its height measures cue-period minus pre-cue median log swimming speed for that trial. Negative values mean slower swimming during the cue. A value near zero means similar vigor in both windows.

## Individual fish

<!-- selector -->

Dots are measured trials. A dashed stretch connects observations across one or more missing cues. Its timing and shape are estimates. Before the first observation and after the last in a phase, the curve is undefined. A single measured cue appears as a point. Every inventoried fish is included.

## Paired and unpaired curves

![Median vigor curves and counts of contributing fish in each recording series](group-curves.png)

Each arm’s curve is the median across fish with a curve at that cue. The contributing fish can change over time. The lower strips show how many fish contribute a curve and how many have a direct measurement at that cue. [Group-curve values](group-curves.csv)

## Change from late Pre

For each fish, we summarize the curve by its median during late Pre (cues 10–14) and again during post-pairing training or early Test. The table gives the median within-fish change from late Pre, in log units. It includes a fish when its curve reaches both periods, even if a period contains only one observed point.

| Phase | Paired Delay | Unpaired |
|---|---:|---:|
{chr(10).join(lines)}

## How gaps enter the curve

The primary measurement uses all measurable positive swimming speeds in both corrected windows with 100 ms margins and adequate tracking. There are {observed:,} observed cue contrasts and {interpolated:,} interpolated cue positions. The numerical study also gives a sensitivity analysis requiring detectable movement during at least 10% of each window.

At observed cues the method uses a local median when three observations fall within two cue positions of the center. Sparse anchors retain their measured values. Shape-preserving cubic interpolation connects the anchors, with a straight line between two anchors. Fitting restarts across experimental phases and after early Test. Test cues 1–5 therefore have their own fitted segment. A downward interpolated stretch indicates one possible path between observations. Individual changes within a gap remain unknown.

[Trial values and surrounding observations]({(run/'points.csv').as_uri()}) · [Fish shifts]({(run/'fish.csv').as_uri()}) · [Primary and sensitivity summaries]({(run/'arm-summary.csv').as_uri()}) · [Run record]({(run/'manifest.json').as_uri()}) · [Editable guide](study.md)
"""


def selector(points):
    cases = {}
    options = []
    for fish, frame in points.groupby("fish", sort=True):
        arm = ARMS[frame.condition.iloc[0]][0]
        label = f"{fish} · {arm} · {frame.series.iloc[0]}"
        options.append(f'<option value="{fish}">{html.escape(label)}</option>')
        fields = ["trial", "segment", "raw", "curve", "status", "left_anchor", "right_anchor"]
        cases[fish] = json.loads(frame[fields].to_json(orient="values", double_precision=5))
    data = json.dumps(cases, ensure_ascii=True).replace("</", "<\\/")
    return (f'<label for="fish">Choose a fish </label><select id="fish">{"".join(options)}</select>'
            f'<p id="coverage"></p><img id="profile" src="profiles/{EXAMPLE}.png" alt="Individual vigor curve">'
            f'<p><a id="download" href="profiles/{EXAMPLE}.png">Open this fish’s PNG</a></p>'
            '<details><summary>Inspect the trials and interpolation anchors</summary><div class="scroll"><table>'
            '<thead><tr><th>Cue</th><th>Phase</th><th>Observed</th><th>Curve</th><th>Source</th>'
            '<th>Left anchor</th><th>Right anchor</th></tr></thead><tbody id="rows"></tbody></table></div></details>'
            f'<script type="application/json" id="cases">{data}</script>')


CSS = """*{box-sizing:border-box}body{margin:0;color:#173b40;background:#f1f5f3;font:16px/1.53 'Segoe UI',sans-serif}main{max-width:1060px;margin:auto;padding:2rem clamp(1rem,4vw,3rem);background:white}h1{font-size:clamp(2rem,4vw,3rem);line-height:1.13}h2{margin-top:2rem;color:#09594f}img{width:100%;height:auto}a{color:#00675d;overflow-wrap:anywhere}select{font:inherit;padding:.45rem;max-width:100%}.scroll{overflow:auto}td,th{padding:.35rem .7rem;border-bottom:1px solid #d5dedb;text-align:left}th{background:#edf4f1}table{border-collapse:collapse;font-size:.92rem}details{margin:1rem 0}summary{cursor:pointer}figure{margin:0}figcaption{font-size:.92rem}nav{display:flex;flex-wrap:wrap;gap:1rem}@media print{body,main{background:white;padding:0}nav,select,label,details{display:none}img,table{break-inside:avoid}}"""
JS = """const cases=JSON.parse(document.querySelector('#cases').textContent),select=document.querySelector('#fish');
function show(){const id=select.value,p=cases[id];document.querySelector('#profile').src='profiles/'+id+'.png';
document.querySelector('#download').href='profiles/'+id+'.png';document.querySelector('#profile').alt='Swimming vigor across cues for '+id;
document.querySelector('#coverage').textContent=p.filter(r=>r[4]==='observed').length+' observed cues · '+p.filter(r=>r[4]==='interpolated').length+' interpolated cues · '+p.filter(r=>r[3]===null).length+' without a curve value';
const body=document.querySelector('#rows');body.replaceChildren();for(const r of p){const tr=body.insertRow();for(const v of r)tr.insertCell().textContent=v??'—';}}
select.value=Object.hasOwn(cases,location.hash.slice(1))?location.hash.slice(1):'20221115_10';select.addEventListener('change',show);show();"""


def publish(run, out):
    path = run/"manifest.json"
    initial = digest(path)
    registry = json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("points.csv", "fish.csv", "arm-summary.csv"):
        if digest(run/name) != registry["files"][name]:
            raise ValueError(f"Unverified input {name}")
    points = pd.read_csv(run/"points.csv", dtype={"fish":str, "series":str}).sort_values(["fish", "trial"])
    roster = pd.read_csv(run/"fish.csv").set_index("fish", verify_integrity=True)
    summary = pd.read_csv(run/"arm-summary.csv", dtype={"series":str})
    if set(roster.index) != set(points.fish) or EXAMPLE not in roster.index:
        raise ValueError("Individual points and fish roster differ")
    if not points.groupby("fish").trial.apply(lambda x: x.tolist() == list(range(5,95))).all():
        raise ValueError("Unexpected trial sequence")
    out.mkdir()
    profiles = out/"profiles"
    profiles.mkdir()
    apply_theme(profile="nature-main")
    plt.rcParams.update({"figure.constrained_layout.use":False,"figure.autolayout":False,
                         "savefig.bbox":None,"font.family":"DejaVu Sans"})
    for fish, frame in points.groupby("fish"):
        if not fish.replace("_","").isdigit():
            raise ValueError("Unexpected fish identifier")
        individual(frame, profiles/f"{fish}.png")
    group_chart(points, out)
    md = out/"study.md"
    md.write_text(article(summary, points, run), encoding="utf-8")
    pandoc = shutil.which("pandoc")
    if not pandoc:
        import pypandoc
        pandoc = pypandoc.get_pandoc_path()
    body = subprocess.check_output([pandoc, "-f", "gfm", "-t", "html5", str(md)], encoding="utf-8")
    assert body.count("<!-- selector -->") == 1
    body = body.replace("<!-- selector -->", selector(points))
    nav = '<nav><a href="#individual-fish">Find a fish</a><a href="#paired-and-unpaired-curves">Group curves</a><a href="#change-from-late-pre">Phase changes</a></nav>'
    (out/"study.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Delay swimming vigor</title><style>'+CSS+'</style><main>'+nav+body+'</main><script>'+JS+'</script></html>', encoding="utf-8")
    shutil.copyfile(__file__, out/Path(__file__).name)
    if digest(path) != initial:
        raise RuntimeError("The numerical run changed while rendering")
    files = {p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"study-manifest.json").write_text(json.dumps({"input":str(path),"input_sha256":initial,
                       "example":EXAMPLE,"profiles":len(roster),"files":files},indent=2), encoding="utf-8")
    print(files["study.md"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=STUDY)
    args = parser.parse_args()
    args.run = canonical_pc_reference(args.run)

    args.out = relocated_external_directory(args.out, for_write=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        bundle = Path(stage)/"reader"
        publish(args.run.resolve(), bundle)
        bundle.rename(args.out)
