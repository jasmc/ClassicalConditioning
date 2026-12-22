"""Publish the December Delay vigor and immobility curves from authenticated tables."""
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

from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.pc_working_storage import LOGICAL_HOME, TECHNICAL, canonical_pc_reference, DIGESTED, data_root
from classical_conditioning.figures.theme import apply_theme


NAME = "delay-continuous-movement-20261207-v1"
RUN = data_root(DIGESTED) / "paper-behavioral-reanalysis" / NAME
STUDY = Path(LOGICAL_HOME) / TECHNICAL / "figures/figure-03/assembly/studies/learning-performance" / NAME
EXAMPLE = "20221117_08"
ENDPOINTS = [("vigor_log", "vigor_smooth_log", "Vigor while swimming", "ln speed difference"),
             ("immobility_pp", "immobility_smooth_pp", "Time spent still", "percentage points")]
ARMS = {"Delay": ("Paired Delay", "#006e60"), "Control": ("Unpaired", "#9d4418")}
STAGES = [(5, 14), (15, 15), (16, 64), (65, 69), (70, 94)]
INK = "#263b44"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paint_phase(ax):
    ax.axvspan(64.5, 69.5, color="#eaf3f7", zorder=-3)
    for boundary in (14.5, 64.5):
        ax.axvline(boundary, color="#9dabb1", lw=.65, zorder=-2)
    ax.set_xlim(4, 95)
    ax.set_xticks([5, 15, 25, 35, 45, 55, 65, 75, 85, 94])
    ax.spines[["top", "right"]].set_visible(False)


def lines(ax, x, y, color, split=None, lw=1.8):
    # Keep phase boundaries, missing cues and pre-first-pairing opportunities apart.
    for lo, hi in STAGES:
        mask = (x >= lo) & (x <= hi)
        if not mask.any():
            continue
        subsets = [mask] if split is None or lo != 16 else [mask & split, mask & ~split]
        for subset in subsets:
            ax.plot(x, np.where(subset, y, np.nan), color=color, lw=lw, marker=".", ms=2.5)


def profile(row, trials, out):
    fig, axes = plt.subplots(2, 1, figsize=(10.7, 5.2), sharex=True)
    fig.subplots_adjust(left=.125, right=.965, top=.79, bottom=.16, hspace=.45)
    cond, color = ARMS[row.condition]
    fig.suptitle(f"{row.fish}   ·   {cond}   ·   {row.series}", y=.965, x=.125, ha="left",
                 fontsize=17, color=INK, fontweight="bold")
    fig.text(.125, .875, "Dots show individual cues. Lines summarize neighboring measured cues. Blue marks Test 1–5.", fontsize=9)
    x = trials.trial.to_numpy()
    for ax, (raw, fitted, title, units) in zip(axes, ENDPOINTS):
        paint_phase(ax)
        ax.axhline(0, color="#8f9ea5", ls=":", lw=.9, zorder=-1)
        ax.set_title(title, fontsize=11, loc="left", pad=5, color=INK)
        ax.set_ylabel(units, fontsize=9)
        y = trials[raw].to_numpy(dtype=float)
        ax.scatter(x, y, s=12, color="#596d76", alpha=.72, linewidths=0, zorder=2)
        lines(ax, x, trials[fitted], color, trials.post_pairing.eq(True).to_numpy())
        if not np.isfinite(y).any():
            ax.text(.5, .76, "No measured cue–baseline contrasts", ha="center",
                    va="center", transform=ax.transAxes, fontsize=10)
        else:
            missing = ~np.isfinite(y)
            ax.plot(x[missing], np.full(missing.sum(), .025), "|", color="#9babad",
                    ms=4, transform=ax.get_xaxis_transform())
    axes[-1].set_xlabel("Scheduled cue number")
    fig.savefig(out, dpi=145)
    plt.close(fig)


def cohorts(points, roster, out):
    series = sorted(roster.series.unique())
    fig, axes = plt.subplots(4, len(series), figsize=(11, 6.7), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [3.3, 1, 3.3, 1]})
    fig.subplots_adjust(left=.12, right=.98, bottom=.115, top=.79, hspace=.48, wspace=.20)
    fig.suptitle("Swimming vigor and time spent still during Delay conditioning", x=.12, ha="left",
                 y=.97, fontsize=17, color=INK, fontweight="bold")
    fig.text(.12, .91, "Median across the fish with a local curve at that cue. Lower strips count the fish contributing.", fontsize=10)
    x = np.arange(5, 95)
    exported = []
    for j, s in enumerate(series):
        axes[0, j].set_title(f"{s} series", fontsize=12, fontweight="bold", loc="left", pad=8)
        for k, (_, smooth, _, units) in enumerate(ENDPOINTS):
            curve_ax, count_ax = axes[2*k:2*k+2, j]
            for ax in (curve_ax, count_ax):
                paint_phase(ax)
            curve_ax.axhline(0, color="#808d93", ls=":", lw=.8)
            for arm, (_, color) in ARMS.items():
                values = points[points.condition.eq(arm) & points.series.eq(s)]
                table = values.groupby("trial")[smooth].agg(["median", "count"]).reindex(x)
                lines(curve_ax, x, table["median"], color)
                lines(count_ax, x, table["count"].fillna(0), color, lw=1.2)
                exported.append(table.reset_index().assign(series=s, condition=arm, endpoint=smooth))
            count_ax.set_ylim(bottom=-.5)
            if j == 0:
                measure = "Vigor" if k == 0 else "Stillness"
                curve_ax.set_ylabel(f"{measure}\n({units})", fontsize=9)
                count_ax.set_ylabel("Fish", fontsize=8)
    for i in range(4):
        ymin = min(ax.get_ylim()[0] for ax in axes[i])
        ymax = max(ax.get_ylim()[1] for ax in axes[i])
        for ax in axes[i]:
            ax.set_ylim(ymin, ymax)
    for ax in axes[-1]:
        ax.set_xlabel("Scheduled cue number", fontsize=9)
    handles = [Line2D([], [], lw=2.5, color=c, label=name) for name, c in ARMS.values()]
    fig.legend(handles=handles, ncol=2, loc="upper right", bbox_to_anchor=(.98, .883),
               frameon=False, fontsize=9)
    fig.text(.12, .855, "Pre 5–14     Training 15–64     Test 65–94     Early Test shaded", fontsize=9, color=INK)
    fig.savefig(out / "group-curves.png", dpi=150)
    plt.close(fig)
    pd.concat(exported).to_csv(out / "group-curves.csv", index=False)


def pretty(value, decimals=2):
    return "—" if pd.isna(value) else f"{value:.{decimals}f}"


def intro(population, silence, contrasts, run):
    names = {"immobility": "Time still (pp)", "vigor": "Vigor (ln units)"}
    lines = []
    early = population[(population.series == "all") & (population.phase == "test")
                       & (population.quantity == "smooth_change_from_pre")]
    for endpoint in ("vigor", "immobility"):
        vals = []
        for arm in ARMS:
            matched = early[early.condition.eq(arm) & early.endpoint.eq(endpoint)]
            if len(matched) != 1:
                raise ValueError(f"Missing unique group estimate: {endpoint}, {arm}")
            row = matched.iloc[0]
            vals.append(f"{pretty(row['median'], 3 if endpoint == 'vigor' else 2)} ({int(row['n'])}/{int(row['inventory'])} fish)")
        lines.append("| " + " | ".join([names[endpoint], *vals]) + " |")
    stops = silence[silence.series.eq("all") & silence.phase.eq("test")].set_index("condition")
    days = contrasts[contrasts.endpoint.eq("immobility") & contrasts.phase.eq("test")
                     & contrasts.quantity.eq("smooth_change_from_pre")].set_index("series")
    return f"""# How did swimming vigor and time spent still change across Delay cues?

Every inventoried fish appears in the selector. Each panel shows the difference between the cue and the immediately preceding baseline on that trial. A downward shift in vigor means slower swimming during the cue. An upward shift in stillness means a larger share of tracked time spent still during the cue. A moving or still fish can contribute to the stillness curve. Speed while swimming requires measured movement.

## Individual fish

<!-- selector -->

The opening example, 20221117_08, stayed still throughout each of the five early Test cues. Four followed a baseline with movement and one followed a baseline already entirely still. It has no cue-period swimming speed on those five cues. [Open this example as a PNG](profiles/20221117_08.png)

## Time course in each recording series

![Median of individual smooth curves by arm and recording series, with the number contributing at each cue](group-curves.png)

The colored lines summarize the fish whose local curves reach that cue. The fish contributing to a line can change along the time axis. Each fish contributes once per cue. The lower strips show those counts. The paired and unpaired groups are plotted separately in each series. [Values behind the group plot](group-curves.csv)

## Early Test relative to late Pre

For each fish, take its median smoothed contrast over Test cues 1–5 and subtract its median smoothed contrast over late Pre. The table gives the median of those within-fish changes, combining the two series. A negative vigor change or a positive stillness change indicates a shift toward cue-related suppression. The fraction in parentheses counts fish with curve support in both periods over the full inventory. Each fish counts once.

| Within-fish change | Paired Delay | Unpaired |
|---|---:|---:|
{chr(10).join(lines)}

Across {int(days.loc['all','days'])} recording days with comparable paired and unpaired fish, the mean paired-minus-unpaired difference in the early-Test stillness change was {days.loc['all','mean_day_difference']:.2f} percentage points. The difference was {days.loc['2022','mean_day_difference']:.2f} points in 2022 and {days.loc['2024','mean_day_difference']:.2f} in 2024. The comparison gives equal weight to recording days and matches fish by series, dose and schedule.

Among early Test trials with movement before the cue, paired fish stayed entirely still during {int(stops.loc['Delay','baseline_motion_then_cue_quiet'])}/{int(stops.loc['Delay','baseline_motion_trials'])} cues across {int(stops.loc['Delay','fish_with_baseline_motion_then_cue_quiet'])} fish. Unpaired controls did so during {int(stops.loc['Control','baseline_motion_then_cue_quiet'])}/{int(stops.loc['Control','baseline_motion_trials'])} cues across {int(stops.loc['Control','fish_with_baseline_motion_then_cue_quiet'])} fish. A further {int(stops.loc['Delay','baseline_and_cue_quiet'])} paired and {int(stops.loc['Control','baseline_and_cue_quiet'])} unpaired trials were entirely still in both windows. [Stillness transition counts]({(run/'population/silence.csv').as_uri()})

[Population summaries by arm and series]({(run/'population/arm-summary.csv').as_uri()}) · [Matched comparisons across recording days]({(run/'population/contrasts.csv').as_uri()})

## Measurements and gaps

On each measurable trial, vigor is median log positive swimming speed during the cue minus its counterpart just before the cue. Stillness is the percentage of valid tracked time without detected tail movement. Subtracting the pre-cue percentage from the cue percentage gives the stillness contrast in percentage points. For a fish still throughout both windows, this contrast is zero and cue stillness is 100%. The trial table shows both absolute percentages.

Each smooth uses the median within two cue positions on either side, with at least three contiguous measured cues. Short runs retain their dots. Smoothing restarts across missing trials and at phase boundaries, including after Test cue 5. Tracking gaps leave an empty value. Both windows require at least 90% tracking under the corrected timing and shock rules. The vigor contrast additionally requires movement during at least 10% of each window. These are trial measurement rules. Fish remain visible even with no measurable curves.

[Trial measurements]({(run/'points.csv').as_uri()}) · [Fish measurements and coverage]({(run/'fish.csv').as_uri()}) · [Numerical run record]({(run/'manifest.json').as_uri()}) · [Editable guide](study.md)
"""


def selector(roster, points):
    fields = ["trial", "phase", "vigor_log", "vigor_smooth_log", "immobility_pp",
              "immobility_smooth_pp", "baseline_still_fraction", "cue_still_fraction",
              "tracking_reason", "vigor_reason"]
    cases = {}
    options = []
    for fish, part in points.groupby("fish", sort=True):
        row = roster.loc[fish]
        label = f"{fish} · {ARMS[row.condition][0]}"
        options.append(f'<option value="{fish}">{html.escape(label)}</option>')
        trial_data = part[fields].copy()
        trial_data[["baseline_still_fraction", "cue_still_fraction"]] *= 100
        values = json.loads(trial_data.to_json(orient="values", double_precision=4))
        cases[fish] = {"series": str(row.series), "arm": ARMS[row.condition][0], "rows": values}
    data = json.dumps(cases, ensure_ascii=True).replace("</", "<\\/")
    headers = ("Cue", "Phase", "Vigor", "Smoothed vigor", "Stillness Δ (pp)", "Smoothed Δ (pp)",
               "Baseline still (%)", "Cue still (%)", "Tracking / movement observation", "Vigor observation")
    return (f'<label for="fish">Choose a fish </label><select id="fish">{"".join(options)}</select>'
            f'<p id="coverage"></p><img id="profile" src="profiles/{EXAMPLE}.png" alt="Individual vigor and immobility curves">'
            f'<p><a id="download" href="profiles/{EXAMPLE}.png">Open this fish’s PNG</a></p>'
            '<details><summary>Inspect all scheduled trials</summary><div class="table-wrap"><table><thead><tr>'
            + "".join(f"<th>{h}</th>" for h in headers) + '</tr></thead><tbody id="rows"></tbody></table></div></details>'
            + f'<script type="application/json" id="cases">{data}</script>')


CSS = """*{box-sizing:border-box}body{margin:0;color:#173b40;background:#f1f5f3;font:16px/1.53 'Segoe UI',sans-serif}main{max-width:1050px;margin:auto;padding:2rem clamp(1rem,4vw,3rem);background:white}h1{font-size:clamp(2rem,4vw,3rem);line-height:1.13}h2{margin-top:2rem;color:#09594f}img{width:100%;height:auto}a{color:#00675d;overflow-wrap:anywhere}select{font:inherit;padding:.45rem;max-width:100%}.table-wrap{overflow:auto}td,th{padding:.35rem .7rem;border-bottom:1px solid #d5dedb;text-align:left}th{background:#edf4f1}table{border-collapse:collapse;font-size:.92rem}details{margin:1rem 0}summary{cursor:pointer}figure{margin:0}figcaption{font-size:.92rem}nav{display:flex;flex-wrap:wrap;gap:1rem}@media print{body,main{background:white;padding:0}nav,select,label,details{display:none}img,table{break-inside:avoid}}"""
JS = """const cases=JSON.parse(document.querySelector('#cases').textContent),select=document.querySelector('#fish');
function show(){const id=select.value,p=cases[id];document.querySelector('#profile').src='profiles/'+id+'.png';
document.querySelector('#download').href='profiles/'+id+'.png';document.querySelector('#profile').alt='Swimming vigor and time still across cues for '+id;
const count=i=>p.rows.filter(r=>r[i]!==null).length;
document.querySelector('#coverage').textContent=p.series+' · '+p.arm+' · Cues with a measurement: vigor '+count(2)+' of '+p.rows.length+', time still '+count(4)+' of '+p.rows.length+'.';
const body=document.querySelector('#rows');body.replaceChildren();for(const r of p.rows){const tr=body.insertRow();for(const value of r)tr.insertCell().textContent=value??'—';}}
select.value=cases[location.hash.slice(1)]?location.hash.slice(1):'20221117_08';select.addEventListener('change',show);show();"""


def publish(run, out):
    manifests = [run/"manifest.json", run/"population/manifest.json"]
    bindings = {str(path): digest(path) for path in manifests}
    tables = {}
    for folder, manifest, names in [(run, manifests[0], ("points", "fish")),
                                     (run/"population", manifests[1], ("arm-summary", "contrasts", "silence"))]:
        registry = json.loads(manifest.read_text(encoding="utf-8-sig"))
        for name in names:
            path = folder / f"{name}.csv"
            if registry["files"][path.name] != digest(path):
                raise ValueError(f"Unverified inputs in {path}")
            tables[name] = pd.read_csv(path, dtype={"series":str,"fish":str})
    roster = tables["fish"].set_index("fish", verify_integrity=True).sort_index()
    points = tables["points"].sort_values(["fish","trial"])
    if set(roster.index) != set(points.fish) or points.duplicated(["fish","trial"]).any():
        raise ValueError("Invalid fish roster or duplicate trial")
    if not points.groupby("fish").trial.apply(lambda x: x.tolist() == list(range(5,95))).all():
        raise ValueError("Unexpected scheduled trial grid")
    out.mkdir()
    images = out / "profiles"
    images.mkdir()
    apply_theme(profile="nature-main")
    plt.rcParams.update({"figure.constrained_layout.use":False,"figure.autolayout":False,
                         "savefig.bbox":None,"font.family":"DejaVu Sans"})
    cohorts(points, roster, out)
    for fish, part in points.groupby("fish"):
        if not fish.replace("_","").isdigit():
            raise ValueError("Invalid acquisition ID")
        profile(roster.loc[[fish]].reset_index().iloc[0], part, images / f"{fish}.png")
    md = out/"study.md"
    case = points[points.fish.eq(EXAMPLE) & points.trial.between(65,69)]
    assert case.cue_fully_still.sum()==5 and case.stop_after_swimming.sum()==4 and case.already_still.sum()==1
    assert case.vigor_log.isna().all()
    md.write_text(intro(tables["arm-summary"], tables["silence"], tables["contrasts"], run), encoding="utf-8")
    pandoc = shutil.which("pandoc")
    if not pandoc:
        import pypandoc
        pandoc = pypandoc.get_pandoc_path()
    body = subprocess.check_output([pandoc, "-f", "gfm", "-t", "html5", str(md)], encoding="utf-8")
    assert body.count("<!-- selector -->") == 1
    body = body.replace("<!-- selector -->", selector(roster, points))
    nav = '<nav><a href="#individual-fish">Find a fish</a><a href="#time-course-in-each-recording-series">Compare groups</a><a href="#early-test-relative-to-late-pre">Early Test results</a></nav>'
    (out/"study.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Delay vigor and immobility</title><style>'+CSS+'</style><main>'+nav+body+'</main><script>'+JS+'</script></html>', encoding="utf-8")
    shutil.copyfile(__file__,out/Path(__file__).name)
    if any(digest(Path(path)) != sha for path,sha in bindings.items()):
        raise ValueError("Inputs changed during rendering")
    files = {path.relative_to(out).as_posix():digest(path) for path in sorted(out.rglob("*")) if path.is_file()}
    record = {"inputs":bindings, "files":files, "example":EXAMPLE, "profiles":len(roster)}
    (out/"study-manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(f"Published {len(roster)} profiles, source {files['study.md']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--out",type=Path,default=STUDY)
    args = parser.parse_args()
    args.run = canonical_pc_reference(args.run)
    args.out = relocated_external_directory(args.out, for_write=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        dest=Path(stage)/"reader"
        publish(args.run.resolve(), dest)
        dest.rename(args.out)
