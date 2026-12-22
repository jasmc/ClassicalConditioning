"""Publish an offline atlas from saved, authenticated Delay trajectory results."""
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
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.pc_working_storage import LOGICAL_HOME, TECHNICAL, canonical_pc_reference, DIGESTED, data_root, recorded_input_hash
from classical_conditioning.figures.theme import apply_theme


NAME = "delay-trajectory-band-20261207-v1"
RUN = data_root(DIGESTED) / "paper-behavioral-reanalysis" / NAME
STUDY = Path(LOGICAL_HOME) / TECHNICAL / "figures/figure-03/assembly/studies/learning-performance" / NAME
EXAMPLES = ("20221115_01", "20221117_04")
PHASES = [("Pre", 5, 14), ("Train", 15, 64), ("Test", 65, 94)]
INK, FISH, LIMIT, CONTROL, SHADE = "#1d3842", "#006e66", "#a2481e", "#8d9ba4", "#fcf0e7"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids(value):
    return str(value).split("|") if pd.notna(value) and str(value) else []


def call_text(assessable, flagged):
    return ("Flagged" if flagged else "Below rule") if assessable else "Open"


def draw(fish, points, all_points, path):
    fig, ax = plt.subplots(figsize=(11.5, 4.65))
    fig.subplots_adjust(left=.095, right=.90, top=.79, bottom=.26)
    ax.set_xlim(4, 95)
    centered = pd.notna(fish.pre_center)
    ax.axvspan(64.5, 69.5, color="#eaf3f7", zorder=-4)
    ax.axhline(0, color="#8f9a9d", lw=.9, ls=":", zorder=-2)
    for boundary in (14.5, 64.5):
        ax.axvline(boundary, color="#c2cacc", lw=.8)
    for title, x in [("Pre", 9.5), ("Training", 39), ("Test", 79.5)]:
        ax.text(x, 1.035, title, transform=ax.get_xaxis_transform(), ha="center", fontsize=9, color=INK)
    refs = ids(fish.reference_ids)
    background_ids = refs if refs else ids(fish.center_ids)
    if centered:
        for ref in background_ids:
            control = all_points[ref]
            for phase, lo, hi in PHASES[1:]:
                values = control.reindex(range(lo, hi + 1)).smooth
                ax.plot(values.index, values, color=CONTROL, lw=.7, alpha=.56, zorder=-1)
    for phase, lo, hi in PHASES:
        g = points.reindex(range(lo, hi + 1))
        value = g.centered if centered else g.raw
        before = g.reason.eq("before prior pairing/opportunity")
        ax.scatter(g.index[~before], value[~before], s=12, color=INK, linewidths=0, zorder=4)
        ax.scatter(g.index[before], value[before], s=18, edgecolors=INK, facecolors="none",
                   linewidths=.9, zorder=4)
        if phase != "Pre" and centered:
            ax.plot(g.index, g.smooth, color=FISH, lw=2, marker=".", ms=2.6, zorder=3)
        if phase == "Train" and centered:
            ax.plot(g.index, g.control_center, color="#60696b", lw=1.1, ls="--", zorder=1)
            ax.plot(g.index, g.lower, color=LIMIT, lw=1.5, zorder=2)
            crossed = g.crossing.eq(True)
            ax.scatter(g.index[crossed], g.smooth[crossed], marker="o", s=27, c=LIMIT,
                       edgecolors="white", linewidths=.5, zorder=5)
        missing = value.isna()
        ax.plot(g.index[missing], np.full(missing.sum(), .015), "|", color="#6e777b",
                markersize=4, markeredgewidth=.9, transform=ax.get_xaxis_transform(), zorder=5)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(min(y_min, -.075), max(y_max, .075))
    train = points.reindex(range(15, 65))
    if train.lower.notna().any() and centered:
        ax.fill_between(train.index, ax.get_ylim()[0], train.lower.to_numpy(dtype=float), color=SHADE, zorder=-3)
    if centered:
        ref = fish.pre_center
        secondary = ax.secondary_yaxis("right", functions=(lambda y: y + ref, lambda y: y - ref))
        secondary.set_ylabel("Cue minus baseline (ln units)", fontsize=9)
        secondary.tick_params(labelsize=8)
    if points.raw.notna().sum() == 0:
        ax.text(.5, .61, "No measurable trial vigor in the saved series", ha="center",
                transform=ax.transAxes, fontsize=11, color=INK)
    ax.set_xlabel("Scheduled cue number", fontsize=9)
    ax.set_ylabel("Change from own Pre (ln units)" if centered else "Cue minus baseline (ln units)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xticks([5, 15, 25, 35, 45, 55, 65, 75, 85, 94])
    arm = "Paired Delay" if fish.condition == "Delay" else "Unpaired control"
    fig.text(.095, .95, f"{fish.fish}   ·   {arm}   ·   {fish.series}", fontsize=15, color=INK, weight="bold")
    subtitle = ("Downward change indicates greater cue-related slowing relative to this fish’s Pre."
                if centered else "Too few usable Pre trials to center this fish. Dots show uncentered trial contrasts.")
    fig.text(.095, .89, subtitle, fontsize=9.5, color=INK)
    keys = [Line2D([], [], lw=0, marker=".", color=INK, label="Observed trial"),
            Line2D([], [], color=FISH, lw=2, label="Focal fish smooth"),
            Line2D([], [], color=CONTROL, lw=.9, label="Matched controls"),
            Line2D([], [], color="#60696b", lw=1.1, ls="--", label="Control center"),
            Patch(facecolor=SHADE, edgecolor=LIMIT, label="Below training limit"),
            Line2D([], [], color=LIMIT, lw=0, marker="o", ms=5, label="Crossing"),
            Line2D([], [], color="#6e777b", lw=0, marker="|", ms=6, label="Missing trial"),
            Patch(facecolor="#eaf3f7", label="Test 1–5")]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .035), ncol=4, frameon=False,
               fontsize=8.5, handlelength=2.2, columnspacing=2)
    fig.savefig(path, dpi=135, bbox_inches=None, facecolor="white")
    plt.close(fig)


def summary_table(fish):
    lines = ["| Rule | Paired Delay | Unpaired control |",
             "|---|---:|---:|"]
    for field, title in [("training", "Trajectory crossed during training"),
                         ("repeat", "Repeated early-Test suppression"),
                         ("joint", "Training crossing and repeated early Test")]:
        values = []
        for arm in ("Delay", "Control"):
            group = fish[fish.condition.eq(arm)]
            assessed = group[f"{field}_assessable"].eq(True)
            flags = group[f"{field}_flag"].eq(True)
            if (flags & ~assessed).any():
                raise ValueError(f"{field} flag outside assessable fish")
            values.append(f"{int(flags.sum())}/{int(assessed.sum())} of {len(group)} inventoried")
        lines.append(f"| {title} | {' | '.join(values)} |")
    return "\n".join(lines)


def validation_text(run, fish, manifests):
    observed = {}
    for folder, field, names in [
            ("validation", "output", ["simulation.csv"]),
            ("crosswalk", "files", ["comparison.csv", "alternative-center-days.csv"])]:
        manifest_path = run / folder / "manifest.json"
        manifests[str(manifest_path)] = digest(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if recorded_input_hash(manifest["inputs"], run / "manifest.json") != digest(run / "manifest.json"):
            raise ValueError(f"{folder} was run against a different primary analysis")
        for name in names:
            path = run / folder / name
            if digest(path) != manifest[field][name]:
                raise ValueError(f"Unverified evidence {path}")
            observed[name] = pd.read_csv(path)
    zero_path = run / "zero-center-fish.csv"
    if digest(zero_path) != json.loads((run / "manifest.json").read_text())["files"][zero_path.name]:
        raise ValueError("Unverified zero-center sensitivity")
    zero = pd.read_csv(zero_path).query("condition == 'Delay' and joint_assessable")
    sim = observed["simulation.csv"].query("series == 2022").set_index(["condition", "scenario", "metric"])
    def rate(arm, scenario, metric):
        row = sim.loc[arm, scenario, metric]
        return f"{row.fraction:.1%} ({int(row.fish_runs_positive):,}/{int(row.fish_runs_assessed):,} fish-runs)"
    positive = fish[fish.condition.eq("Delay") & fish.joint_flag.eq(True)]
    rotations = observed["alternative-center-days.csv"]
    rotations = rotations[rotations.fish.isin(positive.fish) & rotations.training_call.ne("open")]
    stable = [f for f, g in rotations.groupby("fish") if g.training_call.eq("flag").all()]
    common = observed["comparison.csv"].query("first == 'WIP' and second == 'Test + trajectory'").set_index("condition")
    def compare(arm):
        row = common.loc[arm]
        return f"{row.both+row.first_only}/{row.shared} for WIP and {row.both+row.second_only}/{row.shared} for Test plus trajectory"
    return f"""### How stable are these calls?

With the control center fixed at zero, {int(zero.joint_flag.eq(True).sum())}/{len(zero)} assessable paired fish met both criteria. Rotating which eligible day supplied the control center left {', '.join(stable)} flagged in every assessable allocation among the {len(positive)} primary joint positives. For fish 20221117_11, the observed Pre range extends to approximately {fish.set_index('fish').loc['20221117_11','pre_low']:.2f} ln units below its own median. A return inside that range can still represent appreciable slowing.

On fish assessable under both methods, the paired comparison was {compare('Delay')}. In controls it was {compare('Control')}. [Common-fish calls]({(run/'crosswalk/comparison.csv').as_uri()}) · [Reference-day rotations]({(run/'crosswalk/alternative-center-days.csv').as_uri()}) · [Zero-center calls]({zero_path.as_uri()})

### Can the search locate a known interruption?

Across 512 simulated datasets per scenario, the matched 2022 control trajectories with serial and recording-day drift crossed the training limit in {rate('Control','null_serial_day_drift','any_episode')}. In paired trajectories with a planted 0.25-ln interruption, the search located suppression in both windows plus an observed return in {rate('Delay','interrupted','interrupted_pattern_located')}. Masking all middle-window measurements yielded {rate('Delay','interrupted_masked_middle','interrupted_pattern_located')}. These experiments retain the observed eligibility masks. Repeated fish-runs measure performance under those simulation assumptions. [Simulation results]({(run/'validation/simulation.csv').as_uri()}) · [Design and independent replay]({(run/'validation/manifest.json').as_uri()})"""


def page_text(fish, run, checks):
    return f"""# Where does each Delay fish show cue-related slowing?

Select a fish to see its measured trials, the supported parts of its trajectory and the behavior of comparable unpaired fish. Downward movement on the left axis means a stronger shift toward cue-related slowing than this fish usually showed before pairing.

<!-- explorer -->

## Reading the trajectory

Each dot gives the cue-period minus baseline median log positive swimming speed for one measurable trial. Open dots mark measurable training cues before the first pairing or matched opportunity. The left axis subtracts the fish’s median contrast on Pre cues 10–14. Zero is that fish’s late-Pre reference. The right axis puts the same dots back in their original cue-minus-baseline units. When there is insufficient late Pre, only the uncentered measurement can be displayed. Tick marks along the bottom show trials without a plotted measurement. A well-tracked fish can stop swimming and have undefined swimming vigor.

At each supported training or Test cue, the green line gives the median of at least three contiguous measured cues within two positions on either side. An unmeasured cue breaks support. The gray traces show actual individual matched controls, each centered on its own Pre. The viewer identifies cases where only center-fitting controls are available for the background. The orange lower limit applies to the entire training search. A crossing requires the focal smooth to fall below both this limit and zero. Adjacent crossing cues form one episode. Between episodes, three consecutive supported smooths inside the fish’s own observed late-Pre range count as a descriptive return. A gap leaves the path through it unknown. The pale blue region contains Test cues 1–5. The green Test smooth uses the Test phase descriptively. The independent repeated-Test decision uses the first five cues.

[Paired example PNG](profiles/{EXAMPLES[0]}.png) · [Unpaired example PNG](profiles/{EXAMPLES[1]}.png) · [Earlier walkthrough fish](profiles/20240607_01.png)

## What did the rule flag?

Entries give **flagged / assessable**, followed by the full acquisition inventory. Each rule has its own denominator. An open assessment can reflect missing observations or a small reference set.

{summary_table(fish)}

The recording day of the focal fish is withheld. A single prespecified matched day supplies the control center. Other eligible matched controls each contribute their largest downward deviation across all their supported training cues. The lower limit uses the rank for a 90% one-sided individual-trajectory prediction band, which needs at least nine calibration fish. Different observation masks and recording-day dependence affect how well that nominal level transfers. The observed control fraction describes these unpaired recordings. An individual paired fish’s unpaired outcome is unknown.

{checks}

## Evidence

[Every fish]({(run/'fish.csv').as_uri()}) · [Trial values and band]({(run/'points.csv').as_uri()}) · [Training episodes]({(run/'episodes.csv').as_uri()}) · [Numerical run and definitions]({(run/'manifest.json').as_uri()}) · [Editable guide](study.md)
"""


CSS = """
*{box-sizing:border-box}body{margin:0;color:#1b3440;background:#f1f5f4;font:16px/1.5 'Segoe UI',sans-serif}
main{max-width:1180px;margin:auto;background:#fff;padding:1.6rem clamp(1rem,4vw,3rem) 3rem}
h1{font-size:clamp(1.85rem,4vw,3rem);line-height:1.12;max-width:23em}h2{font-size:1.4rem;margin-top:1.9rem}
a{color:#006762}select{font:inherit;padding:.45rem;max-width:100%}img{width:100%;height:auto;display:block}
.tools{display:flex;flex-wrap:wrap;gap:.45rem}.tools button{font:inherit;font-size:.88rem;color:#09564f;background:#eef5f2;border:1px solid #adccc2;padding:.28rem .65rem;border-radius:4px;cursor:pointer}
section{padding:1rem clamp(.35rem,2vw,1.3rem);border:1px solid #c5d5d2;border-radius:6px}
table{display:block;max-width:100%;overflow:auto;border-collapse:collapse}td,th{text-align:left;padding:.45em .65em;border-bottom:1px solid #c7d7d4}
th{background:#edf4f2}p,li,a{overflow-wrap:anywhere}#outcome{font-weight:600}#details{color:#41575e}
@media print{body,main{background:white;padding:0}select,label,.tools{display:none}section{break-inside:avoid}a{color:inherit}}
"""

JS = """
const source=JSON.parse(document.getElementById('cases').textContent);
const select=document.getElementById('fish'), image=document.getElementById('trajectory');
function show(){
  const c=source[select.value];
  image.src='profiles/'+select.value+'.png';
  image.alt=select.value+' '+c.arm+' trajectory with observed trials, controls and training band where assessable';
  document.getElementById('outcome').textContent=c.outcome;
  document.getElementById('details').textContent=c.details;
  document.getElementById('episodes').textContent=c.episodes;
  document.getElementById('download').href=image.src;
  document.getElementById('reference-fish').textContent=c.references;
  const body=document.getElementById('trial-rows');
  body.replaceChildren();
  for(const values of c.trials){
    const row=body.insertRow();
    for(const value of values){row.insertCell().textContent=value??'—';}
  }
}
select.addEventListener('change',show);
for(const button of document.querySelectorAll('button[data-fish]')){
  button.addEventListener('click',()=>{select.value=button.dataset.fish;show()});
}
show();
"""


def make_explorer(fish, episodes, all_points):
    data = {}
    options = []
    for row in fish.sort_values(["condition", "fish"]).itertuples():
        name = row.fish
        arm = "Paired Delay" if row.condition == "Delay" else "Unpaired control"
        selected = " selected" if name == EXAMPLES[0] else ""
        options.append(f'<option value="{html.escape(name)}"{selected}>{arm} · {name}</option>')
        matches = episodes[episodes.fish.eq(name)]
        intervals = [f"cue {int(e.start)}" if e.start == e.end else f"cues {int(e.start)}–{int(e.end)}"
                     for e in matches.itertuples()]
        calls = [f"{label} — {call_text(getattr(row, field+'_assessable'), getattr(row, field+'_flag'))}"
                 for field, label in [("training", "Training"), ("repeat", "Early Test"), ("joint", "Both")]]
        details = (f"{int(row.n_pre)} usable late-Pre trials · {int(row.reference_n)} calibration controls"
                   f" · {int(row.n_searchable)} training centers with focal/reference overlap")
        if not ids(row.reference_ids) and ids(row.center_ids):
            details += f" · gray lines show {len(ids(row.center_ids))} center-fitting controls"
        if pd.notna(row.reason):
            details += f" · {row.reason}"
        timing = "Observed crossing intervals: " + ", ".join(intervals) if intervals else (
            "No crossing detected on the assessable portion." if row.training_assessable
            else "Training crossing assessment is open.")
        if pd.notna(row.recovery):
            timing += f" Recovery assessment: {row.recovery}."
        trial_rows = []
        if name in all_points:
            for trial in all_points[name].itertuples():
                values = [trial.raw, trial.centered, trial.smooth, trial.control_center, trial.lower]
                trial_rows.append([int(trial.Index), trial.phase,
                                   *(round(float(value), 4) if pd.notna(value) else None for value in values),
                                   trial.reason, "Crossing" if trial.crossing == True else ""])
        ref_list = ", ".join(ids(row.reference_ids)) or "none"
        fit_list = ", ".join(ids(row.center_ids)) or "none"
        data[name] = dict(arm=arm, outcome="   |   ".join(calls), details=details, episodes=timing,
                          references=f"Calibration fish: {ref_list}. Center-fitting fish: {fit_list}.",
                          trials=trial_rows)
    payload = json.dumps(data, ensure_ascii=True).replace("</", "<\\/")
    jumps = [(EXAMPLES[0], "Paired example"), (EXAMPLES[1], "Unpaired example"),
             ("20240607_01", "Earlier walkthrough")]
    flagged = fish[fish.training_flag.eq(True)].sort_values("fish")
    if not flagged.empty:
        jumps.append((flagged.iloc[0].fish, "Example selected for a crossing"))
    buttons = " ".join(f'<button type="button" data-fish="{f}">{label}</button>' for f, label in jumps)
    return f"""<section><label for="fish">Fish </label><select id="fish">{''.join(options)}</select>
<p class="tools">{buttons}</p>
<p id="outcome"></p><img id="trajectory" src="profiles/{EXAMPLES[0]}.png" alt="Paired example trajectory">
<p id="details"></p><p id="episodes"></p><a id="download" href="profiles/{EXAMPLES[0]}.png">Open this fish’s PNG</a>
<details><summary>Inspect trial values and reference fish</summary><p id="reference-fish"></p>
<table><thead><tr><th>Cue</th><th>Phase</th><th>Cue − baseline</th><th>Shift from Pre</th>
<th>Smoothed shift</th><th>Control center</th><th>Lower limit</th><th>Trial observation</th><th>Episode evidence</th></tr></thead>
<tbody id="trial-rows"></tbody></table></details>
</section><script type="application/json" id="cases">{payload}</script>"""


def publish(run, out):
    run = run.resolve()
    manifest_path = run / "manifest.json"
    manifest_hash = digest(manifest_path)
    inputs = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    inputs = inputs["files"]
    tables = {}
    for name in ("fish", "points", "episodes"):
        filename = f"{name}.csv"
        if digest(run / filename) != inputs[filename]:
            raise ValueError(f"Unverified input {filename}")
        tables[name] = pd.read_csv(run / filename, dtype={"fish": str})
    fish, points, episodes = (tables[key] for key in ("fish", "points", "episodes"))
    before_manifest = run / "before-pairing-manifest.json"
    before_hash = digest(before_manifest)
    supplemental = json.loads(before_manifest.read_text(encoding="utf-8-sig"))
    before_path = run / "points-before-pairing.csv"
    if (supplemental["primary_run_sha256"] != manifest_hash or
            supplemental["files"][before_path.name] != digest(before_path)):
        raise ValueError("Unverified descriptive pre-pairing points")
    before = pd.read_csv(before_path, dtype={"fish": str}).set_index(["fish", "trial"], verify_integrity=True)
    points = points.set_index(["fish", "trial"], verify_integrity=True)
    if (before.eligible_for_training_search.any() or
            not points.loc[before.index, "reason"].eq("before prior pairing/opportunity").all()):
        raise ValueError("Descriptive pre-pairing rows overlap the training search")
    points.loc[before.index, ["raw", "centered"]] = before[["raw", "centered"]]
    points = points.reset_index()
    if fish.fish.duplicated().any() or points.duplicated(["fish", "trial"]).any():
        raise ValueError("Duplicated fish or trial")
    if set(points.fish) - set(fish.fish) or set(episodes.fish) - set(fish.fish):
        raise ValueError("Rows outside the registered inventory")
    if any(not str(f).replace("_", "").isdecimal() for f in fish.fish):
        raise ValueError("Unsupported fish identifier for PNG filename")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Select an empty output for a new publication: {out}")
    photos = out / "profiles"
    photos.mkdir()
    placeholder = points.iloc[:0].set_index("trial")
    all_points = {f: g.set_index("trial").sort_index() for f, g in points.groupby("fish")}
    apply_theme(profile="nature-main")
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.autolayout": False,
                         "savefig.bbox": None, "font.family": "DejaVu Sans"})
    for row in fish.itertuples():
        draw(row, all_points.get(row.fish, placeholder), all_points, photos / f"{row.fish}.png")
    md = out / "study.md"
    checks = {}
    md.write_text(page_text(fish, run, validation_text(run, fish, checks)), encoding="utf-8")
    tool = shutil.which("pandoc")
    if not tool:
        import pypandoc
        tool = pypandoc.get_pandoc_path()
    body = subprocess.check_output([tool, "-f", "gfm", "-t", "html5", str(md)], encoding="utf-8")
    if body.count("<!-- explorer -->") != 1:
        raise ValueError("Missing or repeated explorer placement")
    body = body.replace("<!-- explorer -->", make_explorer(fish, episodes, all_points))
    (out / "study.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Individual Delay trajectories</title><style>' + CSS + '</style><main>' + body +
        '</main><script>' + JS + '</script></html>', encoding="utf-8")
    shutil.copyfile(__file__, out / Path(__file__).name)
    files = {path.relative_to(out).as_posix(): digest(path) for path in sorted(out.rglob("*")) if path.is_file()}
    if (digest(manifest_path) != manifest_hash or digest(before_manifest) != before_hash
            or any(digest(Path(path)) != sha for path, sha in checks.items())):
        raise RuntimeError("The numerical source changed during rendering")
    record = dict(numerical_manifest=str(manifest_path), numerical_sha256=manifest_hash,
                  before_pairing_manifest=str(before_manifest), before_pairing_sha256=before_hash,
                  validation_and_crosswalk_manifests=checks,
                  profiles=len(fish), example_ids=EXAMPLES, files=files,
                  source_sha256=digest(Path(__file__)))
    (out / "study-manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Published {len(fish)} profiles, source {files['study.md']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=STUDY)
    args = parser.parse_args()
    args.run = canonical_pc_reference(args.run)
    args.out = relocated_external_directory(args.out, for_write=True)
    if args.out.exists():
        raise FileExistsError(f"Existing study folder: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".trajectory-atlas-") as staging:
        bundle = Path(staging) / "bundle"
        publish(args.run, bundle)
        bundle.rename(args.out)
