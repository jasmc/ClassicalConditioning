"""Publish the self-contained scientific report for the Delay stillness experiment."""
import argparse
import html
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.pc_working_storage import LOGICAL_HOME, TECHNICAL, canonical_pc_reference
from classical_conditioning.figures.theme import apply_theme
from scripts.paper.figure_03.delay_stillness import RUN, digest


STUDY = Path(LOGICAL_HOME) / TECHNICAL / "figures/figure-03/assembly/studies/learning-performance" / RUN.name
ARMS = {"Delay": ("Paired Delay", "#006e60"), "Control": ("Unpaired", "#9d4418")}
EXAMPLE = "20221117_08"


def phase_marks(ax):
    ax.axvspan(64.5, 69.5, color="#eaf3f7", zorder=-5)
    for boundary in (14.5, 64.5):
        ax.axvline(boundary, color="#9dabb1", lw=.65, zorder=-3)
    ax.set_xlim(4, 95)
    ax.spines[["top", "right"]].set_visible(False)


def plot_group(p, dest):
    fig, axes = plt.subplots(2, 2, figsize=(10, 4.8), sharex=True, sharey="row",
                             height_ratios=[3, 1], layout="constrained")
    for j, (series, frame) in enumerate(p.groupby("series")):
        ax, count = axes[:, j]
        ax.set_title(f"{series} series")
        for arm, (label, color) in ARMS.items():
            course = frame[frame.condition.eq(arm)].groupby("trial").smooth_pp.agg(["median", "count"])
            for k, (lo, hi) in enumerate([(5, 14), (15, 15), (16, 64), (65, 69), (70, 94)]):
                piece = course.loc[lo:hi]
                ax.plot(piece.index, piece["median"], color=color, lw=2, label=label if k == 0 else None)
                count.plot(piece.index, piece["count"], color=color, lw=1.5)
        phase_marks(ax)
        phase_marks(count)
        ax.axhline(0, color="#88969a", lw=.75, ls=":")
        count.set_xlabel("Scheduled cue")
        count.set_ylim(bottom=-1)
    axes[0, 0].set_ylabel("Cue minus baseline stillness\n(percentage points)")
    axes[1, 0].set_ylabel("Fish")
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle("Cue-related stillness by recording series", fontweight="bold")
    fig.savefig(dest, dpi=145)
    plt.close(fig)


def plot_cases(points, dest):
    dest.mkdir()
    for fish, frame in points.groupby("fish"):
        fig, (absolute, delta) = plt.subplots(2, 1, figsize=(8.8, 4.8), sharex=True, layout="constrained")
        arm, color = ARMS[frame.condition.iat[0]]
        for name, shade, label in [("cue_still_pct", color, "Cue"), ("baseline_still_pct", "#9da8a8", "Baseline")]:
            absolute.scatter(frame.trial, frame[name], s=10, color=shade, label=label, alpha=.72)
        absolute.set_ylim(-5, 105)
        absolute.set_ylabel("Time still (%)")
        absolute.legend(frameon=False, loc="lower left", ncol=2)
        delta.scatter(frame.trial, frame.shift_pp, color="#657478", s=9, alpha=.72)
        for _, piece in frame.groupby("segment", sort=False):
            delta.plot(piece.trial, piece.smooth_pp, lw=2, color=color)
        delta.axhline(0, lw=.7, color="#758988", ls=":")
        delta.set_ylabel("Cue minus baseline\n(percentage points)")
        delta.set_xlabel("Scheduled cue")
        if not frame.shift_pp.notna().any():
            delta.text(.5, .8, "No processed trial measurements", transform=delta.transAxes, ha="center")
        for ax in (absolute, delta):
            phase_marks(ax)
        fig.suptitle(f"{fish}  ·  {arm}  ·  {frame.series.iat[0]}", fontweight="bold")
        fig.savefig(dest / (fish + ".png"), dpi=110)
        plt.close(fig)


def build(run, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = run / "manifest.json"
    source = json.loads(manifest.read_text())
    for name in ("points.csv", "fish.csv", "summary.csv"):
        if digest(run / name) != source["files"][name]:
            raise ValueError(f"Unverified study input {name}")
    p = pd.read_csv(run / "points.csv", dtype={"fish": str})
    fish = pd.read_csv(run / "fish.csv", dtype={"fish": str})
    summary = pd.read_csv(run / "summary.csv", dtype={"series": str})
    overall = summary[summary.series.eq("all") & summary.phase.eq("test")].set_index("condition")
    paired, control = overall.loc["Delay"], overall.loc["Control"]
    text = (f"The median fish showed a {paired.median_change_pp:+.2f}-percentage-point change in paired Delay "
            f"({paired.fish_with_change} fish) and {control.median_change_pp:+.2f} points in unpaired controls "
            f"({control.fish_with_change} fish). Each value compares cue-related stillness during the first five "
            "Test cues with the same fish’s late Pre. Positive values mean the cue was accompanied by more stillness.")
    counts = (f"After some movement during baseline, fish remained still throughout the tracked cue on "
              f"{paired.early_test_baseline_motion_then_quiet}/{paired.early_test_baseline_motion} paired trials "
              f"and {control.early_test_baseline_motion_then_quiet}/{control.early_test_baseline_motion} control trials. "
              f"Another {paired.early_test_quiet_in_both} paired and {control.early_test_quiet_in_both} control "
              "trials were already fully still at baseline and remained still throughout the cue.")
    legend = ("The upper plots show the median across fish with a local curve at that cue. The lower plots show "
              "the number contributing. The vertical lines mark the starts of Training and Test. Blue marks Test cues 1–5.")
    method = ("Stillness is the percentage of valid tracked time with no detected tail movement. The trial contrast "
              "subtracts baseline stillness from cue stillness. Both windows require 90% tracking after the 100 ms margins. "
              "Gray dots show trial contrasts. The colored curve is a median of three to five consecutive observed cues "
              "within two cue positions and stops at gaps and phase boundaries. Each fish’s median during early Test is "
              "compared with its median on late-Pre cues 10–14. These changes describe behavior across these recordings.")
    link = (run / "summary.csv").as_uri()
    title = "Stillness during Delay conditioning"
    markdown = (f"# {title}\n\n{text}\n\n{counts}\n\n![Stillness in both recording series](group-stillness.png)\n\n"
                f"{legend}\n\n## Individual fish\n\n[Browse the fish](study.html#individual) · "
                f"[Example fish](profiles/{EXAMPLE}.png)\n\n## Methods\n\n{method}\n\n[All numerical summaries]({link})\n")
    css = ("body{max-width:980px;margin:auto;padding:1rem;font:17px/1.55 system-ui;color:#243b42}"
           "img{width:100%;height:auto}h1{line-height:1.15}select{font:inherit;max-width:100%}"
           "@media print{select{display:none}figure{break-inside:avoid}}")
    options = "".join(f'<option value="{f.fish}"{" selected" if f.fish==EXAMPLE else ""}>{f.fish} · {ARMS[f.condition][0]}</option>'
                      for f in fish.itertuples())
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>{css}</style><main><h1>{title}</h1><p>{text}</p><p>{counts}</p>'
            f'<img src="group-stillness.png" alt="Cue-related stillness by series"><p>{legend}</p>'
            f'<h2 id="individual">Individual fish</h2><label>Fish <select id="fish">{options}</select></label>'
            f'<img id="profile" src="profiles/{EXAMPLE}.png" alt="Selected fish’s stillness trajectory">'
            f'<h2>Methods</h2><p>{method}</p><p><a href="{html.escape(link)}">Numerical summaries</a> · '
            f'<a href="study.md">Editable study</a></p></main><script>'
            'document.getElementById("fish").onchange=function(){document.getElementById("profile").src="profiles/"+this.value+".png"}'
            '</script></html>')
    apply_theme(profile="nature-main")
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "study"
        dest.mkdir()
        plot_group(p, dest / "group-stillness.png")
        plot_cases(p, dest / "profiles")
        (dest / "study.md").write_text(markdown, encoding="utf-8")
        (dest / "study.html").write_text(page, encoding="utf-8")
        shutil.copyfile(__file__, dest / "reader.py")
        record = {"inputs": {str(manifest): digest(manifest)}, "command": sys.orig_argv,
                  "files": {p.relative_to(dest).as_posix(): digest(p) for p in dest.rglob("*") if p.is_file()}}
        (dest / "study-manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=STUDY)
    args = parser.parse_args()
    args.run = canonical_pc_reference(args.run)

    build(args.run, relocated_external_directory(args.output, for_write=True))
