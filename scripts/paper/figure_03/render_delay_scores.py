"""Render individual expression from the authenticated Delay trial and bin tables."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import numpy as np

from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.theme import apply_theme, mm_to_in


COLORS = {"Delay": "#ec008c", "Control": "#00aeef"}
EPOCHS = ((5, 14), (40, 64))


def example_fish(fish):
    """Choose distinct nearest empirical quartiles, breaking ties by fish ID."""
    scored = fish[fish.condition.eq("Delay") & fish.score.notna()].sort_values("fish")
    if len(scored) < 3:
        raise ValueError("Three distinct scored Delay fish are needed for main examples")
    chosen = []
    for quantile in (.25, .50, .75):
        remaining = scored[~scored.fish.isin(chosen)]
        distances = (remaining.score - scored.score.quantile(quantile)).abs()
        chosen.append(remaining.loc[distances.idxmin(), "fish"])
    return chosen


def score_panel(ax, fish, field, title, xlabel):
    ax.set_title(title, loc="left", weight="bold", pad=5)
    ax.axvline(0, color=".55", lw=.65, ls=":", zorder=0)
    rng = np.random.default_rng(20261205)
    labels = []
    for y, group in enumerate(("Control", "Delay")):
        group_rows = fish[fish.condition.eq(group)].sort_values("fish")
        values = group_rows[field].dropna()
        labels.append(f"{group} ({len(values)}/{len(group_rows)})")
        ax.scatter(values, y + rng.uniform(-.17, .17, len(values)), c=COLORS[group],
                   s=10, marker="o" if group == "Delay" else "D", lw=0, alpha=.72)
        if len(values):
            ax.plot([values.median()] * 2, [y - .23, y + .23], c="black", lw=1.1)
    ax.set(yticks=[0, 1], yticklabels=labels, ylim=(-.45, 1.45), xlabel=xlabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def heatmap(ax, bins, cmap):
    table = bins.pivot(index="trial", columns="bin_start_s", values="robust_z")
    table = table.reindex(index=range(5, 95), columns=range(-20, 20))
    ax.imshow(table.to_numpy(), cmap=cmap, vmin=-2, vmax=2, aspect="auto",
              interpolation="nearest", extent=(-20, 20, 94.5, 4.5))
    for boundary in (14.5, 64.5):
        ax.axhline(boundary, c="white", lw=.45, alpha=.9)
    for boundary in (0, 10):
        ax.axvline(boundary, c="#009d54", lw=.6)
    ax.set(xticks=[-20, 0, 10, 20], yticks=[5, 40, 65, 94], xlabel="Time from CS onset (s)")


def trial_curve(ax, data, field, limit, color):
    ax.axhline(0, c=".55", ls=":", lw=.55)
    for start, end in EPOCHS:
        ax.axvspan(start - .5, end + .5, color="#e5e9ec", zorder=-1, lw=0)
        values = data.loc[data.trial.between(start, end), field].dropna()
        if len(values):
            ax.hlines(values.median(), start, end, color="black", lw=1.15, zorder=4)
    ax.scatter(data.trial, data[field], s=6, c=color, lw=0, alpha=.74)
    ax.set(xlim=(4, 95), xticks=[5, 40, 65, 94], ylim=(-limit, limit),
           xlabel="Scheduled CS trial")
    ax.spines[["top", "right"]].set_visible(False)


def format_score(value, digits=2):
    return f"{value:+.{digits}f}" if np.isfinite(value) else "undefined"


def intensity_scale(fig, rect, cmap):
    ax = fig.add_axes(rect)
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-2, 2), cmap=cmap),
                       cax=ax, orientation="horizontal", ticks=[-2, 0, 2])
    bar.ax.tick_params(labelsize=6, length=2, pad=1)
    bar.outline.set_linewidth(.45)


def render(fish, trials, bins, out):
    """Write the main SVG/PNG and all input fish (including undefined scores) to PDF."""
    out = Path(out)
    if fish.fish.duplicated().any() or trials.duplicated(["fish", "trial"]).any():
        raise ValueError("Nonunique fish/trial key in figure inputs")
    if set(fish.condition) != set(COLORS):
        raise ValueError("Expected Delay and Control")
    examples = example_fish(fish)
    by_fish = fish.set_index("fish")
    observed = trials.groupby("fish", sort=False)
    images = bins.groupby("fish", sort=False)
    shared_limit = max(.25, float(trials.primary_outcome.abs().max()) * 1.04)
    main_limit = max(.25, float(trials.loc[trials.fish.isin(examples), "primary_outcome"].abs().max()) * 1.04)
    movement_limit = max(1, float(trials.movement.abs().max()) * 1.04)
    with mpl.rc_context():
        profile = load_presentation_profile("nature-main")
        theme = apply_theme(profile=profile)
        cmap = mpl.colormaps[theme.intensity_cmap].copy()
        cmap.set_bad(theme.heatmap_bad_color)
        mpl.rcParams.update({"figure.constrained_layout.use": False, "figure.autolayout": False,
                             "savefig.bbox": None, "svg.fonttype": "none"})
        fig = plt.figure(figsize=mm_to_in(183, 166))
        fig.text(.028, .972, "Individual expression during delay conditioning", fontsize=11, weight="bold")
        fig.text(.970, .972, "Exploratory · event-window revision", ha="right", fontsize=7)
        fig.text(.028, .941, "Pre-training (CS 5–14) minus late training (CS 40–64)   ·   Positive values indicate greater suppression during training.", fontsize=6.9)
        for left, field, title, xlabel in (
            (.145, "score", "a   Conditional bout vigor", "Change in response − baseline log vigor"),
            (.645, "movement_score", "b   Time spent moving", "Change in response − baseline movement (pp)"),
        ):
            ax = fig.add_axes([left, .754, .325, .123])
            score_panel(ax, fish, field, title, xlabel)
        fig.text(.028, .682, "Points show individual fish; vertical bars show group medians. Counts give defined scores / processed fish.", fontsize=6)
        fig.text(.028, .650, "Individual Delay fish nearest the quartiles of the conditional vigor score", weight="bold", fontsize=7.6)
        for col, (fish_id, label) in enumerate(zip(examples, ("25th", "50th", "75th"))):
            left = .085 + .328 * col
            row = by_fish.loc[fish_id]
            fig.text(left, .622, f"{'cde'[col]}   Near {label} percentile", fontsize=7.2, weight="bold")
            fig.text(left, .597, str(fish_id) + "   ·   Log-vigor score " + format_score(row.score), fontsize=6.4)
            ax = fig.add_axes([left, .392, .228, .187])
            heatmap(ax, images.get_group(fish_id), cmap)
            if col == 0:
                ax.set_ylabel("CS trial")
            fig.text(left, .311, f"Defined: Pre {row.n_pre}/10   ·   Late {row.n_late}/25", fontsize=6)
            ax = fig.add_axes([left, .147, .228, .145])
            trial_curve(ax, observed.get_group(fish_id), "primary_outcome", main_limit, COLORS["Delay"])
            if col == 0:
                ax.set_ylabel("Response − baseline (ln vigor)")
        intensity_scale(fig, [.085, .047, .17, .009], cmap)
        fig.text(.285, .048, "Heatmap: robust baseline z of log vigor. Black = undefined.", fontsize=6)
        fig.text(.285, .021, "Trial plots: shaded epochs enter the score; black bars show epoch medians.", fontsize=6)
        fig.savefig(out / "figure3.svg")
        fig.savefig(out / "figure3.png", dpi=210)
        plt.close(fig)
        with PdfPages(out / "atlas.pdf") as pdf:
            for fish_id, row in by_fish.sort_values(["condition"], kind="stable").iterrows():
                data = observed.get_group(fish_id)
                fig = plt.figure(figsize=mm_to_in(183, 133))
                fig.text(.06, .925, f"{row.condition}   /   {fish_id}", fontsize=13, weight="bold")
                fig.text(.06, .872,
                         f"Log-vigor score {format_score(row.score)}   ·   Movement score {format_score(row.movement_score, 1)} pp   ·   "
                         f"Defined log-vigor trials: Pre {row.n_pre}/10, late training {row.n_late}/25", fontsize=8)
                ax = fig.add_axes([.09, .26, .33, .495])
                heatmap(ax, images.get_group(fish_id), cmap)
                ax.set(ylabel="CS trial", title="Robust baseline z of bout log vigor")
                intensity_scale(fig, [.13, .12, .23, .017], cmap)
                for bottom, field, title, limit in (
                    (.58, "primary_outcome", "Response − baseline (ln vigor)", shared_limit),
                    (.23, "movement", "Response − baseline movement (pp)", movement_limit),
                ):
                    ax = fig.add_axes([.54, bottom, .41, .18])
                    trial_curve(ax, data, field, limit, COLORS[row.condition])
                    ax.set_title(title, loc="left", pad=3)
                fig.text(.065, .035, "Heatmap black = undefined. Green lines mark CS onset and offset. Shading = scoring epochs; bars = observed medians.", fontsize=6.5)
                pdf.savefig(fig)
                plt.close(fig)
    return examples
