# Figure 1: Protocol and individual behavioral examples

## Frozen presentation · 16 December

| Scope | Artwork and matching legend | Evidence and methods |
|---|---|---|
| Full figure | [SVG](<../../../../../Paper Figures/figure-01/figure-01-robust-z-score-20261216-v01.svg>) · [Legend](<../../../../../Paper Figures/figure-01/figure-01-robust-z-score-20261216-v01-legend.md>) | [Presentation state](current-state.json) · [Scientific selections](../../../../records/frozen-analyses/selections.md) |
| D/E · Tail angle and vigor | [SVG](<../../../../../Paper Figures/figure-01/frozen-panels/figure-01-panels-d-e-20261215-v02.svg>) · [Legend](<../../../../../Paper Figures/figure-01/frozen-panels/figure-01-panels-d-e-20261215-v02-legend.md>) | [Activity measures and bout detection](../../methods/activity-and-bouts.md) |
| F/G/H · Single-fish heatmaps | [SVG](<../../../../../Paper Figures/figure-01/frozen-panels/figure-01-panels-f-g-h-20261215-v01.svg>) · [Legend](<../../../../../Paper Figures/figure-01/frozen-panels/figure-01-panels-f-g-h-20261215-v01-legend.md>) | [Robust baseline normalization](../../decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps) |

**Reading E and F.** E’s colour strips match the marked trials in H (fixed 3 s Trace).
F shows the control fish. G shows Delay. The earlier E/F index and the signal,
half-second and heatmap-row reviews from 9 October are unavailable at their
original links. The panel groups above use the December mapping.

## Reviewing the selected version

Use `scripts/figure_working_copy.py display-target` to resolve the frozen pair.
Check placement, legend, claim evidence and release record together. Record
each concern with its panel, version, evidence, impact, proposed change and
owning plan. Review notes confer no approval. For edits, start a separate
draft using the [assembly instructions](assembly.md) and [methods](../../methods/README.md).

The [6 December reanalysis review](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/Figure-1.html>)
documents the earlier acquisition snapshot and per-fish comparison. The
[earlier agenda](review.md) uses older panel labels. Keep the [editable legend](legend.md)
separate from the frozen legend above.

## Figure 1

A shows preparation and illumination, B shows the four within-trial contingencies,
C shows the session timeline and D shows the selected tail-angle traces.
The [scoped selection index](../../../../records/frozen-analyses/selections.md)
records the earlier A–D freeze.

The 13 October E freeze used unbinned raw-baseline-scaled black traces (0–5)
and rows from the Delay heatmap (source F, displayed as G). Its scoped
approval and the [October F/G/H definition](panels-f-g-h/README.md#frozen-scientific-definition)
apply to that earlier version. See the [presentation state](current-state.json)
for the December assembly.

## Historical October robust-normalized draft

The 31 October working assembly applies the [standing robust normalization decision](../../decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps)
to F/G/H and the exact linked E colour bands, with a shared dimensionless
colour scale of ±2. E black traces retain their separate raw-frame scaling.
Control displayed trial 12 is undefined because its single baseline bin has
zero MAD. Current state binds the normalized data, numerical checks and browser
review; earlier scoped freezes remain immutable and are not replaced. The
composition descriptions below retain those historical sources; the October
heatmap method is recorded here for comparison.

## Panel composition

For the December freeze use the [frozen presentation and matched legend](current-state.json). D and E follow the 3 s Trace example in H.

### Historical October composition

The table below records the earlier E-to-G mapping. Original F/G/H identifiers map H→F, F→G and G→H in that display.

| Panel | Purpose |
|---|---|
| A | head-fixed preparation, CS, basal illumination and optovin US |
| B | within-trial CS–US protocol contingencies: Delay, 3sTrace, 10sTrace and unpaired control |
| C | across-session protocol, phase trial counts and US pulse durations |
| D | representative measured tail angle for selected fish and trials |
| E | matching frozen frame-vigor with exact selected 1 s Delay heatmap rows (display G) on a separate color scale |
| F | unpaired-control single-fish 1 s baseline-centered direct log-frame median heatmap |
| G | Delay single-fish 1 s baseline-centered direct log-frame median heatmap |
| H | 3sTrace single-fish 1 s baseline-centered direct log-frame median heatmap |

October F/G/H selection: [1 s direct log-frame medians, managua_r](../../../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json). The 2026-10-09 V12 source is superseded within F/G/H and remains preserved; no whole-figure freeze is inferred.

The [25 October reconciliation](../../../../records/figure-reviews/authority-reconciliation-20261025/README.md)
records the recovered H selection, matching caption, source bindings and exact
render-evidence transport. Its current image/legend is an unfrozen example, not
a new scientific freeze.

## Fixed-10sTrace illustrative candidate review

The separate [candidate review](trace10-learner-selection/current-state.json) provisionally recommends 20230309_07 as an illustration; it does not replace selected artwork or freeze a panel. See the [handoff](../../../../records/figure-reviews/figure-01/trace10-learner-handoff-20261020.md).
