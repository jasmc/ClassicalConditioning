# Figure 1: Protocol and individual behavioral examples

The 16 December freeze covers the full robust-z-score assembly and its panels. Earlier scoped freezes remain documented separately.

The [6 December reanalysis review](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/Figure-1.html>) shows the selected example fish against the 15:33 acquisition snapshot. It includes the matched legend, an editable SVG, a print PDF and the day's per-fish processing comparison.

Use `scripts/figure_working_copy.py display-target` to resolve the frozen SVG and its matching legend. The October approval and November draft are historical. Neither selects the active artwork. Start a separate draft for edits.

- [Earlier review agenda](review.md)
- [Current presentation state](current-state.json): frozen artwork, matching legend and freeze record.
- [Assembly instructions](assembly.md)
- [Editable legend](legend.md)

Scientific authority: [scoped selection index](../../../../records/frozen-analyses/selections.md). Shared definitions: [methods](../../methods/README.md).

## Reviewing the selected version

Check panel placement, the matching legend, the evidence for each claim and
the release record together. In the [December legend](<../../../../../Paper Figures/figure-01/figure-01-robust-z-score-20261216-v01-legend.md>),
H marks the examples in D and E. Use the [scoped state](current-state.json)
for those arrows and any change to the D/E analysis. The earlier agenda uses
older panel labels. Record each concern with the panel, version, evidence,
impact, proposed change and owning plan. Review notes confer no approval.

## Figure 1

A shows preparation/illumination; B shows the four within-trial contingencies; C shows the session timeline; D shows the selected measured tail-angle traces. Their accepted source bytes come from the retained A–D freeze. Older approval dates alone do not make those panels obsolete.

E’s scoped 2026-10-13 freeze uses unbinned raw-baseline-scaled black traces (0–5) and exact rows from frozen source panel F (Delay, displayed as G). The joint [F/G/H definition](panels-f-g-h/README.md#frozen-scientific-definition) owns their processing, eligibility, normalization and display units. E’s current scientific definition is accepted by its separate scoped freeze; D and whole-figure draft changes remain separately recorded in [state](current-state.json).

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
