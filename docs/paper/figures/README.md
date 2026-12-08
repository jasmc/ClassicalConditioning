# Paper figures

Open the [PC figure and analysis workspace](<F:/Analysis + Paper/START-HERE.html>) for current figures and the searchable catalogue.

The first paper release covers Figures 1–4. Figure folders are the main workspace; they own panel composition, scientific purpose, legends and unresolved review. Shared methods are linked once.

| Figure | Purpose | Accepted scope |
|---|---|---|
| [Figure 1](figure-01/README.md) | Protocol and individual behavioral examples | A–D, E and F/G/H 1 s medians (2026-10-13); whole assembly not frozen |
| [Figure 2](figure-02/README.md) | Population responses and inference | A pooled 1 s medians (2026-10-14), D/E B and G LogMedian; other panels proposed |
| [Figure 3](figure-03/README.md) | Individual learning and validation | Proposed |
| [Figure 4](figure-04/README.md) | Conditioned-response temporal profiles | Proposed |

- [Figure guide](shared/iteration-workflow.md): task routes, scientific mappings, Nature presentation, layout, guarded publication and freezing.
- [Shared assembly safeguards](shared/assembly-preflight.md)
- [Cross-figure editorial notes](shared/review.md)
- [Exact scientific selections](../../../records/frozen-analyses/selections.md)
- [Methods](../methods/README.md), [decisions](../decisions.md) and [paper-wide review](../review.md)

Current means explicitly selected for a scope, not newest filename. A frozen panel does not freeze its whole assembly. A current presentation draft does not supersede scientific selection. Historical freezes remain accepted evidence within their recorded scope.

On JOAQUIM open **Analysis + Paper → ClassicalConditioning Outputs → START-HERE.html**,
then choose a figure. **Frozen panels** opens the accepted artwork for each listed
scope. For Figure 1 this includes the later Arial presentation for A and the
joint F/G/H row. For Figure 2 it includes A, D, E and G. The working G analysis
is exploratory; use the frozen G link for the accepted LogMedian result. Figures 3
and 4 have working versions and retained alternatives. Within each scope, working
families identify current drafts; other saved versions can be browsed by family.
Figure 4 has separate delay, 3sTrace and full-window working families. A view
without a recorded legend association displays that gap.

The [main-paper collection](main-paper-current-state.json) selects Figures 1 and 2
for one continuous SVG-and-legend HTML. With the [project environment](../../project-maintenance/storage.md#host-configuration-and-verification) active, run `python
scripts/main_paper_figures.py build` before plural paper-figure display requests;
resolve its exact authenticated HTML with `display-target`. Individual figure
and panel requests keep their scoped views. Inclusion is presentation selection,
not a whole-figure scientific freeze.

Supplementary content is grouped by parent figure and owned by [Plan 09](../../../Plans/09_SUPPLEMENTARY_FIGURES.md). Progress belongs only in the [implementation index](../../../Plans/IMPLEMENTATION_STEP_INDEX.md).

Current F/G/H selection: [1 s direct log-frame medians, managua_r](../../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json). The 2026-10-09 V12 source is superseded within F/G/H and remains preserved; no whole-figure freeze is inferred.

Current E selection: [unbinned raw-baseline-scaled traces, 0–5, current F bands](../../../configs/paper-figures/selections/figure1-panel-e-raw-frame-freeze-20261013.json); E only is frozen.

[Review library](review-library.md): direct discussion, Markdown, HTML and alternative-approach links for Figure 2 G/H/I and Figures 3/4, including later SSD-only scientific drafts.
