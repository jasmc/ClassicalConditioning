# Paper figures

Open the [PC figure and analysis workspace](<F:/Analysis + Paper/START-HERE.html>) for current figures and the searchable catalogue.

The first paper release covers Figures 1–4. Figure folders are the main workspace; they own panel composition, scientific purpose, legends and unresolved review. Shared methods are linked once.

| Figure | Purpose | Presentation and open work |
|---|---|---|
| [Figure 1](figure-01/README.md) | Protocol and individual examples | [16 December robust-z-score freeze](figure-01/current-state.json). D and E follow H. |
| [Figure 2](figure-02/README.md) | Population responses | [16 December event windows, v02](figure-02/current-state.json). Presentation frozen, observational analysis provisional. |
| [Figure 3](figure-03/README.md) | Individual expression | [Frozen descriptive Delay display](figure-03/current-state.json). Cohort and learner method open. |
| [Figure 4](figure-04/README.md) | Response timing | Drafts and alternatives. Cohort and individual-learning choices remain open. |

- [Figure guide](shared/iteration-workflow.md): task routes, scientific mappings, Nature presentation, layout, guarded publication and freezing.
- [Shared assembly safeguards](shared/assembly-preflight.md)
- [Cross-figure editorial notes](shared/review.md)
- [Exact scientific selections](../../../records/frozen-analyses/selections.md)
- [Methods](../methods/README.md), [decisions](../decisions.md) and [paper-wide review](../review.md)

Current means explicitly selected for a scope, not newest filename. A frozen panel does not freeze its whole assembly. A current presentation draft does not supersede scientific selection. Historical freezes remain accepted evidence within their recorded scope.

Use the state records above for the full assemblies and matched legends. The browser also preserves earlier panel freezes, working drafts and alternatives. Check their scope before comparing them. Figure 4 has separate Delay, 3 s Trace and full-window families.

The [main-paper collection](main-paper-current-state.json) selects Figures 1 and 2
for one continuous SVG-and-legend HTML. With the [project environment](../../project-maintenance/storage.md#host-configuration-and-verification) active, run `python
scripts/main_paper_figures.py build` before plural paper-figure display requests;
resolve its exact authenticated HTML with `display-target`. Individual figure
and panel requests keep their scoped views. Inclusion is presentation selection,
not a whole-figure scientific freeze.

Supplementary content is grouped by parent figure and owned by [Plan 09](../../../Plans/09_SUPPLEMENTARY_FIGURES.md). Progress belongs only in the [implementation index](../../../Plans/IMPLEMENTATION_STEP_INDEX.md).

Current F/G/H selection: [1 s direct log-frame medians, managua_r](../../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json). The 2026-10-09 V12 source is superseded within F/G/H and remains preserved; no whole-figure freeze is inferred.

Current E selection: [unbinned raw-baseline-scaled traces, 0–5, current F bands](../../../configs/paper-figures/selections/figure1-panel-e-raw-frame-freeze-20261013.json); E only is frozen.

[Review library](review-library.md): direct discussion, Markdown, HTML and alternative-approach links for Figure 2 G/H/I and Figures 3/4, including later retained scientific drafts.
