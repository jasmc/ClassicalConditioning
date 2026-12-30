# Paper figures

[Frozen Figures 1 and 2 with legends](<../../../../Paper Figures/all-paper-figures.html>) · [Figure search](<../../../../START-HERE.html>) · [Saved versions and studies](review-library.md)

Open the frozen reader to view both figures together. Use a figure guide below
for individual panels, matching legends and open scientific questions.

| Figure | Purpose | Presentation and open work |
|---|---|---|
| [Figure 1](figure-01/README.md) | Protocol and individual examples | [16 December robust-z-score freeze](figure-01/current-state.json). D and E follow H. |
| [Figure 2](figure-02/README.md) | Population responses | [16 December event windows, v02](figure-02/current-state.json). Presentation frozen, observational analysis provisional. |
| [Figure 3](figure-03/README.md) | [Individual expression](figure-03/learner-pipeline.md) | [Combined index](figure-03/learner-pipeline.md#combined-index), drafts and alternatives, including the [16 December descriptive checkpoint](figure-03/current-state.json). Cohort and learner method open. |
| [Figure 4](figure-04/README.md) | Response timing | Drafts and alternatives. Cohort and individual-learning choices remain open. |

- [Figure guide](shared/iteration-workflow.md): task routes, scientific mappings, Nature presentation, layout, guarded publication and freezing.
- [Shared assembly safeguards](shared/assembly-preflight.md)
- [Exact scientific selections](../../../records/frozen-analyses/selections.md)
- [Methods](../methods/README.md), [decisions](../decisions.md) and [paper-wide review](../review.md)

## Analysis and comparison records

**Main manuscript · 29 December 2026** · [Panel review and evidence](<../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/main-figure-review.md>) · [Figure 1 legend](<../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/figure-01-legend.md>) · [Figure 2 and S12 legend](<../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/figure-02-legend.md>). Use this record for the working proof. The frozen shelf and historical comparison draft have different display and population bindings.

Check the [decision register](../decisions.md) and the relevant figure guide before selecting observations or using a saved display. Apply each contributing figure’s rules to alternatives, supplements and cross-figure studies as well.

- **Figure 2.** Follow the [scope decision](../decisions.md#figure-2--fixed-3-s-trace-conditioning-28-december-2026) and [analysis inputs](figure-02/README.md#analysis-inputs). Use the [population reader](../../../scripts/paper/figure_02/population.py) for the corrected roster, trials, tables, multiplicity families and artwork. Use `inputs()`, `table()`, `alternative()` and `artwork()`. Require `require_trials` for supplied trials and `require_artwork` for either layout and its matching legend. Historical displays, shared ledgers and copied panels cannot establish eligibility. [Comparison log](../../../Plans/03.2_FIGURE_2_PANEL_METHODS.md#version-legends).
- **Figure 3 Delay.** Apply the [eligibility and comparison procedure](figure-03/learner-pipeline.md#1-before-scoring-any-response) through the [population reader](../../../scripts/paper/figure_03/population.py) before selecting targets, pooling controls or fitting. Retained walks are exploratory. Historical producers and display labels cannot establish primary membership. [Comparison log](figure-03/learning-notes.md#version-legends).
- **Figure 4.** Follow the [figure guide](figure-04/README.md) and [comparison log](figure-04/version-legends.md).

Keep Figure 3 and 4 drafts protected. Check the [cleanup plan](../../../Plans/20_ANALYSIS_CODEBASE_CLEANUP.md) and applicable author holds before proposing any disposition. [Prior independent review](../../../records/figure-reviews/figure-02/2026-12-06-afternoon-cohort-check.md).

## Which version to use

Follow the state for the requested panel or assembly. A presentation freeze
only covers its recorded scope. Figure 4 has separate Delay, 3 s Trace and
full-window families.

For Figure 1, use the [December guide](figure-01/README.md) for E and F.
The [October E selection](../../../configs/paper-figures/selections/figure1-panel-e-raw-frame-freeze-20261013.json)
and [October F/G/H selection](../../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json)
use the earlier panel mapping. The 9 October V12 source was superseded within F/G/H.

The [registered collection](main-paper-current-state.json) has a separate
publication record. The 27 December check found that the source states had
advanced. Use the frozen reader above for the saved presentation. To check the
registered collection again, run `python scripts/main_paper_figures.py display-target`.
For a requested refresh, follow the [collection workflow](shared/iteration-workflow.md#main-paper-collection).

Supplementary content is grouped by parent figure and owned by [Plan 09](../../../Plans/09_SUPPLEMENTARY_FIGURES.md). Progress belongs only in the [implementation index](../../../Plans/IMPLEMENTATION_STEP_INDEX.md).
