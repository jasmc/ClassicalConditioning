# Figure 2 G

Native Historical LogMedian and phase-aware LMM remain the current accepted selection with their frozen limitations.

Use the owning [figure overview](../README.md), [review](../review.md) and [scoped selection index](../../../../../records/frozen-analyses/selections.md).

The [current G/H/I methods reference](../current-methods.md) separates the selected
working draft from preserved older Methods and links the source-bound statistical audit.

## Frozen scientific definition

The frozen outcome is `median(ln positive response bout frames) − median(ln positive baseline bout frames)`, summarized across fish. Baseline is [-15,0) s, response [0,9) s, and scheduled CS trials are 5–94. The exact selected record has 29 Delay and 28 control fish; those counts apply to this scoped selection and do not approve other populations.

The selected scientific record preserves the whole-fish trajectory bootstrap (5,000 resamples, seed 10, pointwise percentile 95% intervals) and the recorded block/local/trial model families. Its trial LMM is phase-aware and baseline-adjusted, with fish random intercept/slope and the frozen contrast/reference/correction definitions. Consult the [exact scientific selection](../../../../../records/frozen-analyses/figure-02/panel-g/2026-10-09-historical-log-median/manifests/scientific-selection.json) for model terms and multiplicity.

**Frozen limitations remain:** exploratory analysis, heavy residual tails, unavailable Test3 local M/R, and no learning-onset claim. Freezing selects an exact result with its limitations; it does not remove them.

## Analysis study guide

Start with the [Delay timing reading packet](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-02/panel-g/studies/delay-timing/README.md>)
to revisit the plain-language PDF and Plans 03 and 03.1 together. The PDF explains
the saved provisional comparison and how to read its ribbons.

The author-requested [explanatory source](analysis-guide.md) builds a separate,
dated HTML guide covering G, its alternatives, independent analyses, exclusions
and legacy learner counts. Delivery identities and browser checks are recorded
in [the guide review record](../../../../../records/figure-reviews/figure-02/g-analysis-guide-20261017.json).
This teaching/notebook artifact does not update scientific or presentation selections.

## Pending manual review and retention

Author direction, 26 October 2026: both the older explanatory-guide revisions
and the different scientific/model versions of G await manual review. Preserve
both scopes, their source bundles and existing notebook access paths. The
[bundle inventory](../../../../../records/repository-history/2026-10-26-storage-disposition-review/figure2-g-guide-bundle-review.json)
distinguishes repeated assets from unique text/code and records the unchanged
artifact identities. No G payload was moved, merged or deleted by this review.

| Explanatory-guide revision | What distinguishes it |
| --- | --- |
| Preview 01 (retired) | Earlier explanation and reader code; separate notebook key. |
| Preview 02 (retired) | Added distinctions between planned contrasts, original D/M/R families and proposed versus executed methods; separate notebook key. |
| Preview 03 (retired) | Same manuscript as preview 02, with different builder/reader behavior and an added freeze-record source; separate notebook key. |
| [Before chapter 14 completion](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/studies/analysis-guide/history/figure-02-g-analysis-guide-20261023-before-completion/review.html>) | Corrected last-US explanation and link maintenance; its original 13 chapter sections remain byte-identical in the current guide. |
| [Current discussion guide](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/studies/analysis-guide/review.html>) | Adds chapter 14; retains the pre-completion guide's notebook key. |

All 20 figure assets bound by each earlier guide match their counterparts in the
current guide. This identifies repeated artwork, while the explanations, code,
manifests and notebook histories retain distinct roles. Older last-US wording
was corrected to annotated US-end time plus a separate bout-presence rule;
the older wording is historical explanation, not another approved definition.
Four distinct notebook keys remain across these five pages. Older origins and
the existence of personal notes have not been inspected.

Scientific/presentation alternatives remain separate from those guide revisions:

- Exploratory presentations without asterisks: [original](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/versions/figure-02-g-exploratory-20261016/review.html>) and [revised](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-02/panel-g/versions/figure-02-g-exploratory-20261016-v02/review.html>).
- Exploratory presentations with asterisks: [original](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/versions/figure-02-g-exploratory-20261016-asterisks/review.html>) and [revised](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-02/panel-g/versions/figure-02-g-exploratory-20261016-asterisks-v02/review.html>). The [exploratory state](exploratory/current-state.json) retains its existing scoped selection.
- Independent analyses: [first report](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/versions/figure2-G-independent-review/20261014-analysis-01/review.html>) and [second analysis folder, including its staged reports](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/versions/figure2-G-independent-review/20261014-analysis-02>).
- [Historical Delay versions](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/assembly/versions/figure2_delay_all_versions_20261009/figure2_delay_all_versions_20261009.html>) retain older outcome/model alternatives together.

Reading links do not change scientific or presentation selections. This is a
navigation inventory, not a judgment that the variants are scientifically equivalent.

## December Delay versus Control method alternatives

Both models estimate the Control minus Delay gap in response log bout vigor at each trial, adjusting for the fish’s pre-stimulus vigor. Change since Pre subtracts the mean gap across the ten pre-training trials. Both models allow each fish its own intercept and trial slope.

- **Phase-aware spline mixed model.** Fit a Gaussian linear mixed model by maximum likelihood with separate condition-by-phase curves and a fixed spline basis in training and testing. Resample whole fish within condition and refit the model. The nominal 95% simultaneous band covers the 90 gaps and 90 changes together. A trial mark indicates that its interval excludes zero.
- **Generalized additive mixed model (GAMM).** Fit a Gaussian model with a linear Pre trend and separate eight-function cubic spline bases for each condition in training and testing. Restricted maximum likelihood selects the strength of each second-difference smoothing penalty. The exploratory fit supplies population gap and change estimates only. Trial-level inference would require uncertainty estimates.
