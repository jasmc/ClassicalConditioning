# Figure 2: working-draft methods

**Current Figure 2 analysis** · [Approved roster and inputs](../../../../scripts/paper/figure_02/population.py) · [Corrected main and alternative](README.md) · [Retirement queue](<../../../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-28-figure-02-retirement/queue.json>)

Use the 28 December fully reinforced roster for every new calculation. The descriptions below document previous versions for historical review.

## December Figure 2 G–I event-window draft

The [assembly state](current-state.json) selects the December presentation and
its matching legend. The G–I rebuild carries forward the provisional 289-fish
roster and the phase-aware log-vigor model from the 6 December checkpoint. It
uses event-defined timing on the reconstructed 700 Hz capture grid. Baseline
is [−15, −0.10) s from logged CS onset. Response is [+0.10, E − 0.10) s, where
E is the logged paired US onset or the assay-matched 9, 13 or 20 s endpoint for
unpaired and catch trials. Each observed point is the across-fish median of
the within-fish and within-trial difference of positive-bout log-vigor medians. The mixed model
uses response-window log medians with baseline-window log median as a
covariate, and its bands use whole-fish resampling.

The [December timing decision](../../decisions.md#crbaseline-timing-margin--4-december-2026)
also defines an arithmetic mean-vigor ratio. The linked numerical ledger
retains that companion outcome, uses all finite moving-vigor samples
including zeros, compares both margins on common-defined trials, and records
unrelated US overlap by window. The displayed G–I estimand is the log-vigor
difference. Consult the saved legend for the refitted model and the supplement
for defined counts and overlap counts. [Figure 2 and its legend](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-02/assembly/versions/figure-02-event-windows-20261207-v1/Figure-2.html>) · [Canonical window manifest](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1/manifest.json>)

The [scoped selection index](../../../../records/frozen-analyses/selections.md)
continues to select accepted science for A, D/E version B, and G.

## October assembly reference

The remainder preserves methods for the earlier working draft, reconciled
on 25 October 2026, and the 31 October heatmap update. The
[earlier assembly caption](legend.md) covers that draft.

The [detailed Methods preserved on 16 October](../shared/figure-specific-methods.md)
retain their original wording and hashes. They describe earlier rosters,
eligibility, correction families and pending panels. Use that document for its
recorded historical scope, rather than as the current H/I or whole-draft recipe.

| Scope | Preserved 16 October description | Selected working draft |
|---|---|---|
| B/E/H | 19 controls and 40 3sTrace fish | Expanded 90-control/89-3sTrace roster; B/E/H remain unfrozen |
| C/F/I | Pending authenticated inputs | Fixed 10sTrace draft with 32 controls and 29 10sTrace fish; common 61-fish roster |
| D/E/F block eligibility | D minimum 3; E minimum 1; F pending | Minimum 3 eligible trials in each five-trial block in all three panels |
| D/E/F multiplicity | Joint D/E Holm36 | Separate Holm18 within D, E and F; frozen D/E version B remains preserved |
| H/I trajectory | H total-activity ratio and fish IQR; I pending | Observed log-median differences and pointwise whole-fish bootstrap 95% intervals |
| G | Accepted Historical LogMedian with phase-aware LMM | Same scoped scientific selection and limitations; presentation is separately selected |

The 32 controls in the fixed 10sTrace roster share acquisition identities with
historical 3sTrace controls. They are not independent new acquisitions across
assays. A populated panel does not establish paper-wide dataset completeness
or an approved primary cohort.

## Heatmap normalization (author direction, 31 October 2026)

A–C retain individually baseline-centred 1-s log-vigor bins and equal-fish
arithmetic means. Each pooled condition/trial row then follows the
[approved median/MAD robust recipe](../../decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps)
over [−15,0) s. Shared colour limits are ±2 dimensionless robust z-score units.
State binds the saved normalized data and verification. All six pooled
heatmaps have defined baseline scales. D–I retain their existing outcomes,
units, inference and source bytes; accepted historical A is preserved.

### Bring up when reviewing panels A–C

Take the Delay cell for CS trial 40, 2–3 seconds after CS onset. Each fish
supplies the median log vigor of its eligible positive bout frames in that
second, centred on its own baseline for that trial. Average the defined
fish values with equal weight. Apply the pooled row's baseline median/MAD
normalization for display. Only the first step bins time.
[Binning and pooling implementation](../../../../src/classical_conditioning/figures/pooled_log_heatmap.py).

Suppose A swims for 800 ms, B for 50 ms, and C is well observed but stays
still. A and B have equal weight for conditional intensity. C contributes
observed stillness to a movement outcome and has no within-bout intensity.
Pooling their bout frames directly would give A about 16 times B's weight
on a common 700 Hz grid. At the next panel review, ask which question the
colour should answer. For vigor during swimming, show contributing fish over
the eligible cohort or pair the intensity heatmap with a movement heatmap.
For whole-group movement, use an outcome that includes observed stillness
and retains tracking gaps as unknown.

## Outcome, aggregation and uncertainty

G/H/I use the selected tail-bend angular-speed metric. Within each fish/trial,
take the median natural logarithm of finite positive valid detected-bout frames
in the response window, then subtract the corresponding baseline log median.
Baseline is [−15,0) s relative to CS onset; response windows are [0,9), [0,13)
and [0,20) s for Delay, 3sTrace and fixed 10sTrace. Empty eligible windows remain
undefined. This is conditional bout-frame movement intensity; it does not measure
movement probability or zero-inclusive activity. There is one logarithm, with
no second log, amplitude scaling or temporal smoothing of these trajectories.

The plotted trajectory is the median across contributing fish at each scheduled
trial, 5–94. Pointwise percentile 95% intervals use 5,000 whole-fish trajectory
resamples within condition, with the recorded seed 10 and missing trials retained.
These describe uncertainty in observed medians. D/E/F black block summaries
instead show fish median/IQR after within-fish trial aggregation; IQR describes
fish spread and is not a confidence interval.

## Model annotations

The models fit the response-window log median with baseline log median as a
covariate. This baseline adjustment differs from the subtraction in the plotted
outcome. Fixed-effect population means and contrasts are distinct from plotted
fish medians and their bootstrap intervals.

| Row | Saved model/contrast | Correction |
|---|---|---|
| D | Baseline-adjusted condition-by-ten-trial-block interaction relative to Pre; fish random intercept and trial slope | Holm8 |
| M | Local baseline-adjusted condition difference at centred trial; fish random intercept | BH9 |
| R raw/FDR | Local condition-by-within-block-trial slope difference | Raw and BH9 |
| Trial change | Phase-aware baseline-adjusted condition trajectory; fish random intercept/slope; control-minus-experimental change relative to average Pre5–14 | BH90 |

The phase fixed design contains condition-by-phase terms, a Pre linear term and
separate schedule-defined four-column cubic spline bases for Train and Test.
Primary block/phase diagnostics record `lbfgs`, the requested `1 + trial_scaled`
random structure and no fallback. Local fits record `powell` and random intercepts.
Exact formulas, covariance, scaling, failures and warnings belong to the bound
run records, not current command defaults. The recovered H/I fitter explicitly
uses maximum likelihood; complete historical driver/runtime closure remains open.

Trial symbols mark BH90 p < .05, rather than a p-value tier. Other statistical
labels use the caption's thresholds; G's unavailable Test3 local results remain
`n/a`. Positive trial-change contrast and negative condition-by-block coefficients
can express the same experimental suppression direction because their contrasts
use opposite condition orders. Neither identifies learning onset or extinction.

## Audit and remaining limits

The [source-bound audit record](<../../../../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/analyses/figure-02-ghi-statistical-audit.json>)
links the exact evidence and paired Markdown and HTML report. It reconciles saved
outcomes, contributing counts, coefficients, correction families, phase contrasts,
bootstrap payloads and named SVG statistical annotations without refitting models.
It separately records missing historical code/runtime bindings and the original
producer-binding gap for I's bootstrap draw file.

All three phase fits retain heavy residual tails. Numerical agreement is not
model calibration, biological validation, paper-wide cohort approval or production
verification. XML annotation checks establish label content and marker counts;
they do not establish painted visibility or exact marker placement. The
[canvas-overdraw correction](<../../../../../Paper Figures/Workspace/Figures/figure-02/assembly/studies/figure-reviews/canvas-visibility-publication-20261028.json>)
was selected on 28 October after fresh browser frame measurements and visual
review. It changes only the two E/F white background fills; remaining production
renderer checks are separate work.
