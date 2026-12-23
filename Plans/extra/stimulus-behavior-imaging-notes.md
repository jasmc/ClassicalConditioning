# Author notes on stimulus timing, behavior and imaging

Transcribed from the author’s pasted notes. The original date and protocol version are unspecified. Check marks, corrections and tentative wording below refer to the transcription.

## Stimulus timing

The author clarified that this table describes CS and US presentation rules. The handwritten ranges are pending a check against the applicable protocol. [Plan 01](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#protocol-schedule-notes-for-materials-and-methods)

| Sequence | Phase | Approximate timing as written | Circled value |
|---|---|---|---|
| US–US | Priming / habituation | ✓ ~2 min | 2 min ± 10 s |
| US–CS–US | Habituation | ✓ ~1 min | 1 min ± 5 s |
| CS–CS | Pre-Train, written above crossed-out “habit.” | ~1 min, offset to onset | 65–75 s, written above crossed-out “55” |
| CS–US–CS | Pre-Train | ~1 min, offset to onset | 65–75 s |
| Any | Train | ~2 min | 105–135 s |

- Minimum CS–CS offset-to-onset interval → 5 s.
- CS–US or US–CS → 0.5 s. Confirm the edges and whether this is a minimum separation for an unpaired schedule.
- Before a catch trial → 1 min. Confirm the reference event and edge.
- “Almost 15 min in Pre.” Confirm phase boundaries and protocol coverage.
- “This info in the Mat. & Methods.” Confirm which protocol or conditions the table covers and whether the heading reads ITI (inter-trial interval) or ISI (inter-stimulus interval).

## Behavioral processing

- Review the quantiles in `3_`. The likely reference is [legacy Script 3](../../legacy/scripts/3_FishGrouping.py).
- Consider the median. Try `log(raw_vigor)` before any scaling, then subtract `median(log(raw_vigor_baseline))`. Compare this proposed `log_median` under [Plan 06](../06_ANALYSIS_AND_STATISTICS.md#candidate-vigor-normalization-and-two-epoch-model).
- Review discarding fish. Consider the viability test and response to a long US. Reconcile this with [Plan 02](../02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#author-requested-consolidation-before-later-review).
- After reviewing `3_`, try the NaN-fraction threshold in `4_` (`nan_discard`). Identify the intended revision and parameter under [Plan 01](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#paper-scale-evidence).
- How might Gemini find patterns in raw data? See [Plan 19](../19_AI_SCIENTIFIC_WORKFLOW.md#gemini-raw-data-exploration-question).

## Imaging

Follow up in the [imaging backlog](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#candidate-checks-from-the-authors-imaging-notes).

- Voxel analysis. “The whole plane at once is similar to analysing trial by trial” with “analysis” written above and a mark near “baseline.” The author is unsure whether the mark crosses out the idea or links it to the baseline.
- Align all trial data with the CS at the same index. Save the attributes, add an image flag, keep the time from the trial images and consider `DeltaF` as an `xarray`.
- Plot all ROIs and start with raw data. Should the motion-correction offset be discarded when calculating the ΔF/F baseline?
- Consider ΔF/F followed by scaling to [0, 1], Gaussian blur with σ = 2, and `(F − F₀)/(F₀ + c)` for display only.
- Check the maximum projection across planes and inspect frames after the US.

## Alternative Figure 1 layout

The author wants to keep this layout as an option and leave LTM / MK-801 placement open. The sketch includes a “works at the population level” annotation on the block view pending verification of the contributing data and comparison. [Plan 07](../07_FIGURE_BUILD_TOOLS.md#alternative-figure-1-layout)

| Row | Left | Middle | Right |
|---|---|---|---|
| Setup and protocol | ✓ Setup with fish | | Protocol. Refer to the supplementary figure and say “approx. times”. |
| Example fish | Possible tail angle for a Delay example | Vigor | Heatmaps for Delay and Control example fish |
| Population and LTM | Normalized vigor per five-trial block for Delay and Control. Arrow from “pooled data heatmaps” below. | Possible normalized vigor per trial to show when learning is established | LTM / MK-801. “Move to another figure or leave it.” |

“LTM / MK 801” also appears in the lower right.

## Statistical modeling

Follow up in [Plan 06](../06_ANALYSIS_AND_STATISTICS.md#candidate-vigor-normalization-and-two-epoch-model).

- Margin prompts are “Epochs” and “Features”. The main note proposes a two-epoch dataset and an estimated control-group effect.
- Fit an LME with Delay fish shrunk toward the control group. Report a single-fish BLUP with CI or SE. Confirm which epochs and fish effect were intended.
- Follow-up from the author. Train and Test may be the two epochs. Fish with few usable trials or noisy data may be the candidates of interest for shrinkage. The fish-level effect, control reference and uncertainty treatment remain open.
- Consider multivariate distance from the control distribution. The sketch shows two axes and an arrow pointing toward a cluster.

## Research and data analysis

- [ ] Define the cohorts. [Plan 02](../02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#author-requested-consolidation-before-later-review)
- [ ] Analyze all experiments, including MK-801 and puromycin. [Plan 06](../06_ANALYSIS_AND_STATISTICS.md#candidate-vigor-normalization-and-two-epoch-model)
- [ ] Decide what to include in the supplementary data. [Plan 09](../09_SUPPLEMENTARY_FIGURES.md)
- [ ] Find all notes on Figure 3 and inventory the different ways to classify behavior. [Figure 3 learning notes](../../docs/paper/figures/figure-03/learning-notes.md#classifier-notes-to-recover)
- [ ] Check the author’s previous notes. Start with the [existing conditioning notes](2026-12-07-conditioning-notes.md) and follow their sources.
- [ ] Review robust z-scores in the heatmaps and related plots. [Plan 01](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#paper-scale-evidence)

## Admin and technology

- [ ] **Priority reminder.** Review previous artifacts and identify cleanup candidates. Start with the [output retention plan](output-retention.md) and bring proposed dispositions to the author by group.
- [ ] Clarify whether API credits are needed and available. [Plan 19](../19_AI_SCIENTIFIC_WORKFLOW.md#gemini-raw-data-exploration-question) tracks the Gemini question. The intended API service remains open.
