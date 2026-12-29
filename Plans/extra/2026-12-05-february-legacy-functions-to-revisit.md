# February legacy functions to revisit

Use the February 14 snapshot `2f63ef4` to inspect these functions. The March 24 snapshot `bf46bf7` is useful for distinguishing a changed plotting default from a feature that already existed in February. The [capability audit](../../records/scientific-evidence/audits/2026-12-05-february-march-capabilities.md) links the source inventory and matched comparisons.

The [deferred QC and analysis restoration plan](LEGACY_QC_AND_ANALYSIS_RESTORATION.md) covers preprocessing, individual fish, grouping and downstream plots across all six legacy scripts.

### 1. Can we inspect a particular US response by event number?

In `2_ExampleFishPlotting.py`, `run_bout_zoom` could select a fish, stimulus, trial and time window. Separately, `run_individual_trials` could draw signed-vigor heatmaps aligned to US onset. February defaulted to CS; March enabled both CS and US.

The [selected-event trace command](../../docs/running-analysis/rendering.md#inspect-a-us-pulse-by-acquisition-number) accepts fish `20230419_10`, US 21 and terminal US 79 by acquisition event number. Use the paired traces and provenance to review time zero, frame support and missing intervals. The signed US heatmap remains a design question because its pre-US baseline and display scale affect interpretation. [Plan 07](../07_FIGURE_BUILD_TOOLS.md#selected-us-inspection-after-first-release-input-qc)

### 2. Can we reproduce the fifth learner classifier?

In `6_LearnersQuantification_LogMedian.py`, `extract_change_feature` uses the response median of log vigor minus the baseline median of log vigor. The standard adapter covers four other archived variants. A [separate historical comparison](LEGACY_QC_AND_ANALYSIS_RESTORATION.md#learner-evidence-p3) tested the fifth on a recovered Delay table. WIP reproduced the archived CSV on a different input. The original Stage 5 invocation remains unverified. Comparing these replays cannot isolate the effect of the classifier alone. [Figure 3 learning notes](../../docs/paper/figures/figure-03/learning-notes.md#historical-replay) · [Earlier learner audit](../../records/scientific-evidence/audits/2026-12-05-legacy-grouping-learners.md)

### 3. Would a before/after tail-position map answer a mechanistic question?

The optional `run_trajectory` in the same example-fish script converted segment angles to spatial coordinates and plotted where the tail lay during bouts before and after the stimulus. Its histogram helper survives in the legacy tree. For a later Figure 4 follow-up, try one verified trial, compare reconstructed positions with tracking, and check how many frames contribute to each window. The historical inclusive windows both contain time zero. [Plan 10](../backlog/10_TAIL_MECHANISTIC_ANALYSES.md)

### A numerical difference to remember when comparing outputs

Historical stage 4 took a median across samples at each exact trial time, then averaged those medians within a bin. The current helper averages one bin value per fish. On the same unequal-contribution fixture, the results were **2.5833** and **3.625**, respectively. The modern behavior has regression coverage. For an old figure, identify the producer and inspect contributor counts before interpreting a discrepancy biologically. [Plan 06](../06_ANALYSIS_AND_STATISTICS.md) · [Pooling regression](../../tests/test_per_trial_scaled_vigor.py)

### Script 6 — Learner diagnostics

The 14 February LogMedian source enabled seven outputs after classification:

- Observed behavioral trajectories, using median normalized vigor in ten-trial blocks.
- Acquisition versus recovery feature-space scatter when more than one feature was selected.
- Sorted fish-level BLUP (mixed-model estimate) plots with uncertainty for each selected feature.
- Modelled trajectory overlays by condition, with uncertainty bands.
- Individual-fish panels and combined summary grids by condition.
- Separate condition grids for raw and scaled CS-aligned vigor heatmaps.
- A per-fish classification CSV with condition, joint score, empirical p-value, directional votes, label, and each feature’s BLUP, standard error and directional evidence.

All seven switches default to true in `2f63ef4:6_LearnersQuantification_LogMedian.py` (lines 110–116; export and plotting calls at 2333–2404). The Figure 3 atlas and corrected BLUP comparison cover some of these views. Historical WIP and LogMedian paths reused output names, so a surviving filename alone cannot identify its producer. [Historical source](https://github.com/jasmc/ClassicalConditioning/blob/2f63ef48361d6e80d1b8e1393894d7e5a3dedf55/6_LearnersQuantification_LogMedian.py#L2333-L2404) · [Learner replay requirements](../../docs/paper/figures/figure-03/learning-notes.md#historical-replay)
