# Standing decisions and production evidence, 7 December 2026

This audit covers the [consolidated decision register](../../../docs/paper/decisions.md) and its active December processing scope. It reviews the active F: Analysis checkout at base `45e44f71570d52ff64d040adc681547e3b321296` with local edits. The Figure 2 and Figure 3 timing replays have their own producer evidence. Historical selections remain scoped by the [freeze index](../../frozen-analyses/selections.md).

## Processing and quality control

| Decision | Disposition and evidence |
| --- | --- |
| Current processing boundary, reconstructed clock, 700 Hz and supported tracking | Implemented and verified for the bound generation. The [clock kernel](../../../src/classical_conditioning/preprocessing/frame_clock.py) fits after the startup skip. The [production detector replay](2026-12-04-butterworth-bout-production.md) checks native-to-grid inputs and decoded stages. The [F: example's normal CLI resume](<F:/Digested Data/paper-behavioral-reanalysis/terminal-qc-20261205-v1/cases/20230419_10/routine-resume-verification.json>) binds five reused numerical stage markers. Native-only processing and the raw-boundary detector are superseded for new runs. Arrival timestamps are retained as acquisition evidence. |
| Routine-swim bout detector, SG vigor and bout-only analytical vigor | Implemented in the [grid detector](../../../src/classical_conditioning/preprocessing/bout_detector.py) and [corrected-frame metric adapter](../../../src/classical_conditioning/preprocessing/candidate_metrics_from_corrected_frames.py). The [frozen manifest](../../frozen-analyses/shared/bout-detector-20261204/manifest.json) and production replay bind the settings and support. This verification covers the tested inputs and numerical equivalence. Scientific generalization of detector labels remains bounded by the review excerpts. |
| Logged duration gates, paired gap and exact stimulus counts | Implemented in [protocol configuration](../../../src/classical_conditioning/config/protocols.py) and [routine protocol verification](../../../src/classical_conditioning/ingestion/protocol_verification.py), with mapped exceptions in the observational producer. The 5 December bands supersede the >400 ms terminal floor and 90–110 ms historical Train band. Final observations bind the [current policy](<F:/Digested Data/paper-behavioral-reanalysis/cohort-observation-review-20261205-v1/snapshots/b5a572a8ae9d4ad8409477c248583268d422f9d95d78ef3f86b0deacb774f0ed/current-policy.json>). Acquisition `20240618_01` has 475 ms and is unresolved under the strict terminal floor, with separate training-duration flags. The older `20230419_10` terminal producer record still names its >400 ms version. Its observed 481 ms also clears the current floor in the later catalog. Use the reconciled policy when interpreting saved status. |
| Training response and startup support | Implemented in the [cohort observational reconciler](../../../scripts/workflows/metrics/cohort_observation_review.py) and its [current stimulus evaluator](../../../scripts/workflows/metrics/delay_stimulus_review.py). `20230307_05` retains unsupported US 1 and a short early pulse as advisories, with 46 Train windows checked and zero signal flags. `20230419_10` also retains unsupported initial edges. [Final acquisition rows](<F:/Digested Data/paper-behavioral-reanalysis/cohort-observation-review-20261205-v1/snapshots/b5a572a8ae9d4ad8409477c248583268d422f9d95d78ef3f86b0deacb774f0ed/acquisitions.csv>) expose source, intervals and holds. The mapped producer owns short and partial schedules. |
| Corrected logs and physical stimulus caveat | Selected protocol paths and SHA-256 values are bound per acquisition in the final catalog and producing case receipts. Checked `20230419_10`'s selected stimulus hash against its [terminal-verification record](<F:/Digested Data/paper-behavioral-reanalysis/terminal-qc-20261205-v1/cases/20230419_10/publications/b89a15fc67894d65a2b6cb2cf648c720/20230419_10/terminal-verification.json>). The saved log is the timestamp evidence. This review does not certify external delivery or discover corrected copies outside the selected roster. Ambiguity stays with the author. |
| Whole-fish decision, reviewed roster and shared fish | Rehashed and independently counted the final acquisitions table. All 361 `whole_fish_decision` values are `pending author adjudication`. The operational statuses are 308 analyzed, 48 completed with flags and five clock/camera holds. [Cohort outcome loading](../../../src/classical_conditioning/analysis/cohort_outcomes.py) verifies the reviewed cohort and inputs by digest. `20230307_05` has one verified [acquisition receipt](<F:/Digested Data/paper-behavioral-reanalysis/validated-observation-20261205-v1/cases/20230307_05/qc-receipt.json>) and two Trace memberships. The [completed catalog review](2026-12-05-full-cohort-validity-reanalysis.md) records replay of both endpoints in all 32 shared controls. Membership reconciliation before dispatch is a documented workflow step. An independent raw run pointed at a fresh project does not automatically reconcile the global membership roster. Confirm exact primary memberships and reuse verified saved outputs before further dispatch. |
| Universal last-US evidence and visual adjudication | The completed observational catalog exposes pending, flagged and clock-held cases. The later terminal rule resolves straightforward passages from logged identity, supported onset, five seconds of valid tracking and detected activity. Terminal nonresponse still requires visual confirmation. The catalog is the observed status evidence. It does not record completion of the author's visual disposition of every failed/unevaluable result. |

## Figures and open scientific choices

| Decision | Disposition and evidence |
| --- | --- |
| Figure 1 fixed-3-s illustration | The [US companion producer](../../../scripts/paper/figure_01/panels_f_g_h/build_us_companion.py) binds `20230419_10` and acquisition CS 10, 17, 63, 66, 93. The [saved pilot](2026-12-05-f-drive-terminal-qc-verification.md) independently replayed the example samples. Their display ordinals subtract the four acclimation CSs. These are qualitative illustrations. |
| Median/MAD for new heatmaps | The completed [Delay pooled replay](<F:/Digested Data/paper-behavioral-reanalysis/delay-pooled-observations-20261205-v1/numerical-verification-5688ea56bfca74b2e5166b11b17d61c66c804302056abe5e9d8271de30167f3a/verified.jsonl>) independently checked snapshot `9bd2bd91bd605df605ba155242fcad19cd9a55bdc2771a0d2d8667cb946bea2b`, including 7,200 pooled cells. The [Figure 2 A–C scoped producer](../../../scripts/paper/figure_02/assembly/apply_robust_normalization.py) implements the approved order. The routine single-fish static and publication signed-log CS heatmap now applies median/MAD from finite [−15,0) bins after the existing bin and coverage calculation. Its new output suffix retains previous exports, and its sidecar records baseline counts and scales per trial. The named historical interactive mode retains its prior display recipe. |
| Candidate QC population heatmap and other QC quantities | Open scope. The [routine population diagnostic](../../../src/classical_conditioning/figures/population_heatmap.py) still pools covered 0–1 scaled within-bout activity. The [routine figure scheduler](../../../src/classical_conditioning/pipeline.py) also continues to schedule `total-activity-scaled` for both CS and US alignments as a separate diagnostic. Robust scaling 0–1 inputs would retain the superseded upstream scaling. Switching to pooled signed-log values would change the upstream estimand and eligibility. Auto-review rejected that proposed population change because it would materially change the diagnostic without trusted approval and scientific review. Confirm whether to retire these diagnostics from routine runs, retain them as explicitly historical diagnostics, or replace them with new log-vigor routes. Movement probability, time moving, bout rate and fish coverage have their own quantities and would each need a defined baseline mapping for robust standardization. |
| Scoped October decisions and release | The [D/E B selection](../../../configs/paper-figures/selections/figure2-DE-B-freeze-20261009.json) supersedes the earlier D/E arithmetic-ratio and Wilcoxon/Mann–Whitney recipe within that freeze. The [G selection](../../../configs/paper-figures/selections/figure2-G-logmedian-freeze-20261009.json) records Historical LogMedian as accepted within its own scope. The December working drafts have distinct science and presentation bindings. The [first-release plan](../../../Plans/08_FIRST_RELEASE_FIGURES_1_TO_4.md) still owns release approval for Figures 1–4. |
| Learner representation, moving-time threshold and Figure 3 vote | The [learner plan](../../../Plans/04_FIGURE_3_LEARNER_ANALYSIS.md) and [statistics plan](../../../Plans/06_ANALYSIS_AND_STATISTICS.md) keep these open. The 10% moving-time idea, a 3-of-5 rule and prospective learner criteria remain discussion proposals. The normal pipeline's `learner:figures` entry is blocked on the recorded learner approval and validated renderer. Model or learner status does not decide primary membership. |

An independent numerical fixture tested the normalization with out-of-window baseline values, a collapsed scale, an empty baseline and an unclipped score above the display maximum. The audit inspected existing producer records and replay receipts without dispatching raw processing or adjudicating an acquisition. Retain the compact record with its exact catalog, historical references and scoped figure replay manifests.

## Routine and batch entry paths

The [three-assay replay](<../../../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/audits/2026-12-07-cs-us-window-regression.json>) checked the
recording-level computation on authenticated Delay, 3 s Trace and shortened
10 s Trace grids. Direct comparisons with the logged clock reproduced both
estimands and finite counts at both margins on CS 10, 15 and 25 for each fish.
The [cohort metric comparison](../../../src/classical_conditioning/analysis/metric_comparison.py)
now reads CS values from authenticated trial tables. Its saved metadata binds
each table digest. The runner checks these identities on reuse. Nominal
one-second bins still supply the explicitly labelled profile-coverage diagnostic.

The locked Python 3.13 environment passed 108 tests across
`test_cs_us_windows`, `test_trial_outcomes`, `test_candidate_runner`,
`test_metric_comparison`, `test_capture_clock`, `test_protocol_verification`,
`test_uniform_tracking_grid`, `test_run_pipeline`, `test_intake` and
`test_profile_figures`. A further cohort regression deliberately supplied
temporal-bin values that disagreed with the canonical CS trial table and
confirmed that the comparison consumed the latter. The wider configuration,
cohort, model-input, comparison-render and command-organization check passed
33 of 34 tests. The import-cycle test reported reciprocal imports in
`reviews/pc_landing.py` and `reviews/folder_routes.py`; both imports also exist
at base revision `45e44f7`.

| Path | Finding and disposition |
| --- | --- |
| Ordinary routine and supported batch | The [routine CLI](../../../src/classical_conditioning/cli.py) uses inventory, verified intake and the shared candidate runner. The [supported batch executor](../../../src/classical_conditioning/operations/batch_work.py) delegates data stages to that same runner on previously admitted intake. The current trial outcome producer issues and authenticates the event-window policy and ratio companion. A new optional `expected_source_sha256` binding in the existing routine config allows a reviewed source roster to specify exact triplet identity. The routine checks admission before intake, and intake checks its staged source digests again before publication. No separate MK-801 intake or analysis command is needed. |
| Live December 7 MK-801 | [Progress](<F:/Digested Data/paper-behavioral-reanalysis/mk801-remaining-raw-triplets-20261207-v1/progress.json>) showed `20240610_06` processing after two completed cases. The [generation admission record](<F:/Digested Data/paper-behavioral-reanalysis/mk801-remaining-raw-triplets-20261207-v1/direct-original-completion.json>) pins both checked-out handoff scripts. The [recorded case runner](<F:/Digested Data/paper-behavioral-reanalysis/mk801-delay-fixed3s-20261206-v1/resume-after-analysis-cutover-v2/run_raw_cases.py>) uses the common intake conversion API and invokes five analysis stages directly. The [20240610_05 verification](<F:/Digested Data/paper-behavioral-reanalysis/mk801-remaining-raw-triplets-20261207-v1/cases/20240610_05/observation-verification.json>) binds the standard compact export and its numerical replay. That export independently recalculates response/baseline log medians at zero margin and nominal endpoints. The live supervisor, case, and pinned producers were left in place for historical completion. This receipt does not establish current-window CS estimates. |
| Standard and partial untreated observational exports | The [standard supervisor](<F:/Digested Data/paper-behavioral-reanalysis/standard-observation-20261205-v1/standard_batch_v2.py>) invokes routine processing, then [the compact figure exporter](<F:/Digested Data/paper-behavioral-reanalysis/standard-observation-20261205-v1/figure_inputs_export.py>) independently recomputes `[0,9/13/20)` CS scalar windows. The [partial measurement producer](<F:/Digested Data/paper-behavioral-reanalysis/nonstandard-observation-20261205-v1/measurement.py>) also computes fixed nominal CS windows and has [saved execution evidence](<F:/Digested Data/paper-behavioral-reanalysis/nonstandard-observation-20261205-v1/first-full-scope-resumed-case-verification.json>). The saved December 5 trees are historical producers. Their binned heatmaps, US-response QC and support characterization have distinct roles. For a future compact numerical publication select the canonical authenticated 100 ms and zero-margin trial outcomes, with the reviewed partial pair map where applicable. Keep the prior compact tables and replay with their original meanings. The exploratory [Delay pool](../../../scripts/workflows/metrics/pool_delay_observations.py) reads those fixed-window scalar tables and remains bound to that source generation. |
| Reuse and approval | Verified same-project intake and stage reuse is automatic. Cross-project membership reconciliation remains a pre-dispatch decision, described in the [routine guide](../../../docs/running-analysis/run-pipeline.md#check-for-shared-fish-before-dispatch). The reviewed cohort loader verifies the cohort and requires an included recording's authenticated outcomes. The accepted cohort is distinct from an observation-only batch. Use the existing routine for fresh approved work and the archived evidence for exact replay of sealed legacy routes. Puromycin queue files describe planned work and gate release on MK-801 and source checks, with no numerical execution shown by those files. |

For new MK-801 jobs, the [routine configuration instructions](../../../docs/running-analysis/run-pipeline.md#check-for-shared-fish-before-dispatch) record the source binding and ordinary command. Current-window backfills of completed cases are derived products of their authenticated saved signal and event evidence. Source admission, whole-fish adjudication and scientific promotion are separate decisions.

## Figure 2 and Figure 3 numerical release

The [shared ledger manifest](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1/manifest.json>)
has SHA-256 `4ead9b0e8285ebe521c5ad9ed019e306fef18cf382f8d08accbfdbd257cd2c55`.
All 20 package member hashes verified. The 57,600 rows have unique recording,
assay, group, CS ordinal and margin keys. The two roster flags preserve the
figures' distinct populations. Both the shared Delay rows and each Trace
control's assay-specific membership are identifiable. Python 3.13.14 produced
the numerical reruns. Python 3.14.2 serialized the combined table. Repeating
the merge with the locked 3.13.14 environment produced identical values in all
30 fields of all 57,600 rows and in the summary table.

| Figure scope, displayed CS 5–94 | Fish-trial memberships | Ratio defined at 100 ms | Ratio defined at 0 ms | Defined at both | Crossed 1 on common-defined trials | Possible unrelated shock overlap at 100 / 0 ms |
|---|---:|---:|---:|---:|---:|---:|
| Figure 2 G–I | 28,260 | 24,479 | 24,506 | 24,479 | 327 | 1,309 / 1,318 |
| Figure 3 Delay | 7,290 | 5,601 | 5,614 | 5,601 | 95 | 304 / 307 |

Counts are before panel-specific shock screening. All flagged rows in this
ledger belong to controls. Crossing one means that the arithmetic ratio was
strictly below one under one margin and strictly above it under the other on
the same trial. Individual changes are available even where the median change
was zero. Recomputing ratios from the two stored arithmetic means agreed
throughout both scopes. [Per-group margin comparison](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1/window-summary.csv>)

For Control fish `20221118_09`, CS 15, independent full-grid reconstruction
found one finite zero among 5,215 baseline samples. The response had 14 finite
samples at 100 ms and 84 at zero margin. The respective ratios were 0.298501
and 0.424917. Unrelated US 19 overlaps the baseline at both margins. The
ledger retains both ratios and Figure 3 screens that observation from the
displayed score. The [Delay replay receipt](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-cs-us-event-window-shard-20261207-v1-replay.json>)
also verified every trial row, bin row and inventory entry against the saved
shard with its source hashes checked before and after the replay.

The [Figure 2 assembly and legend](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-02/assembly/versions/figure-02-event-windows-20261207-v1/Figure-2.html>)
have 63 hash-bound files under the presentation lock. Reading the lower and
upper simultaneous band columns in the three trial-contrast files reproduced
47 consecutive marked CSs for Delay (Train 9 to Test 5), 53 for 3 s Trace
(Train 6 to Test 8) and zero for 10 s Trace. Each assay's saved execution log
contains 999 accepted bootstrap draws. The marks describe group contrasts.
They do not estimate individual learning onset.

The [Figure 3 Delay draft and legend](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.html>)
have 27 hash-bound artifact entries in `preview.json`. Taking each fish's
median trial log difference across CS 5–14 minus its median across CS 40–64,
after screening unrelated shock overlap, reproduced group medians of 0.137230
for Delay (42 of 44 fish defined) and 0.007637 for Control (35 of 37). The
heatmap color scale is dimensionless robust z with display limits of ±2.
Both figures retain the drafted log-vigor outcome. Selection of the arithmetic
ratio as a plotted outcome and whole-fish adjudication remain author decisions.
