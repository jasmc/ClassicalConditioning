# Fish Discarding, Eligibility and Paper Cohort



**Scope:** Define the reviewed primary cohort from technical evidence and the
author-reviewed US-response rule, then make every primary paper output verify
the approved cohort version. Model and comparison eligibility is owned by
[Plan 06](06_ANALYSIS_AND_STATISTICS.md#deferred-discarding-questions-rows-1722)
and the figure-specific model plans listed below.

## Fish decision worksheet

[Read all 27 rows](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.html>) or [edit the single Markdown source](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>). The interview covers rows 01–16, including open thresholds. Rows 17–27 await model review. Keep the row IDs stable and refresh the reading view and provenance together after edits. Record individual fish decisions in the reviewed cohort manifest.

## From recording to eligible fish

Reconcile the raw recording, corrected event log, processing run, acquisition ID
and proposed comparison before pooling. List failures, repeated recordings,
shared controls and pending cases. Show counts at each transition separately
for recordings and unique fish. Apply the [whole-fish decision](../docs/paper/decisions.md#whole-fish-inclusion-and-experiment-assignment--4-december-2026).
Separate technical QC from behavior-dependent review and from missing outcomes
within accepted fish. Keep the author’s roster decision separate from permission
to process a recording. Reuse verified outputs for shared fish.

Require the [December processing generation](../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026).
Bind the [shared detector](../docs/paper/decisions.md#shared-routine-swim-bout-detector--4-december-2026)
and [within-bout angular vigor](../docs/paper/methods/activity-and-bouts.md#locked-within-bout-angular-vigor)
separately. The detector uses the selected Butterworth envelope. Within-bout
angular speed uses the seven-sample cubic Savitzky–Golay smoother on the
supported 700 Hz grid. Validate implementation and support on the same
time base and bout mask. Keep older candidate comparisons as sensitivity
work. Carry both identities into main and supplementary outputs.

## Boundary and evidence

Automatically pass a straightforward terminal check when the identified pulse is [strictly longer than 475 ms](../docs/paper/decisions.md#stimulus-timing-gates--5-december-2026), onset is supported, all five seconds have valid tracking and bout activity overlaps the window. Exactly 475 ms or less leaves viability unresolved even if the fish moves. Retain the trace and result for a pass without placing that case in the author's review queue solely for the terminal check.

For personal review of flagged fish, the author selected the unsmoothed tail-angle trace. Include pre-onset context and mark the logged pulse, detected bouts and tracking gaps on the same time axis. A replay of tracked tail points is optional if a particular trace raises a question.

Use the [deferred personal review list with trace links](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/behavioral-reanalysis-review-20261204/training-first-20261205/fish-for-review.html>) for the [training-US review scope](../docs/paper/decisions.md#training-us-review-and-startup-support--5-december-2026). The [acquisition queue](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/behavioral-reanalysis-review-20261204/training-first-20261205/fish-review-queue.csv>) records source, clock, training and terminal evidence alongside processing availability. Preserve source-order event identities when startup timestamps are coarse.

- [ ] **Author review — clear terminal-window movement followed by a tracking gap.** For any fish matching this pattern, keep the whole-fish decision pending personal review even when the observed bout is unambiguous. Show the corrected terminal pulse, bout timing, and start and end of the gap on the same trace. A clear bout followed by missing tracking does not automatically pass or fail the fish.

- [ ] **Author review — shortened fixed-10-s recordings 20250715_08, 20250716_05 and 20250716_07.** No terminal viability pulse has been identified in their corrected logs. Bring each fish's phase map, last logged events and available end-of-recording tracking to the author at roster review. Record the author's whole-fish decision and reason for each. All three are pending personal review.

- [ ] **20230425_02 — control, corrected stimulus log.** Revisit with the author at roster review. In the selected working log, CS 17 spans 102 ms and US 20 spans 10,015 ms. Confirm whether a later corrected file exists and record the authoritative path and hash. If the anomaly persists, bring the whole fish to the author for disposition. Status: pending roster review.

- [ ] At the roster interview, ask the author for the exact control fish IDs for fixed 3 s Trace and fixed 10 s Trace. Reconcile each list against the catalog and read back the shared and comparison-specific IDs for confirmation before producing primary plots. Count a shared acquisition once within each applicable comparison and once in any total of distinct fish.

The [selection inventory](../records/scientific-evidence/audits/EXCLUSION_AND_SELECTION_INVENTORY.csv) records
active, legacy, and deferred selection operations. The implemented
[`assess-discarding` guide](../docs/paper/methods/recording-quality-and-cohorts.md) specifies
the technical evidence and exploratory legacy-rule projection. The latter,
including its merged learner-input prerequisite, cannot set primary membership.

Primary membership uses prespecified technical criteria and the narrowly scoped
US-response rule in rows 04–06. Exclusion for no response during the five
seconds from US onset requires the author's visual confirmation of a full
pulse, clean tracking, and no response. Baseline silence, conditioned-response
silence or strength, learner status, and imaging availability leave membership
unchanged. Processing limitations and outcome eligibility are recorded at their
own scope. Preserve phase-specific evidence to explain the whole-fish disposition.
Record the US decision as observed responsiveness under the assay conditions.
When pulse evidence or tracking is inadequate, retain an unevaluable status and
the reason for review. Keep any independent evidence about fish health explicit.

The paper inventory and draft manifest must account for every expected
recording, including missing, incomplete, ambiguous, failed, technically
invalid, and pending cases. The reviewed manifest records inclusion reasons,
reviewer, timestamp, policy identity, source QC identity, and condition
counts. Use that manifest as the sole discard list and derive the exclusion
report and overview from it. Primary outputs fail if the approved cohort version
cannot be verified. A change to an approved frozen decision requires a new
cohort ID. Preserve source files for review and scoped analyses.

### Author decisions on candidate scope, 4 December 2026

For the three shortened fixed-10-s recordings, map the logged trials for diagnosis. Keep terminal-check evidence and whole-fish disposition pending. Apply the [pulse QC decisions](../docs/paper/decisions.md#us-pulse-duration-review--4-december-2026) when adjudicating an apparent miss.

Review tracking gaps by the affected window without an automatic whole-fish percentage cutoff. On 4 December the author authorized current-detector QC-only batches on F: after source and protocol checks. Primary fits, figures and cohort publication await sign-off.

Review zero-dose fish alongside the untreated behavioral candidates and retain their source experiment. Review the 37 partially reinforced fixed-3-s assignments for the primary cohort and retain the actual reinforcement schedule. These decisions establish review eligibility. Individual inclusion and phase-specific eligibility require review. The [catalog reconciliation](../records/scientific-evidence/audits/2026-12-04-develop-reanalysis-ledger.md) records the denominators.

## Current automation and historical plan

Automatic assessment already exists: the corrected `run-pipeline` route invokes `assess-discarding` after per-fish processing and before exploratory comparison. A focused assessment command is also available. These technical/exploratory tables do not remove raw/processed files, publish an approved cohort or silently authorize paper exclusions. Frozen-cohort application is a separate downstream operation. Whether a job is currently running requires its run ledger; code presence alone does not establish an active job.

This work was already planned on 2026-09-02 in Git revision `83cbeee`, `Plans/steps/08_FULL_REPROCESSING_QC_AND_COHORT.md`. That version separated local fixture plumbing from paper C0/C1 review. Its decision register deferred the historical per-block OR/AND completeness issue pending real cohort counts. The present Plan 02 is the successor, before Analysis and Statistics, not a new competing plan.

## Author-requested consolidation before later review

The [author’s research checklist](extra/stimulus-behavior-imaging-notes.md#research-and-data-analysis) asks to define the cohorts and cover all experiments, including MK-801 and puromycin. Inventory each experiment, treatment/dose, corresponding protocol and controls, shared fish, and eligible comparison membership before scheduling analyses. Mark unclear assay assignments and missing recordings explicitly.

### Experiment D spacing and retention

**30 December 2026 · Run, provisional · delay-spacing-D-20261230-v01.** Does the change in Δ log vigor from late pre-training to early test differ after massed and spaced Delay training? [Figure](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/delay-spacing-D-20261230-v01/delay-spacing-D.pdf>) · [Legend](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/delay-spacing-D-20261230-v01/legend.md>) · [Zero-margin check](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/delay-spacing-D-20261230-v01/delay-spacing-D-zero-margin.pdf>) · [Study manifest](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/delay-spacing-D-20261230-v01/manifest.json>).

**Screen.** [Workbook 12](<file:///F:/UPDATE%20Spreadsheets%20experiments/12.%20Experiments%2009-Oct%202023_delay%20massed%20vs%20spaced%203-h%20long%20memory.xlsx>), tab 2, rows 3–35 and the [pinned roster](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/manifest.json>) give 32 assignments. The [run](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/analysis.json>) processed only 13 massed fish missing current results. Retain the [prior D/G run](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/analysis.json>) for the reused 14 spaced fish. The [screening record](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/display/roster.csv>) lists the reason for every hold. No new permanent exclusion or paper membership was assigned.

- No B2 for `20231019_01` or `20231020_04`. Hold `20231018_02` because its 62-cue recording starts training at CS13 and two PT cues would be paired. Hold `20231031_03` and `20231031_04` pending assignment review. The logs match the opposite schedules on their rigs. Keep the original labels.
- **Author review.** [Three response windows for 20231017_01](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/delay-spacing-D-20261230-v01/pulse-review.pdf>) · [Pulse records](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/display/pulses.csv>). B1 US62 and B2 US21 and US28 each have valid timing and 3,500 valid frames but no detected movement over five seconds. The terminal check passed. Apply rules 05–06 to the whole fish. Retain, request more evidence, defer or confirm exclusion with a reason. The current comparison omits this fish throughout.

**Result.** [Within-fish changes](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/display/paired.csv>) use the 700 Hz two-block pipeline and positive within-bout log vigor. Each five-cue summary requires at least three observations. Median ET minus PT was −0.2147 in 10/12 massed fish and −0.0747 in 13/14 spaced fish. ET was undefined for `20231017_04` and `20231018_03`, PT for `20231031_01`. [Figure 2 tests](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/display/holm18.csv>) give two-sided Brunner–Munzel P = 0.3621 and Holm P = 1.00 for the schedule comparison of ET minus PT. Removing the margins gives P = 0.3027 and Holm P = 1.00. The ET to LT comparison between schedules is unavailable with eight massed pairs. Five dates contribute paired changes in both groups. No clear difference or equivalence is established. Both schedules were paired, with different elapsed training times. A swim-priming pulse occurred between ET cues 4 and 5.

**Verification.** [Tables and producer identities](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/display/manifest.json>) · [Study renderer](<../../Processed Data/paper-behavioral-reanalysis/delay-spacing-D-20261230-v01/render.py>). Independent review reproduced the primary contrast and holds. The figure uses observed medians and 5,000 whole-fish draws, separate clocks and trial counts as in the two-block comparison. Panel c adds paired changes. The single-session Control model does not apply. Both views and the pulse page were inspected. The automated comparison to frozen 2A, 2D and 2G remains unverified for labels and strokes across the combined layout. Colours here distinguish schedules. No freeze.

### Untreated Delay memory inventory — 27 December 2026

**29 December · Run, provisional · untreated-spaced-delay-E-D-G-20261229-v1.** Joaquim requested a separate analysis of D and G alongside untreated E before deciding about pooling. Does the within-fish change from pre-training to early test recur across experiments? [Figure](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/untreated-spaced-delay-E-D-G-20261229-v1/untreated-delay-E-D-G.pdf>) · [Legend and denominators](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/untreated-spaced-delay-E-D-G-20261229-v1/untreated-delay-E-D-G-legend.md>) · [Zero-margin check](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/untreated-spaced-delay-E-D-G-20261229-v1/untreated-delay-E-D-G-zero-margin.pdf>) · [Artwork record](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/untreated-spaced-delay-E-D-G-20261229-v1/manifest.json>).

The [source roster](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/manifest.json>) applies the spaced restrictions below. The [run ledger](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/analysis.json>) records both blocks for 14 D Delay fish and 4 G fish per arm. The [summary producer](../scripts/workflows/delay/untreated_summary.py) verifies the original untreated E tables (16 Delay, 11 Control). The [display record](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/display/manifest.json>) binds all three sources. Keep E separately for its treatment comparison and retraining data. No Block 3 or retraining contributes here.

On the 700 Hz grid, display B1 CS5–64 and B2 CS1–30. Summarize Δ log vigor in natural log units using each fish’s median across at least three of five defined trials. PT uses B1 CS10–14, ET uses B2 CS1–5 and LT uses B2 CS26–30. Trial bands use 5,000 within-arm whole-fish draws per cohort. [Median within-fish ET minus PT](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/display/paired.csv>) with 100 ms margins was −0.051 in E Delay (12/16), −0.075 in D (13/14) and −0.032 in G Delay (4/4). Controls were −0.018 in E (9/11) and +0.015 in G (4/4). The signs persisted without margins. Estimates are descriptive. D has no unpaired group. G has only three Delay fish with PT and LT.

**Pending author review.** Reconcile the two D label conflicts below. Check [pulse flags](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/display/flags.csv>) and [individual eligibility](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/display/review.csv>), particularly the E terminal nonresponse in `20231214_01` and 24 silent pulse windows after the test in G control `20240709_01`. G lacks a B2 terminal pulse. The [first three intercue priming pulses](<../../Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1/display/pulses.csv>) lasted 38–53 ms in G, 89–116 ms in D and 55–101 ms in E. The first falls between ET cues 4 and 5. Age and reporter differences remain. No pooled estimate, test, exclusion ruling or paper adoption. Both renders were inspected. The automated comparison of the full layout to frozen 2A, 2D and 2G remains unverified for labels, strokes and ticks.

**29 December · Proposed replication, E scope unchanged.** [Catalogue v04](<../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v04/fish-catalogue.tsv>) and the original B1/B2 stimulus logs support two separate checks. For an untreated Delay versus unpaired comparison, start with 8–9 July 2024 (workbook 19, tab 1, rows 4–11). Each date has two Delay and two unpaired fish with both recordings. Restrict to B1 CS10–14 and B2 CS1–5, with B2 CS26–30 secondary. The first fixed pair in B2 is CS31. Keep cohorts separate because age, reporter line and later retraining differ. For a paired-only replication, workbook 12 tab 2 has 14 two-block fish with both spaced labels and spaced timing, plus massed-labelled `20231031_03` showing spaced timing. Hold it and the opposite discrepancy `20231031_04` for reconciliation. The four long training gaps follow B1 cues 24, 34, 44 and 54 in E Delay and these spaced recordings. Check eligibility and missing vigor independently before considering a cohort-stratified analysis. No pooling or new outcome analysis authorized by this note.

**Source check only.** I verified the [catalogue](<../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261224-v1/fish-catalogue.tsv>) against its manifest, checked the listed stimulus, camera and tail paths, and recounted logged cues by block. Counts below describe recordings. Historical “All blocks” coverage refers to matching per-fish filenames only. Eligibility, phase definitions and numerical agreement with the current pipeline remain open.

| Experiment | What is present | What needs review |
|---|---|---|
| [July 2024](<file:///E:/2024%2007_Long-term%20memory%20control,%20delay%20new>) · workbook 19, tab 1, rows 4–23 | 10 Delay and 10 unpaired Controls without puromycin. Block 2 and legacy combined files cover 8 + 10. Block 3 covers 8 + 9. | Delay 20240715_03 and 20240722_04 have only raw B1. The former has an excluded legacy B2 file under 2+3. Control 20240709_01 lacks B3. Count 20240715_02 once despite the OLD B1 log. Among B2 entrants, B1 spaced patterns cover 4 Delay and 9 Controls, continuous patterns 4 and 1. B2 has 70 or 80 cues. Confirm comparable early test windows within schedule before combining. |
| [October 2023](<file:///F:/Results%20(paper)/2023%2010_Long-term%20memory%20spaced%20vs%20massed%20delay>) · workbook 12, tab 2 | 16 massed and 16 spaced labels, all paired Delay by timing. 15 per label have both blocks and legacy combined files. 29 have 64 + 60 cues. | 20231019_01 and 20231020_04 have B1 only, filed under “died in between blocks” on D. 20231018_02 has 62 + 60 cues. 20231031_03 (massed label) has a spaced pattern and _04 (spaced label) a continuous pattern. Longest B1 training CS onset intervals after cue 14 were 728.1 and 134.8 s. The worksheet uses Trace labels. No unpaired comparison here. |
| [November–December 2022](<file:///E:/2022%2011-12_CC%20long-term%20memory%20%26%20savings>) | 116 catalogue keys across single-day and two-day protocols, including Trace. 20 single-day keys join 64 + 40 cues, with 13 Delay and 7 control labels. | Timing is unresolved for these 7 controls. Reconcile single-log sessions and identities across days separately. Catalogue omits an invalid event for 20221207_03. The keys do not count unique Delay fish. |
| November–December 2023 · untreated arms of B | 27 queued untreated pairs (16 Delay, 11 Control), 22 more untreated IDs held. Only 20231116_02 is untreated among the three fish with both event windows computed. | The [checkpoint](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-plan-20-handoff/checkpoint.json>) matches both ledgers below. Nine intake blocks, six computed blocks pending eligibility. Last updates 24 December UTC. [Process verification](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-plan-20-handoff/verification.json>) found no worker despite running labels. Cause unknown. [Plan 20 A](20_ANALYSIS_CODEBASE_CLEANUP.md) reopened only for [experiment E](#experiment-e--29-december-2026). |
| January 2024 · pilot C | 10 untreated Delay fish with two blocks alongside 7 treated fish. | Deferred separately, including the untreated arm. |

**Open source gaps.** [Workbook folder](<file:///F:/UPDATE%20Spreadsheets%20experiments>) · workbook 4, tab “3---” has January 2023 dates. Workbook 12, tab 1 includes 9–12 October 2023. No matching dates in catalogue stimulus paths. Trace the originals before counting these worksheet entries. The last four slots on workbook 19, tab 1, lack a new date. The July 25 mg/L directory was empty.

### Drug cohort review — 2026-12-24

**Resume here.** Check the linked generation and author decisions before extending a run. Update this section in place. The per-fish records own membership, reasons and evidence. Keep old outputs for historical checks only. The [additional drug figure](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/mk801-puromycin.pdf>) and its [input manifest](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/manifest.json>) bind this review to the saved rosters. A change in eligibility requires a new roster check before reusing a plot.

**MK-801 · author decisions recorded.** The [whole-fish record](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/mk801-remaining-raw-triplets-20261207-v1/current-cohort-20261223-v1/cohort-dispositions.json>) binds the [December run](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/mk801-remaining-raw-triplets-20261207-v1/current-cohort-20261223-v1/manifest.json>) and the evidence for each case. The plots use 157 included fish. Three are excluded by the author. Resolve the following before final selection.

- [ ] **Visual review by author.** Check the flagged training or terminal pulses against the saved tail angles, logs and tracking support for `20230420_09`, `20230421_02`, `20230421_08`, `20230421_10`, `20230425_03`, `20230425_07` and `20240626_03`. Open the linked evidence under each recording in the whole-fish record. Record the decision and reason there.
- [ ] **Log review.** Confirm the authoritative log for `20230425_02` (see its existing review above). Check the 475 ms terminal event and training durations for `20240618_01`. Both await author review. Resolve the three separate worksheet identities in `unresolved_worksheet_entries` against original triplets before counting them.
- [x] **Prior cleanup scope closed.** The [retirement record](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/mk801-raw-triplet-reanalysis-20261206-v1/parquet-retirement.json>) covers the ten approved intermediate files only. Any further removal needs a separate file-specific decision.

**Puromycin A · fixed 3-s Trace, 0 and 5 mg/L.** The [December execution and review record](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-A-20261206-v1/current-cohort-20261223-v1/manifest.json>) reports 31 newly processed and 33 shared recordings with verified results out of 69 in the [source queue](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-A-20261206-v1/queue.json>). All 64 plotted fish await whole-fish eligibility review. Reuse verified results when this work resumes.

- [ ] **Protocol.** Reconcile pairing for `20230519_12` and the shortened phase map for `20230803_10` before using their trials.
- [ ] **Clock.** Review `20230803_09`, `20230803_11` and `20230803_12` against the [clock audit](<file:///F:/Analysis%20%2B%20Paper/Analysis/records/scientific-evidence/audits/2026-12-05-independent-clock-check.md>). The last case also needs a verified current receipt. Keep all five held cases separate from exclusions.
- [ ] **Worksheet reconciliation.** [Workbook 8](<file:///F:/UPDATE%20Spreadsheets%20experiments/8.%20Experiments%2016-May%202023_unpaired%2C%20trace%20with%20Puromycin%20vs%20without.xlsx>) lists `20230517_04`, `20230518_06` and `20230519_06` outside the queue. Check whether each was acquired, renamed or never recorded. The manifest's `legacy_review` remains open. Check unique evidence and readers before presenting any removal for author approval.

#### Experiment E · 29 December 2026

Joaquim reopened Plan 20A for this analysis alone. The [active plan](https://chatgpt.com/space/page_c62db66a75a48191a240ad34358e4095) uses the November–December 2023 spaced Delay experiment, legacy `delayLongTermSpacedpuromycin5mg-all`. Use the [versioned E manifest](<../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/experiment-E-training-only-20261229-v1/manifest.json>) and [execution ledger](<../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/experiment-E-training-only-20261229-v1/analysis.json>). Retain only fish with linked B1 and B2. Of 48 technical candidates, 27 are untreated (16 Delay, 11 controls) and 21 received 5 mg/L in training only (10 Delay, 11 controls). Omit all six exposed in both blocks. Preserve workbook 13 sheet, date, notes and original assignment. Keep the 26 prior holds, January pilot and other experiments outside this run.

The [E producer](../scripts/workflows/delay/experiment_e.py) verifies the historical inventory, current catalogue, raw triplets and measurement records. The prior producer fingerprint changed. Use the new Delay environment and preserve the original generation read-only. Count the interval from B1 last CS offset to B2 first CS onset. The historical `gap_ms` ends at the first priming US. Check the additional US during retention separately from swim priming and paired retraining.

Review tracking, viability and pulse flags with Joaquim before comparisons. Use the 28 December Figure 2 Delay A/D/G methods with E data alone. Summarize Δ log vigor with at least three defined cues per five, primary B2 1–5 minus B1 10–14, secondary B2 26–30. Preserve unsupported observations as missing. Compare Delay and control changes within dose, then assess their difference across doses directly and repeat within sheet 2. Follow the active plan for multiplicity, contributor minima and model checks.

**29 December · Descriptive E plots pending eligibility.** [Main PDF](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/experiment-E-vigor-20261229-v1/experiment-E-vigor.pdf>) · [Legend](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/experiment-E-vigor-20261229-v1/experiment-E-vigor-legend.md>) · [Zero-margin check](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/experiment-E-vigor-20261229-v1/experiment-E-vigor-zero-margin.pdf>) · [Display tables](<../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/experiment-E-vigor-study-20261229-v1/display/manifest.json>) · [Study record](<../../Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/experiment-E-vigor-20261229-v1/manifest.json>). All 96 recording blocks passed the source checks. At both margins PT and ET are defined for 12 untreated Delay and 9 controls, 7 training-only Delay and 8 controls. The contributor counts on individual phases can differ. The E ledger retains ten fish for pulse or movement review. Show actual contributors under each curve until Joaquim adjudicates eligibility. Keep formal group contrasts and tests pending.

The [renderer](../scripts/workflows/delay/experiment_e_plots.py) follows the 28 December measurements and the 29 December v13 display scale for the five-cue summaries. Two recording clocks replace the single session. The trial axes expand to include the full pointwise intervals. The study record binds frozen A/D/G references, current artwork and legend inputs, figure hashes and style checks. The checker resolved the SVG styles but could not match the panel-letter role between a six-panel study and the frozen groups. Visual review of both saved PNGs confirmed readable letters, phase guides, keys, intervals and spacing. Bold treatment headings identify columns. The study combines heatmap, point, whisker and curve roles from separate references. This is a provisional review with no selection or freeze.

**December 24 checkpoint · historical scope only.** **Puromycin B · 3-hour retention, spaced Delay, 5 mg/L.** Under the [24 December decision](../docs/paper/decisions.md#spaced-delay-puromycin-b-processing--24-december-2026) the author approved the recovered phases and a start with verified group B fish. This supersedes the [earlier hold](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/admission-decision.json>) for that scope. Keep the 10 mg/L January pilot separate, including its untreated fish. Preserve the original [intake and per-ID holds](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/current-cohort-20261224-v1/manifest.json>) and the [700 Hz processing ledger](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/current-cohort-20261224-v1/analysis.json>). Leave both stages stopped. The working inventory governs technical routing only. The author decides whole-fish eligibility before primary comparisons.

For historical B identity checks, check the [comparison and source hold](../docs/running-analysis/run-pipeline.md)
and run `.venv/Scripts/python.exe -B -m scripts.maintenance.check_puromycin_resume`
from Analysis. The producer binds every package Python file, including figure
helpers. A matching input report does not establish that the earlier process
has stopped or that any individual fish is eligible.

- [x] **Approved cue map.** The [legacy phases](../legacy/modules/my_experiment_specific_variables.py#L2603) and [five-trial comparisons](../legacy/scripts/5_NormalizedVigorPlotting.py#L546) indicate Block 1 baseline CS 5–14 and training 15–64, then priming and Block 2 retention CS 1–30 and retraining 31–60. Use independent clocks. Analyze Block 2 cues 1–30 before paired retraining in both original arms. Cue numbers restart for Block 2. Compare late baseline (B1 10–14) with early and late retention (B2 1–5 and 26–30). Record unrelated US overlaps and missing observations. Four priming USs precede retention. Historical whole-fish selection is separate.
- [x] **Intake started.** The [source queue](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/queue.json>) has 80 IDs. The 54 queued pairs comprise 27 treated and 27 untreated fish. Distinguish exposure in both blocks (six treated) from training-only exposure (21 treated) using [Workbook 13](<file:///F:/UPDATE%20Spreadsheets%20experiments/13.%20Experiments%2016-Nov%202023_unpaired%2C%20delay%20spaced%203-h%20long%20memory%20with%20Puromycin%20vs%20without.xlsx>), sheets 1–2. Preserve timing, assignment and QC evidence before comparing groups. No inference or paper roster approved.
- [ ] **Source follow-up.** Block 2 for `20231207_03` and `20231208_01` was absent from the three checked 5 mg/L source trees on G:, L: and D:. Check alternate IDs, backup or session notes. For `20231214_03` the saved first log stops at cue 41 while the camera continues for about 70 min. Seek the corrected log or an interruption record. Do not reconstruct trials. Reconcile catalogue keys for `20231213_02`, `20231214_02`, and `20231214_03` with the L: acquisition evidence before release.
- [ ] **Cross-block identity.** Hold all 16 September–October 2024 IDs. Setup labels change across blocks and the current inventory keeps separate acquisition keys. Confirm the transfer rule and untreated status before joining. For `20241020_04`, the hyphenated Block 2 camera covers all tracking IDs except a single leading tracking frame and ends on the same ID. This supports a within-block match only. Request a corrected Block 1 log for `20241013_01`.
- [ ] **Whole-fish review.** Retain `20231124_02` for terminal review (475 ms). Check the worksheet evidence for `20231212_02` and `20231213_02` (cue LEDs and handling), `20231213_04` (development), `20231215_02` (weak UV and discard note), and `20231219_03` (pins). Review detector and tracking support for flagged training pulses and terminal checks after processing. Do not turn technical holds or legacy choices into exclusions automatically.
- [ ] **Historical roster · provenance only.** The [historical pooled tables](<file:///F:/Results%20%28paper%29/2023%2011_Long-term%20memory%20control%2C%20delay%20spaced%20training%20with%20Puromycin%20%285%20mg%20per%20L%29/All%20blocks/Processed%20data/pkl%20files/3.%20Pooled%20data>) contain 67 distinct IDs, 58 in B and nine labeled untreated from the [January pilot queue](<file:///F:/Analysis%20%2B%20Paper/Processed%20Data/paper-behavioral-reanalysis/puromycin-C-20261206-v1/queue.json>). Reconcile `20240111_01` first. The two block labels disagree and [Workbook 13](<file:///F:/UPDATE%20Spreadsheets%20experiments/13.%20Experiments%2016-Nov%202023_unpaired%2C%20delay%20spaced%203-h%20long%20memory%20with%20Puromycin%20vs%20without.xlsx>) sheet 3 row 16 indicates treatment. Sheets 1 and 2 distinguish exposure in both blocks from first-block-only exposure. Check the original treatment record and the later exclusion entries for `20231213_04` and `20241020_02` against the historical pooled table. Continue with the verified B roster. Preserve the earlier tables for comparison and keep the January conflict out of the current run.

**Puromycin C · 10 mg/L pilot.** Deferred by author. Check the pilot labels before any reuse of controls. New processing requires explicit release under the linked queue.

**Figure follow-up.** The exploratory packet uses the shared [assay definitions](../src/classical_conditioning/config/experiments.py) and [figure contract](../configs/paper-figures/figure-elements.json). Doses occupy separate columns. Before plotting retention, verify the spaced Delay definition and phase mapping. If doses are overlaid, review [historical dose shades](../legacy/modules/my_experiment_specific_variables.py#L2502) with the author before adopting them.

During the discarding review, ask whether the proposed viability-test and long-US response checks refer to distinct observations, and specify which pulses, windows and response evidence each uses. Compare them with the standing terminal viability and training-US decisions and route disputed fish to the author. Evaluate the linked [NaN-fraction proposal](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#paper-scale-evidence) at its intended measurement level before considering any cohort consequence.

On 2026-10-11 the author requested combining **all legacy discarding steps**, with review later. The combined review below covers preprocessing, propagation through grouping/scaled plots, normalized-vigor row/completeness and paired-test filters, all four learner variants and display selectors. Preserve each original rule, order, default, threshold/configuration, AND/OR logic and bypass; do not silently intersect all rules into a new primary population. Later review must approve the disposition and numerical policy before activation. Current automatic assessment omits some of these later families; documentation consolidation does not change that execution.

## Author interview notes through row 16 — 2026-12-03

**Historical record.** The [5 December timing decision](../docs/paper/decisions.md#stimulus-timing-gates--5-december-2026) supersedes the older duration thresholds below, including rows 03–04. Use the [author worksheet](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>) for later clarifications and open questions.

The table preserves the interview wording. For rows 03–04, use the [current terminal procedure](#boundary-and-evidence) for both pass and nonresponse review. The [scientific decision
record](../docs/paper/decisions.md#2026-12-03--reviewed-us-responsiveness-for-future-primary-cohorts)
records the change to primary membership. Operational criteria and cohort
application still require separate review and instruction.

| Worksheet row | Author decision and remaining evidence |
| --- | --- |
| 01 · Processed input | Flag an unreadable processed file and wait for the author's rebuild decision. Keep the case pending and record the failure and raw-input availability. |
| 02 · Technical coverage | Even one tracking gap puts overall fish eligibility up for review. Record the affected trials and windows. Coverage thresholds remain open. |
| 03 · Last-US duration | Identify the terminal check from the protocol. Apply the sole terminal duration criterion of logged duration >400 ms. Exactly 400 ms or a missing/uncertain terminal check leaves viability unresolved. Assess every fish and share one tail-angle plot with row 04 when available. Clear ongoing movement in the five-second window counts toward viability; record whether a new bout starts separately. |
| 04 · Last-US response | Exclude the whole fish for visually confirmed stillness throughout the five seconds from onset of an identified, plausible terminal pulse logged at >400 ms with clean tracking throughout. A plausible corrected log suffices for stimulus evidence. Record failure of the terminal check and leave its biological or hardware cause unknown. Visually review apparent detector misses. Flag unevaluable checks separately. |
| 05 · Train US response | A visually confirmed missed response to even one full Train US with clean tracking is grounds for primary exclusion, even if the fish responds to the last US. Explicitly flag the fish and trial and show the pulse and tracking evidence. |
| 06 · Re-Train US response | Apply the same reviewed five-second rule to Re-Train. Record the trial and phase and preserve earlier evidence for whole-fish adjudication. Distinguish a protocol without Re-Train from missing expected Re-Train evidence. |
| 07 · Baseline bouts | Keep the fish eligible when baselines are quiet with valid tracking. Record valid stillness and mark the affected trials unavailable only for comparisons requiring baseline bout intensity. |
| 08 · Response-window bouts | Keep the fish in the primary cohort when response windows are quiet with valid tracking. Record valid stillness for movement analyses and mark the affected windows unavailable for comparisons requiring response bout intensity. |
| 09 · Discard record and enforcement | Use the reviewed cohort manifest as the only discard list. Derive exclusion reports from it and retain the source files. Every primary paper output must stop with an error if it cannot verify that it used the approved cohort version. |
| 10 · Example fish | Main-paper examples must come from the approved cohort for the analysis they illustrate. Record the selected fish, trials, and display window as part of the figure provenance. |
| 11 · Grouping and review overview | Keep a single review page showing the excluded fish together. Use the same verified cohort for primary grouping displays and pooled analysis inputs. |
| 12 · Scaled-vigor plots | Remake a primary plot from verified cohort inputs if its existing input cannot be verified. When only part of the approved group contributes measurements to the plotted block, give both counts in the caption, for example “25 of 28 fish contributed.” |
| 13 · Normalized-vigor cohort | Apply the reviewed cohort without a branch-level discard switch. The author declined a full-experiment normalized-vigor sensitivity that adds back fish excluded solely for a missed US response. |
| 14 · Analysis scope and CS color | Use all ages and rigs in the approved cohort by default. Restrict to a rig only when explicitly declared in the analysis setup. Preserve the option to pool by conditioned-stimulus (CS) color as a separate analysis setting from rig and plot colors. Verify the source and completeness of CS-color labels before pooling. |
| 15 · Window coverage and vigor | Record valid tracking coverage, usable computed vigor, and whether a bout was observed separately for each window. Keep the legacy trial-level cutoff of more than 90% missing vigor in either window under consideration. Its final use and any additional minimum usable sample count or duration remain open. Valid stillness follows rows 07–08. |
| **16 · Trial eligibility for mixed models** | **Keep each trial for any analysis where the measurements that analysis needs are usable, and keep the fish in the cohort.** Record the missing or unusable inputs for each affected analysis. |

**Interview paused at row 17.** Resume with the six-trials-in-any-block
question after the author reviews the modeling alternatives. Use the same
worksheet IDs to trace each deferred question to its owner.

| Worksheet rows | Decision owner |
| --- | --- |
| 17–22 | [Plan 06](06_ANALYSIS_AND_STATISTICS.md#deferred-discarding-questions-rows-1722) owns mixed-model and other comparison eligibility, paired coverage, and fit warnings/failures. [Plan 3.1](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md#cohort-and-comparison-eligibility) applies these questions to Figure 2 candidates. |
| 23–27 | [Figure 3 learning notes](../docs/paper/figures/figure-03/learning-notes.md#eligibility-and-denominators) cover learner inputs, epoch/block coverage, feature availability, feasibility and classification status. [Plan 5.1](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md#consequences-of-learner-eligibility-for-figure-4) owns the consequences for Figure 4 profiles and contributor counts. |

When updating the editable worksheet, carry the decisions through row 16 and the
model-plan handoff into its paired Markdown and HTML. Preserve the October
worksheet version and refresh the source and review bindings for the new version.

## Combined legacy review: rules and their original stages

**Review pending.** The following source-linked inventory brings the earlier combined legacy review into this plan. It does not approve numerical thresholds, enable exclusion switches, recompute a cohort or change accepted panel freezes. The dated original is recoverable from Git commit `5ef37f5b84b0e71b87f0e65ed97579907dbdfecc` at `records/scientific-evidence/audits/fish-selection-policy-review-2026-10-11.md` (SHA-256 `3913af082071c09ca4f182dffb86047afeebe705de48e7fa374fe129a9e52133`).

The combined package preserves where a rule acts and its original recipe. Gathering rules together does not mean AND-ing every check into one new primary exclusion switch. List propagation is not a new independent check, model sample-size gates are not fish quality rules, and example selection is not population eligibility.

| Stage/source | Behavior to preserve for review | Executable default or scope | Proposed review ownership; not approval |
|---|---|---|---|
| Preprocessing `run_discard` | Failed/unreadable per-fish inputs; viability, Train/Re-Train, baseline and CR checks below; legacy logs/file movement | `RUN_DISCARD=False`; runs only if explicitly enabled | Processing disposition versus technical/behavioral screening must be distinguished |
| Last observed US viability | Last observed US end at least 0.4 s after onset and bout in inclusive 0–5 s window | Inside enabled preprocessing discard route | Rows 03–04 separate duration warnings from author-reviewed primary exclusion |
| Train US response | Bout in each selected observed Train US trial within inclusive 0–5 s | Same route; preserve exact block matching and event availability | Row 05 defines author-reviewed primary exclusion |
| Re-Train US response | Same check when the source route has a Re-Train block; absence has legacy bypass behavior | Same route; report absent-block versus unevaluable cases | Row 06 defines author-reviewed primary exclusion and preservation of Train evidence |
| Baseline bout completeness | At least 3 bout-bearing trials in each selected five-trial block, baseline inclusive −15–0 s | Source block set/windows preserved, including Late Pre-train, Early Test and Late Test | Eligibility/sensitivity; no automatic primary exclusion from activity alone |
| CR bout completeness | At least 3 bout-bearing trials per required block in experiment-specific inclusive CR interval | Preserve selected-CS/empty-selection guards, trial mapping and original thresholds | Outcome-dependent eligibility/sensitivity |
| Grouping (`3_FishGrouping`) | Reads `Discarded_fish_IDs.txt`; separates included/discarded heatmap grids, but pooled rows are not equivalently filtered | `APPLY_FISH_DISCARD=True` when list exists | Propagation/display difference, not another biological criterion |
| Scaled vigor (`4_ScaledVigorPlotting`) | Reads/reuses the same list for plotted/processed tables | `APPLY_FISH_DISCARD=True` when list exists | Propagation; review population consistency |
| Normalized vigor (`5_NormalizedVigorPlotting`) | Optional reuse of list at aggregation/model/plot entry points | `APPLY_FISH_DISCARD=False` | Propagation is disabled by default, other row/statistical filters still exist |
| Normalized pooled metadata scope | Optional age and rig/setup-color restrictions; condition, alignment, selected blocks/windows | Age/setup defaults are `all`; selected plot/experiment routes define remaining scope | Experiment scope/display/analysis selection; cannot be mistaken for generic QC |
| Normalized finite-row preparation | `prepare_main_df` drops missing normalized vigor, trial/block, baseline and response fields | Applied when that model preparation route runs | Reason-coded row eligibility |
| Normalized ANY-block fish rule | `prepare_main_df` retains fish meeting `minimum_trials_per_fish_per_block` in **any** block, then retains their remaining rows | Executable ANY-block behavior, not an all-block requirement | Preserve for comparison; final analysis-specific completeness decision remains open |
| Normalized paired block test | Wilcoxon branch builds a subset with all requested blocks; skips when block coverage is missing | Conditional statistical branch | Paired-contrast eligibility, not whole-cohort exclusion |
| Normalized plotting/statistics finite subsets | Nonfinite outcome removal, available pairs, requested blocks and coverage-dependent plotting/test subsets | Per consumer; retain original selected windows and denominators | Row/block/display/model eligibility and contribution counts |
| Learner variants: input preparation | Missing fields, normalized outcomes/baseline/response validity and selected features | Separate nominal/new/improved/WIP recipes; configuration overrides may differ from dataclass defaults | Pre-fit learner eligibility, not primary membership |
| Learner epoch/block completeness | Required feature epochs and per-five-trial-block counts; active recipes include 6 trials per epoch and 3 per constituent block | Preserve actual instantiated configuration and acquisition/recovery feature selections for each variant | Learner-specific eligibility; do not silently unify variants |
| Learner feature completeness | Intersection of fish with required acquisition/recovery/model features; finite transforms and model-derived failures | Later in feature/model calculation, outside the current pre-fit assessment | Learner eligibility with explicit unavailable/uncertain status |
| Learner model sample-size gate | Minimum fish with all features can abort a model fit | Variant/configuration dependent | Model feasibility, not exclusion of individual fish from paper cohort |
| Example-fish plotting (`2_ExampleFishPlotting`) | Selected fish, conditions, trials and display windows | Manual illustration scope; trace all source selectors in the index | Display selection only |

The [selection source index](../records/scientific-evidence/audits/legacy-selection-source-index-2026-10-11.json) covers all nine current legacy scripts with hashes and selection-related source-line candidates. Comments and repeated calls are not independent rules. The [selection inventory](../records/scientific-evidence/audits/EXCLUSION_AND_SELECTION_INVENTORY.csv) also includes current consumers. Original executable semantics remain in the legacy files.

### What the current assessment covers

The automatic assessment includes readability, last/Train/Re-Train US, baseline/CR bout checks, propagation metadata, and a merged pre-fit learner-input prerequisite. [Additional observation tables](../docs/paper/methods/recording-quality-and-cohorts.md#reading-and-retaining-the-evidence) project normalized-vigor missing fields, the six-trial ANY-block rule, selected paired-block coverage and variant-specific learner prerequisites. Later model-derived failures require model execution. The combined exploratory status projects rules on the selected refactored metric. The technical defaults of one matched frame and zero minimum valid-frame fraction still need paper-policy review.

Some exploratory and manual routes still bypass the shared cohort; they require migration. Valid immobility is not proof of tracking failure, and bout-only vigor can be undefined for a no-bout window. Preserve original rule order, defaults, AND/OR logic, bypasses and dependencies when evaluating alternatives; repeated application of a list is not independent attrition.

## Detailed consolidation and later-review workflow

This sequence implements the author's request to collect all legacy discarding steps first and review the solution later. The documentation/source inventory is available; executing the evaluation, approving rules and enabling the final policy are future work. Progress belongs only in the implementation index. Plan 02 remains before Plan 06.

### 2.1 Establish the source and recording inventories

- Authenticate all nine legacy scripts: preprocessing/discarding, example plotting, grouping, scaled vigor, normalized vigor, and nominal/new/improved/WIP learners. Include their helper/configuration dependencies and earlier revisions where a rule changed.
- For every selection-related operation, record its source revision/hash, function/call site, execution stage, affected unit, inputs and output consumers. Distinguish actual instantiated settings from unused dataclass defaults or comments.
- Record the complete expected paper recording denominator supplied by Plan 01, including incomplete, ambiguous, failed, unprocessed and unavailable recordings. Identify which saved inputs can authenticate each legacy recipe; absent inputs remain explicit.
- Extend the existing [source index](../records/scientific-evidence/audits/legacy-selection-source-index-2026-10-11.json) and [selection inventory](../records/scientific-evidence/audits/EXCLUSION_AND_SELECTION_INVENTORY.csv), rather than creating another independent fish list.

**Deliverable:** One source-linked rule catalogue and expected-recording inventory. Source-line candidates are reviewed into actual operations; comments and repeated calls are not counted as independent rules.

### 2.2 Collect post-preprocessing screening

Document and later reproduce these as distinct original rules:

1. Readability and presence of per-fish inputs; raw/processing failures and ambiguous identity.
2. Last observed US viability: observed event/end timing and the original bout-bearing window.
3. Train US bout response in the original selected trials/windows.
4. Re-Train US response, including the original absent-Re-Train bypass.
5. Baseline bout-bearing trial completeness in each original required block.
6. CR-window bout-bearing trial completeness, including experiment-specific windows and empty-selected-CS guards.
7. Resulting text lists, reasons and original file-move behavior as historical provenance only.

Capture exact boundaries, counts, event interpretation, AND/OR logic, enabled/disabled flags and fail/unevaluable behavior. `RUN_DISCARD=False` in the current legacy source is recorded accurately. Supported evaluation must never reproduce destructive file movement. Preserve valid immobility separately from tracking failure and undefined bout-only vigor.

**Deliverable:** Individual rule definitions and source-specific preprocessing-screen recipes, with no numerical policy approval implied.

### 2.3 Trace propagation into grouping and scaled-vigor consumers

- Follow `Discarded_fish_IDs.txt` and reason files through grouping, per-fish grids, pooled data and scaled-vigor processing/plots.
- Record that grouping can split heatmaps without equivalently filtering pooled rows; record scaled-vigor list application and its defaults.
- Trace every reused list to the rules that produced it. Do not count reapplication of a previously excluded fish as additional independent attrition.
- Include manual condition/fish/trial/example selectors and metadata restrictions. Distinguish processing scope, illustration selection and actual model population effects.

**Deliverable:** Producer-to-consumer graph showing where nominally related plots/tables use different populations.

### 2.4 Collect normalized-vigor plotting and statistical filters

Keep the later families separate from post-preprocessing checks:

1. Optional discard-list reuse (`APPLY_FISH_DISCARD=False` by default here).
2. Age, setup/rig, condition, alignment, block and trial-window selection.
3. Missing/nonfinite normalized vigor, baseline/response and trial/block fields removed by model preparation.
4. Minimum-trial fish selection in `prepare_main_df`: the executable **ANY-block** rule, its configured minimum and the remaining sparse rows retained after it passes.
5. Paired-test complete-block/pair subsets, missing-block skip behavior and analysis-specific contributing counts.
6. Other plotting/model finite-row, available-pair and coverage subsets discovered in the source scan.

The ANY-block rule and a possible all-required-block alternative are different recipes. Preserve the inherited behavior before comparing alternatives; an all-required-block fix is not silently approved by this plan. A paired contrast can require complete pairs without removing that fish from unrelated analyses.

**Deliverable:** Explicit fish-, trial-, block- and contrast-level eligibility definitions, with the original order and defaults preserved.

### 2.5 Collect all four learner variants

- Record each variant's input fields, finite/positive transformations, selected acquisition/recovery features, epoch trial counts and constituent-block completeness checks.
- Keep the actual configured thresholds, selected features and variant-specific differences; a merged pre-fit prerequisite is not equivalent to running four complete classifiers.
- Include later feature/model failures, intersections of fish with required features and minimum-fish model-feasibility gates. Identify whether a failure removes rows, marks a fish ineligible or stops a model.
- Preserve controls as references and eligible/insufficient/uncertain statuses separately. Labels are outcomes of a method, not primary inclusion criteria.
- Use the Figure 3 learning notes for learner-specific decisions. Assessment and final learner-method validation remain distinct; do not fit new classifiers merely to populate the exclusion catalogue.

**Deliverable:** Four source-specific eligibility profiles plus a comparison of shared versus variant-specific requirements and unevaluable cases.

### 2.6 Define one evaluation contract, without activating a primary policy

Specify a future audit-only evaluator that reads authenticated inputs and publishes one combined evidence bundle:

- Stable experiment/condition/fish identity, recording inventory status and source/configuration/recipe hashes.
- Per-operation unit (recording, fish, frame, trial, block, pair, feature or model), observed evidence, exact parameter values, rule status and reason.
- `pass`, `fail`, `not_applicable` and `not_evaluable` states with explicit semantics. Missing input is not a pass; unavailable processing is not automatically a biological exclusion.
- Dependencies and applicability: evaluate independent checks even when an earlier rule fails, and mark genuinely dependent checks unevaluable when their required inputs are absent.
- Original stage order and cumulative attrition for each original executable recipe, plus independent rule effects and overlap. Comparisons across incompatible metrics/windows/versions remain labelled as different recipes.
- Fish/trial/block/model counts by experiment/condition and complete expected denominator; distinguish exclusions, pending processing and analysis-specific noncontribution.

Reuse the existing technical/exploratory assessment where it matches the intended recipe. Add the missing normalized-vigor and later learner families to the common evidence contract when implemented; do not force all rules into one global Boolean intersection. Rules with no authenticated reproduction inputs remain documented and unevaluated.

**Deliverable:** An auditable evaluation specification and, when the evaluation work is authorized and inputs are ready, a combined external rule matrix, flow/overlap tables and provenance bundle. No current source data, cohort or frozen figure is changed.

### 2.7 Prepare the later author-review packet

The packet must show:

- Every inherited rule and default, grouped by original stage, with source evidence and actual population/row effects.
- Which rules are already evaluated by `assess-discarding`, which are absent from it, and which later consumers currently bypass the shared cohort.
- Counts for original recipes and explicitly labelled alternatives, including ANY-block versus required-block completeness where evaluable.
- Disposition of each rule: technical or author-reviewed US primary membership, processing disposition, outcome or learner eligibility, display selection or repeated propagation.
- Unresolved thresholds, partial-recording treatment, minimum usable information, per-contrast block requirements and unevaluable cases. Do not select settings using favorable condition effects.
- A draft coherent pipeline and versioned policy definition, identifying accepted boundaries separately from proposed numerical choices.

**Review checkpoint:** Present the expected inventory and the evidence for the technical and reviewed US criteria. Resolve pulse duration and tolerance by protocol, evidence of full delivery and clean tracking, coverage thresholds, and how to handle unresolved cases before applying C0 and approving the C1 manifest. Review deferred model thresholds in the plans above.

### 2.8 Implement and freeze only after the policy review

1. Record approved C0 criteria, parameters, exceptions, scope, rationale and evidence in the scientific decision register and versioned policy configuration. The assessment defaults of one matched frame and zero minimum valid-frame fraction are not approved paper criteria.
2. Validate against the expected paper inventory. Preserve failed and pending cases, retain every independently evaluable reason, and test that the US-response rule requires the author's explicit visual decision. Flag under-delivery and missing evidence for review.
3. Generate and review one draft per-fish cohort manifest, then freeze C1 with the explicit cohort command. Save numerical payloads externally and retain policy/provenance records in the repository.
4. Build authenticated cohort trial outcomes and sample flow. Migrate supported population models/figures to this cohort once; replace private downstream fish lists with explicit cohort-authenticated eligibility artifacts.
5. Keep outcome/model/learner/display eligibility reason-coded without rewriting primary membership. A fish with no eligible rows still appears in sample flow.
6. Publish primary and separately identified approved sensitivity results. Later changes require a new policy/cohort identity and invalidate dependent results; historical methods and accepted figure freezes remain unchanged.

**Deliverable:** One approved policy, one reviewed immutable paper cohort, supported consumer migration and complete inventory-to-figure count reconciliation. This phase cannot be declared complete from the existence of assessment code or fixture tests.

### 2.9 Required implementation checks

- Source/configuration hashes, original default switches and original AND/OR/bypass semantics are reproducible.
- Repeated discard-list propagation does not create double-counted exclusions; separate original recipes retain their own denominators.
- Unknown/duplicate/mismatched identities and stale inputs fail explicitly; unavailable inputs remain unevaluable.
- Assessments are deterministic and auditable; no evaluator moves/deletes scientific source files.
- Changing conditioned-response strength, baseline or response-window stillness, or learner labels leaves primary membership unchanged. Verify that a missed US response changes membership only through a recorded author decision with full-pulse and clean-tracking evidence.
- Fish membership is applied once, joins are validated and row/model eligibility cannot silently alter the primary cohort.
- Counts reconcile at recording, fish, trial, block, contrast, feature/model and displayed-contributor levels.
- Author approval is required before draft numerical criteria drive a new paper cohort. No scientific method or threshold is frozen by editing this plan.

The existing cohort boundary and assessment infrastructure supply part of this workflow. The complete legacy evaluation, later policy review and paper-scale consumer migration remain future work.

## Required evidence and exit gate

- Unknown, duplicate, missing, condition-mismatched fish and stale artifact
  hashes fail rather than disappearing.
- Manifest application is row-order invariant. Outcome and learner eligibility
  changes leave the approved cohort hash unchanged.
- An included fish with no eligible outcome rows remains visible in sample
  flow; every ineligible row has a reason.
- Cohort hash changes invalidate dependent results. Every supported
  population table, model, and figure carries the matching cohort identity.
- No supported downstream command reads active legacy discard lists or
  constructs a private inference population.
- Counts reconcile from complete inventory through final figures, with named
  eligibility reasons for any outcome-specific difference.

The work is complete when Gate C0 is approved, a reviewed immutable C1 cohort
is frozen, all population consumers authenticate that cohort, and the sample
flow reconciles. Earlier detailed cohort plans remain in Git history; this
plan owns the current requirements.

When reviewing historical outputs, reconcile the recorded reason with detector-valid exposure. The earlier product could label an observed quiet window `no_detector_valid_samples`. The current trial table reports `no_detected_movement` for observed silence and an undefined count when valid exposure is zero. Record whether any historical decision used the reason alone. [Source trace](../records/scientific-evidence/audits/2026-12-03-behavioral-code/README.md)
