# Restore valuable legacy QC and analysis plots

**Status — Deferred.** This proposal is saved for later consideration. It does not schedule an implementation or authorize a data run.

## Summary

Restore useful inspection and analysis capabilities from the February–March codebase across all six numbered scripts, starting with preprocessing and individual-fish quality control (QC).

**Future implementation covers code, documentation and tests only.** Do not generate real-data reports, process experimental recordings, rerun statistical analyses or modify existing scientific outputs.

Use February revision `2f63ef4`, the earlier `b0dfcb3` grouping implementation and March revision `bf46bf7` as historical references alongside the [capability audit](../../records/scientific-evidence/audits/2026-12-05-february-march-capabilities.md) and [February notes](2026-12-05-february-legacy-functions-to-revisit.md). Check the current tools before extending them. The [scientific decisions](../../docs/paper/decisions.md) govern new analysis.

## 1. Restore preprocessing and individual-fish QC

| Capability | Implementation |
|---|---|
| Full-session behavior overview | Plot distal tail angle in degrees against elapsed hours, with tracking support, stimulus timing and visible recording gaps. Preserve brief movements during downsampling using minimum and maximum values. |
| Camera and tracking QC | Consolidate existing frame-loss, clock, tracking-validity and synchronization diagnostics. Add distributions across recordings and links to individual anomalies. |
| Protocol inspection | Combine existing stimulus timelines, event counts, duration checks, interstimulus intervals, pairing errors and recorded-versus-expected schedules. |
| All-trial inspection | Generate aligned CS and US trace stacks showing angle, within-bout vigor, stimulus intervals and missing tracking. Support selection by acquisition event number. |
| Individual heatmaps | Restore comparable CS- and US-aligned views with shared scales, phase boundaries, trial identities and coverage indicators. |
| Exclusion review | Present flagged, pending, reviewed and unavailable fish in comparable heatmap grids, with reasons and links to supporting evidence. |

Reuse the existing capture clock, movement state, protocol verification and [selected-event traces](../../docs/running-analysis/rendering.md#inspect-a-us-pulse-by-acquisition-number). Extend them where necessary without duplicating scientific computations.

Apply the approved median/MAD normalization to new vigor heatmaps. For US alignment, reuse the existing Figure 1 companion's assay-specific baseline definitions where applicable. Leave unsupported baseline mappings explicitly unavailable.

## 2. Restore grouping and downstream analysis plots

### Scripts 3–4 — Grouping and scaled vigor

- Single-fish heatmap contact sheets grouped by experiment, condition and review status.
- Population heatmaps accompanied by contributing-fish counts and coverage.
- Individual catch-trial profiles alongside pooled catch trials.
- Block-by-block and phase-by-phase comparisons.
- Visible distinctions between valid inactivity, absent bouts, missing tracking and undefined normalization.

### Script 5 — Response and baseline analysis

- Per-fish baseline and response trajectories with their corresponding normalized outcomes.
- Condition-level trajectories with individual fish, medians and interquartile ranges.
- Block and phase boxplots, paired individual changes and trial-level contribution counts.
- Separate displays of arithmetic vigor ratios, log-median differences and swimming time.

Reuse existing cohort-response renderers and verified trial outcomes. Preserve current assay-specific timing margins and reviewed-cohort requirements.

### Script 6 — Learner diagnostics

Extend the existing learner comparison and individual atlas tools to support the following views and exports.

- Observed individual and group trajectories.
- Acquisition-versus-recovery feature scatterplots.
- Sorted fish-level mixed-model estimates with uncertainty.
- Modelled trajectory overlays.
- Individual classification cards and combined heatmap grids.
- Exportable classification evidence and trial attrition tables.

Keep the fifth LogMedian classifier as a separately authenticated historical replay, following the [Figure 3 learning notes](../../docs/paper/figures/figure-03/learning-notes.md#historical-replay). Do not infer missing original inputs or promote exploratory labels into the paper cohort.

## 3. Preserve two historical computations

Add an explicit `--legacy-diagnostics` option for the following calculations when the necessary inputs are available.

| Diagnostic | Historical behavior |
|---|---|
| Anticipatory US vigor ratio | Reproduce Script 1's mean bout vigor leading up to US onset divided by the preceding baseline mean, preserving its original inclusive window boundaries. |
| Samples-per-fish heatmap | Reproduce Script 4's summed nonmissing scaled-vigor sample counts within each bin divided by the condition's fish count. Values may exceed one. |

Label both quantities explicitly and keep them separate from current response metrics and unique-fish coverage. Record the input metric, denominator, timing conventions and historical revision. See `2f63ef4`, Script 1 lines 1057–1094 and Script 4 lines 591–653.

Keep legacy automatic exclusions, destructive file movement and obsolete processing defaults disabled.

## 4. Provide one reusable review interface

Add a standalone `classical-conditioning review-behavior` command with the following options.

| Option | Purpose |
|---|---|
| `--project-dir`, `--analysis-id` | Select an existing processing run and its authenticated evidence. |
| `--recording-id` | Request detailed inspection for particular recordings. Repeatable. |
| `--alignment` | Select `CS`, `US` or `both`. Default to `both`. |
| `--cohort-id` | Enable downstream comparisons using an existing reviewed cohort. |
| `--legacy-diagnostics` | Enable the two historical calculations. |

When eventually invoked, the command will produce a linked local HTML review organized as **cohort → fish → trial**.

- Prepare lightweight summaries and available heatmaps for every inventoried recording.
- Prepare detailed traces for flagged and explicitly requested recordings.
- Support subsequent requests for additional fish without repeating preprocessing.
- Resolve relocated evidence through verified identities and hashes. Preserve immutable historical reports.
- Retain unavailable, failed and ambiguous cases with clear explanations.
- Keep routine processing unchanged and make review generation entirely on demand.

Use the current observation snapshots, processing completion markers and applicable fish catalog identities. Separate technical findings, historical rule projections and author decisions throughout.

## 5. Implementation order and acceptance

| Priority | Work package |
|---|---|
| P0 | Shared evidence readers, source verification, recording identity and review command. |
| P1 | Full-session overview, preprocessing QC summaries and all-trial CS/US inspection. |
| P1 | Individual heatmap grids, exclusion review and navigation. |
| P2 | Population coverage, catch comparisons, block and phase plots. |
| P2 | Optional historical diagnostics. |
| P3 | Learner visualization extensions and classification evidence. |

Use synthetic fixtures to verify correct event numbering, tracking gaps, quiet recordings, missing baselines, zero MAD, unequal sample contributions, repeated assay memberships, incomplete protocols and changed source hashes.

Test historical calculations against independently calculated fixture expectations. Verify that existing commands and scientific results remain unchanged when the new tooling is disabled.

When implementation resumes, document the new capabilities in the existing [validation](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md), [cohort](../02_DISCARDING_AND_COHORT_IMPLEMENTATION.md), [figure tooling](../07_FIGURE_BUILD_TOOLS.md) and [analysis](../06_ANALYSIS_AND_STATISTICS.md) plans. Keep the before/after tail-position reconstruction in [Plan 10](../backlog/10_TAIL_MECHANISTIC_ANALYSES.md) as a separate mechanistic investigation.

**Completion means the implementation is tested and ready for future use.** No real-data report or scientific analysis is generated during this work.
