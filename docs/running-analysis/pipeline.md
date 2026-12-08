# Pipeline execution reference

**Scope:** Technical reference for supported commands and implementation/comparison routes. Some recipes below are historical or exploratory. Accepted paper methods are defined by [Current figures](../paper/figures/README.md) and the exact frozen selections; this manual does not supersede them.

The supported routine entry point is `classical-conditioning run-pipeline
--config <strict-json-file>`. See the [README](../../README.md) for every JSON
field and a complete user workflow. This guide maps the active source modules
and their trust boundaries for manual review.

## Call graph and artifacts

```text
cli.py -> run_config.py -> pipeline.py
  -> inventory.py                  all raw groups, source SHA-256
  -> intake.py                     verified/rebuilt triplet, QC, durable status
  -> analysis/candidate_runner.py  700 Hz capture-time three-metric recipe family
       -> corrected_frame_preprocessing.py
       -> candidate_metrics_from_corrected_frames.py
       -> analysis/movement_state.py
       -> analysis/temporal_profiles.py
       -> analysis/trial_outcomes.py -> analysis/cs_us_windows.py
  -> analysis/discarding.py         technical + exploratory assessment of all records
  -> analysis/metric_comparison.py  descriptive comparison of ready recordings
  -> bounded two-process renderer
       -> figures/temporal_profiles.py (5 CS families, 4 US families per ready fish)
       -> analysis/review/trace_review.py (ready fish)
       -> figures/metric_comparison.py (5 outcomes × CS/US)
       -> figures/cohort_response.py (5 families when cohort+metric selected)
       -> figures/population_heatmap.py (matched frozen cohort + fish coverage)
       -> figures/learning_diagnostics.py and learning_onset.py (when ready)
  -> Metadata/<analysis_id>_pipeline_run.json
```

The direct-from-intake candidate calculation in
`preprocessing/benchmarks/candidate_metrics_from_intake.py` is retained for historical reproduction. All supported stage commands select capture-time recipes.
Run `figure-example-traces` separately to render ordered CS trials or
US pulses from authenticated capture-time artifacts. See the [figure guide](rendering.md).

### One production route for CS–US analyses

The author selected one production analysis pipeline on 7 December 2026.
Implement method changes in the stage called by `run-pipeline`. A batch can
prepare configs and dispatch that command. A figure can consume its verified
tables or pass a digest-bound saved grid through the same stage calculation.
Record the cohort, input digests, code identity, environment, parameters,
outputs and verification in the run manifest. Keep independent calculations
for numerical checks and dated producers for exact historical reproduction.

Start new recording analyses with the routine command above. The standalone
trial-stage command calls the same builder. Its recording output is
`Processed data/<recording-id>/candidate-trial-outcomes-grid700.parquet`.
The selected metric row has `metric_id=legacy_distal_angular_speed` and
`alignment=CS`. It carries the policy identity, actual bounds in absolute
milliseconds, unrelated US overlap counts, finite and positive sample counts,
arithmetic means, positive-sample log medians and the paired US ordinal.
`arithmetic_ratio` and `log_median_difference` use the 100 ms margin.
The `_zero_margin` fields use precisely the same recording and sample definition.
The per-recording trial summary reports both defined counts and the median
paired change on common-defined trials. Compare the summary and Parquet digests
with the trial completion marker before reuse. A change to the timing generation
invalidates reuse of the old trial stage.

The [shared calculation](../../src/classical_conditioning/analysis/cs_us_windows.py)
also serves figure replays on authenticated saved grids. For a known nonstandard
schedule, the [reviewed map](../../src/classical_conditioning/config/reviewed_cs_us_pairs.json)
binds the selected raw stimulus hash and actual CS/US counts. It projects the
5 December phase-resolution ledger, including offset-supported pairs. Unknown
nonstandard conditioned schedules yield missing CS–US estimands until their
pairing map is resolved. US-aligned QC and unrelated temporal profiles retain
their own measurement windows. An older batch's completion marker identifies the
generation that ran. A current CS–US result requires the window policy in the
trial product or a digest-bound replay from its saved measurement grid.

The routine metric comparison reads the authenticated recording-level CS
outcomes and gives each contributing trial equal weight. Its temporal-bin
coverage columns describe the nominal profile QC interval. US comparisons
continue to use their existing temporal profiles. The comparison receipt
records a trial-table digest for every contributing recording.

## Trust boundaries

1. `inventory.py` recursively groups camera, tracking, and protocol sources.
   It records complete, incomplete, ambiguous, and invalid-name groups with
   content hashes. This scan is unconditional.
2. `intake.py` compares each selected complete triplet with the source
   manifest and verifies all three lossless Parquet hashes. Unchanged verified
   intake is reused; new or changed triplets are published transactionally.
   `Metadata/intake_status.json` records ready, incomplete, and failed reasons
   after each recording. An unchanged failure requires `retry-intake` or a
   changed source. After corrected per-fish outcomes have run,
   `analysis/discarding.py` assesses all inventory records, including
   processing failures, before cohort comparison. Its technical and
   exploratory outputs do not make a reviewed inclusion decision.
   Assessment is observation-only. `assessment_status` records incomplete or
   failed observation separately; failure does not interrupt the population
   comparison or alter its inputs. Expected IDs supplied in the routine config
   remain in assessment without becoming processing requests.
3. `candidate_runner.py` authenticates each upstream stage and reruns a stale
   stage at its stable path. Corrected preprocessing uses measured timestamps,
   frame gaps and valid-point masks; the metric kernel calculates three
   candidates in native units. A single detector supplies movement/bout state
   to every metric. Trial outcomes and comparison retain coverage and fish
   identity. Runner invocation manifests are replaceable; frozen cohort
   manifests in `cohort.py` are immutable.
4. `pipeline.py` submits each ready render to at most two worker processes.
   Per-fish detector review and profiles are submitted at their input-ready
   callbacks; comparison and cohort families are submitted after their
   respective data are available. Failure of one render is recorded and does
   not make another figure optional. LME diagnostics run after a model fit;
   required gates control the onset plot. Learner plots and paper panels are
   blocked with explicit reasons until their scientific contracts exist.
5. `figures/export.py` publishes PNG or SVG/PDF and a provenance sidecar
   atomically. Publication SVG contains semantic artist IDs and embedded
   sidecar authentication; structural checks reject missing/duplicate IDs.

The two-stage command, technical policy fields, and source-linked exploratory
rules are documented in [discarding assessment](../paper/methods/recording-quality-and-cohorts.md).

`Metadata/<analysis_id>_pipeline_run.json` is always written, including after
inventory, intake, analysis, or figure failure. Each required figure has a
`completed`, `failed`, or `blocked` disposition with a reason where relevant.
Its `figure_authentication` binds selected cohort, metric definition, settings,
and raw inventory. The [paper registry](../../configs/paper-figures/behavior-paper.json)
declares intended panel roles without pretending descriptive plots are final
paper panels.

## Scientific boundaries

The reviewed cohort is a separate immutable decision. Candidate comparisons
are descriptive, and model outputs are diagnostic until their parameters and
inference are approved. Figure 2 population heatmaps require frozen-cohort
fish coverage; per-fish profiles are not substitutes. Figure 4 signed,
baseline-centered learner timing must be defined independently of classifier
features. See the [draft comparison](../../records/figure-history/shared/draft-comparison.md) for
panel-level gaps and the [cohort plan](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md)
for remaining assessment gates.

## Observation evidence

Assessment summaries and consumer summaries reference immutable evidence
snapshots; keep the referenced path/hash when retaining a result. The stable
`observation-current.json` pointer is navigation only. CSV copies support review;
Parquet carries the machine-readable tables. New decisions stay pending, and
existing reviewed cohorts continue to govern their own analyses.

See [fish assessment and contribution records](../paper/methods/recording-quality-and-cohorts.md#reading-and-retaining-the-evidence)
for outputs, expected-recording arguments and the optional saved legacy-table
audit. Contribution observers describe existing filtering; they do not change
scientific masks, numerical results or fish membership.
