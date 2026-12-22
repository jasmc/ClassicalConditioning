# Output and provenance guide

**Scope:** Technical reference for supported commands and implementation/comparison routes. Some recipes below are historical or exploratory. Accepted paper methods are defined by [Current figures](../paper/figures/README.md) and the exact frozen selections; this manual does not supersede them.

`save_dir` is a derived-data project, not a second raw-data folder. The active
pipeline separates machine-readable data, human review evidence, provenance,
and rendered figures so that each can be reviewed and regenerated safely.

## Directory contract

| Directory | Contents | Review rule |
| --- | --- | --- |
| `Processed data/` | Parquet tables consumed by later stages | Never edit in place; rebuild instead. |
| `Quality checks/` | Acquisition reports, coverage summaries, diagnostics, QC images | Review here before interpreting results. |
| `Metadata/` | Raw-source manifests, resolved settings, markers, hashes, run ledgers | Retain alongside every exported data set. |
| `Figures/` | PNG, publication, or interactive renderings | Regenerate from verified source artifacts. |

## Per-recording flow

For `<recording-id>`, intake writes lossless `camera.parquet`, `tracking.parquet`,
and `stimulus_events.parquet` below `Processed data/<recording-id>/`. The normal
capture-time route then creates a native-frame table with fractional capture offsets and a reference epoch, candidate metrics, shared
movement/bout state, temporal profiles, and trial outcomes in the same folder.

Every stage also writes two independent forms of evidence:

- a human-facing summary in `Quality checks/<recording-id>/`; and
- a machine-verifiable completion marker in `Metadata/`.

The summary explains coverage, gaps, counts, or diagnostic outcomes. The marker
records artifact paths/hashes and upstream lineage. They answer different
questions and should be retained together.

## Cohort, inference, and operational outputs

- `Processed data/Analyses/<analysis-id>/` contains tables pooled across
  successful recordings, such as metric comparison, model input, permutation,
  bootstrap, mixed-effects, and learning-onset outputs.
- `Processed data/Cohorts/<cohort-id>/` contains frozen reviewed cohort data;
  it is created only by explicit cohort commands, not by filename filtering.
- `Processed data/Batches/<batch-id>/` records resumable operational state for
  `plan-batch` and `execute-batch`.
- Matching analysis/cohort QC reports live below `Quality checks/Analyses/` or
  `Quality checks/Cohorts/`; matching completion markers live under `Metadata/`.

## How artifact verification governs reuse

Completed files are eligible for reuse only when their completion marker
authenticates the expected outputs and upstream source. This protects against:

- a manually edited Parquet table;
- an output copied from another recording or recipe;
- an incomplete prior publish; and
- a downstream artifact built from stale input.

`overwrite: false` therefore means “verify and reuse only compatible complete
artifacts,” not “skip whenever a filename exists.” When verification fails,
preserve the evidence, diagnose the mismatch, and rebuild deliberately with
`overwrite: true` if that is the intended recovery.

Trial-outcome summaries record the selected experiment and resolved
`config.response_window_s`. Verification compares that saved window with the
current experiment definition. Older Trace outcomes made with a 9 s response
window are rejected by per-fish and cohort loaders; rerun the capture-time route
before rebuilding downstream cohort, LME, and ratio-figure artifacts.

## Local evidence checks

Run from Analysis with the project interpreter. [Evidence review](../../.agents/skills/evidence-review/SKILL.md) covers the manual path when a scope has no adapter. Check relevant changed evidence before answering. No hook or command here approves science.

```sh
python -B -m scripts.reviews.evidence inspect figure2
python -B -m scripts.reviews.evidence verify figure2 --measure log-difference
python -B -m scripts.reviews.evidence changed figure2 --changed delay/fish-blocks.csv
python -B -m scripts.reviews.evidence explain figure2
python -B -m scripts.reviews.evidence review cohort
python -B -m scripts.reviews.evidence review delay
python -B -m scripts.reviews.evidence review stillness
python -B -m scripts.reviews.evidence review vigor
python -B -m scripts.reviews.evidence review trajectory
python -B -m scripts.paper.figure_03.learner_pilot
```

Inspect shows recorded inputs, environment and dependency keys. Changed checks current bytes of named keys, downstream members and required inputs, or all keys if omitted. Repeat --changed for multiple keys. Reuse hashes only within that invocation. Verify and review replay the pinned summaries, explain includes the graph. Exact historical Git blobs can support a replay while a working copy differs. Changed deliberately reports that difference. Missing data, stale bytes, wrong versions and contradictory measures exit nonzero. Read the status and reason. A check of part of a graph says nothing about unrelated members.

Figure 2 covers the December event-window version only. The block tables inherit the earlier windows. The observed trajectory uses event windows. Inspect the matching legend for exclusions and timing. Neither operation refits a model or validates intervals. The Figure 2 builder checks the producer manifest and dependency hashes before finishing. Publication also replays block and trial summaries and checks recorded final fit diagnostics. Retain the complete optimizer history, including rejected attempts. A successful retry cannot establish scientific validity. Delay summary publication rechecks bound components and records a new manifest when a chat ID is available. If receipt storage fails after publication, record the existing manifest using the receipt skill after verifying its digest. Do not republish to repair a receipt.

The cohort and Delay adapters replay their entire bounded checks for every operation. Named changes apply only to Figure 2. The cohort adapter checks only the 6 December roster and dispositions. For the learner pilot, distinguish unavailable, measured but inconclusive, and flagged fish. Check controls, common coverage and threshold switches before interpretation. No pilot adopts a label.

The additional Delay checks are read-only and version-specific. Stillness counts baseline-active trials and fish separately. Vigor reconstructs changes from saved curves, compares common fish and all contributors within matched strata and days, and checks withheld-window errors. Trajectory reconciles episode membership and joint assessments and compares centers. The commands authenticate directly bound evidence and summarize saved observations. They cannot establish learning, refit curves or certify all upstream processing.

For the [6 December Figure 2 cohort statement](../../records/figure-reviews/figure-02/2026-12-06-afternoon-cohort-check.md), run `python -m scripts.reviews.check_figure2_cohort_claim` from Analysis with the project interpreter. It reads the claim and lock digest from the review, verifies the roster and inclusion table, and counts distinct recording IDs and fish–assay pairs. A contradiction or insufficient evidence returns a nonzero exit code. For a panel-specific denominator, inspect the saved contribution table and the eligibility of the individual statistic. For an independent check, give a fresh reviewer the scientific question and project entry point, withhold the expected counts, and compare the resulting evidence chains.

For the December Delay analyses, resolve learner definitions in the [learning notes](../paper/figures/figure-03/learning-notes.md). For vigor compare matched days within series. Leave-one-day ranges describe sensitivity. For classification compare assessable identities, disagreements among common fish and controls lost by requiring both phases. In these analyses reduced movement can change measurement opportunity. Missing responses cannot date extinction.

## Output-review checklist

Start with the exact claim and the version that produced it. Use [local evidence checks](#local-evidence-checks) where their scope matches. Otherwise follow [evidence review](../../.agents/skills/evidence-review/SKILL.md) with the actual source records. Preserve failed checks and the distinction between observed and inferred results.

For outputs of the project pipeline:

1. Read the pipeline run ledger in `Metadata/` to see config, selected IDs,
   skips, failures, and generated figures.
2. Read per-recording acquisition/coverage summaries in `Quality checks/`.
3. Confirm the recipe IDs and marker lineage before joining or comparing tables.
4. Keep `Metadata/` when copying a result set to another machine or collaborator.
5. Treat figures as views; use the Parquet table and QC summary as the review
   source when a visual result is surprising.

Apply this check before reporting results in every analysis chat, including a brief answer, a new analysis and a manuscript handoff. Identify the claim and locate its exact saved result row, output version, input identities and measure or comparator. Check units, biological replication, cohort and relevant scope against Methods and the applicable scientific selection. Recompute the quantity or cross-check a separate saved record when feasible. Check claims about execution against the recorded run ledger, diagnostics or audit output. Report the producer, command and environment to the extent recorded. A reproduction recipe alone establishes only how to run the work.

Return each statement with its source, scientific status and finding (supported, contradicted, or insufficient evidence). Identify the specific missing record or mismatch. Use existing manifests and exact recovery. Refit or rerun only when separately requested. Routine figure display follows its scoped route.

For filename examples and the directory table, see the [directory contract](#directory-contract). The exact recipe-bearing suffix
is intentionally variable and should be read from the marker rather than
guessed from this guide.
