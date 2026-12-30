# Figure 4 — CR Profiles


**Depends on:** approved metric/outcome contract, frozen reviewed primary
cohort, and [learner classification](../docs/paper/figures/figure-03/learning-notes.md)
**Delivers:** one authenticated post-classification analysis run plus focused
rerender commands for population and learner-stratified outputs

## Purpose

Run the complete single-metric population and learner-stratified analysis from
one immutable cohort and one frozen learner representation. The routine run
must produce the ratio, catch, block, learning-onset, diagnostic, and
learner-stratified outputs without allowing any consumer to construct its own
fish population.

Figure 4 owns the Control–Learner, Control–Nonlearner and Learner–Nonlearner
behavioral comparisons within Delay, 3sTrace and 10sTrace and across
experiments, if Gate L approves categories. If Gate L approves a continuous
score or trajectory, use that representation for the profiles. Document what
is comparable across assays, including matched or shared controls and
assay-specific timing and coverage. State whether each comparison describes the
observations used to construct the representation or evaluates separate data
under the approved validation design.

This plan integrates rather than supersedes:

- [Fish Discarding, Eligibility and Paper Cohort](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md);
- [Learning-Onset Analysis Completion](03_FIGURE_2_LEARNING_ONSET.md);
- [Learner Analysis and Validation](../docs/paper/figures/figure-03/learning-notes.md);
- [Response-model comparison and final Figure 4 implementation](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md#full-window-spline-exploration-and-final-figure-4-implementation), including the spline/GAMM function research, remaining validation and renderer handoff;
- [Learning-Onset Analysis Reference](../docs/running-analysis/learning-models.md); and
- [Figures and Reproducible Reporting](07_FIGURE_BUILD_TOOLS.md).

## Scientific boundary and execution order

The classifier cannot precede every cohort decision: it needs stable reviewed
membership and stable outcome artifacts as inputs. Conversely, the complete
learner-stratified figure run cannot precede the classifier. Use this order:

```text
approved preprocessing + one selected metric
  -> technical assessment, then exploratory legacy-rule screening
  -> reviewed primary cohort under Plan 02
  -> authenticated cohort trial outcomes and temporal profiles
  -> frozen learner representation/classification manifest
  -> integrated population + learner-stratified analysis run
  -> registered figures and release evidence
```

The primary population LME remains label-independent even when it is executed
by the final post-classification command. Learner labels annotate the frozen
cohort; they never add or remove primary-cohort fish.

## Cohort and legacy-discard policy

### Primary cohort

The primary cohort follows [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md),
including the author-reviewed US-response rule. Valid baseline and
conditioned-response stillness affect outcome eligibility where appropriate.
Learner classification and profile coverage are tracked separately.

The two-stage command records technical evidence and a source-linked
exploratory legacy-rule projection. Learning-onset trial eligibility remains
in its cohort-authenticated inference route; learner model-derived feature
availability remains for later learner analysis.

### Exploratory legacy-rule projection

Preserve the historical behavior-dependent discard procedure as a named,
non-destructive sensitivity policy. It is not technical QC, is not
paper-approved, and must not define the primary cohort or the classifier's
reference population.

The policy records each component separately:

1. the final observed US trial has a recorded US end at least 0.4 s after
   onset and at least one detected bout in 0-5 s;
2. every observed Train US trial has at least one detected bout in 0-5 s;
3. Re-Train US trials, when present, satisfy the same bout rule;
4. each of Late Pre-train (CS 10-14), Early Test (CS 65-69), and Late Test
   (CS 90-94) has at least three distinct trials with a detected bout in the
   baseline window `[-15, 0]` s;
5. each of those three blocks also has at least three distinct trials with a
   detected bout in the assay-specific CR window; and
6. every required component and every selected block must pass (AND logic).

The evaluator reads authenticated artifacts, writes component reasons and an
assessment hash, and never moves source or processed files. It also records
one merged learner-input check; it does not run a classifier. Only technical
columns may inform primary review. After learner labels exist, report the
exploratory status by condition and learner stratum.

## Timing and independent evaluation

See [worksheet rows 23–27](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.html#rule-23>) when reporting learner-stratified profiles. [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#fish-decision-worksheet) links to the editable source.

Check each fish’s authenticated corrected log and schedule, including partial
reinforcement and shortened recordings. Verify CS duration separately from
the [CS offset to US onset gap](../docs/paper/decisions.md#stimulus-timing-gates--5-december-2026).
For paired trials the expected gaps are −1, +3 and +10 s for Delay, fixed
3 s Trace and fixed 10 s Trace, respectively. Check the logged onset against
that schedule. Unpaired and catch trials have no expected pairing gap.
Use 9, 13 and 20 s from cue onset as assay-matched landmarks where applicable.
Flag any earlier 9 s fixed-3-s-Trace guide for review. Logged times cannot
establish physical stimulus latency without independent calibration.

Record each fish’s trials used for learning scores and for evaluation. Keep
same-data strata descriptive. For independent claims specify the held-out,
cross-fitted or independent design, handle absent or unmeasurable responses
explicitly and exclude post-shock activity from anticipatory timing. The
10 s Trace landmark at +20 s is at the observation boundary. Estimating a
peak or onset needs its own method and uncertainty. Use the representation
approved in Figure 3, adapting the renderer if categories are unsupported.

## Experiment-owned catch and block definitions

For `allDelay`, `all3sTrace`, and `all10sTrace`, CS trials
`25, 39, 53, 59, 65` are catch trials. Trial 65 is both the first Early Test
trial and a catch trial. Catch membership and declared ten-trial blocks come
from `ExperimentSpec`; commands and plotting modules must not maintain private
trial lists.

### December observational drafts

[Delay and fully reinforced Trace profiles](../docs/paper/figures/figure-04/version-legends.md)

**30 December · Exploratory recovery study.** The [alternative Figure 4 and S4A–D](../docs/paper/figures/figure-04/version-legends.md#persistence-and-recovery-after-cue-offset) compare fixed windows on pooled omissions, individual catches, blocks and the screen with probes withheld. Evaluate eligibility and the same-fish Pre contrast before adopting an interpretation. The integrated cohort and validation gates remain open.

**30 December · Exploratory Delay comparison.** The [manual selection study](../docs/paper/figures/figure-04/version-legends.md#delay-timing-in-the-manual-selection) uses vigor first, swimming time alongside it, a five-probe pool including Test 1 and nine scheduled blocks. Inspect the series-specific gaps before interpreting the aggregate. The primary cohort, learner rule and integrated release remain open.

## CR-profile estimands

The following scaled-activity and median/IQR specification is for the proposed
integrated workflow. It differs from the December drafts above. Confirm the
outcome and aggregation with the author before adopting it.

Catch and block temporal profiles use `Scaled total activity` and the existing
temporal-profile coverage field. Values below the configured coverage threshold
are missing, never zero-filled.

Aggregation order is fixed:

```text
trial + fish + time bin
  -> trials pooled within fish and profile group
  -> one fish value per group and time bin
  -> condition/learner-stratum median and fish IQR
```

Every fish has equal cohort weight. The catch figure pools all five configured
catch trials within fish. The block figure uses every declared CS ten-trial
block. Panel data report contributing trials and fish for every time bin.

Same-data learner/non-learner profiles are descriptive classifier
characterization. Learner-group inference requires the held-out, cross-fitted,
or independent validation mode frozen at Gate L.

## Final integrated command contract

After a learner manifest is frozen, `run-pipeline` receives the relevant
scientific identities. It has no figure or intake enable switch:

```text
cohort_id
selection_assessment_id / selection_assessment_hash
metric
learner_representation_id / classifier_execution_id
validation_mode
```

The command authenticates one selection-assessment hash, one cohort hash, one
selected metric, one learner manifest hash, and all source outcome/profile
hashes. It then produces:

1. primary and named-sensitivity sample flows, including the legacy-discard
   cross-tab;
2. cohort-authenticated single-metric comparison/summary;
3. the complete label-independent learning-onset analysis and diagnostics;
4. selected-block, trial-ratio, and event-aligned-ratio figures;
5. pooled catch and declared ten-trial block profiles;
6. learner-representation sample flow and learner-stratified versions of the
   applicable temporal and trajectory outputs; and
7. figure/result provenance proving common cohort, metric, classifier, and
   validation identities.

Dedicated commands remain available for focused rerenders. They must enforce
the same authentication and may not accept arbitrary fish lists.

## Remaining integration work

Existing behavior is described in [the dated implementation evidence](../records/scientific-evidence/audits/INTEGRATED_IMPLEMENTATION_AT_CLEANUP_20261010.md).

Still required before the learner workstream can execute:

- approval of the operational cohort criteria, reviewed primary cohort, and
  validation of the two-stage audit on paper-scale inputs;

Gated on the learner workstream:

- the canonical learner/continuous-representation manifest and validated join;
- final Gate L stratum identities and validation-mode-specific inference;
- a Figure 4 panel-data and renderer adaptation if Gate L selects a continuous
  or model-based representation instead of categorical learner labels; the
  implemented four-stratum renderer requires a classifier manifest;
- the learner-stratum impact report for the exploratory legacy-rule status;
- learner-figure rendering from a frozen representation and signed independent
  timing panel data; and
- paper-scale execution and figure registration.

## Required tests before completion

- All migrated experiments expose exactly catches 25, 39, 53, 59, and 65.
- The legacy sensitivity evaluator enforces every component and every block,
  records component reasons, and performs no file moves.
- Changing conditioned-response values or profile coverage leaves the approved
  cohort unchanged. Primary US-response exclusions follow the Plan 02 review.
- Learner labels cannot alter the primary cohort hash.
- LME trial eligibility and learner model-derived feature failures remain
  explicit without changing approved cohort membership.
- Catch/block aggregation is trial-within-fish then equal-fish, with explicit
  coverage and counts.
- Every table, model, and figure in one integrated run carries identical cohort,
  selection-assessment, metric, learner-manifest, validation-mode, and source
  hashes as applicable.
- Diagnostic failure suppresses inferential annotations without suppressing
  descriptive sample-flow and profile outputs.

## Exit gate

One routine post-classification command regenerates all registered population
and learner-stratified outputs from a single frozen technical cohort and a
single selected metric. Primary membership is independent of learning
expression; behavior-dependent legacy screening is visible only as a named
sensitivity analysis; all catches include trial 65; and every output is
traceable to common authenticated identities.

## Preserved detailed requirements

The [implementation design](../records/scientific-evidence/designs/individual-learning-implementation.md) and [outputs/validation design](../records/scientific-evidence/designs/individual-learning-outputs-and-validation.md) preserve unique conditional schemas, joins, output families and validation requirements. Use them with the approved representation; categorical examples are conditional on Gate L. Current scientific principles live in [shared methods](../docs/paper/methods/individual-learning.md), with [interface guidance](../docs/running-analysis/individual-learning-interfaces.md).
