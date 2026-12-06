# Figure 3 — Learner Analysis and Validation

**Scope:** Individual conditioned behavioral expression, Figure 3, and learner-dependent Figure 4/CR-profile outputs using existing recordings. No additional experiments are available. A categorical learner/non-learner label is optional; an approved continuous or longitudinal result still completes the learner workstream.

**Depends on:** Frozen corrected preprocessing and selected metric/detector; authenticated technical/exploratory assessment; label-independent primary cohort (C1); approved outcomes (O) and the necessary population-analysis contract (S). Final method selection waits for stable inputs. Gate L approves the learner representation and validation design.

**Unlocks:** Reviewed learner-focused claims and Figure 3, plus learner-aware outputs in [Plan 05](05_FIGURE_4_CR_PROFILES.md), [figure reporting](07_FIGURE_BUILD_TOOLS.md) and [the Figures 1–4 release](08_FIRST_RELEASE_FIGURES_1_TO_4.md). Population membership and inference remain independent of learner results.

## Phase 1: Method review and Gate L decision

Keep [extinction during Testing](04.1_FIGURE_3_ALTERNATIVE_ANALYSES.md#open-question-extinction-during-testing)
open as a separate Figure 3 question. Review the historical handling with the
author before deciding whether to add an analysis.

### Recommended working analysis for the reprocessed Delay draft (5 December 2026)

The original plan asks one classifier to serve several purposes. Rankable
individual expression, prediction of later behavior, and evidence for a distinct
learner class require different evidence. For this draft, report individual
expression continuously. A fish's unobserved response under the alternative
training condition limits causal interpretation even with a control reference.

Use the October draft's fixed epochs with a provisional pre-US [0,8) s response
and [−15,0) s baseline. With the earlier [0,9) s definition, logged shocks
intersect 363 of 1,100 scheduled late-Train windows in the 44 observational
Delay fish and 166 of 925 windows in the 37 controls. Excluding them changes
the set of paired and unpaired trials in the groups. Use each fish's actual
logged pulses to screen overlap even at 8 s. Take the median of the log
positive bout speeds across individual eligible 700 Hz samples in each window,
then subtract baseline from response. Reconstruct the earlier [0,9) s trial
medians from those same samples and check agreement with the saved source.
Compare masked 8 and 9 s scores under this common operator, and masked versus
unmasked 9 s scores to quantify the effect of screening. A separate
equal-one-second-bin median sensitivity gives each measurable second equal
weight regardless of the number of eligible bout samples it contains.
Record observed and scheduled trial counts for every estimate.
Subtract the late-Train median (acquisition CS 40–64) from the Pre median
(CS 5–14). A positive score means the CS response became smaller relative to
baseline among measurable bouts. Show the epoch counts out of 10 and 25,
including fish for which either epoch is undefined. Show the same direction of
change in fraction of valid exposure spent moving as a companion where measured.
This keeps loss of movement visible when there are too few bouts to estimate
their speed. Use the complete observational inventory for sample flow and
identify which source series and controls contribute. QC passage is provisional.

For any future categorical handoff, first define the smallest meaningful excess
suppression over contemporaneous controls and the intended error rate with the
author. Propagate uncertainty in both the individual and its reference. Evidence
above the margin can support an operational “suppression expressed” flag.
Evidence that an effect lies within prespecified equivalence bounds can support
“small expression on this measure.” Intervals spanning the decision boundary
are indeterminate. Retain insufficient measurement as a separate status.
Neither low conditional speed change nor its precise absence establishes
failure to learn. Keep continuous scores if calibration, precision or predictive
value is inadequate. The [validation sequence](04.1_FIGURE_3_ALTERNATIVE_ANALYSES.md#decision-sequence-for-the-december-delay-data)
owns the proposed checks. Gate L and final cohort membership remain open.

1. Hold the end-to-end methodology workshop after the non-learner prerequisites are stable. Distinguish population conditioning, individual expression, held-out prediction and evidence for discrete classes. Critique whether the original binary learner framing is scientifically justified.
2. Compare a prespecified continuous acquisition contrast, a control-calibrated score when eligible controls suffice, and longitudinal/state-space/change-point approaches when trial dynamics warrant them. Consider component/PCA diagnostics and mixture/clustering alternatives without treating components or clusters as validated learner classes.
3. Separate acquisition from recovery, immobility from missing tracking, and biological interpretation from classifier eligibility. Preserve the legacy nominal/new/improved/WIP variants as historical comparators, not ground truth or a canonical method by default.
4. Design simulations/power checks, individual uncertainty, control calibration and validation splits before comparing candidate results. Compare null performance, gradual/abrupt effects, serial dependence, missingness, window/metric sensitivity, resampling stability and later held-out prediction on identical authenticated inputs.
5. Record alternatives, assumptions, rejection reasons, feasible precision and the rationale for imposing or declining categories. Approve Gate L in the [decision register](../docs/paper/decisions.md): estimand, representation, implementation/version, metric/detector, transformation, features/direction, coverage, reference/calibration, any meaningful-effect margin or threshold/rule, seed/resampling, validation mode and permitted claims.

**Exit:** One justified representation and prospective validation design are approved. Rejecting categories does not remove the required individual-learning analysis. Independent new-cohort validation is unavailable; insufficient existing-data independence limits claims to descriptive results.

Scientific comparison and literature: [method-review reference](../docs/paper/methods/individual-learning.md).

## Phase 2: Implementation and scientific validation

1. Wrap and characterize the four legacy classifiers with explicit immutable inputs/configuration, isolated external destinations and versioned manifests; preserve algorithm identity and authenticated regression results before adaptation.
2. Implement the approved representation and evidence-rich fish-level manifest. Preserve experiment/condition/fish identity, cohort/policy and assessment hashes, metric/detector/method versions, source/code identity, features or scores/trajectories, uncertainty, eligibility reasons, any rules/thresholds and disjoint construction/evaluation trial sets.
3. Annotate derived CS/US time-series, trial summaries and panel data through validated many-to-one joins. Stop on duplicate keys; report unmatched fish. Keep controls as references and insufficient-information fish explicit. Model-specific feature failures never remove fish from the frozen primary cohort or create an independent discard path.
4. Reuse approved outcome functions and Plan 05 aggregation/selectors for movement occurrence, fraction moving, bouts, conditional vigor and approved zero-inclusive activity. Resolve catches and blocks from experiment configuration; aggregate samples → trials → within fish → across fish, with contributing counts and fish-level or justified hierarchical uncertainty.
5. Validate the chosen method with the prespecified existing-trial/phase holdout or cross-fitting design. Evaluation outcomes must not inform score design, thresholds, reference fitting, behavioral eligibility or corresponding labels. Same-data strata describe rule-selected behavior; their differences are not independent confirmation of learning.
6. Run manifest/identity, cohort-hash, eligibility, join-cardinality, fixed-seed, legacy-regression, selector-consistency, coverage, fish-first aggregation and leakage checks. Revisit and revalidate the recipe if upstream metric, outcomes or preprocessing change.

**Exit:** Auditable derived artifacts and validation results satisfy Gate L; the primary cohort and original datasets remain unchanged. Inadequate precision/calibration or validation is reported as a limitation, never concealed by favorable learner splits.

Interfaces and tests: [implementation contract](../records/scientific-evidence/designs/individual-learning-implementation.md). Schemas and QC: [outputs and validation specification](../records/scientific-evidence/designs/individual-learning-outputs-and-validation.md).

## Phase 3: Figure 3 and downstream outputs

Author direction, 2026-10-15: choose a few illustrative learner/nonlearner
fish for the main paper and show all fish in supplementary data. Implement
the [individual-fish display design](../docs/paper/figures/figure-03/individual-fish-display.md):
build and review the complete inventory-linked atlas before selecting examples;
join each heatmap to its exact classifier input, feature epochs, continuous
decision evidence and coverage/eligibility reasons. Preserve unclassified and
technically excluded entries separately, and retain informative borderline or
cross-method disagreements in the atlas. Use only the selected legacy metric.
The source/output review is [recorded here](../records/scientific-evidence/audits/figure3-individual-display-legacy-review-2026-10-15.json).
Main examples are explanatory illustrations, not independent validation.
Aggregate Control/Learner/Nonlearner behavioral comparisons remain Figure 4 only.

1. Produce representation/eligibility and sample-flow tables, feature/score distributions, individual examples/atlas, trial trajectories and validated learner-focused results. For approved categories, retain underlying continuous evidence and reference/unclassified counts; otherwise use the approved scores or trajectories.
2. Supply individual-fish, selected single-trial, catch, grouped/five-trial-block, phase and trial-by-trial views with movement occurrence alongside conditional vigor. Reuse configured pooled catches and ten-trial selectors for the integrated run; do not silently substitute one block definition for another.
3. Keep panel-data generation separate from rendering. Every sidecar/caption identifies cohort/input/method hashes, eligibility, alignment, windows, event identity, contributing fish/trials, uncertainty and validation mode. Adapt downstream Figure 4 grouping to the approved representation rather than forcing categories.
4. Integrate with Plans 05 and 07 and review Figure 3 plus applicable downstream claims for the first Figures 1–4 release. Save one consolidated external review containing requested versions/provenance; numerical payloads and media remain external. Panel/figure freezing uses the explicit freeze gate and its scientific, structural and visual checks.

**Exit:** Reviewed panels and downstream results express the approved representation faithfully, show coverage and uncertainty, and distinguish descriptive characterization from held-out prediction or confirmatory evidence.

## Completion criteria

- [ ] Prerequisite inputs, cohort and outcome/inference contracts are authenticated and stable.
- [ ] Method workshop, comparisons, simulation/power evidence and Gate L decision are recorded.
- [ ] One approved representation is implemented with a versioned evidence-rich manifest.
- [ ] Unique keys, eligibility, cohort preservation, joins, coverage and shared selectors pass verification.
- [ ] Non-circular existing-data validation supports every inferential claim; unsupported claims remain descriptive.
- [ ] Figure 3 and learner-dependent Figure 4/profile outputs preserve approved semantics and provenance.
- [ ] Original scientific data and historical classifier results remain intact; permanent outputs are external.

This is the sole active learner plan, including the former method-review and output/validation workstreams. Detailed requirements remain in [learner documentation](../docs/paper/methods/README.md). Track progress only in the [implementation index](IMPLEMENTATION_STEP_INDEX.md).

## Preserved detailed requirements

The [implementation design](../records/scientific-evidence/designs/individual-learning-implementation.md) and [outputs/validation design](../records/scientific-evidence/designs/individual-learning-outputs-and-validation.md) preserve unique conditional schemas, joins, output families and validation requirements. Use them with the approved representation; categorical examples are conditional on Gate L. Current scientific principles live in [shared methods](../docs/paper/methods/individual-learning.md), with [interface guidance](../docs/running-analysis/individual-learning-interfaces.md).

## Completed corrected-BLUP comparison, 25 October 2026

The [completed run and study](../docs/running-analysis/figure3-blup-comparison.md)
close the previously unfinished Delay/control comparison: all 57 input fish,
999 refitted calibration datasets and four independent 499-dataset stress
scenarios. The guide compares matched raw means, raw medians, corrected total
and control-relative BLUP effects, no-AR1 sensitivity, separate recovery and all
four saved legacy decisions for every fish. Original data, legacy outputs,
selected Figure 3 and Figure 4 alternatives remain unchanged.

Matched-model pointwise coverage is approximately 95%; null family-bound rejection
is approximately 5%, with the degenerate-null boundary behavior reported. This
completes the exploratory numerical comparison, not Gate L or full-assay
validation. The final estimand/representation, adequate information, meaningful
margin if used, primary cohort and permitted claims still require explicit
scientific choices using this evidence. The existing single-path draft is not
automatically replaced.

## Historical learner coverage for Gate L

- [ ] On an authenticated same-cohort comparison, reconcile trial and fish IDs through input translation, preparation, finite model rows, fit or fallback, and classification for each of the four supported variants. Exercise zero baseline, zero response, undefined ratios and missing features at the three-per-block and six-per-epoch boundaries. Distinguish an unclassified fish from a classified negative. The [matched two-fish fixture](../records/scientific-evidence/audits/2026-12-05-legacy-grouping-learners.md) supplies a known attrition case.

### Can we reproduce the fifth learner classifier?

The February 14 source at `2f63ef4:6_LearnersQuantification_LogMedian.py`
uses `extract_change_feature` to model change across epochs in each fish’s
median log vigor during the response minus its median log vigor at baseline.
The four archived variants in the current adapter use other input contracts.

- [ ] Authenticate the original LogMedian stage-5 pooled table and its producer,
  configuration, assay, cohort and trial keys. Check the baseline and response
  columns against the recorded windows and transformation order.
- [ ] Replay the fifth source in isolation. Compare eligible fish, retained
  trial IDs, model-used rows, epoch features and final labels with a bound
  original result. Report unresolved identities or unavailable outputs.
  Keep any run on reconstructed inputs explicitly identified as a new
  comparison. [Source digests and variant evidence](../records/scientific-evidence/audits/2026-12-05-legacy-grouping-learners.md)
- [ ] For the [seven historical learner diagnostics](backlog/2026-12-05-february-legacy-functions-to-revisit.md#script-6--learner-diagnostics), identify which originals can be bound to the fifth classifier and its stage-5 input. Reconcile fish IDs in the plots and exported CSV with the fish reaching each model stage. Record available originals, reconstructed outputs and unresolved producer identities separately.
