# Analysis and Statistics Design


**Scope:** Population effects, longitudinal analysis, uncertainty, sensitivity,
individual heterogeneity, and the required learner-analysis workstream
**Depends on for final execution:** approved cohort, outcome definitions, and
shared bout-segmentation configuration
**Does not require for discussion:** final paper-scale artifacts

## Observations and claims

For each outcome report the eligible denominator, observed trials, valid
coverage and contributing fish. In a covered quiet bin, time moving can be
zero while conditional intensity is undefined. Inadequate tracking leaves
movement unknown. Display occurrence or time moving alongside conditional
vigor and distinguish complete stops, missing tracking and interpolated values.

For [Figure 2 G–I](../docs/paper/figures/figure-02/current-methods.md#december-figure-2-gi-event-window-draft)
distinguish the plotted log difference, the baseline-adjusted model and the
[companion arithmetic ratio](../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026).
Preserve the [scoped selections](../records/frozen-analyses/selections.md),
including D/E B and G. Check assumptions, uncertainty, test families and
diagnostics for each new contrast. Comparisons of smoothers and raw estimates
remain exploratory. Define and validate acquisition onset and subsequent
decline separately. Neither the first band excluding zero nor a later loss of
significance establishes a biological onset or extinction time.

For individual expression follow the [Figure 3 synthesis](<../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md>)
and [December reporting decision](../docs/paper/decisions.md#figure-3-delay-expression-fractions--7-december-2026).
First assess suppression in Test 1–5 (Test 1 optional) relative to the fish’s own Pre and
comparable controls. Then report the subset with corroborating training
evidence. Separate training-only expression, observed interruption and gaps in
observation. Apply the same assessment to unpaired fish and report flag rates,
uncertainty and assessable denominators. A training-only predictor answers a
different question. Evaluate continuous trajectories and heterogeneity before
adopting categories. The roster, meaningful change and classification method
remain open for author review.

## Training slopes and the proposed fish-subset check

For the Train comparison, state the group-level offset and the group difference in change over trials as distinct contrasts. Specify the trial range, fish-level repetition and availability of defined observations in each condition. Identify the effect size, units and uncertainty for the chosen contrast. For session summaries, name what is averaged or taken as a median within fish and which independent units contribute to the interval.

Before evaluating the “15 fish / 75%” proposal, recover the intended comparison, whether 15 is total or per group, and what a subset must retain (effect direction, magnitude or significance). If the question is stability, omit whole fish, retain their trial structure and group assignments, and report how the estimate changes and which omissions matter. Fourteen-of-fifteen has only 15 distinct subsets for one fixed pool. Prospective power would require a specified alternative, design and decision rule. Keep the 75% suggestion open. [Original question](extra/2026-12-07-conditioning-notes.md)

## Purpose

Design one coherent analysis strategy for the behavioral paper. Start with the
scientific questions and experimental structure, then choose the smallest set
of models that answer them honestly. Improve the existing LME where it is a
reasonable model and compare it against a simpler fish-level analysis.

Learner heterogeneity is a required paper workstream. It must produce a
scientifically interpretable account of individual learning and the paper's
learner-related outputs. It must also test whether the final representation
should be a continuous score, responder probability, latent trajectory,
binary/multiclass label, or a combination. Requiring learner analysis does not
justify choosing a hard threshold before that comparison. The operational
requirements live in
[Learner Representation and Analysis](../docs/paper/figures/figure-03/learning-notes.md).

The implemented exploratory model-input, LME, permutation, and bootstrap code
is described in [the current LME reference](../docs/running-analysis/learning-models.md).
The newer condition-aware implementation and its remaining paper gates are in
[Learning-Onset Analysis Completion](03_FIGURE_2_LEARNING_ONSET.md).
Earlier statistics and learner plans remain in Git history. Their learner
requirements are in the active learner plan.

## Candidate vigor normalization and two-epoch model

- After the [Script 3 and Script 4 review](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#paper-scale-evidence), evaluate the proposed `log_median`: take `log(raw_vigor)` before scaling and subtract the median of `log(raw_vigor_baseline)`. Specify the baseline window and the unit of centering, how zero vigor and missing samples are treated, and any response-window summary. Compare the candidate with the existing log-median definition and current outcome on matched fish, trials and windows. Keep the candidate status until reviewed.
- Consider Train and Test as the two epochs. The author suggested paying particular attention to fish with few usable trials or noisy measurements. Explore an LME with an estimated control-group effect and evaluate whether less precise Delay-fish estimates should be pooled more strongly toward a control reference. Specify the features, which fish-level coefficient would be pooled, the control reference and how trial support and measurement uncertainty enter the model. Report single-fish BLUPs with an explicitly defined CI or SE and track information available per fish. Compare any multivariate distance from the control distribution on prespecified features, with control calibration and the same coverage accounting. If this is used for classification, link it to the [Figure 3 classifier inventory](../docs/paper/figures/figure-03/learning-notes.md#classifier-notes-to-recover).
- After [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#author-requested-consolidation-before-later-review) reconciles the roster and control membership, scope analyses for all experiments, including MK-801 and puromycin. Define the outcome, comparison and time window for each assay before selecting a model or figure placement.

[Author’s processing and modeling notes](extra/stimulus-behavior-imaging-notes.md#statistical-modeling)

## Questions to resolve before choosing a model

1. What is the main biological claim: a conditioned-versus-control difference
   in change, a condition-by-time trajectory, a response during a named CS
   window, or something else?
2. What is the independent experimental unit? For population claims it is the
   fish, not frames or trial rows.
3. Which outcome most directly represents the claim: total activity, movement
   probability, conditional movement intensity, or bout initiation/rate?
4. What time scale matters: prespecified phase/block contrast, trial trajectory,
   or the full event-aligned curve?
5. If the paper claims extinction, what evidence shows that an established
   conditioned response subsequently declines or is absent? Prespecify the
   comparison and uncertainty; loss of statistical significance alone is not
   evidence of extinction.
6. Is individual heterogeneity adequately described by continuous fish effects,
   or is there evidence for distinct learner classes?
7. Which observations are exploratory, and which—if any—remain independent for
   confirmation?

## Deferred discarding questions (rows 17–22)

See [worksheet rows 17–22](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.html#rule-17>) alongside the comparison questions below. [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#fish-decision-worksheet) links to the editable source.

Resume these questions after reviewing LME, GAMM, response families and the
simpler fish-level alternatives. Start each candidate with the approved
cohort for its declared scope. Apply row 16 using the actual model inputs and
retain each fish's cohort status. Carry separate window evidence for valid
tracking, usable vigor and bout occurrence from [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#author-interview-notes-through-row-16--2026-12-03).

| Worksheet row | Question to resolve before selecting the analysis |
| --- | --- |
| 17 · Trial and block coverage | Can each model use sparse valid rows, or does the planned contrast need minimum coverage in specific blocks? Compare the legacy six usable rows in any block with requirements based on the blocks that answer the question. Specify units, denominators, and treatment of fish with no rows in a block. |
| 18 · Local comparison feasibility | For a trial or block contrast, what counts and coverage are sufficient in each condition? Define when to return an unavailable contrast and report the contributing fish and trials. |
| 19 · Fit warnings and failures | Which convergence, singularity and uncertainty warnings invalidate a result? Define permissible retries or simpler prespecified fits, the evidence to report, and when to return a failed or unavailable result. Preserve the approved cohort during these checks. |
| 20 · Fish-block summaries | Which fields does each summary actually need, what represents a valid observation, and how many usable trials support a fish-block estimate? Audit the effect of legacy broad `dropna()` on rows with otherwise usable outcomes. |
| 21 · Between-condition and within-fish comparisons | Identify the independent unit and repeated fish before choosing a test. Compare legacy available fish-block summaries with design-appropriate comparisons and show the actual contributors for each contrast. |
| 22 · Paired block comparisons | Decide which measurements make a complete pair. Compare coverage in the two blocks being contrasted with the historical requirement for all selected blocks, and justify any broader completeness requirement. |

Use the [Figure 2 comparison plan](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md#cohort-and-comparison-eligibility)
to test these decisions on the trial-trajectory and block-level candidates.

## Non-negotiable analysis rules

- Bout segmentation is shared across all metrics.
- Fish are the population-level independent units; repeated trials and frames
  remain nested within fish.
- Condition identity must be present in every population comparison. An
  overall early-to-late change pooled across control and conditioned fish does
  not test conditioning.
- The effect direction must be named once and used consistently in artifacts,
  models, figures, and prose.
- Different outcome types do not automatically receive the same Gaussian LME.
- Failed, non-converged, rank-deficient, or disallowed singular fits cannot
  produce publication-ready coefficients or figures.
- Exploratory alternatives are compared using prespecified criteria, not by
  choosing whichever gives the smallest p-value.
- A learner label derived from an outcome cannot independently confirm a
  difference in that same outcome.
- Learner analysis is required for the paper, but a categorical learner label
  is adopted only if the scientific review and validation support it.

## Current implementation findings to resolve before paper approval

Keep panel-specific concerns in
[panel review comments](../docs/paper/figures/README.md), including the Figure 2
D/E legacy-test audit and complete comparison matrix. For those block panels,
the author excludes recording day and selects fish-level rank tests; an LMM
is not required for the named pairwise questions. The corrected review uses
explicitly matched Wilcoxon pairs, unclipped values, same-block Mann–Whitney
comparisons and direct between-group comparisons of fish-level changes.
Their paper claim hierarchy, assumptions, uncertainty and multiplicity remain
questions for this plan; completing a comparison table does not approve them.
This scoped choice does not replace the separate trajectory/onset workstream.

- The older exploratory LME route does not implement the required condition
  contrast or its interaction with learning time. The newer learning-onset
  route implements condition-aware block and longitudinal models, but its
  scientific configuration and paper-scale validation remain open; see
  [learning-onset implementation](03_FIGURE_2_LEARNING_ONSET.md).
- The older exploratory permutation and bootstrap routes pool conditions and
  test overall change. The learning-onset route has condition-aware fish-level
  robustness checks; their paper-scale calibration and interpretation remain
  open.
- Bout-rate handling does not yet use a matched baseline bout-rate estimand.
- Suppression-effect sign documentation is inconsistent.
- Cohort identity and the final scientific choices for factor references,
  planned contrasts, multiplicity, and fit-failure rules are not frozen for
  paper use, even where engineering implementations exist.
- Existing deterministic and synthetic tests do not replace calibration at the
  paper sample size or a reviewed paper run.

## Discussion and exploration programme

### 2.1 Define claims, estimands, and outcome hierarchy

Write one primary claim in plain language and translate it into one estimand.
Name one primary outcome; secondary outcomes should answer distinct biological
questions rather than repeat the same claim. Record:

- conditioned and comparison populations;
- baseline and response windows;
- early/late or continuous-time definition;
- direction and scale of the effect;
- aggregation order from frames to trials to fish;
- missingness and minimum-coverage rules; and
- whether the result is exploratory or confirmatory.

### 2.2 Explore the data without silently selecting the final model

Use paper-scale descriptive summaries to understand distributions, zeros,
coverage, fish-level trajectories, condition balance, day/rig structure, and
outliers. Keep a decision log of what was inspected and which later choices
could have been influenced. Exploration may motivate candidates; it does not
turn the same observations into untouched confirmation data.

### 2.3 Improve and challenge the LME

If the primary outcome is continuous and an LME is plausible, evaluate a small
prespecified family around a scientifically meaningful formula such as a
condition-by-time or condition-by-phase interaction, with fish as the grouping
unit. Decide rather than assume:

- raw, transformed, or model-family scale;
- baseline as subtraction, covariate, or repeated period;
- categorical phase/block versus continuous trial trajectory;
- random intercept alone versus a justified fish-level slope;
- whether day/rig effects are estimable;
- reference categories and planned contrasts; and
- covariance, residual, influence, and optimizer diagnostics.

Reject or demote the LME if the outcome distribution is incompatible, the
design cannot support the random-effects structure, fits are persistently
singular, or conclusions depend on a small number of fish.

### 2.4 Compare one strong simpler alternative

Implement a condition-aware fish-level contrast as the minimum robustness
analysis. Each fish contributes one prespecified effect; compare those effects
between conditioned and control groups using a design-appropriate permutation
or robust interval. This sacrifices trajectory detail but makes the biological
unit and effective sample size explicit.

Consider GEE/cluster-robust GLM when a population-average probability or rate
is primary. Consider a hierarchical Bayesian model only if it solves a concrete
problem that the LME/GEE cannot and priors plus diagnostics can be reviewed.
GAM/functional curves, point-process models, and HMMs remain exploratory tools
unless the scientific question specifically requires them.

The bounded [Figure 2 G GAMM exploration](03_FIGURE_2_LEARNING_ONSET.md#gamm-exploration--2026-10-18)
specifies the proposed population-model comparison, boundary assumptions and
calibration gates; it does not select a new primary model.

### 2.5 Match models to outcome families

For Figure 2 G/H/I, use the [outcome and model comparison](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md#author-reading-order-and-decision) to distinguish smoothing choices from response-family choices and to document any change of estimand before Gate S.

- Continuous positive activity/intensity: assess log-normal, Gamma, or another
  justified positive model; a Gaussian LME requires acceptable residuals.
- Movement probability/occupancy: use binomial information with fish clustering
  rather than treating proportions as unconstrained Gaussian values without
  justification.
- Bout counts/rates: use the observation time as exposure and consider Poisson
  or negative-binomial behavior; do not pair response bout rate with baseline
  total activity.
- Event-aligned curves: use them descriptively unless a prespecified functional
  inferential method and multiplicity rule are justified.

### 2.6 Analyze individual heterogeneity and complete the learner workstream

First show fish-level effects and trajectories continuously. Estimate how much
fish differ, how uncertain each effect is, and whether apparent subgroups are
stable under trial/fish resampling. Ask whether a threshold adds scientific
meaning beyond a continuous score.

The paper requires learner-focused analysis. Compare continuous scores,
random-slope distributions, change points, mixture models, latent trajectories,
responder probabilities, and categorical classes where scientifically
plausible. This comparison decides how the required learner result is
expressed; it does not decide whether individual learning is examined at all.

If categorical classification proceeds, freeze its inputs, threshold,
eligibility, uncertainty, and validation mode. Same-data learner/non-learner
comparisons are descriptive. Confirmatory claims require held-out, cross-fitted,
or independent evidence. If categorical classification is rejected, the paper
must still report the approved continuous or model-based learner analysis and
the evidence for not imposing classes. Full requirements are in
[the Figure 3 learning notes](../docs/paper/figures/figure-03/learning-notes.md).

### 2.7 Define uncertainty, multiplicity, and sensitivity

Specify one primary uncertainty method and a bounded sensitivity set. Relevant
checks include:

- fish bootstrap or model-based intervals with fish-level robustness;
- cohort and coverage rules;
- outcome and baseline definitions;
- selected metric versus legacy benchmark;
- smoothing/threshold settings for the shared detector;
- random-effects alternatives justified before fitting;
- day/rig influence; and
- multiplicity across the limited family of primary/secondary contrasts.

Do not run an unrestricted grid and report only favorable variants.

### 2.8 Freeze diagnostics and failure behavior

For each adopted model, define required convergence evidence, singularity and
boundary rules, model-rank checks, residual or calibration diagnostics,
influence checks, minimum fish/observation counts, and optimizer sensitivity.
A failed fit produces a failed result artifact and no final figure annotation.

### 2.9 Build reproducible analysis artifacts and tests

Version the final model input, formula, factor references, cohort/outcome IDs,
contrasts, uncertainty configuration, diagnostics, and results. Add synthetic
recovery tests for the intended condition effect, null behavior, factor coding,
row-order invariance, fish weighting, multiplicity, and failure propagation.

## Decision sequence

1. Discuss and record the primary claim, estimand, outcome hierarchy, and the
   required learner estimand.
2. Review paper-scale descriptive distributions and sample structure.
3. Prespecify the improved LME or replacement model plus one strong alternative.
4. Freeze cohort, model input, contrasts, diagnostics, uncertainty, and
   validation status.
5. Implement only the approved primary route and bounded sensitivity analysis.
6. Complete the learner workstream using the approved continuous, categorical,
   or combined representation and its specified validation mode.

## Saved GHI statistics: scientific follow-up

The [source-bound G/H/I audit](<../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/analyses/figure-02-ghi-statistical-audit.json>)
already reconciles saved arithmetic, coefficients, bootstrap payloads and named
SVG statistical annotations. Its residual excess kurtosis is approximately
8.0/9.3/14.0 for G/H/I. These findings prioritize adequacy and calibration review;
they neither invalidate a model by themselves nor approve its inferential claims.

For the author walkthrough, follow one saved result from valid bout frames
across the response window through transformation, missingness and
aggregation to the plotted value and its model annotation. Use the
[Figure 2 working methods](../docs/paper/figures/figure-02/current-methods.md)
and bound run records to show baseline subtraction and covariate adjustment,
IQR and confidence intervals, and each fitted model's outcome, fixed effects,
fish random intercept and any random slope, time terms, fitting settings and
residual checks. Explain each Holm or Benjamini–Hochberg family and the
longitudinal contrast behind each trial symbol. Distinguish reproducibility of
the saved numbers from evidence about model adequacy and scientific validity.

Use the existing outcome/model decision process above to:

1. State the claim and estimand supported by each panel, separating conditional
   movement intensity from movement occurrence, descriptive medians from model
   means, and baseline subtraction from adjustment. Resolve which comparisons
   are primary and which remain exploratory.
2. Assess heavy tails, residual serial dependence, unequal condition/phase
   variation, sparse or behavior-dependent availability and influential fish
   against the intended uncertainty/claim. Use a bounded, justified robustness
   comparison rather than selecting a model by favorable stars or learner counts.
3. Establish coverage/error-control evidence at the applicable cohort sizes and
   missingness patterns. Reuse existing simulations where their estimand and
   conditions match; document remaining assay-specific gaps. Numerical agreement
   of saved p-values cannot establish that calibration.
4. Record the approved model/uncertainty/contrast/multiplicity choices and
   permitted language before a new paper run. Coordinate acquisition or any
   extinction claim with Plan 03, individual representation with the Figure 3 learning notes and
   dependent Figure 4 comparisons with Plan 05. Retain scoped frozen originals.

Completion requires claim-specific adequacy, robustness and calibration evidence,
with explicit limits for unsupported claims. Source/runtime recovery remains
owned by Plan 01; figure production verification remains owned by Plan 07.

## Deliverables

- analysis discussion and decision log;
- primary claim, estimand, outcome hierarchy, and effect direction;
- improved LME specification or documented reason for replacement;
- one condition-aware fish-level robustness analysis;
- model diagnostics and publication-stopping criteria;
- planned contrasts and multiplicity family;
- bounded sensitivity plan;
- completed learner-methodology decision and required learner outputs, with a
  justified continuous, categorical, or combined representation;
- versioned model-input, result, diagnostic, and test artifacts; and
- methods-ready interpretation including limitations.

## Exit gate

The primary population result can be regenerated from an approved cohort and
outcome artifact; it directly tests the conditioned-versus-control estimand;
diagnostics pass; fish-level uncertainty and the bounded robustness analysis
agree or their disagreement is explained; all model choices are traceable; and
any learner-stratified claim is clearly labeled descriptive or uses independent
validation. The learner-plan exit gate must also pass before the paper's learner
claims or learner figure are designated final.

For the historical population comparison, verify both aggregation orders on
the [unequal-contribution and endpoint fixtures](../records/scientific-evidence/audits/2026-12-05-legacy-grouping-learners.md).
On source-bound historical data, compare exact-time pooled medians followed
by a bin mean against one bin value per fish. Report samples per fish and
contributing fish in their own units. Trace observations at 0 and 9 seconds
through both window definitions before interpreting fish-level differences.
