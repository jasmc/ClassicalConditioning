# Consolidated scientific and scope decisions

## Imaging during conditioning

**Author decision · 29 December 2026.** The primary aim is to compare neural activity across brain regions and relate it to behavioral responses during conditioning. Following the same individual neurons across visits is an optional additional analysis. A regional comparison can proceed without matching individual cells when the anatomical assignment and coverage support it.

The [migration plan](../../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#current-migration-status-and-next-comparison) preserves the existing behavior analysis and starts with whole-cue comparisons. Region boundaries, assignment methods, response measures and coverage thresholds remain open. Imaging remains separate from the first Figures 1–4 release.

## Primary proof for Figures 1 and 2 • 29 December 2026

Joaquim requested implementation of the [main figure review](<../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/main-figure-review.md>) for Figures 1 and 2 only. The working manuscript uses the signed E display, the restricted 3 s population, the same primary 100 ms margins for blocks and trials, and explicit distinctions between group gaps and changes from Pre. S12 shows the existing gap and change estimates while the older pulse-screen fit remains outside current evidence. The review documents the implementation choices. Whole-fish decisions, release and new freezes remain open. No change to Figures 3 or 4.

## Figure 2 • Fixed 3 s Trace conditioning, 28 December 2026

The author excluded the partially reinforced training schedule from Figure 2, including both layouts, contrasts and supporting analyses. Eligibility follows the reviewed partial-3s designation linked by experiment, acquisition key and selected protocol. Keep fully reinforced 3 s Trace recordings from the same experiment and every eligible unpaired control. This scope leaves the clock policy and other figures’ roster decisions intact. The catalogue retains the recorded source condition.

For all subsequent Figure 2 work, [the corrected analysis reader](../../scripts/paper/figure_02/population.py) is the default. The partially reinforced acquisitions remain a separate experimental condition. Every revision must recheck the reviewed schedule and full acquisition and protocol identity before selecting trial rows, derived tables, alternative displays or statistical families. The author retired the pooled drafts and queued linked versions for deletion following dependency and viewer verification.

The [review candidate](<../../../Paper Figures/Workspace/Figures/figure-02/assembly/studies/figure-02-full-reinforcement-20261228-v01/README.md>) records the contributor counts and earlier evidence. Its [roster](<../../../Processed Data/paper-behavioral-reanalysis/figure-02-full-reinforcement-20261228-v01/roster.csv>) governs numerical readers. The December 16 presentation and its denominator describe the frozen historical figure. Adoption of the revised assembly and whole-fish adjudication remain open.

## Figure 3 individual trajectories — 29 December 2026

Joaquim wants classification based on the reconstructed curve. The key periods for statistical assessment are late Pre, late Training, early Test and, for extinction, late Test. Fitting curves separately by phase is an option. Keep the early Test assessment independent of Training and later Test. Retain the observations and their uncertainty, with no imputed repetitions. The [two held-out controls](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#why-two-controls-were-flagged>) illustrate the distinction between an exploratory flag and evidence from the fitted curve. No particular model, window length, significance threshold or classification has been selected.

**29 December · Vigor and screening priority.** Joaquim chose to retain the median across all eligible positive log speed samples during detected swimming in each window. Longer bouts can contribute more observations. He prioritizes automatic identification of the clearest individual responses and accepts leaving ambiguous fish unclassified. The [pipeline comparison](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#screening-for-clear-vigor-suppression>) is exploratory. He has not chosen a smoother, confidence weight, movement cutoff, reference or final classification rule.

**29 December · Biological priority for the clearest Delay cases.** Joaquim wants the [whole-fish decision](#whole-fish-inclusion-and-experiment-assignment--4-december-2026) checked before classification. Inspect all of Pre for drift and comparability with controls and give late Pre the most weight. Check the expectation of cue responses near zero, including the actual course in controls. For a clear overall case, look for suppression late in Training and at the start of Test, especially Test 1, relative to both the fish’s own Pre and comparable controls. Early acquisition speed and the timing of later fading are secondary. Retain the separate Test-only count and prior joint-evidence guidance. The last ten Training trials and first five or ten Test trials are examples. No exact windows, mandatory single-trial test, historical discard list or threshold was selected. [Rules and comparison](figures/figure-03/learner-pipeline.md)

## Figure 3 Delay vigor and swimming time — 27 December 2026

Vigor is the primary measure for Figure 3 Delay. Joaquim considers W a strong potential learner on the strength of the consistent, unusual suppression of vigor in early Test. Increased swimming time during the same cues does not reduce his confidence. Record that increase alongside the vigor response. For Fish 1, Joaquim judges the relative change from the immediate baseline. The absolute vigor level does not diminish his confidence provided the measurements are reliable. He judges suppression sustained across most of training in Fish 1 and gives very little weight to the apparent increase at CS43 because its direction depends on one bout. This judgment leaves the observation in place and sets no general exclusion rule.

On Pre and early Test alone, Joaquim would leave [Fish 2](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#vigor-and-swimming-time-in-early-test>) out of the potential learner count. Vigor rose on four of five Test trials and the swimming-time reduction was inconsistent. After reviewing Training, Joaquim also rejects the stretch of reduced swimming time at CS46–59 as evidence of learning in this fish, particularly because that pattern does not recur in Test.

Joaquim counts Fish 3 as a potential learner based on sustained vigor suppression during Training alone. Keep this category separate from both Test counts. Check the same patterns in individual controls with comparable opportunities. The example sets no numerical cutoff. For later review, consider how swimming duration and the number of contributing bouts in both the baseline and the cue affect the uncertainty of each vigor change. No particular interval or weighting method has been chosen.

When comparing Fish 3 and C2, Joaquim gives most weight to how consistently and for how long suppression occurs, and how clearly the response changes from that fish’s own Pre. Consider the size and reliability of both increases and decreases, as well as behavior during Test. He sees no clear evidence of learning in C2’s CS43–53 stretch because the response looks similar to Pre and the increases in vigor look as convincing as the reductions. This judgment sets no numerical weight or minimum duration.

Before seeing Test or the group assignment, Joaquim considers Fish 4 a potential learner on the strength of Training alone, with less confidence than Fish 3. The consistency of vigor suppression convinces him and he gives little weight to the very small, unreliable increases. After seeing Test with the group still hidden, Joaquim includes Fish 4 in both the early Test count and its Training-supported subset. Count the fish once in each and leave it out of the separate Training-only category. He defers the question of how often controls show large swimming-time reductions on the trials with less convincing vigor suppression to the later joint analysis. This judgment sets no cutoff or independent swimming-time qualification.

Before either group was revealed, Joaquim judged Fish 5 a nonlearner and saw no pattern emerging during Training. Keep it outside both counts and the separate Training-only category in this exercise. This case sets no general requirement for Training evidence in the Test count. For Fish 5, Joaquim gives the vigor reductions at Tests 2 and 3 almost equal weight, perhaps slightly more to Test 2. He gives little importance to whether the resampling interval just includes or just excludes zero. This judgment fixes no numerical weight. For this example Joaquim wants the reconstructed vigor trajectory to retain a visible dip at Tests 2–3, probably shallower than the observations. The choice of method and amount of smoothing remain open.

Before the group reveal, Joaquim finds no convincing evidence of new vigor suppression in Fish 6. The final Pre trials already show lower vigor during the cue and he sees no clear trend thereafter. He also sees no clear, consistent swimming-time pattern across Training and Test that would justify calling Fish 6 a learner. Leave it out of both Test counts and the separate Training-only category in this exercise. This example sets no fixed Pre window or requirement for a monotonic trend.

Assess both vigor and swimming time whenever measurable. Joaquim counts a fish as a potential learner when it shows a consistent cue-specific reduction in swimming time that is unusual in comparable unpaired fish, even if vigor stays unchanged. Include Q and R once each in the total and report them separately. Q shows reduced swimming time with demonstrably unchanged vigor. Joaquim has much less confidence in Q than in an otherwise similar fish with convincing suppression of both measures. R repeatedly stops during the cue after active baselines, so cue vigor is unassessable. X shows convincing swimming-time suppression accompanied by a reliable increase in vigor. Joaquim counts X once, in a separate category, with much less confidence than Q. Check how often comparable controls with similarly reduced swimming time also show an increase in vigor. Also retain counts for vigor suppression alone and suppression of both measures. Retain the [two reporting targets](#figure-3-delay-expression-fractions--7-december-2026) and identical checks in unpaired fish. See the [comparison record](figures/figure-03/learning-notes.md#vigor-and-swimming-time-in-early-test).

Follow each fish’s vigor and swimming time separately from Pre through early and late training and Test. This extends the December 7 reporting targets to both measures. Joaquim includes S in the training-supported subset when convincing suppression switches from vigor during training to swimming time in Test. He has more confidence when the same measure shows suppression in both phases. Keep the switch visible and check its frequency in comparable controls. No numerical confidence weight has been chosen.

Joaquim’s goal is classification of potential learners. He wants to explore individual behavioral trajectories as a way to handle noise and missing trials in classification, drawing on the idea behind Figure 2G. Joaquim accepts using other fish to estimate variability. The timing, direction and shape of each fish’s response must come from its own observations. Do not pull its trajectory toward another fish’s curve or any group curve. He accepts using shared variability estimates for both uncertainty and the amount of smoothing. How best to estimate variability for each fish remains open. The mathematical method is open. Compare with direct trial evidence. A whole-history view may show uncertain carryover into Test 1 after sustained Training suppression. Keep Training behavior out of the early Test count. Do not screen or downweight Test 1 according to the last Training US in Delay, Trace or their controls. Joaquim designed the phase spacing to avoid this concern. Use one shared US exclusion window for vigor and swimming time within Training. Its duration is undecided. On retained trials each measure still requires appropriate observations. A tracked stop contributes zero swimming time while bout vigor is undefined. A prediction from Training contributes no observed Test repetition. The second count is the subset that also shows Training evidence assessed without borrowing from Test. Keep Training-only evidence visible separately. The [proposed isolation check](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#linking-training-and-test>) remains to be implemented.

Within early Test, Joaquim counts a fish once under “both” when each measure shows convincing suppression, even on different trials. Distinguish same-trial suppression from suppression on separate trials as in T. Check how often each pattern occurs in comparable individual controls under the same rules.

Joaquim treats U’s two unusually weak bouts as some evidence of vigor suppression with much lower confidence. Swimming time immediately before each CS is critical context. Check how often comparable controls swimming equally little during the CS also show such weak bouts. If such weak bouts are common in those controls, Joaquim counts U as a potential learner on swimming time alone. Retain the weak bouts as observations. They provide no additional confidence in learning in this case.

Joaquim wants separate analyses of vigor and swimming time followed by a joint assessment for each fish. Keep all three. Complete stops remain part of the swimming-time history. For early Test, count V once in a separate category when neither measure alone suffices but their simultaneous reduction recurs consistently across trials and is genuinely unusual in comparable controls. Keep V distinct from T, where each measure qualifies on its own. When too few comparable controls can establish how unusual the combination is, Joaquim keeps V separate as promising with insufficient control evidence, outside the main count. The required repetition, control support and rarity remain open.

## Spaced Delay puromycin B processing — 24 December 2026

The author released verified group B recordings for processing with the recovered two-block phases. The [run manifest](<../../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/current-cohort-20261224-v1/manifest.json>) records the scope and binds the earlier hold as an input. Individual eligibility remains open. The 10 mg/L pilot C remains deferred, including its untreated fish. Follow the [implementation plan](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) for the outstanding reviews.

## Separate Delay reports and interpolate vigor across missing trials — 7 December 2026

The author requested an individual smooth vigor curve with interpolation across missing trials and no fish-level eligibility decision. The vigor report owns those estimates. The author also requested an independent stillness analysis with its own results and report. This updates how the two outcomes are presented for Delay. The interpolation algorithm, trial-level measurement rules and cohort summaries are implementation choices documented in the vigor study.

## Figure 3 Delay expression fractions — 7 December 2026

The author chose two reported fractions. The first is convincing suppression of bout vigor during unreinforced Test trials 1–5 relative to the fish's own Pre and comparable unpaired fish. Test 1 is optional. The second counts the subset with corroborating pre-shock suppression after pairing during training. Distinguish late support from earlier support with a measured interruption. An unobserved interval leaves persistence unresolved. Training-only expression stays visible separately. Report time swimming and complete cue-period immobility alongside the vigor assessment. Apply each rule to both arms, estimate the unpaired flag rate and its uncertainty, and report coverage before deciding what learner language is warranted. This decision specifies the reporting target. Cohort adjudication, biological margin and Gate L method selection remain open.

**29 December clarification for convincing Test vigor evidence.** Joaquim requires comparable Pre cue responses and, alongside the reduction from the fish’s own Pre, a significantly lower response than comparable unpaired fish across early Test trials considered together. No individual trial has to reach significance. Early suppression may persist or fade. The exact start of fading is immaterial. With comparable Pre and strong, repeated early suppression below every available control, Joaquim would count the fish as a lower-confidence potential learner if too few controls leave significance unresolved. The [statistical options](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#testing-early-suppression-with-few-controls>) remain proposals.

**29 December · Control reference for Test vigor.** Joaquim supports pooling 2022 and 2024 controls if their Pre and Test dynamics are compatible and experimental differences are accounted for. He asks to use partial histories and questions excluding same-day controls. The [proposed comparison](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#pooling-controls-with-gaps>) separates the main reference from validation on new days. In the hypothetical case, Joaquim retains at least a Test candidate when three of four same-day controls also suppress but the fish shows convincing suppression relative to its own comparable Pre and pooled controls. Develop the rule first, then assess how often it flags controls. Compatibility, the statistical model and the rule for classifying individuals remain open.

**29 December · Joint evidence in Figure 3 Delay.** Joaquim considers the [hypothetical fish](<../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md#joint-evidence-from-late-training-and-early-test>) convincing overall when it shows modest, consistent suppression in both late Training and early Test and the combined pattern is statistically significant and very uncommon in comparable controls. Neither phase needs to reach significance independently for that overall judgment. In the second hypothetical, sustained late Training suppression followed by one clear matching response at Test 1 is convincing overall even when Tests 2–5 return to baseline. This judgment assumes comparable Pre, reliable responses and a pattern very rare among controls. With equally uncommon patterns and equally strong late Training, Joaquim has less confidence when the only clear reduction is on Test 2 after a measured ordinary response on Test 1. This fish remains at least a potential learner overall. Keep the two Test-based counts independent of this additional route. No particular method, window or new fish label was selected.

## Valid processed data for current analyses — 6 December 2026

The author selected the **4 December 2026 pipeline change with the applicable 5 December refinements** as the boundary for valid processed data. For each data-bearing panel or claim, trace the actual input digest to the processing run, pipeline generation and applicable timing, clock and eligibility rules below. A later copy, a new render, a freeze date or a later analysis of an older processed table cannot establish current validity. Mark missing lineage unverified. Preserve older outputs and their exact selections as historical evidence. Raw acquisitions, artwork-only edits and byte-recovery checks have separate roles. This ruling does not authorize removal.

## Stimulus timing gates — 5 December 2026

Use the authenticated stimulus log for duration and pairing checks. A nominal
100 ms training US passes duration QC at **75–125 ms inclusive**. A nominal
50 ms US passes at **25–75 ms inclusive**. An identified terminal viability
pulse must be **strictly longer than 475 ms**, with no upper bound. This
replaces the earlier >400 ms duration floor. The existing five-second tracking
and movement criteria apply at the new floor. A terminal pulse of exactly
475 ms leaves viability unresolved.

The nominal 10 s CS uses **9,800–10,200 ms inclusive**. For an identified
conditioned pair, compare **US onset minus logged CS offset** with the expected
gap (Delay −1 s, fixed 3-s Trace +3 s, fixed 10-s Trace +10 s), with an inclusive
**±200 ms** tolerance. Keep the CS duration check and the pairing check
independent. Unpaired controls and scheduled catch trials have no expected
pairing gap. Use the actual pair map for partial or shortened schedules.

Keep isolated short-US timing flags as observations. A priming-only issue
remains outside the training-response decision. Timing bands do not adjudicate
clock failures, missing or uncertain edges, incomplete tracking, confirmed
nonresponse or conflicting log labels. Whole-fish decisions remain with the
author.

## Training US review and startup support — 5 December 2026

For behavioral US-response review, assess the identified training shocks (US 19–64 in the standard full schedule). Preserve early priming US rows and their support status for provenance. A problem confined to an initial US outside training does not by itself hold the fish for author review. Check whether the same timing problem affects any training window. The previously agreed terminal viability check remains separate. Shortened or partially reinforced recordings require their actual phase and pairing map.

Use the current reconstructed native capture clock, its post-startup reference and the common 700 Hz grid. Keep validated work moving while listing fish with unresolved source, clock, training-response, terminal or assignment issues for later review. An acquisition's completed processing and the author's whole-fish decision have separate records.

## Corrected stimulus logs — 4 December 2026

When the author has supplied a corrected stimulus log, use that version for analysis and bind its path and hash to the acquisition. An older copy kept as an original is provenance. The author attributes the historical issue to Arduino message flushing and subsequent C# handling. Reconstructing that failure is outside the present analysis. Ask the author when the corrected version is ambiguous or has an obvious unresolved event anomaly. Keep the affected fish pending review; do not silently swap event labels or fall back to the superseded log.

## Figure 1 example trials — 4 December 2026

For fixed-3-s Trace fish 20230419_10, the author selected one representative trial from each of five predefined phases: Pre-Train, early Train, late Train, early Test and late Test. In that order the displayed trials are 6, 13, 59, 62 and 89 (acquisition CS 10, 17, 63, 66 and 93).

The author sought recordings with clear movement across trials and few prolonged stretches without evident activity. The two conditioned fish illustrate good learners and the control was chosen as a representative control. These were qualitative choices for illustration. Final legend wording can wait.

## Whole-fish inclusion and experiment assignment — 4 December 2026

The author accepts or excludes the entire fish for the primary analysis. Inspect individual files, clock intervals, trials and phases to diagnose a problem and determine whether the recording can be recovered as a whole. Selecting only usable files, intervals or phases from a failed fish is outside the approved analysis. An unresolved fish stays pending until adjudicated. Preserve its raw evidence. An undefined measurement in an accepted fish remains missing or undefined according to the outcome definition.

Review the experiment roster with the author before primary analysis. For each acquisition, document source experiment, protocol actually run, condition, treatment/dose, proposed paper comparison(s), and evidence for shared controls or disputed assignments. Record source identity and eligibility separately.

An eligible fish may contribute to multiple plots under the same acquisition ID. The author recalls controls shared between fixed 3 s and fixed 10 s Trace, as well as controls specific to fixed 3 s Trace. Exact assignments remain provisional until the author supplies the fish IDs for each comparison.

**Shared fish reuse — 6 December 2026.** A fish can serve in several experiments or comparisons. Record each membership against the same acquisition ID and reuse the verified current outputs for that acquisition. A new membership, panel or figure does not authorize rerunning intake, preprocessing, QC or per-fish analysis. For example, a shared untreated control keeps one acquisition ID and supplies its saved 13 s and 20 s response windows to the two Trace comparisons, respectively. If the required output or window is missing, its lineage is uncertain, or the identity cannot be verified, hold that contribution and ask the author before any rerun. Use the [pre-dispatch check](../running-analysis/run-pipeline.md#check-for-shared-fish-before-dispatch) when building a queue.

## US pulse-duration review — 4 December 2026

The [5 December stimulus timing decision](#stimulus-timing-gates--5-december-2026)
supersedes the duration thresholds and pairing metric in this dated record. For both automatic pass and visual nonresponse review, require a logged terminal pulse **strictly longer than 475 ms**. At 475 ms or below, viability remains unresolved.

**Automatic terminal pass for straightforward cases.** An identified terminal pulse meeting the current duration rule, with supported onset, valid tracking throughout the five-second window and detected bout activity in that window, passes the terminal check automatically. This includes a bout already in progress at onset. Retain the evidence for audit. This pass resolves only the terminal check.

**Terminal nonresponse.** Exclude the whole fish when the corrected log identifies a plausible terminal pulse meeting the current duration rule, tracking is clean throughout the five seconds from logged onset, and visual inspection confirms no movement. The logged pulse is sufficient stimulus evidence for this decision. Record the reason as failure of the terminal viability check; both an unresponsive animal and a failure of physical stimulus delivery remain possible. A detector miss alone requires visual review. This clarification concerns the terminal check.

**Order of decisions.** Complete the clock reconstruction and validate event alignment before settling training US and CS durations, other training timing windows, or latency criteria (including CS-to-US and stimulus-to-movement timing). Retain the available logged measurements and existing diagnostic flags for review. At the timing review, distinguish alignment to host-received messages from independently verified physical stimulus timing. The 5 December decision supplies the current duration gates.

**Duration history.** The 4 December clarification used logged `End − Beg > 400 ms` with no upper cutoff. The lower bound changed on 5 December. The programmed duration was 500 ms. Assess clean tracking and clear movement in the five seconds from logged onset, including movement already underway and continuing into the window. Record ongoing activity separately from a new bout. A missing, short, uncertain or unobservable check leaves viability unresolved. Apply the previously agreed visual adjudication rule to a credible full pulse with clear tracking and no movement. Train tolerances were still under review on 4 December.

For full standard untreated Delay, fixed 3-s Trace and fixed 10-s Trace sessions, the historical review used inclusive logged-duration ranges of **90–110 ms for Train US** and **490–510 ms for the terminal check**. Both bands are historical. Identify the pulse type before applying the current gates to a nonstandard or shortened schedule. Keep the 50-ms pulses and CS–US pairing tolerance separate. Excluding a fish for a missed response requires visual confirmation of full delivery, clean tracking and absence of a response during the five seconds after onset. Preserve unresolved cases in the review inventory.

Review gaps by the affected outcome window, without an automatic whole-fish percentage cutoff. Keep the fish pending when a gap compromises the five-second US check. Review supported trials after phase mapping for the three shortened fixed-10-s recordings. Their terminal-check eligibility stays pending. [Cohort review decisions](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md)

## Shared routine-swim bout detector — 4 December 2026

The author selected and froze the **40 Hz effective Butterworth low-pass, 2°/ms envelope threshold, 20-interval merge limit** for routine swim bouts on the supported 700 Hz grid. The centered 20-frame maximum of angular speed supplies the envelope and the final boundaries. The selected run retains a 40-interval minimum duration and a 1°/ms internal peak requirement. Within-bout vigor follows the separate SG lock below. The [frozen detector record](../../records/frozen-analyses/shared/bout-detector-20261204/manifest.json) binds the numerical implementation and reviewed evidence. The [pipeline audit](../../records/scientific-evidence/audits/2026-12-04-butterworth-bout-pipeline.md) records the freeze-time state. The [later production audit](../../records/scientific-evidence/audits/2026-12-04-butterworth-bout-production.md) verifies deployment on a Delay crop.

## Within-bout angular vigor on the 700 Hz grid — 4 December 2026

**Author locked after review of bouts and non-bout intervals.** Use legacy spatial filtering of distal tail angle followed by a centered seven-sample cubic Savitzky–Golay temporal smoother for reported within-bout vigor. Compute angular speed as the absolute wrapped first difference of that filtered angle divided by 1000/700 ms, assigned to the later grid node. Use only consecutive supported observations within the same bout. Full legacy spatial filtering plus the ten-sample temporal mean supplies the sensitivity comparison. The raw grid angle supplies the visual reference. The [exact filter and support rules](methods/activity-and-bouts.md#locked-within-bout-angular-vigor) define this selection.

The [three-trace pilot](https://chatgpt.com/space/page_37a19c36f6b08191b9b2b5dd507a4a49) applies this choice to fixed pilot bouts. For the matched comparison all three traces use the established common interior. Bout detection has its own decision process, and replacement of published panel inputs requires a separately reviewed generation.

## CR/baseline timing margin — 4 December 2026

For reanalysis of the arithmetic CR/baseline vigor ratio in Delay, 3 s Trace and 10 s Trace, the author selected a **100 ms primary margin** and a **0 ms sensitivity check**. Use seconds relative to logged CS onset. Let E be the logged paired US onset, or the assay-matched endpoint for catches and unpaired trials (9, 13 or 20 s respectively).

| Analysis | Baseline window (s) | CR window (s) |
|---|---|---|
| Primary | [−15, −0.10) | [+0.10, E − 0.10) |
| Sensitivity | [−15, 0) | [0, E) |

Use the same fish, trials, bout mask and vigor definition for both calculations. A bout crossing an edge contributes its eligible samples inside each window. Report defined trial counts under each margin and compare ratios on trials defined under both. Flag unrelated US pulses overlapping control windows. The margin allows for uncertainty in stimulus placement on the tracking clock. [Stimulus-log evidence and three-assay pilot](../../records/scientific-evidence/audits/2026-12-04-behavioral-method-decisions.md#100-ms-pilot)

**7 December extension.** Apply these event windows to the 6 December Figure 2
G–I assembly and the 5 December Figure 3 Delay draft, and through the
[routine pipeline](../running-analysis/pipeline.md#one-production-route-for-csus-analyses)
for applicable new analyses. The ratio divides the arithmetic mean within-bout
SG vigor during response by its baseline mean, including finite zero speeds.
A missing mean or zero baseline leaves the ratio undefined. The existing
log-vigor outcome subtracts baseline median log positive vigor from response
median log positive vigor. Record both estimands and obtain author direction
before promoting a change of panel outcome. Keep unrelated shock-overlap flags
available before any panel-specific screening.

## 2026-12-04 — Common 700 Hz grid for new behavioral processing

The author selected per-recording interpolation of tracked geometry onto
a common 700 Hz time grid before deriving vigor and detecting bouts.
The reconstructed capture clock supplies the source timestamps. Preserve
native frame identities, missing support, logged event times, historical runs
and the scientific identity of each selected panel. This supersedes the
native-only analysis grid in the 3 December clock decision. The reported-vigor filter was subsequently locked above. Detector settings and the future paper roster have their own decision records.

## 2026-12-03 — Confirm swims on averaged angles and locate bends on the original frames

For new behavioral analyses, use one shared bout detector on reconstructed native frames. A centered 10-frame mean of tail angle and a 4°/ms envelope confirm movement. Estimate the first and last bends directly from the observed raw angles. Count each shared raw interval once, including when several peaks confirm it. All downstream outcomes use the final interval and bout ID. See the [detector definition](methods/activity-and-bouts.md#earlier-raw-boundary-detector-reference).

## 2026-12-03 — Native reconstructed capture time for new behavioral analyses

The author selected reconstructed capture time on original camera frames as the sole clock for new behavioral analyses, subject to audit and implementation verification. Estimate cadence from the camera record. Preserve arrival timestamps as acquisition evidence. Use the same reconstructed timebase for angular derivatives, bout durations, exposure and alignment to logged stimuli. When relative cadence or event alignment lacks support, record which outputs are unavailable. A failed clock assessment is a processing limitation, separate from a decision about fish inclusion.

This decision covers the timebase. The diagnostic 700 Hz interpolation, changes to filtering or detector thresholds, changing the response-window endpoint, and replacement of a previously selected figure each require their own scientific assessment. The [input validation plan](../../Plans/01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md) owns verification and paper-scale accounting.


## 2026-12-03 — Reviewed US responsiveness for future primary cohorts

For future primary-cohort review, a missed response to the last US or any
Train or Re-Train US is grounds for exclusion when the author visually
confirms a full pulse, clean tracking, and no response in the five seconds
from onset. Possible under-delivery triggers a warning even if the fish
responds. Preserve earlier evidence when an exclusion follows a Re-Train
failure so a separately approved Train-scoped analysis can consider it.
Baseline and conditioned-response stillness affect outcome availability as
appropriate. Learner status and model failures leave primary membership unchanged.

The reviewed cohort manifest is the sole discard list. Primary paper outputs
must verify the approved cohort version or stop with an error. This decision
revises the earlier technical-only boundary for future cohorts. The [5 December timing gates](#stimulus-timing-gates--5-december-2026) resolve pulse tolerances. Review delivery and tracking evidence separately. The [Plan 02 interview record](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#author-interview-notes-through-row-16--2026-12-03)
owns the working details. Existing cohorts, implementation and frozen results
retain their recorded status.

## 2026-10-31 — universal last-US assessment and visual exclusion review

Author direction: assess last-US timing and the bout response after the last US
for every fish, including already-flagged, pending and unavailable recordings.
Failures and unevaluable checks require explicit warnings. For a fish flagged
by either last-US check, show one shared tail-angle-over-time plot around that
stimulus, with timing, bout interval and missing/invalid tracking identified.
Every proposed exclusion or failed check must be presented for the author's
visual review, during assessment or at its conclusion; unavailable plotting
inputs remain an explicit unresolved case.

The [editable combined rule worksheet](<../../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>) is bound by the [study-source registry](study-sources.json). It collects the legacy
stages, AI recommendations and per-step author input. The inherited 0.4 s annotation test is historical. Follow the [current terminal review procedure](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#boundary-and-evidence) for timing, movement and visual review. This author direction establishes assessment/review requirements; it
does not approve automatic exclusions, freeze membership, claim a completed
paper-scale check or certify that the dedicated warning/plot workflow is
already implemented. The 3 December decision above governs future primary-cohort review.

## 2026-10-31 — robust baseline normalization for all heatmaps

**Author-approved standing direction:** from now on, use median/MAD robust
z-scoring across all heatmaps, including single-fish, population and stratified
heatmaps. This replaces Q10 scaling and baseline-subtraction-only normalization
for new heatmap work. The choice follows the Figure 2 B comparison: the broad
patterns were similar, and the author selected the symmetric, general-purpose
baseline-spread definition rather than a lower-tail-specific reference.

The approved recipe is `baseline-mad-robust-z-v1`. For each displayed time row,
use its finite baseline-bin values over **[−15,0) s relative to CS onset**:

```text
B   = median(baseline bins)
MAD = median(abs(baseline bins - B))
S   = MAD / 0.6744897501960817
Z(t) = (P(t) - B) / S
```

The factor is approximately 1.4826 times MAD. Output is dimensionless, with
baseline median zero and normal-calibrated MAD one; neither baseline Q10 = −1
nor ordinary standard deviation = 1 is required. This is a baseline-relative
descriptive score, not a significance statistic or a normality transformation.

Preserve the upstream metric, bout eligibility, log transform, bin estimator,
timing, cohort and aggregation. For single-fish heatmaps, apply the recipe to
each fish/trial's binned log-vigor row. For population heatmaps, retain individual
fish/trial baseline centring and equal-fish pooling, then apply the recipe
separately to each pooled condition/trial row, as in the reviewed Figure 2 B
alternative. Do not move robust scaling before fish pooling. Stratified
population heatmaps use the same order within each declared group. Other
heatmap structures must explicitly map their rows and baseline reference before
using this rule; do not invent a baseline or reinterpret a non-vigor quantity.

Use finite bins only; preserve missing cells, contributing-fish counts and
coverage. A missing baseline or nonfinite/nonpositive S makes the whole row
undefined. Do not insert an epsilon, fill missing values or numerically clip
scores. Record baseline-bin counts and S for each row, and inspect small scales;
no new minimum-bin or small-scale threshold is approved by this decision.
Verify baseline median zero and normal-calibrated MAD one on defined rows.
Legends/colourbars must identify robust normalization and dimensionless units;
colour limits are a separate scoped choice (the B comparison used ±2).

This approves the method for future heatmap work, not a retroactive rewrite of
accepted freezes or an automatic selection of the exploratory B artwork.
Existing frozen bytes and reproduction recipes remain immutable; current
selected artwork/legends continue to describe their actual saved method until
new versions are computed, verified and published through the scientific route.
Implementation is not claimed paper-wide by this decision record. In particular,
stability under whole-fish resampling has not been established by the visual
comparison, and normalization does not change non-heatmap outcomes or inference.

## 2026-10-12 — frozen versions define current

Author instruction: the current versions are the frozen versions. The latest explicitly accepted freeze governs its own scope; an earlier accepted panel remains current until replaced. Other recipes are legacy or proposed. Scientific definitions and accepted limitations stay exactly as frozen; a panel freeze does not automatically approve the full assembly or first release.


Resolve current accepted scopes through [Current figures](figures/README.md)
and the exact [selection records](../../records/frozen-analyses/selections.md).
The chronology below preserves earlier instructions, including superseded
Figure 1 E/F/G/H V12 and Figure 2 rank-test/ratio choices. It does not override
later scoped selections or the separate working-presentation state. Detector,
cohort, learner and release gates remain separate. No new approval is created here.

**2026-10-09 standing author update:** [all analytical vigor is bout-only](../../records/scientific-evidence/decisions/BOUT_ONLY_VIGOR_POLICY_2026-10-09.md). No-bout periods are NaN and ignored before every vigor calculation. This supersedes earlier all-frame vigor definitions; historical/frozen artifacts remain preserved. The D/E mean-ratio and log-median comparison has been rebuilt under this shared rule; D/E version B was subsequently selected and frozen; that selection does not cover other panels.

This document exists to stop the analysis from feeling open-ended. It
collapses the scattered per-step "gate" checklists into one place, records
the actual decisions made, and sets implementation priorities so the full
roadmap is not silently re-litigated per step.

Earlier step plans and their acceptance criteria remain in Git history. Items
outside the immediate priority lane are deferred, not silently declared done,
and can be resumed when the corrected paper-analysis path is further advanced.

Update this file when a decision changes. Do not duplicate its content back
into the individual step plans beyond a short pointer.

## Standing decisions and their chronology

| Gate | Decision |
| --- | --- |
| G0 (scope) | Same core claim and same fish/experiments as the original paper. No scope expansion. |
| T0 (raw tracking semantics) | Raw `angleN` columns are **radians**. Legacy analysis converts them to degrees with `* (180/pi)` before vigor (`data_io.read_tail_tracking_data`, legacy `my_functions`). Candidate metrics keep radians. `angle1..angle14` behave as local intersegment bends (agree with XY-derived segment orientation changes on the pilot); `angle15` is a terminal placeholder. Measured `xN`/`yN` are present and treated as **tracking-image pixels**; absolute µm calibration is **not required** for relative activity metrics. Confidence and independent body-axis fields are absent. Synchronized video remains optional/deferred for blinded validation only. |
| T1 (activity metric) | **Metric frozen by the author on 2026-10-06: tail bend angular speed** (`legacy_distal_angular_speed`, rad/ms), using the existing corrected measured-time formula. All paper activity analyses, assessments and panels follow this choice. Angular L1 and whole-tail XY remain explicit comparison/sensitivity metrics. Evidence, name, formula, limitations and downstream consequences are in [the selection record](../../records/scientific-evidence/decisions/metric-selection-2026-10-06.md). Shared bout segmentation remains unchanged; detector/smoothing policy approval remains separate. |
| C0 (cohort inclusion) | **Future criteria partly decided.** Use approved technical evidence plus the [author-reviewed US-response rule](#2026-12-03--reviewed-us-responsiveness-for-future-primary-cohorts). Numerical criteria and reviewed membership remain open. The current [assessment command](methods/recording-quality-and-cohorts.md) records evidence and exploratory projections. The [cohort plan](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) owns implementation and review. |
| S (statistics) | **Open in the [analysis and statistics design](../../Plans/06_ANALYSIS_AND_STATISTICS.md).** The existing fish-grouped LME, fish permutation, and fish bootstrap are exploratory engineering scaffolds, not the approved strategy. The primary estimand, outcome family, condition contrast, random-effects structure, diagnostics, uncertainty, multiplicity, and validation status must be decided together. The LME may be improved, demoted to sensitivity, or replaced. The legacy statistical route remains frozen as `legacy-paper` reproduction only—not extended or “fixed.” |
| L (learner analysis) | **Required paper workstream; method open.** Complete the [Figure 3 learning and validation notes](figures/figure-03/learning-notes.md). Begin with continuous fish-level effects and heterogeneity and compare continuous, longitudinal, probabilistic, and categorical representations. A binary or multiclass classifier is used only if it adds defensible meaning and avoids circular confirmation. If a hard classifier is rejected, the paper still reports the approved continuous or model-based learner result and the reason classes were not imposed. |
| F (figures) | Only two figure modes are actively maintained going forward: static PNG and publication SVG/PDF. Interactive local HTML figures are frozen as-is (already implemented, not broken, not deleted) but receive no further investment. |

**Gate F scope clarification:** this historical limit concerns interactive
analysis renderers. Later author requests explicitly maintain HTML reading,
annotation, selected-figure display and version-comparison/navigation pages.
Those derivatives wrap authenticated saved artwork; they do not authorize new
analytical dashboards, scientific recomputation or replacement of editable
publication masters. See the [figure workflow](figures/shared/iteration-workflow.md#display-and-working-formats)
and [ordered review library](figures/review-library.md).

### Addendum (2026-08-31) — historical pickle timebase

Stage-1 gzip pickles for `20221115_04` and `20221116_12` advance
`Original frame number` within trials at `expected/predicted` (reciprocal of
current interpolate). Package Parquet matches current
`FrameID *= expected/predicted` physics (`predicted/expected` Original slope).
CS onset still agrees; edge misalignment ~0.33 s. Do **not** invert
`legacy-paper` interpolate to match pickles. The underlying finding is also in
[the analysis audit](../../records/scientific-evidence/audits/01_ANALYSIS_FINDINGS.md#h1-historical-per-fish-pickles-warp-within-trial-time-via-reciprocal-original-frame-rate).

## Legacy D/E ratio instructions — superseded by accepted B within that scope

For **Figure 2 D/E block-ratio panels**, the author excludes recording day
entirely and selects the conventional fish-level rank-test review rather than
an LMM: paired Wilcoxon within fish and Mann–Whitney between independent groups,
including direct between-group comparisons of matched fish changes. The frozen
`legacy_distal_angular_speed` metric and CS baseline `[-15,0)` s remain in use.
The author selected the shared-left-axis PT/ET/LT paired-plot appearance with
straight statistical lines and translucent black median/IQR markers.
The author subsequently **froze this D/E style on 2026-10-09**, adding a
horizontal **1.0 reference in each ratio subpanel: fully black, alpha 1.0,
drawn behind all data**. Fish and median/IQR transparency remain as selected.
This is a presentation-only change; saved data, tests and correction are
unchanged. The exact frozen artifacts are linked from the panel comments.

The request to ensure complete comparisons is implemented as an exploratory
candidate with all three block pairs: 6 within-condition, 3 same-block
between-condition and 3 between-group change comparisons per available assay.
Holm24 is its conservative review family, not a final paper-family decision.
The primary/secondary claim hierarchy, assumption review, uncertainty and
scientific approval remain open. The author requested a durable place for
deferred comments per panel; these live in
[panel review comments](figures/README.md). The D/E instructions do
not change other panels, the separate onset/trajectory review, or literal
`legacy-paper` reproduction. F remains inconclusive without authenticated data.

## Figure element identities and future freezes (2026-10-09)

The author selected a uniform paper style and a durable scientific element
contract for each explicit panel/assembly freeze. The
[single figure guide](figures/shared/iteration-workflow.md#what-happens-when-the-author-freezes)
owns the procedure; the [unified contract](../../configs/paper-figures/figure-elements.json)
owns current machine-readable roles and presentation values. Freeze records bind
the contract version/hash, registry, resolved styles, scoped exceptions, source/data
hashes and final exports. Explicit prior approvals persist within recorded scope;
unresolved exceptions need actual author decisions, distinct from scientific definitions.
The author selected code-enforced checks **only at explicit freeze time**; ordinary
rendering/export does not invoke the gate. Scientific mappings, structure and
unmeasurable renderer properties still require genuine completed review evidence.
The [SciFigEditor review](../analysis/figures/SCIFIGEDITOR_REVIEW_2026-10-09.md)
retains the historical integration rationale. Existing frozen figures, data and
specifications remain unchanged; this does not reactivate the deferred general
artifact-schema registry below.

## What is deferred or minimized in the current priority lane

- **Schema registry / logical-content hashing / typed artifact metadata**: the optional design remains in Git history, with no active implementation step. Current SHA-256 byte hashing and atomic transactional publication are sufficient for the first scoped analysis release. Reopen only a specific part if a concrete need appears.
- **Historical interactive analysis renderers**: frozen, no further polish;
  later-authorized HTML reading/display/version navigation has the separate
  scope explained after Gate F above.
- **The 10-gate formalism as a recurring per-step ritual**: replaced by this single document. Gates are not re-asked per step; they are only revisited if new information changes a decision (for example, real cohort numbers when deciding Gate C0).
- **Categorical learner implementation**: final implementation waits for stable
  preprocessing, cohort, and outcomes, but the learner-method review and design
  are active and required (see Gate L).
- **Combined legacy discarding recipe**: retained for historical comparison.
  The scope of the future primary US-response criterion is recorded in the
  [3 December decision](#2026-12-03--reviewed-us-responsiveness-for-future-primary-cohorts).
- **First analysis release**: release main Figures 1–4 when their code, scientific decisions, analysis and evidence are ready. Supplementary composition, tail mechanisms and imaging are separate. Preserve a tagged commit and frozen manifest linking inputs, cohort, configuration, results, and figures; candidate and legacy runs are analysis evidence, not interim releases. See [the final release plan](../../Plans/08_FIRST_RELEASE_FIGURES_1_TO_4.md).
- **Expansion of legacy characterization**: lower priority because the existing characterization (see [the codebase behavior map](../../records/scientific-evidence/legacy/02_CODEBASE_BEHAVIOR_MAP.md) and [analysis findings](../../records/scientific-evidence/audits/01_ANALYSIS_FINDINGS.md)) is sufficient for the immediate path. Additional characterization remains in scope when required by equivalence testing or a concrete migration risk.

## Figure 2 B D/E selection and freeze — 2026-10-09

Joaquim authorized correcting the statistical tests and freezing the selected version B. D/E now use positive valid bout-frame median natural-log response minus baseline, followed by a median of eligible trials per fish/block. No-bout and invalid frames are excluded before every calculation; empty windows remain undefined. Scientific windows, cohorts and eligibility thresholds are unchanged.

Exact two-sided sign tests handle paired fish changes and zero-reference comparisons; Brunner–Munzel t tests handle independent conditioned/control rank/probability comparisons without requiring equal shapes. One Holm36 family covers all D/E comparisons. Fish independence is assumed; day/tank adjustment and exploratory selection remain explicit limitations. Delay effects survive correction; no Trace comparison survives. Earlier Wilcoxon/Mann–Whitney results are superseded, preserved historical evidence.

[D freeze](../../records/repository-archive/ARTIFACT_INDEX.md#artifact-2243b6469ea3) and [E freeze](../../records/repository-archive/ARTIFACT_INDEX.md#artifact-84915add0333) passed the explicit specification 1.1.1 gate. [Scoped selection](../../configs/paper-figures/selections/figure2-DE-B-freeze-20261009.json) records the authoritative panel exports and hashes. This scope does not freeze F or the whole assembly. Existing whole-figure assembly and historical freezes remain preserved. Future assembly must accommodate 54.9 × 53.2 mm per panel to retain effective fonts/strokes.

[Processing handoff](../../records/figure-history/shared/bout-log-processing-and-adaptation-history-2026-10-09.md) supplies the shared scaffold for Figure 1 E–H and whole Figure 2. Other panels require their own estimator, source coverage, statistical scope and freeze; existing Figure 1 quantile-scaled definitions are not replaced by this selection.

### 2026-10-09 — G selected Historical LogMedian freeze
Author explicitly selected native bout-only Historical LogMedian with D/M/R and phase-aware LMM trial statistics. See configs/paper-figures/selections/figure2-G-logmedian-freeze-20261009.json. No second log or smoothing. Test3 local M/R n/a; exploratory, no onset claim. All alternatives consolidated in reviews/figure2_delay_all_versions_20261009.html; verified stale Delay copies removed. Whole assembly and D/E freezes unchanged.


## 2026-10-10 — release and storage scope

Author-approved cleanup: the first release contains main Figures 1–4 and necessary scientific evidence. Supplementary figure composition, tail mechanistic work and imaging remain later/separate work; necessary main-claim validation is retained. This supersedes earlier wording requiring one final release after every follow-on analysis.

The author directed that supported pipeline code, tests, tools and exact frozen definitions, settings, manifests and code remain in the repository. The October plan deferred moving figures, HTML archives, numerical payloads and unused alternative code until their transfer could be verified. Use the [current storage procedure](../project-maintenance/storage.md) for subsequent dispositions. This organizational decision preserved the existing freezes.

## Fish-selection review scope — 2026-10-11

The author requested: “combine all steps of discarding from legacy.... we will review them later”. [Plan 02](../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) owns the cohort review. Its combined legacy review includes preprocessing screening, discard-list propagation, normalized-vigor plotting/model filters, paired-block eligibility and all learner variants. The [3 December decision](#2026-12-03--reviewed-us-responsiveness-for-future-primary-cohorts) updates the original technical-only scope. C0 numerical criteria and C1 reviewed membership remain open.


## Training US numbering and protocol verification — 2026-10-31

The author confirmed that all 18 pre-training USs are retained and the 19th US
starts training. Active one-based training US IDs are 19–64; legacy 18–63 labels
must not select events in new analysis. No first-US discard is introduced.
New temporal/trial outcomes bind the corrected trial map; prior frozen results
and legacy source remain immutable. Protocol verification uses ±0.2 s for CS
and paired-US timing and warns while continuing, without changing cohort
membership. Shared acquisition facts and diagnostic settings live in
`src/classical_conditioning/config/protocols.py`; operational behavior and
rebuild requirements are in [the pipeline guide](../running-analysis/run-pipeline.md#automatic-protocol-verification).

Read-only source check: Delay `20221115_04` (stimulus-log SHA-256
`2a24ffa397fc089196784de42c869983aaf30d4df8405c8938257f006df8d21f`)
and fixed 3sTrace `20230306_01` (`e443d70e499098e450bd5689b42b9cd356143e48cfa0607a6f4cd191a591db54`)
each contained 94 CSs and 79 USs in the inspected historical copies, with 46 matched training pairings
beginning at US 19. One control from each assay remained unpaired-compatible;
recorded pulse-duration deviations were retained as warnings. Fixed 10sTrace
coverage for this code change is synthetic; no paper dataset was regenerated.


### Exact stimulus totals — author clarification, 2026-10-31

For the supported Delay, fixed 3sTrace and fixed 10sTrace assays and their
controls, every complete recording must contain exactly 94 CS events and 79 US
events (78 regular plus the final viability pulse). There is no minimum-count
acceptance rule. Both totals must always be confirmed against the configured
expectation, including resumed preprocessing. Missing and additional events are
reported as discrepancies under the existing warn-and-continue policy. Runtime
configuration and exports use `expected_cs_count` and `expected_us_count`;
legacy minimum-count names/values remain only in historical reproduction inputs.
