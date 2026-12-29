# Paper Input Validation and Reproducibility

## Purpose and boundary

Authenticate the paper-scale inputs and reproducible processing state for the first Figures 1–4 release. Existing pipeline, provenance and fixture infrastructure are implemented; this plan owns the remaining paper-scale evidence, not a fresh implementation from zero. [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) owns fish inclusion/eligibility policy and the reviewed cohort; [Plan 06](06_ANALYSIS_AND_STATISTICS.md) owns outcome/inference choices.

[Dated change ledger, catalog reconciliation and defaults](../records/scientific-evidence/audits/2026-12-04-develop-reanalysis-ledger.md).

## Remaining evidence

### Panel discussion before behavioral reanalysis

Defer the Figure 1 F–H heatmap colour-range decision until the later artwork review. The draft uses ±2. Among defined one-second cells, the percentages outside ±2 are 17.9% in F, 25.2% in G and 21.0% in H. At ±3 the corresponding values are 9.3%, 15.3% and 10.6%. Keep the E strips matched to H when comparing displays.

Author discussion, 4 December 2026. Revisit these proposals with the author when
working on the relevant panel. The existing [decisions](../docs/paper/decisions.md)
identify the selected methods. Resolve new choices together before the paper-wide run.

| Panel or task | What to bring to the author |
|---|---|
| Figure 1 D–H, and movement inputs to Figures 2–4 | The author selected a common 700 Hz grid on 4 December. Compare versioned grid outputs with native-frame evidence over the same supported time spans when reviewing replacements. Inspect grid-origin sensitivity, gaps, CS alignment, bout counts and interval overlap with the actual candidate detector. The prior 1,954 versus 1,102 Delay comparison used an intermediate detector. The ledger’s 517 supported entries span 702.549–702.572 Hz. |
| Figure 1 angle traces, vigor and heatmaps; Figures 2–4 vigor outcomes | Separate the angle used to confirm movement, the signal used to place its boundaries and the speed reported inside it. The [frozen 40 Hz detector](../records/frozen-analyses/shared/bout-detector-20261204/manifest.json) sets the boundaries. The [standard recording route](../records/scientific-evidence/audits/2026-12-04-butterworth-bout-production.md) implements the detector and locked seven-sample cubic SG vigor. Verify their downstream consequences on the next paper generation. Check matched masks, resting jitter, weak bends, split/merged intervals and timing shifts. |
| Figure 2 A–C pooled heatmaps | Bring up the [worked A–C pooling example](../docs/paper/figures/figure-02/current-methods.md#bring-up-when-reviewing-panels-ac). Show the exact fish → trial → second calculation and the contributing fish / eligible cohort for each cell. Compare equal-fish conditional vigor with a movement or exposure view. Pooling individual frames would give more influence to fish supplying more bout frames. Confirm which biological question the author wants the colour to answer. |
| CR/baseline ratio in behavioral panels | Apply the [100 ms primary margin and 0 ms sensitivity check](../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026). Verify resolved windows, eligible exposure, defined trial counts and within-trial changes. Preserve logged paired US identities (training 19–64), assay-matched catch/control endpoints and flags for unrelated pulses. Keep log-median differences and heatmap normalization scoped to their own methods. |
| All behavioral panels | Distinguish observed quiet, unobservable tracking and undefined moving-only vigor. Review false positives in noisy tracks, missed weak movements and quiet intervals sampled independently of detection. Detector agreement and replay establish computational behavior; biological accuracy requires separate evidence. |
| Before replacing results | Review the resolved configuration **with the author**, including per-assay windows, clock/grid, filtering, detector, gap rules and units. Reconcile the fish catalogue together from acquisition/protocol provenance, raw triplet identity, duplicate/shared controls, partial sessions, eligibility and ambiguous assignments. Use Plan 02 for reviewed cohort membership. Generate versioned outputs from authenticated inputs, trace downstream changes through panels, fits and labels, then review proposed replacements against the selected versions. |

The [reported-vigor lock](../docs/paper/decisions.md#within-bout-angular-vigor-on-the-700-hz-grid--4-december-2026) follows the fixed-bout and non-bout reviews. Verify the selected estimator on the final reviewed boundaries when producing new downstream inputs. The [700 Hz Delay audit](../records/scientific-evidence/audits/2026-12-04-grid700-delay.md) also compares 0, 250, 350 and 500 ms margins. The author clarified that the margin addresses timestamp uncertainty. Bouts can cross CS onset.

Use the [capture-clock audit](../records/scientific-evidence/audits/2026-12-03-native-capture-clock.md),
[raw-boundary replay](../records/scientific-evidence/audits/2026-12-03-native-raw-bouts.md),
[matched angle study](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-03-step2-tail-angle-vigor/study.html>)
and [Figure 2 working methods](../docs/paper/figures/figure-02/current-methods.md).

The matched angle study keeps its Markdown and replay scripts beside the HTML.
Both Step 2 replay routes need recovery checks. The archived route lacks
`archived-replay.json`. The legacy route indexes input hashes by original J:
paths, so verify their correspondence to relocated inputs before any replay.
The [Batch 4 study reader](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-batch-4/README.md>)
covers fixed bouts and Step 3 only. Preserve the earlier records and use a
new run directory for any future authorized replay.

### Reconcile individual and pooled plots

For each paper comparison, match the experiment report, acquisition ID, corrected log, saved per-fish data and contributing plotted IDs. Check original event numbers at phase transitions, catch trials and shortened schedules against the actual trial map. When historical pickles or screenshots are available, use them to locate mismatches and record the first differing fish, event, label or time anchor. Report fish present in the roster, eligible fish and actual contributors separately. Route disputed assignments and exclusions to Plan 02.

Recover the author’s “correct SV in all single fish” example if possible. Compare one fish and trial through the individual and grouped scaled-vigor paths before pooling. Identify units, baseline, missing bouts and aggregation order. Record which differences the chosen method requires and which indicate a defect. The original symptom and the meaning of “simplified vigor” remain open. [Author’s notes](extra/2026-12-07-conditioning-notes.md)

### Paper-scale evidence

For the [author’s behavioral processing notes](extra/stimulus-behavior-imaging-notes.md#behavioral-processing), review the pre-stimulus quantile scaling in [legacy Script 3](../legacy/scripts/3_FishGrouping.py). The [Script 5 missing-window check](extra/LEGACY_QC_AND_ANALYSIS_RESTORATION.md#historical-comparisons) is one candidate for `nan_discard`. Before testing a threshold, locate the intended `4_` revision and compare its window, denominator, cutoff, equality rule and trial- versus fish-level effect with Script 5. Report coverage changes on the matched inputs. Route fish eligibility to [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) and the raw-vigor `log_median` candidate to [Plan 06](06_ANALYSIS_AND_STATISTICS.md#candidate-vigor-normalization-and-two-epoch-model).

Review the robust z-score in existing heatmap recipes against the [standing median/MAD direction](../docs/paper/decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps). Check baseline reference, aggregation order, zero MAD, missing samples and color scaling against the saved per-panel recipe. Record any difference before evaluating a new display.

Use the [three-stream review record](../records/scientific-evidence/audits/2026-12-04-behavioral-method-decisions.md) for the selected ratio margin and the separate vigor and detector reviews.

1. Produce the expected paper recording inventory by experiment/condition, with source paths/hashes and missing, incomplete, ambiguous and unavailable cases. Reconcile all raw triplets against that denominator; keep external source data in place.
2. Identify the exact code revision, locked environment and resolved input/processing configuration for the reference run. Authenticate existing outputs before scheduling any regeneration; record source, configuration, stage and output fingerprints.
3. Validate corrected measured-time preprocessing, synchronization/frame gaps and shared detector behavior across the paper inputs. Use the author-selected tail bend angular speed metric and approved bout-only vigor sampling; detector/smoothing validation does not reopen the selected metric or historical panel freezes.
4. Reconcile protocol/timing evidence through the [stimulus QC implementation design](#stimulus-timing-and-control-randomization-qc). Record coverage and unresolved mappings explicitly; missing inputs or processing failures are not automatically biological exclusions.
5. Deliver one traceable input-validation report and authenticated stage identities to Plan 02 and the outcome/inference owners. Distinguish full paper validation from fixture tests and provisional scientific runs.

For legacy-to-current figure review, name the exact figure, panel and two
versions. Verify inputs, resolved assay parameters and producer lineage before
comparing saved results. Attribute differences to cohort or eligibility,
timing or processing, outcome or aggregation, inference, or rendering. Record
the rationale for intentional differences and flag those that remain
unexplained. Start with the
[completed source audit](../records/scientific-evidence/audits/2026-12-03-behavioral-code/README.md)
and use Plan 07 for presentation checks.

## Stimulus timing and control randomization QC

### Protocol schedule notes for Materials and Methods

The author clarified that the [transcribed table](extra/stimulus-behavior-imaging-notes.md#stimulus-timing) describes CS and US presentation rules. Reconcile it against the generator revision and authenticated event logs for the applicable conditions. Resolve ITI versus ISI, which protocol versions and edges define each entry, the scope of the 0.5 s rule, the interval immediately before a catch trial and what the nearly 15 minutes in Pre measures. Compare intended ranges with delivered intervals by phase and stimulus sequence. Use the confirmed approximate intervals and any applicable exceptions in the proposed Figure 1 schematic, supplement and Materials and Methods. Existing [timing gates](../docs/paper/decisions.md#stimulus-timing-gates--5-december-2026) continue to govern acquisition QC.

### Scope and implementation boundary

Build Python QC for Delay, fixed 3sTrace, fixed 10sTrace and their configured
controls, per recording and across recordings. Extend existing intake,
verification and run reports. Keep three separate results: logged protocol
delivery, control timing structure, and links to behavioral quality evidence.

The author requested implementation of the reusable descriptive stimulus plot
set on 1 November 2026, including configurable future protocols. Its supported
interface and five complementary views are documented in
[stimulus timing plots](../docs/running-analysis/run-pipeline.md#stimulus-timing-plots).
That request does not authorize the optional inferential route below,
new exclusions, condition relabeling,
behavioral recomputation, frozen-record changes or manuscript edits.
[Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) retains cohort ownership;
[Plan 06](06_ANALYSIS_AND_STATISTICS.md) retains scientific inference ownership.

### Existing code and evidence

| Source | Reuse and remaining work |
|---|---|
| [`config/protocols.py`](../src/classical_conditioning/config/protocols.py) | Shared counts, phases, nominal durations, control constraints and warning policy; do not duplicate these constants in renderers. |
| [`config/experiments.py`](../src/classical_conditioning/config/experiments.py), [`trial_map.py`](../src/classical_conditioning/config/trial_map.py) | Explicit assay/condition aliases, corrected event mappings and fingerprint validation. |
| [`ingestion/protocol_verification.py`](../src/classical_conditioning/ingestion/protocol_verification.py) | Existing numerical evaluator, authenticated-input verification and transactional JSON/HTML publication. Extend this route. |
| [`intake.py`](../src/classical_conditioning/intake.py) | Lossless stimulus table, acquisition evidence and existing `protocol_timeline.png`. |
| [`analysis/candidate_runner.py`](../src/classical_conditioning/analysis/candidate_runner.py), [`pipeline.py`](../src/classical_conditioning/pipeline.py) | Existing routine/resume verification and run summaries; integrate new evidence without coupling it to behavioral computation. |
| [`tests/test_protocol_verification.py`](../tests/test_protocol_verification.py) | Existing fixtures for all assays, exact totals, tolerance boundaries, catches, aliases and stale maps. Extend rather than replace. |
| Legacy `run_plot_protocols()` and `my_functions.plot_protocol()` | Reference for trial rasters and interval views only. Do not import the legacy experiment module: it creates folders and contains superseded settings. |

Bounded read-only inspection on 31 October 2026 found 57 regular Delay stimulus
files and 60 files in the historical fixed-3sTrace raw folder, all with 94 CS and
79 US labels. These file counts do not define a cohort or prove assay provenance.
Delay `20240624_03` also has an `_original` source with 95 CS labels; preserve
both variants and expose their provenance. Delay `20221122_03` contains coarse
scientific-notation epoch timestamps that yield implausible timing despite
correct totals. Use these as real validation cases, without repairing raw data.

For Delay `20221115_04` and `20221115_09`, raw rows equal saved stimulus Parquet
rows and match recorded hashes. Saved trial-outcome timestamps match those
events, but their phase/block labels retain superseded US numbering and their
summaries lack the current trial-map fingerprint. Treat them as historical
alignment evidence, not reusable current outcomes. Their stored Windows paths
also require supported provenance/path resolution before normal authenticated
loading on this Mac; do not rewrite historical manifests to bypass guards.

The October check lacked real fixed-10sTrace inputs at the raw location inspected. On 2 December the then-active processed copy at `Analysis + Paper/Digested Data/all10sTrace-full-v1/` was verified to contain six saved tables for each of 63 entries (32 control, 17 labelled 10sfixedtrace, 14 labelled 10strace). All 189 camera, stimulus and tracking source paths in their manifests resolve under `D:/2023 03_3-s vs 10-s fixed trace/Raw data/` on the Windows workstation. Joaquim retired the December 2 trial map in [Batch 19](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-19/README.md>) and accepted loss of historical replay. The 189 D: source hashes, observed event identities, current block labels and the partial recording 20250715_08 (53 CS, 54 US) are documented in `Maintenance/repository-history/2026-12-02-fixed10-trial-map/verification.json` and its raw-check ledger. Paper cohort and protocol-timing review remain open. The saved Figure 2I fit used 61 fish. The transfer and per-recording checks live under `Analysis + Paper/Maintenance/repository-history/2026-12-02-digested-working-copy/`.
**Storage update, 26 December 2026.** The [Batch 8 review](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-26-batch-8-pipeline/README.md>) distinguishes the 63 historical recording IDs from the December Figure 2 and Figure 4 rosters. The saved trial tables remain readable. The old project is incomplete for upstream replay after retirement of 57 tracking exports. Use the [retained tracking records](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-26-batch-8-pipeline/tracking.json>) for provenance. Their file hashes differ from the historical exports. The [clock hold](<../../Processed Data/paper-behavioral-reanalysis/cohort-observation-review-20261205-v1/coverage-of-acquisitions.json#L10>) for 20230310_07 remains open.

The generator was not found in the inspected code tree. Resolve its location,
versions, intended schedules, seeds and batch assignments before generator-based
inference. Specifically resolve whether 46 CSs were randomized with four fixed
events, or all 50 were randomized, and whether spacing was measured onset to
onset or offset to onset. Logs alone do not settle those questions.

### 1. Extend numerical delivery verification

- Always report exactly 94 expected CS and 79 expected US events, including
  missing and extra labels. Keep raw counts separate from counts with usable
  timestamps; invalid rows must remain visible in evidence.
- Preserve original row identity and raw timestamp text where needed to expose
  precision loss. Assign observed event numbers by stable time ordering, retain
  ties and anomalies, and distinguish observed IDs from expected protocol slots.
- Use the canonical conditioned pair map: CS 15–64 with training catches
  25, 39, 53 and 59; paired US 19–64. Keep analysis catch CS 65 distinct.
  Report expected-pair latency even when it lies beyond the present proximity
  search. Missing/extra events make correspondence uncertain; do not force a
  plausible remapping. Proximity matches remain additional diagnostic evidence.
- For historical pooled-input verification, trace US 18, 19, 63 and 64 from
  their source log into the old and current block tables. Record each event's
  phase, paired CS where applicable, actual inclusion and unresolved identities.
  The [February–March intake audit](../records/scientific-evidence/audits/2026-12-05-legacy-intake-qc.md)
  supplies expected identities against which to check each saved result.
- Retain inclusive 200 ms tolerance for CS duration and paired onset/gap.
  Nominal latencies are 9, 13 and 20 s; derive signed offset gaps from measured
  CS offsets and the shared protocol. Retain US duration measurements and
  nominal 50/100/500 ms comparisons without duration-based exclusions.
- Expose phase and viability provenance. Ordinal slicing into expected phase
  sizes is not independent phase-count verification. Do not silently identify
  an arbitrary last pulse as the expected viability event when identity is
  ambiguous. Pulse presence does not establish a behavioral viability response.
- Detect duplicate onsets, overlaps, invalid durations, implausible/coarse
  timestamps, clock discontinuities and acquisition containment problems.
  Preserve legitimate nonchronological log rows; sorting is not a repair.
- Distinguish outer camera bounds from internal frame gaps and coverage of
  event-aligned windows. Consume authenticated saved coverage where available;
  mark unavailable coverage explicitly. Do not rerun behavioral analyses.
- Preserve warn-and-continue for protocol discrepancies. Existing schema and
  integrity failures retain their established failure behavior.

### 2. Add compact automatic plots

The author-selected plot set supersedes the four-output display proposal below:
recording timelines, dual-alignment rasters, ordered timing measurements with
processed residuals, fish-preserving lag summaries, and schedule comparisons.
The reusable implementation separates `config/protocol_timing.py`,
`analysis/protocol_timing.py`, `figures/protocol_timing.py` and
`ingestion/stimulus_timing.py`; the operational guide owns its current settings.
The remaining numerical-verifier and optional inference requirements retain
their separate scope. This plan does not select a randomness null or threshold.
The following original display proposal is retained as design context; its
filenames and module name are superseded by the supported interface above.

Create `src/classical_conditioning/figures/protocol_qc.py` as a renderer of
verified event evidence. Reuse the shared plotting theme and semantic stimulus
colors. Plot functions must not define eligibility, recalculate behavior or
select sources. Initial display settings below are proposed defaults, not
scientific acceptance thresholds.

| Output under each recording's existing `Quality checks` home | Content and diagnosis |
|---|---|
| `figures/protocol_timeline.png` | Extend the existing timeline with onset/offset lanes, phase provenance, both count comparisons, camera bounds/gaps and a distinct final viability marker. Check truncation, gross phase errors and clustering. |
| `figures/protocol_trials.png` | Compact CS-aligned and US-aligned rasters, with all 94/79 observed anchors when complete, actual neighboring onsets/offsets, phase/block separators and nominal/catch annotations. Start with a local window of -30 to +30 s. Check pairing, variability and phase contamination. |
| `figures/protocol_timing.png` | Duration, inter-onset interval, conditioned latency and signed gap versus event number and elapsed time; small distribution/ECDF insets. Separate short, long and viability US roles. Check drift, extreme gaps and isolated anomalies without hiding order in a histogram. |
| `figures/control_contingency.png` | Controls only: all-pairs signed lag summaries per fish, local -30 to +30 s in 1 s bins and wider -300 to +300 s in 5 s bins; exact target-coincidence counts and contributing anchors/exposure. Check forward, backward and recurrent structure. |

Define lag as US onset minus CS onset. Use all 50 control training CS events for
descriptive contingency, without dropping ordinal catch labels. Separate the
46 training USs, short maintenance pulses and viability. Do not use nearest/next
US latency as the primary contingency distribution. For rate plots, expose
observable phase time and window overlap; if phase boundaries are unverified,
show descriptive counts and the limitation instead of an invented denominator.

Optional deeper review: full-resolution event tables; block-specific rasters;
onset/offset ECDFs; arbitrary lag zoom; broader horizons; and detailed source
variant comparisons. Restore the useful legacy views without inheriting its
-40/+47 s range, 4 s bins, shifted numbering or density normalization.

### 3. Add across-fish aggregation and schedule reuse checks

Create `src/classical_conditioning/ingestion/protocol_summary.py` to consume
verified recording reports and an explicit expected recording inventory.

- Add fish-by-check and fish-by-lag plots to the existing run summary. Keep
  missing recordings, failed verification and uncheckable fields visible.
- Separate assays and show fish values grouped by acquisition day and verified
  protocol batch. Retain unknown batch/day fields as unknown; a filename date
  does not prove protocol-batch or clutch identity.
- Summarize per fish first and weight fish equally. Retain individual curves
  and extremes so a pooled mean cannot conceal one problematic recording.
- Record intended US schedule IDs, matched protocol families and provenance.
  Compare session-relative logged US vectors descriptively; matching US
  schedules do not prove common assay membership.
- Fingerprint intended CS schedules where available. For logged schedules,
  rank similarity after removing only a common time offset and show residuals.
  Do not normalize away clock scaling/drift. Exact logged hashes alone miss
  reuse obscured by timestamp jitter. Validate any future near-match threshold
  against known reused schedules before treating it as a classification.
- Show equal-fish and equal-unique-schedule summaries separately. Reused
  schedules are not independent generator draws. Preserve day/batch dependence
  and reuse relationships in any uncertainty calculation. With insufficient
  independent clusters, show stratified values without a population interval.

### 4. Keep control inference optional and explicitly specified

Automatic delivery and descriptive timing QC must work without a generator.
Create `src/classical_conditioning/ingestion/control_randomization.py` only
when implementing the optional inferential route. Missing model provenance
returns `not_checkable`, never a success claim or an improvised null.

| Null model | Implementation contract |
|---|---|
| Original generator: preferred | Hold intended US schedule fixed and reproduce actual sampling distribution, CS count, fixed events/catches, phase boundaries, spacing, rounding, rejection algorithm and batch/reuse relationships. |
| Constrained schedule model: sensitivity | Specify a distribution over complete admissible CS schedules. Constraints alone do not specify that distribution. Clearly distinguish assumed rules from recovered generator rules. |
| Conditional interval jitter: optional | Specify coarse windows and fixed counts; answer a fine-timing question only. State which clustering has been conditioned away. |

Do not default to unrestricted US randomization, circular shifts or trial
shuffling: these can violate the fixed-US design, phase boundaries or spacing.
The 0.5 s onset constraint itself changes the expected lag distribution; a flat
histogram is not the appropriate null expectation.

Retain effect sizes: target coincidences, full signed lag curves, clustering
and block changes. A proposed additional measure compares US incidence inside
the union of specified CS/post-CS windows with the remaining observable phase
time. Biological window lengths require author agreement before inference.

Before inferential implementation, settle the primary statistic, lag range,
effect direction, independent schedule units, uncertainty and test family under
Plan 06. Prefer a simultaneous envelope over the declared lag vector to
pointwise bin tests. Consider Holm adjustment across separate assay tests;
individual-fish inferential flags also need a declared family across fish.
Use reproducible simulations, include the observed configuration in the Monte
Carlo probability calculation, handle ties conservatively and report simulation
uncertainty. A final run of 9,999 simulations is a proposed cost/precision
setting to benchmark, not an approved scientific requirement.

Non-significance cannot establish randomness or absence of learning. A bounded
contingency claim additionally needs an agreed biological margin and horizon.
No such margin, label policy or exclusion threshold is selected by this plan.

Method references for later implementation: [conditional resampling](https://pubmed.ncbi.nlm.nih.gov/22031767/),
[global envelopes](https://arxiv.org/abs/1307.0239), and
[Monte Carlo probability calculation](https://gksmyth.github.io/pubs/PermPValuesPreprint.pdf).
These methods inform the design; they do not approve its application here.

### 5. Integrate artifacts, commands and resume validity

- Extend the existing `verify-protocol` command, evaluator, JSON/HTML evidence,
  intake links and routine/resumed candidate-run reporting. Add batch-summary
  support through the existing pipeline; do not introduce a parallel launcher.
- Publish recording evidence in `Quality checks/<recording-id>/` and run-level
  plots alongside the existing run report. Keep permanent outputs on the
  configured real storage and linked through supported discovery tools. Do not
  add a repository report family or another progress board.
- Bind evidence to recording/experiment identity, selected raw variants and
  hashes, intake hashes, event correspondence, phase/batch provenance, camera
  coverage, shared protocol/configuration and trial-map fingerprints, evaluator
  version and renderer settings. Null outputs additionally bind the complete
  model specification, generator version, seed and simulation count.
- Preserve publication staging and source rechecks. Authenticate once per
  invocation and reuse that verified evidence across plots without weakening
  source-integrity checks. Avoid reading/hashing large tracking tables per plot.
- Invalidate diagnostic evidence on relevant input/configuration/evaluator
  changes; invalidate plots on renderer/display changes. Neither change alone
  invalidates behavioral frames/metrics. Report stale saved analytical mappings
  through existing guards; do not rebuild them from the QC command.
- Update `docs/running-analysis/run-pipeline.md` and `parameters.md` with the
  implemented interface and limitations. Correct the stale minimum-count wording
  to exact 94/79. Record new scientific decisions only after author agreement.

### 6. Validation and completion criteria

Extend the existing verifier tests and add focused renderer, aggregation and
optional-null tests. Cover:

- Complete conditioned/control sessions in all three assays; inclusive timing
  boundaries; missing and extra CS/US events; first-US retention and corrected
  training US 19–64; analysis catch 65; final viability ambiguity.
- Duplicate onsets, overlaps, nonpositive durations, fractional/nonfinite and
  coarse timestamps, clock reset/drift, legitimate log-order interleaving,
  missing internal camera intervals and events outside acquisition.
- Off-target pairs beyond the old search range, phase contamination, unexpected
  pulse durations, and uncertain mappings after missing/extra events.
- Fixed pairing, backward pairing, variable latency, clustering and drift;
  per-fish patterns that cancel in a pooled curve; reused schedules across days;
  matched US schedules; absent provenance and unequal/missing coverage.
- Original/regular raw variants; changed inputs during publication; changed
  experiment context; stale evidence/renderer settings; and resumed runs.

For any implemented null, test its constraints and sampling distribution,
preservation of fixed events and reuse, reproducibility, calibrated false
positive behavior and sensitivity to prespecified timing failures. Do not use
successful fixture generation as evidence of real generator reconstruction.

Validate against authenticated Delay/3sTrace examples and the real source
anomalies above, then obtain independent real fixed-10sTrace coverage. Verify
raw/intake event equality separately from processed event alignment and labels.
Inspect actual rendered plots for onset/offset legibility, sparse events,
clipping, phase boundaries and viability visibility. Benchmark event-only
processing, authentication I/O and simulation cost separately.

Completion requires linked numerical and rendered evidence, explicit coverage
for every expected recording, successful focused checks, demonstrated resume
validity and honest unavailable/uncheckable cases. Synthetic-only 10sTrace
coverage must remain distinct from real validation. Behavioral quality or
learning is linked only through already authenticated evidence and retains its
own eligibility/approval requirements.

## Saved-analysis provenance follow-up

Use the [G/H/I audit's exact source manifest and gaps](<../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/analyses/figure-02-ghi-statistical-audit.json>)
to close original-run reproducibility gaps alongside paper input validation:

- Recover the exact H/I driver and phase-helper revisions still missing from
  supported recovery, plus the G imported fitter/runtime closure. Search by
  recorded identity/hash; extend the existing recovery index only after exact
  verification. Reuse the 86 G artifact aliases and recovered H/I fitter.
- Recover the original producer binding for I's saved bootstrap draw file, if
  available. Its audit snapshot and successful index/percentile replay do not
  establish that historical binding.
- Establish the historical environment/library identities and effective fit
  settings not recorded in saved diagnostics, including optimizer iteration
  defaults. Do not substitute current defaults or rewrite old expected hashes.
- Document exhausted searches and unrecoverable evidence honestly. If an
  independent reproduction is required, prepare it separately on authenticated
  inputs under the owning scientific plan; compare it with the preserved result
  and seek the necessary scientific acceptance. A new run cannot repair the
  identity of the original run retrospectively.

Acceptance for this follow-up is an authenticated source/runtime/producer map,
or explicit reviewed limitations and a separately traceable reproduction route.
It is not another general repository or storage audit.

## Acceptance

The expected recording inventory, source/stage identities, code/configuration/environment, timing reconciliation and preprocessing/detector validation evidence are mutually traceable at paper scale. Every unresolved case has a disposition and owner. Existing evidence is reused where authenticated; this plan does not authorize recomputation or refreezing during repository cleanup. Progress is tracked only in the [implementation index](IMPLEMENTATION_STEP_INDEX.md); enduring rules live in [governance](../docs/project-maintenance/governance.md).

## Source audit follow-up

During paper-scale input verification, distinguish acquired, detector-valid silence from absence of valid tracking in response coverage reasons. Check the reason against valid sample counts, exposure, movement and finite bout vigor before interpreting historical missingness. Trace the effect of clock and filter choices on those same masks under Gate P. See the [completed current/legacy source audit](../records/scientific-evidence/audits/2026-12-03-behavioral-code/README.md).


## Native capture-time acceptance for new analyses

### Clock reconstruction checklist

For stimulus-log selection, follow the [corrected-log decision](../docs/paper/decisions.md#corrected-stimulus-logs--4-december-2026). Use the identified corrected file where one exists. Escalate ambiguity or an obvious anomaly in that file. Control 20230425_02 is an open example.

**Reanalysis scope.** After clock validation and the planned configuration and roster review, reanalyse every fish in the agreed inventory using the settled detector and within-bout vigor definitions. The Figure 1 examples and the ten-fish QC batch are validation subsets. Account for each fish, including any recording that fails processing, and apply the whole-fish decision rule. The 450 changed Delay heatmap cells are a recorded comparison; manual classification of those cells is not a prerequisite for the reanalysis.

**Unit of decision.** Diagnose the location and cause of a clock failure within each fish. Use segment fits only to investigate or validate recovery of the whole recording. Bring a whole-fish disposition to the author; selecting intact trials from a failed recording is outside scope.

**Apparatus questions resolved, 4 December 2026.** The experimenter confirmed free-running hardware cadence and buffered host receipt. No optical reference is recoverable for these recordings. Validate relative capture timing and alignment to logged Arduino messages; carry the unknown physical offset into interpretation. See the [clock Methods](../docs/paper/methods/activity-and-bouts.md). Independent optical calibration is outside the recoverable scope of this checklist.

**Starting evidence, 4 December 2026.** The current producer already reconstructs relative native capture time. The [four-recording clock and stimulus study](<J:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/behavioral-reanalysis-config-20261204/20261204-stimulus-clocks-and-routines/study.html>) supplies the reference case. For fixed-3-s 20230419_10 US 79, reproduce the 113.25 ms host-receipt gap, the 481 ms logged pulse, 336 grid intervals (480 ms) between current mapped edges, and the 513.84 ms marker spacing under historical revision `47ea3ad`. The latter includes both receipt-based marker placement and a native step applied to resampled indices. None of the three intervals measures physical light duration.

Work in this order. Check off each item with the code revision, input hashes, evidence path, and outstanding exceptions.

The author recalls discarding the historical fish with sudden computer-clock corrections and places them outside the cohorts under review. The search for those fish is closed. Routine clock validation applies to the actual cohort recordings.

**Receipt-counter clarification and legacy replay, 4 December 2026.** The experimenter identified `FrameID` as a C# receipt counter. The [archived routine](../legacy/modules/my_functions.py#L515) counted upward crossings of multiples of 700 fitted frame intervals in cumulative host delay. The historical caller at `47ea3ad` skipped flagged recordings. Its proposed ID correction was commented out. Replaying that revision's helper on the four saved camera tables after its startup trim gave peak cumulative delays of 28.187 ms (20221115_07), 144.458 ms (20221115_09), 162.757 ms (20230419_10) and 341.283 ms (20250715_08), all below their approximately 996 ms thresholds. At 20230419_10 US 79, using the current cadence, the nearest runs of three receipt intervals within 0.005 ms of that cadence before and after the 113.25 ms gap began at host IDs 8965575 and 8967027. Their elapsed-minus-predicted residuals were −0.0763 and −0.0704 ms. This supports local queue recovery. It does not certify every exposure in the recording.

- [ ] For the [three buffer flags and four failed fits](../records/scientific-evidence/audits/2026-12-05-independent-clock-check.md), authenticate the remaining source triplets and trace candidate boundary changes to specific bouts and outcomes in the relevant assays. Review any proposed recovery with the author. The audit records local fit-span sensitivity, all 12 checkpoints for the four failed fits, the post-shift stimulus edges and the loss-during-buffering counterexample.

Baseline on 4 December at `744850c`: all 21 tests in the acquisition-timing, capture-clock and uniform-grid modules passed. The repository structure check reported zero issues. The real-recording and downstream acceptance items below are tracked separately.

- [ ] **Bind the clocks to their sources.** For each distinct acquisition, authenticate the camera, tracking and stimulus triplet, original and corrected log where applicable, and protocol assignment. Retain native frame IDs, elapsed and absolute host receipts, event row IDs, integer Beg/End and timestamp precision. Record the Arduino timer and host receipt semantics as experimenter evidence. Keep intended, logged, mapped and independently measured durations in separate fields.
- [ ] **Verify the native fit and its usable interval.** Independently replay the producer in `preprocessing/frame_clock.py` and `acquisition_timing.py`. Check startup trim, stable reference and end anchors, fitted interval, frame count, all 12 held-out residuals, epoch checks and trailing support. Plot receipt time against frame ID around a burst and a stable interval. Distinguish buffering with consecutive IDs, actual missing IDs, camera reset, persistent rate change and missing tracking. Report relative timing and event alignment separately. For failed fits or suspected changes of cadence, compare candidate segment fits against held-out evidence and seek author review before enabling any fallback.
- [ ] **Audit event-to-frame mapping at both edges.** On the same acquisition, map the original integer timestamps to supported native brackets and the single 700 Hz capture grid. Record first supported samples at or after each edge, residual time to each sample, and the reason for an unsupported edge. Exercise exact equality, between-sample edges, gaps, startup and end-of-recording boundaries. Check the half-open five-second response window on fractional capture time. Separate marker placement from clock relabelling when replaying the old code.
- [ ] **Test error detection as well as successful reconstruction.** Start with `tests/test_acquisition_timing.py`, `tests/test_capture_clock.py` and `tests/test_uniform_tracking_grid.py`. Use a known-time fixture with queued host receipts and drained bursts to check estimated spacing and event membership. Include skipped/duplicate IDs, drift, coarse or reversed epoch and a gap spanning an event. Verify either the correct supported result or the documented unavailable state. Optical alignment remains an uncertainty unless a same-clock photodiode, exposure trigger or synchronized light transition can bound it.
- [ ] **Trace every routine reader and repair verified divergences.** Follow intake → geometry → detector and SG speed → bouts → trial windows and assessment → Figure 1 D–H. Inspect uses of arrival `AbsoluteTime`, nominal FPS, rounded milliseconds, grid vs native IDs, and bout-start vs ongoing movement. Check plot guides, clipping masks and numeric windows against the same logged edge. Preserve historical replay. Bind any changed behavior to a generation identity and exercise fresh execution, restart and stale-output rejection.
- [ ] **Validate on recordings and account for failures.** Start with the four full-recording verification cases, then the ten-fish QC batch and the reviewed inventory. Compare old/current edge assignments on the same CS and US events by phase and assay, including unpaired controls; report median, tails and worst cases in ms. Reconcile camera coverage before interpreting bout or vigor differences. Inspect coarse-time Delay 20221122_03, the three flagged March cadence cases, shortened sessions, and conflicting log rows for control 20230425_02. Use unique acquisitions for clock counts and retain shared-control assay memberships. Carry each discrepancy to a documented repair, verified historical difference or unresolved evidence gap.
- [ ] **Close out Figure 1 and terminal QC.** Use the [5 December F: terminal audit and catalog](../records/scientific-evidence/audits/2026-12-05-f-drive-terminal-qc-verification.md) as historical verification evidence. Apply the current >475 ms terminal rule after configuration and roster review. Resolve the outstanding source and phase exceptions. Report timing eligibility, terminal viability and nominal pulse warnings separately. Use the [approved Train pulse tolerances](../docs/paper/decisions.md#stimulus-timing-gates--5-december-2026) and retain earlier bands only for historical comparisons. For any changed scientific producer, replay the frozen detector, verify full-recording and resume results, compare old/new traces and heatmap cells for the same examples, and check the E/H row links. Update Methods and the execution ledger with residual uncertainty and affected outputs before requesting approval for replacements.

Use the [3 December timebase decision](../docs/paper/decisions.md#2026-12-03--native-reconstructed-capture-time-for-new-behavioral-analyses) for the clock component of Gate P. Authenticate the expected camera logs and report relative cadence, support interval and alignment to logged stimuli separately for each recording. Preserve nominal trial boundaries for the clock comparison. A paired US logged slightly before the nominal response endpoint can leave post-US samples in that window.

Verify buffered arrivals, actual missing IDs, resets, drift, coarse epochs, pre-reference events, chunk continuity and an interrupted/resumed run. Trace the same native clock identity through the analysis and each figure input. Reconcile results against the fixed-row and reconstructed-window Figure 1G replays; the fixed-row comparison holds membership and detector sample widths fixed, and the production comparison uses the fitted cadence for time-to-sample conversion. The [clock audit and per-recording ledger](../records/scientific-evidence/audits/2026-12-03-native-capture-clock.md) record the completed timebase verification and the cases requiring new evidence. Later filter, detector, window and cohort decisions retain their existing owners.
