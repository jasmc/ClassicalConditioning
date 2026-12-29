# Tail Mechanistic Analyses



**Starts after:** Figure 4's conditioned-response (CR) analysis based on pooled
learners is completed and reviewed. Reuse its approved learner definition,
cohort, outcome identities, and timing conventions rather than choosing them
inside this exploratory work.

**Also depends on:** Approved preprocessing, shared bout segmentation, and the
selected activity metric/outcome contract.

**Sequence:** Figure 4 is completed first; these exploratory analyses follow,
independently of the first Figures 1–4 release. Record later work in a separately scoped analysis record.

## Purpose

Preserve the scientifically interesting mechanistic work from the former tail
dynamics plan without presenting it as unfinished core metric implementation.
Begin this follow-on analysis only after Figure 4 establishes the pooled-learner
CR result. Tail geometry, rhythmic power, and traveling-wave analyses can then
explore how movement mechanics relate to that result.
Current metric and bout behavior is documented in
[Activity Metrics, Smoothing, and Shared Bout Segmentation](../../docs/paper/methods/activity-and-bouts.md).
Earlier tail and metric-selection plans remain in Git history.

## Work package — Before/after tail-position maps

Ask whether bout-associated tail shapes occupy different positions after CS
onset than before it, and whether that shift differs between conditioned and
protocol-control fish in the same assay and phase. A pilot has two parts.

1. **Matched source check.** The optional March `run_trajectory` branch in
   [legacy script 2](../../legacy/scripts/2_ExampleFishPlotting.py) selects
   Delay fish `20221115_09`, displayed CS 59 after subtracting four
   (original legacy CS 63). Authenticate the historical pickle, then confirm
   the corresponding acquisition event from the log and corrected trial map
   before pairing frames. The original selects inclusive [−9, 0] and [0, 9] s,
   filters to bouts only when the `Bout` column exists, and directly uses
   scaled angles as segment headings (scale −1.2, segment length 0.05 in
   arbitrary units). Its interpolation allocates an unwritten zero block per
   frame, assumes ascending x, and repeats segment junctions. Its separate
   histograms derive edges and logarithmic count limits per window.
   Record the legacy versus current event/time offsets, zero-time assignments,
   native and grid support, bout-frame counts and arc-length distributions.
   Compare legacy reconstructed shapes, measured XY, and a diagnostic
   reconstruction that accumulates verified local bends from a known first
   heading using measured segment lengths, with fixed median segment lengths
   as a sensitivity. Confirm angle indices, signs and placeholder endpoints
   against XY before reconstructing. Use the same supported frames and
   coordinates in a controlled transform comparison as well as a literal
   legacy diagnostic, so timing and bout selection differences can be seen
   separately. Report any unavailable source or unverified event/frame match.
   [Historical route audit](<../../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/audits/2026-12-03-behavioral-code/bout-to-group.md>)
2. **Exploratory comparison.** Start with one assay and the reviewed Figure 4
   Test epoch on CS-only trials, where the geometry shift is interpretable
   without the paired US. Use reviewed cohort membership and record the
   learner representation, validation mode and scope from
   [Figure 4](../05_FIGURE_4_CR_PROFILES.md). Use its approved pooled-learner
   and control contrast if available for that epoch, alongside the full-cohort
   conditioned/control comparison to show the impact of learner selection.
   Treat same-data learner subgroup results as descriptive. Specify the
   condition, assay, epoch and trial set before inspecting maps. A matched
   pre-training CS-only comparison, where the protocol and support permit,
   checks for pre-existing condition differences. Keep paired training
   trials and actual-US-aligned responses separate from this comparison.

### Input and spatial representation

- Bind each recording to its stimulus, tracking, camera and reviewed
  preprocessing identities. For the capture-grid route read the authenticated
  `frame_preprocessed_grid700.parquet`, `movement_state_candidates-grid700.parquet`
  and `stimulus_events.parquet`, with the grid stimulus alignment, capture-clock
  evidence and current trial map. Match geometry and movement one-to-one
  within recording by grid `FrameID` and check time agreement. The grid ID is
  a lattice index. Use recorded source brackets and native capture-clock
  evidence to trace it to intake `tracking.parquet`; never join a raw camera
  frame ID directly to a grid index. Reject mixed generations. Retain the
  shared approved bout/validity masks and detector identity.
  [Capture-grid pipeline](../../docs/running-analysis/run-pipeline.md)
- Read the corrected frame table's ordered `x0/y0` through the final tracked
  point. The table already subtracts the tail base. Tracking XY is in image
  pixels and there is no independent body-axis measurement. For the proposed
  shape map, rotate each frame so the vector from the base to the next tracked
  landmark points along +x. Define and retain a consistent signed y
  convention with no per-frame reflection. This estimates shape relative to
  the proximal tail and removes motion of that reference direction. Check
  the result in base-centred camera axes and with a fixed recording-level
  proximal axis as orientation sensitivities. Mark a collapsed or unsupported
  reference segment as invalid.
- Divide XY by one recording-wide median complete tail arc length in pixels,
  using supported geometry and the existing candidate length calculation as
  the reference implementation. Hold the scale fixed across windows and
  trials. Record landmark topology and reject incomplete or degenerate
  polylines from the first-pass map. If incomplete tails are common, quantify
  the loss and use a prespecified common landmark subset sensitivity rather
  than interpolating across missing landmarks.
- Resample each valid polyline at 100 equal fractional arc-length midpoint
  locations using linear interpolation of both coordinates along cumulative
  length. Give each location equal weight within a frame. Prototype common
  square bins of width 0.05 tail lengths over [−1.5, 1.5] on each axis and an
  explicit overflow count. Review range, resolution and overflow without
  reference to condition effects, then lock them before comparison. Use the
  same axes, edges and color scale for before/after probability maps, and a
  common zero-centred scale for signed differences.

### Timing, estimand and eligibility

- Align measures to the recorded CS onset in capture-clock time, with the
  verified expected US delay for the assay derived from its paired-training
  protocol. For the exploratory comparison use equal half-open windows
  [−T, 0) and [0, T), where T is the shortest of the approved baseline and
  anticipatory response durations and the verified expected US delay. Lock T
  per assay/epoch; onset samples enter only the response. Confirm support at
  onset and both window edges. Exclude trials with a logged US or a
  non-index stimulus overlapping either comparison window and report their counts
  by condition. Use actual stimulus timestamps for this check, especially
  where control CSs were randomized. Verify eligibility and bounds from the
  same protocol generation for each fish. Document the distinct legacy
  windows separately.
- For each trial/window, estimate the distribution of a uniformly sampled
  position along a tail polyline at a supported instant within a detected
  bout. Use equal sample-time weight on the capture grid and never assign
  time across unsupported gaps. Normalize by supported bout sampling time
  and the within-frame spatial sample count (including overflow), so each
  eligible distribution has total mass one. Weight native diagnostic samples
  by supported interval duration clipped to the window. Count both parts of
  an onset-straddling bout only in their respective windows. Report a
  sensitivity excluding straddling bouts and a separate equal-bout summary
  to assess the influence of long bouts.
- Require paired availability, with prespecified technical coverage and
  measurable bout-geometry support on each side. For the pilot, propose ≥90%
  valid geometry and detector time in each window and ≥40 ms of valid
  bout-geometry time per side. Inspect coverage and score sensitivity to these
  proposed thresholds before adopting them, without tuning on the contrast.
  Keep technical unavailability, valid windows with no detected bout,
  insufficient bout geometry and supported occupancy distinct. A silent
  window has no conditional map. Tabulate eligible/expected trials, valid
  duration, bout duration, bout and frame counts, valid geometry retained
  and overflow for each window. Report paired attrition by fish, condition
  and phase, alongside observed bout availability and fraction moving so a
  change in which bouts qualify can be recognized.
- Calculate the after-minus-before probability map within matched trial,
  average paired trials within each fish with equal weights, then average
  fish within condition with equal weights. Report contributing fish and
  trials. The contrast is conditioned minus control of these fish-level
  changes within assay and epoch. Use the same eligible pairs for the group
  before, after and difference displays. Summarize lateral spread with the
  change in expected absolute lateral position, computed on the normalized
  polyline samples before binning and contrasted with the same aggregation.
  Use whole-fish uncertainty for that exploratory scalar, respecting
  day/tank or assignment clustering if identified by Plan 06. Inspect
  leave-one-fish/day sensitivity. Treat the maps as descriptive and avoid
  pixelwise significance claims. Interpretation is conditional on measured
  swimming bouts and paired eligibility.

### Acceptance checks and saved evidence

- Synthetic straight, bent, translated, rotated, mirrored and rescaled
  polylines exercise topology, sign, coordinate normalization and declared
  invariances. Include vertical/folded tails and known curvature to catch
  x-sorted interpolation, repeated junction samples and spurious origin
  mass. Identical windows give zero change and each supported map sums to
  one, including overflow.
- Test boundary samples, off-grid onset, straddling bouts, tracking gaps,
  incomplete geometry, no-bout windows, stimulus overlap, mismatched source
  IDs and unequal trial/fish counts. Verify exact recorded support,
  mass conservation and equal trial/fish weighting with known-answer
  synthetic data. A null paired/control simulation should show no
  systematic shift. Check the inference design with Plan 06 before any
  stronger claim.
- Retain the provenance manifest, window eligibility/count table,
  trial/fish occupancy and scalar tables, and matched example overlays for
  independent reproduction. Inspect native XY versus grid XY, relative-axis
  and normalization sensitivities, bin/arc-sample resolution, and whether
  missingness or large changes in bout availability limit interpretation.

## Questions

- Does conditioning change the geometry of tail movement, not only its total
  amount or occurrence?
- Do tail-shape modes or their temporal transitions differ across conditions or
  learner representations?
- Does rhythmic movement power change in biologically meaningful windows?
- Is traveling-wave direction or energy altered by acquisition, extinction, or
  trace interval?

## Work package A — PCA or eigen-tail dynamics

Construct an approved body-centred, time-aware tail representation and assess:

- variance explained and loading stability;
- sensitivity to segment count, missing tracking points, and scaling;
- fish-level rather than pooled-frame weighting;
- score trajectories aligned to CS and expected/actual US events;
- phase/block and learner-representation summaries; and
- reproducibility across fish and acquisition days.

PCA is a descriptive coordinate system, not evidence that biological learner
classes exist.

## Work package B — Windowed rhythmic movement power

Define the input signal, time-frequency method, frequency range, window length,
normalization, and missing-data behavior before comparing conditions. Store
power summaries at fish/trial/window level and avoid treating overlapping time
windows as independent animals.

## Work package C — Traveling-wave energy

Estimate propagation across tail position and time only after spatial identity
and timebase are validated. Candidate outputs include direction-resolved energy,
phase gradient, propagation speed, and event-aligned summaries. Compare against
synthetic standing waves, traveling waves, noise, missing segments, and reversed
tail order.

## Validation

- known-answer synthetic shapes and waves;
- invariance to translation and approved scaling;
- sensitivity to sampling rate and smoothing;
- fish-level stability and uncertainty;
- null-condition behavior;
- bounded preprocessing sensitivity; and
- explicit distinction between exploratory and confirmatory use.

## Exit gate

A mechanistic method becomes active only when its biological question, input
representation, expected invariants, validation set, aggregation order,
uncertainty, and manuscript role are approved. Until then these analyses must
not influence selection of the primary activity metric or learner threshold.


This follow-on work does not block [the first release](../08_FIRST_RELEASE_FIGURES_1_TO_4.md).
