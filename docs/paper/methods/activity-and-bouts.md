# Activity Metrics, Smoothing, and Shared Bout Segmentation

**Scope:** Technical reference for supported commands and implementation/comparison routes. Some recipes below are historical or exploratory. Accepted paper methods are defined by [Current figures](../figures/README.md) and the exact frozen selections; this manual does not supersede them.

## Purpose

This document records the current behavior-analysis contract extracted from the
archived tail and metric-selection plans. It describes what exists and which
scientific choices remain open; it is not a substitute for the decision
register or an implementation plan.

## Standard recording bout detector

Run the [guided detector replay](../../../scripts/workflows/metrics/replay_guided_detector_review.py)
from `Analysis` with the guided detector study directory as its argument. It
opens the frozen snapshot for the selected replay. Use `--exploratory audit-check`
or `--exploratory audit-scores` to check the earlier audit in temporary storage
with the same frozen inputs. The launcher checks the inventory and replay
manifest. If a local detector array is missing, it uses the matching frozen
array only in the temporary replay directory. A changed local array stops
the replay. Historical scripts run directly still require their relative files.

The [frozen shared detector](../../../records/frozen-analyses/shared/bout-detector-20261204/manifest.json) defines the bout membership for new analyses using this selection. On the full 700 Hz grid, split the supported spatial distal angle at missing nodes. Apply a third-order Butterworth forward and backward in degrees on each finite span, with odd reflection of 12 nodes and an effective two-pass half-power frequency of 40 Hz. Calculate absolute adjacent differences of the filtered angle in degrees per ms. Use the centered maximum over nodes i−10 through i+9, requiring full support. The first and last eligible nodes of each span are inactive. Threshold at ≥2°/ms, join crossings when next first index minus previous last index is strictly below 20, and retain intervals with last minus first ≥40 and internal peak speed ≥1°/ms. The retained interval itself supplies the edges. Quiet and unsupported samples are distinguished by a separate validity mask.

| Parameter | Standard recording value |
|---|---|
| Input and coverage | Recording-wide 700 Hz capture grid (1.428571 ms per node). Use consecutive grid IDs, valid corrected frames and derivatives, and finite local angles. Upstream tracking requires ≥80% valid landmarks, ≥80% length-weighted heading coverage on a native edge, and a positive derivative interval ≤10 ms. Missing native support splits the run. |
| Spatial reduction | Sum the 16 logged local angles cumulatively to headings H0…H15. Use (H15 + mean(H13, H14, H15))/2, in radians. |
| Frequency and padding | Third-order digital low-pass in second-order sections, forward and reverse, odd reflection of 12 nodes at both ends. Effective two-pass half-power point 40 Hz, single-pass corner 46.1615474512 Hz. The frozen filter requires at least 14 nodes. Production skips spans shorter than 20 nodes because they cannot supply a complete envelope. |
| Speed and envelope | Convert the spatial angle to degrees before filtering. Cast the filtered angle to float32, take the absolute adjacent difference times 0.7, and initialize the first speed in each run to zero. Full centered 20-node maximum (i−10…i+9); no minimum subtraction or median stage. |
| Threshold and merging | Envelope ≥2°/ms. First and last eligible nodes of each envelope span are inactive. Merge when next first index minus previous last index is <20 (at most 18 intervening quiet nodes). Missing support always separates runs. |
| Duration and peak | After merging, last index minus first index ≥40 (≥41 nodes; ≥57.143 ms first-to-last). At least one internal filtered-angle step must reach 1°/ms. Final boundaries are the first and last accepted nodes. |

## Locked within-bout angular vigor

On the supported 700 Hz grid, form cumulative signed headings from the 16 logged local tail angles in radians. Denote the last three cumulative headings by H13, H14 and H15 (zero-based). The legacy spatial distal estimate is the mean of H15 and (H13 + H14 + H15)/3, retaining the logged terminal column. This reproduces the sequential endpoint update in the legacy width-three spatial filter.

Smooth this angle through time with the centered seven-node cubic Savitzky–Golay smoothing weights `[-2, 3, 6, 7, 6, 3, -2] / 21`. Angular speed at node i is the absolute wrapped difference between the smoothed angles at i and i−1 divided by 1000/700 ms, in rad/ms. The two fits together require valid, consecutive samples i−4 through i+3 inside the same bout. An incomplete footprint gives an undefined speed. For matched comparisons with full legacy, omit the first six and last four nodes of each supported run for all methods. Non-bout speed is a diagnostic of apparent movement.

Megabouts provides precedent for smoothing segment-angle traces through time with SG. Its implementation fits each segment with a quadratic, then constructs vigor from multiple segments. The distal endpoint, seven-sample cubic smoother and subsequent first difference here are the author's pilot-based choice. [Megabouts implementation](https://megabouts.ai/_modules/megabouts/preprocessing/tail_preprocessing.html) · [Author decision](../decisions.md#within-bout-angular-vigor-on-the-700-hz-grid--4-december-2026)

## Frame clock for new analyses

The experimenter confirmed that C# incremented `FrameID` when the computer received a frame. Consecutive IDs establish host receipt order. An exposure lost upstream of that counter leaves no hole in the sequence. Each logged elapsed timestamp records receipt. Fit the native cadence on stable runs after startup. For received frame `i`, the current model estimates capture time relative to its reference as `(i − reference_id) × interval_ms`. This assumes the retained sequence spans the exposures at that cadence. A pause followed by rapid arrivals supports buffering. Comparing the receipt delay before the pause and after the queue drains can reveal a persistent discrepancy. The logs alone do not identify an exact number of missing exposures. For new analysis, fit this clock first, then interpolate supported tracking geometry to a recording-wide grid at 1000/700 ms intervals. Grid times are relative to the fitted reference. Derive angular speed and bouts on this grid. Preserve source support across gaps and the original logged events.

The experimenter confirmed on 4 December 2026 that the camera ran freely at a nominal 700 frames/s on its hardware clock and that the acquisition queue held 700 frames. The queue depth comes from the experimenter's recollection and agrees with the parameter in legacy preprocessing. Estimate the actual cadence for each recording. A crossing of the legacy queue threshold flags a recording for timing review. The experimenter recalled no confirmed case of dropped exposures. A few historical fish with sudden computer-clock corrections had already been discarded and are outside the cohorts under review, according to the experimenter.

The Arduino timed the stimuli and the C# application timestamped receipt of the Arduino messages. These recordings have no photodiode trace or identifiable light transition in the camera frames that could calibrate physical light onset. Report behavioral timing relative to the logged stimulus edges. The combined camera and stimulus alignment offset remains unmeasured.

For an event window, subtract the camera reference epoch from the logged stimulus epoch before comparing the boundary with capture-relative grid times. Record pre-reference and out-of-support events explicitly. Camera cadence and alignment to the logged stimulus clock have separate checks. For the arithmetic CR/baseline vigor ratio, the [100 ms margin and zero-margin sensitivity analysis](../decisions.md#crbaseline-timing-margin--4-december-2026) assess sensitivity to samples near the event boundaries. They provide no measured upper bound on the physical timing error.

The grid has one phase per recording and starts from the fitted reference
epoch. Interpolate XY coordinates and local bend angles piecewise linearly
within supported consecutive observations. Handle angular wrapping before
interpolating. Retain the bracketing native frame IDs and the right-frame
weight. A grid point is an estimate along one fish's trajectory. Figure
pooling subsequently operates on elapsed-time bins across contributing fish.
Zúñiga Mouret et al. describe a 500-to-700 fps conversion for compatibility
with a bout classifier. Their Methods leave the temporal kernel unspecified.
The first-order spline has a separate precedent in this project's numbered
workflow. [Published Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10973200/)
· [Legacy interpolation](../../../legacy/helpers/analysis_utils.py)

The [4 December grid decision](../decisions.md#2026-12-04--common-700-hz-grid-for-new-behavioral-processing) uses the capture clock selected on 3 December. Stage markers bind source, fitted clock and output generation. The [pipeline guide](../../running-analysis/run-pipeline.md) gives the supported commands. Historical panels retain their recorded clock and estimator.

See the [recording suitability and Figure 1G validation](../../../records/scientific-evidence/audits/2026-12-03-native-capture-clock.md) for the numerical gates, boundary checks and regeneration scope.

## Frozen paper metric

As of 2026-10-06 the author selected **tail bend angular speed**
(`legacy_distal_angular_speed`, rad/ms) for all paper activity analyses.
See [the decision and retained evidence](../../../records/scientific-evidence/decisions/metric-selection-2026-10-06.md).
The following three metrics remain available for review and sensitivity work.

## Available metrics

The candidate pipeline carries exactly three activity metrics:

1. **Tail-length-weighted angular L1** — absolute frame-to-frame change in XY-derived segment headings per millisecond,
   weighted by represented tail length. A zero-length segment has undefined heading.
2. **Tail-length-normalized whole-tail XY mean speed** — measured tracking-point
   displacement normalized by represented tail length and elapsed capture time for new analyses.
3. **Legacy-derived distal cumulative-angle speed** — the historical distal
   cumulative-angle formula evaluated on elapsed capture time for new analyses.

The legacy-derived metric is now the selected paper metric.
The manuscript's unweighted segment-speed sum and the retired RMS/curvature
candidates are not active selection candidates.

## Shared bout segmentation

Bout segmentation is shared by all three metrics. Metrics are compared on the
same behavioral episodes; no metric-specific detector may redefine which
samples count as movement.

The detector therefore has its own identity and configuration, separate from
the metric used to quantify an accepted bout. Its provenance must include:

- detector input signal;
- smoothing method and parameters;
- onset and offset thresholds;
- minimum duration and gap-merging rules;
- invalid-sample and recording-gap behavior;
- detector implementation and parameter-set versions.

## Smoothing

Smoothing is not inherently a defect. The problem is that it changes peak
amplitude, bout onset/offset, short-bout detectability, and apparent temporal
precision. If smoothing is selected after inspecting which setting produces the
most favorable biological result, it also becomes an undisclosed analysis
choice.

The frozen detector and vigor records specify the following smoothing choices:

- which signal is smoothed: detector source, metric values, or both;
- filter family and exact parameters;
- whether smoothing is causal or centered;
- edge and missing-data handling;
- time units rather than frame-count assumptions;
- the expected effect on onset, duration, and peak measurements; and
- a bounded sensitivity comparison against plausible neighboring settings.

The [freeze-time audit](../../../records/scientific-evidence/audits/2026-12-04-butterworth-bout-pipeline.md) records the previous production differences. The [integration record](../../../records/scientific-evidence/audits/2026-12-04-butterworth-bout-production.md) documents the deployed calculation and numerical checks.

## Implemented and documented behavior

- The three-metric fixture pipeline exists for the two local real recordings.
- New behavioral analyses reach the shared candidate-metric kernel through 700 Hz preprocessing on reconstructed capture time.
- Shared bout segmentation is implemented and is the decided architecture.
- Temporal and trial outcomes can be generated for all three candidates.
- Synthetic and local-fixture tests establish important plumbing and selected
  invariants.

## Still open before paper use

- preprocessing policy for interpolation, gaps, filtering, and corrected
  scaling (Gate P);
- paper-scale recording verification of the standard detector and SG vigor;
- remaining known-answer and legacy-regression coverage;
- approved cohort and outcome contracts for the selected metric;
- robustness to the bounded preprocessing/detector choices; and
- confirmation or explicitly labeled exploratory status.

Manual/video bout validation remains outside the active requirement by user
decision. It is not listed as a completion blocker.

## Outcome separation

For every approved temporal window, preserve distinct outcomes:

- total or zero-inclusive activity;
- movement probability or fraction of valid time moving;
- bout count/rate with observation time as exposure; and
- activity intensity conditional on movement.

This avoids treating immobility as missing behavior or confusing the
probability of moving with how intensely a fish moves once a bout occurs.

## Authority and history

The scientific decisions are in
[docs/scientific-decisions.md](../decisions.md). Earlier metric and tail plans
remain in Git history. Future mechanistic extensions are separated into
[Tail Mechanistic Analyses](../../../Plans/backlog/10_TAIL_MECHANISTIC_ANALYSES.md).

## Current recipe reference

The active candidate recipe writes three frame-level metrics:

| Metric | Calculation and role |
| --- | --- |
| `tail_length_weighted_angular_l1` | Tail-length-weighted mean absolute XY-derived segment heading change per millisecond; reduces dependence on tracking-point spacing. |
| `whole_tail_xy_mean_speed_normalized` | Tail-length-weighted mean XY point speed divided by the recording-wide median tail arc length; units are tail lengths/ms rather than pixels/ms. |
| `legacy_distal_angular_speed` | Within-bout SG angular speed of the spatial distal angle on supported eight-node footprints (rad/ms). The metric name is retained for existing consumers. |

On a standard recording run, the runner verifies the metric and movement generations and rebuilds stale outputs together with their dependents.

For the moving-only vigor outcome, baseline and CS/trace response intensity are
averaged only over frames inside shared detected bouts. A window with no bout is
`NaN`, not zero. Population inference uses the zero-offset contrast
`log(baseline) - log(response)` (the negative of the model's
`log_response - log_baseline` adjustment); non-positive or no-bout pairs cannot
be logged and are excluded with coverage remaining explicit.

## Earlier raw-boundary detector reference

The preceding recording generation used the following rule. For new recordings see [Standard recording bout detector](#standard-recording-bout-detector).

The detector takes a centered 10-sample mean of the summed tail angle and computes absolute wrapped angular change per millisecond of reconstructed capture time. Adjacent frames and at least 80% angular coverage are required for an input derivative. A centered 10 ms median and centered rolling maximum minus minimum (28.571 and 571.429 ms windows) require full support. The detector confirms movement at an envelope threshold of 4°/ms, bridges supported silent gaps of at most 10/700 s, requires at least 40/700 s duration and a peak input speed of at least 1°/ms.

The first and last moving frames come from the summed tail angles before detector smoothing, on the grid used by that run. Within ±5 s of confirmation onset, the detector estimates resting angle and noise from more than 500 supported, unconfirmed samples with envelope below 1°/ms. It uses their median angle and 1.4826 times their median absolute deviation. Four consecutive supported angles on the same side of rest, each more than three noise scales from rest, establish a bend. Bends separated by less than 20 ms of continuously supported samples belong to one excursion. A raw excursion must overlap a confirmation and have observable boundaries. Overlapping supported estimates contribute their union once. Disjoint confirmed excursions have separate IDs.

A missing quiet reference, zero or undefined noise, missing raw match, or censored boundary leaves the affected interval unknown unless another supported estimate establishes movement there. The movement artifact exposes a single valid mask, moving mask and bout ID. The detector summary reports aggregate reasons for unavailable decisions. Vigor is measured on the corresponding pre-detector-smoothing metric samples within the resulting boundaries.

See the [six-recording replay and standard Delay run](../../../records/scientific-evidence/audits/2026-12-03-native-raw-bouts.md) for the detector verification.

### Shared detector and timing comparisons · 22 December 2026

These entries identify comparisons in the saved material. Execution status for this comparison index is **unverified**. The linked records retain their own execution evidence. The review does not change any selection.

- **4 December event rules.** The guided detector review compares filtering and minimum envelope support around tracking interruptions. The case audit separates changes in event membership from changes in the angle trace. Candidate settings in that audit do not supersede the production record. [Rule review](<../../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-guided-detector-review/butterworth-event-rule-audit/rule-review.md>) [Case review](<../../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-guided-detector-review/butterworth-event-rule-audit/case-review.md>)
- **4 December stimulus clocks.** The clock review asks which logged times should align behavior to cue and shock. Interval checks address timing support and cannot by themselves determine a behavioral response. [Clock review](<../../../../Paper Figures/Workspace/Shared Studies/studies/behavioral-reanalysis-config-20261204/20261204-stimulus-clocks-and-routines/study.md>) [Intervals](<../../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-stimulus-log-intervals/study.md>)
- **4 December timing margins.** The margin review examines how trimming cue and shock boundaries changes eligible observation time. The three-assay 100 ms comparison checks sensitivity to that choice. A margin that removes an observation changes the denominator. [Margins](<../../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-stimulus-timing-margins/study.md>) [Three assays](<../../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-stimulus-timing-margins/100ms-three-assays/study.md>)
