# Activity Metrics, Smoothing, and Shared Bout Segmentation

**Scope:** Technical reference for supported commands and implementation/comparison routes. Some recipes below are historical or exploratory. Accepted paper methods are defined by [Current figures](../figures/README.md) and the exact frozen selections; this manual does not supersede them.

## Purpose

This document records the current behavior-analysis contract extracted from the
archived tail and metric-selection plans. It describes what exists and which
scientific choices remain open; it is not a substitute for the decision
register or an implementation plan.

## Frame clock for new analyses

Each retained observation has its native camera frame ID. Fit the camera cadence on stable runs of logged elapsed arrival time after the startup interval. For frame ID `i`, capture time relative to the reference frame is `(i − reference_id) × interval_ms`. This yields a fractional time in milliseconds. Use differences on this clock for angular speed, bout and exposure duration. An intake timestamp is still the measured time the host received a frame. A pause followed by rapid arrivals with consecutive IDs is evidence of buffering.

For an event window, subtract the camera reference epoch from the logged stimulus epoch before comparing the boundary with native capture offsets. Record pre-reference and out-of-support events explicitly. Camera cadence and alignment to the logged stimulus clock have separate checks. The latency from physical exposure to the reference arrival, and from a logged stimulus command to physical light or shock, can remain unknown. Analyses requiring that physical latency need independent synchronization evidence.

The [3 December decision](../decisions.md#2026-12-03--native-reconstructed-capture-time-for-new-behavioral-analyses) applies to new analyses. Stage markers bind source, fitted clock and output generation. The [pipeline guide](../../running-analysis/run-pipeline.md) gives the supported commands. Historical panels retain their recorded clock and estimator.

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

The current code contains a smoothing path, but the paper-authoritative method
still needs an approved contract. Gate T1 must record:

- which signal is smoothed: detector source, metric values, or both;
- filter family and exact parameters;
- whether smoothing is causal or centered;
- edge and missing-data handling;
- time units rather than frame-count assumptions;
- the expected effect on onset, duration, and peak measurements; and
- a bounded sensitivity comparison against plausible neighboring settings.

Until that decision, smoothing is implemented engineering behavior, not a
frozen scientific method.

## Implemented and documented behavior

- The three-metric fixture pipeline exists for the two local real recordings.
- New behavioral analyses reach the shared candidate-metric kernel through native capture-time preprocessing.
- Shared bout segmentation is implemented and is the decided architecture.
- Temporal and trial outcomes can be generated for all three candidates.
- Synthetic and local-fixture tests establish important plumbing and selected
  invariants.

## Still open before paper use

- preprocessing policy for interpolation, gaps, filtering, and corrected
  scaling (Gate P);
- the approved detector source, smoothing, thresholds, duration, and merging
  rules (Gate T1);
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
| `legacy_distal_angular_speed` | Absolute speed of the sum of local tail angles; selected for the paper as tail bend angular speed. Opposing segment changes can cancel. |

Earlier experimental alternatives are no longer part of the active package or
artifact metadata. Rebuild existing candidate artifacts with `overwrite`
enabled when deliberately applying this narrowed metric set.

For the moving-only vigor outcome, baseline and CS/trace response intensity are
averaged only over frames inside shared detected bouts. A window with no bout is
`NaN`, not zero. Population inference uses the zero-offset contrast
`log(baseline) - log(response)` (the negative of the model's
`log_response - log_baseline` adjustment); non-positive or no-bout pairs cannot
be logged and are excluded with coverage remaining explicit.

## Current shared-detector reference

One detector runs per recording because bout segmentation is a property of the
animal's behaviour, not a property of a metric. It reproduces the historical
four-step rule from `legacy/modules/my_functions.py`:

1. Build an envelope: centred rolling **max minus rolling min** of smoothed
   distal cumulative-angle speed, with 28.6 ms and 571.4 ms windows.
   Each input derivative must span adjacent frames and have at least 80% angular tail coverage.
   The median and both envelope windows require full support. A window touching an
   unsupported speed has unknown movement status and contributes no valid exposure.
2. Threshold the envelope at **4 deg/ms**.
3. Merge bouts separated by a valid silent gap of **at most 10/700 s** (about 14.286 ms), then drop bouts shorter than
   **57.1 ms**.
4. Drop bouts whose peak instantaneous angular speed never reaches
   **1 deg/ms**.

The original constants were frame counts at interpolated 700 FPS (20, 400, 10,
40 frames). The active route applies them as milliseconds of *measured* time
and converts them to rad/ms; windows never span a tracking discontinuity.
