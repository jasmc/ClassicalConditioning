---
title: "Scientific audit step 2 · Tail angle and vigor"
lang: en-GB
---

The current frame calculation reproduces the selected tail bend angular speed exactly on the Figure 1G Delay fish. Legacy filtering substantially reduces this speed even when exposure times, frames and bouts are held fixed. The logged angle sum tracks the last segment’s heading in the audited bouts, so sensitivity to the last point follows from the quantity being measured. A blinded reviewer found two reproducible edge cases in the shared detector and angular L1 alternative.

Start with [the matched Delay replay](#delay), then read [the geometry](#geometry) and [the individual bouts](#cases). The [dispositions](#dispositions) state what follows for the paper and code.

## What the two routes compute {#routes}

The 6 October metric decision selects tail bend angular speed in radians per millisecond. Its frame value is the absolute wrapped change in the sum of all logged angles divided by the elapsed capture interval. The 9 October bout-only decision governs downstream analytical vigor. The unit of observation in this audit is a frame pair ending on the later frame. Figure 1G shows repeated CS trials of one fish.

| Operation | Numbered legacy execution | Capture-clock production at `705f53a` |
|---|---|---|
| Input and time | Script 1 reads tracking, camera and protocol with `legacy/helpers/data_io.py`. It converts logged radians to degrees, joins tracking to camera by FrameID, drops startup for cadence/support, estimates the acquisition clock and linearly interpolates local angles on 700 Hz. | Intake authenticates and converts the three logs to typed artifacts. Corrected preprocessing uses the reconstructed capture offsets and observed IDs, retains the logged radian angles, subtracts point 0 from coordinates and applies no body rotation or interpolation. |
| Angle and filtering | Script 1 cumulatively sums across points, then `analysis_utils.filter_data` applies a width-3 spatial filter with updated endpoints and a centred 10-row mean. Selected point 15 becomes `(C13 + C14 + 4 C15)/6` before the time mean, where `Ck` is the cumulative value at point k. With zero terminal placeholder this is `C15 − angle14/6`. Filtered angles are cast to float32 before differentiation. | The kernel sums all 16 logged columns as floats. The production writer rejects a nonzero terminal placeholder above \(10^{-12}\) and checks whole-recording mean circular error and support for the 14 internal bends against XY. The frame speed uses the unsmoothed sum. |
| Speed | Absolute forward-in-row difference assigned to the later row, multiplied by 0.7 in deg/ms. First retained filter row is initially assigned zero before the envelope support trim. The difference is linear across an angular branch cut. | `abs(atan2(sin(Δsum), cos(Δsum))) / Δt`, in rad/ms. A difference needs both endpoints, consecutive IDs, valid timestamps and finite angles, ≥80% finite XY points on each endpoint, and an interval in (0,10] ms. Chunk carry preserves eligible boundary derivatives. |
| Bout detector | Centred max20 − min400 of speed, complete windows, then drop missing rows. Threshold ≥4 deg/ms, first and last eligible indices forced silent. Merge when next start minus inclusive prior end is <10 rows, allowing up to 8 intervening inactive rows. Retain inclusive runs of ≥41 rows. The ≥1 deg/ms peak uses differences internal to the run, excluding the derivative into the first active row. End flag is the first silent row. | The detector alone smooths the selected speed with a 10 ms centred median, then computes 28.57/571.43 ms max/min envelope with full odd windows (7/21/401 samples for Delay). Uses the same 4 and 1 deg/ms thresholds converted to radians. It includes the first active row in the raw speed peak. It joins only valid inactive gaps ≤14.286 ms (up to 10 Delay frames), retains summed derivative durations ≥57.143 ms (41 Delay rows) and breaks at unsupported rows. Both ends are trimmed by the full windows. Finite angular coverage ≥80% is currently gated after the envelope. |
| Conditioning and normalization | Script 1 saves raw and per-trial Q10/Q90 scaled vigor using retained samples with trial time <−15 s, without an explicit bout filter at this step. Matching trial numbers can pool alignments. Script 2 has distinct trace, bout-mean and heatmap paths. Script 3 groups saved columns, and script 4 has bout-mask, clipping, mean/median and quantile procedures. The older `my_functions.clean_data` can set non-bout vigor to zero. The preserved script 1 save has its own `Bout` mask. | Capture trial aggregation takes arithmetic means only on valid moving rows with finite metric values, allowing within-bout zero. An empty vigor window is undefined. Physical coverage and movement probability use their own denominators. Figure 1 log bins use only positive valid detected-bout frame speeds, then one vote per finite baseline bin. |

Both use a frame-1-to-frame-2 derivative before treating its value as a frame-2 observation. New analyses use logged-event windows with inclusive starts and exclusive stops. Delay CS outcomes use [−15, 0) s and [0, 9) s. Counting starts differs from counting all bouts overlapping those windows. The numbered script aligns and crops at its first resampled frame after each event and may interpolate across gaps in the inner-joined data. Capture geometry and clock eligibility are distinct from later bout eligibility and from primary fish inclusion.

The active chain runs `cli.py → pipeline.run_pipeline → intake → build_corrected_preprocessing → build_candidate_activity_metrics_from_corrected → calculate_candidate_metrics → build_candidate_movement_state`, then trial and panel consumers. The detailed `legacy/modules/my_functions.py` is the historical comparison source. Script 1 imports `legacy/helpers/analysis_utils.py`, which retains the relevant filtering arithmetic and has its own repaired timing path. The current intake-only benchmark is a comparison route.

## Figure 1G Delay replay {#delay}

All three identities refer to fish **20221115_07**.

1. **Saved Figure 1G.** The October freeze calls Delay source F. The current presentation displays that fish as G. Replayed its archived producer from authenticated camera, protocol, corrected frames and angular coverage. All **3,507** defined 1-s cells and their eligible counts agree with the frozen dependency. The largest centred-log difference is 2.22 × 10⁻¹⁶. Reapplying the newer baseline MAD normalization matches all 3,507 defined cells of the active artwork input within 4.27 × 10⁻¹⁴ robust-z units.
2. **Executed numbered legacy output on its own 700 Hz grid.** Re-read the saved December script 1 gzip pickle using its own CS-relative frame labels and `Bout` flags. Reproduced **831** starts across the 94 [0,9) s response windows and a median trial response-minus-baseline log difference of **−0.0790**. Its own-grid heatmap has **3,031** defined robust-z cells across trials 5–94 and [−20,20) s (**2,399** on the saved [−15,16) s crop). These numbers combine upstream timing, detector and metric differences.
3. **Fixed-clock comparison.** 8,330,132 matched rows at **1.423342629 ms**. There are 8,330,131 derivative-valid rows, 8,329,725 detector-valid rows, 3,429,694 moving rows and **3,424,126** positive moving rows common to all formulas. Recomputed current speeds match saved production exactly. The 90 × 40 panel-grid replay matches the earlier native study exactly, including missing cells and frame counts.

| Formula on identical capture frames and saved bout mask | Median speed (rad/ms) | Median absolute frame difference (rad/ms) | Median absolute centred-log bin difference | Median absolute robust-z bin difference |
|---|---:|---:|---:|---:|
| Current | 0.08173 | 0 | 0 | 0 |
| Ordinary difference of the raw sum | 0.08173 | 0 | 0 | 0 |
| Legacy spatial filter and linear difference | 0.07482 | 0.00903 | 0.02735 | 0.2220 |
| Legacy spatial and temporal filters and linear difference | 0.03102 | 0.04581 | 0.21575 | 0.4877 |

Five eligible Delay steps exceed π before wrapping, all in moving frames. The largest speed difference from omitting wrap is **1.32648 rad/ms**. The typical log bin is insensitive to those five steps. The combined legacy filters lower the median speed by **62.0%**. The 95th-percentile absolute centred-log bin difference is **1.932**. A 10-row filter on this native grid spans about 14.23 ms and uses native samples. The controlled comparison uses the native clock and holds the detector output fixed.

![Current and legacy-filter formula on identical capture frames and saved bout mask. Dark cells are undefined. Violet lines mark expected paired US. The diagnostic display shows baseline-centred log speed on a shared ±0.5 colour scale.](delay-fixed-mask.png)

The frozen recipe takes each bin’s median of natural-log speed, then subtracts the median of the finite [−15,0) s bin medians. Active artwork additionally divides by baseline MAD / 0.6744897501960817 and uses ±2 for colour. Constant unit conversion adds a constant to the logs and cancels in baseline centring. An invalid or empty bin is undefined. Finite zeros are valid for conditional arithmetic means, while logs require positive speed.

## What the sum measures {#geometry}

Number points 0–15 from tail base to tip. Let \(h_j\) be the heading from point \(j\) to \(j+1\), obtained with `atan2(y[j+1] − y[j], x[j+1] − x[j])` on native image pixels. Positive \(y\) is the logged image direction. With image y increasing down, positive angles turn clockwise in the image. Flipping y changes the signed convention and preserves correctly computed absolute speed.

For nonzero segments the internal logged angles obey \(a_j = wrap(h_j-h_{j-1})\) for \(j=1,...,14\). If the leading term is \(a_0=wrap(h_0-r)\) and \(a_{15}=0\), the wrapped cumulative angle is \(wrap(h_{14}-r)\). Its wrapped time difference equals \(wrap(Δh_{14}-Δr)\). With fixed \(r\) this equals the distal heading change modulo 360°. Internal bends alone give \(wrap(Δh_{14}-Δh_0)\). Continuous unwrapped equality needs a consistent angle branch. Principal wrapping aliases any real change beyond 180° per sample. The inferred reference is a property of the logged values, and its hardware or anatomical origin is unverified.

Hand checks at a 1 ms interval:

| Geometry | Selected speed | What another definition sees |
|---|---:|---|
| Headings (0°,20°,20°) → (0°,40°,20°) with fixed reference | 0 | Internal bends change +20° and −20°. Length-equal absolute segment heading speed averages 20/3°/ms. |
| Every heading rotates +30° by rigid rotation about the base with fixed logged reference | 30°/ms | Internal bends are unchanged. Base translation removal does not remove rotation. |
| Distal heading 179° → −179° | 2°/ms | Ordinary subtraction gives 358°/ms. |
| Last 15 px segment is initially horizontal. The tip moves 3 px perpendicular to it with point 14 fixed | about 11.31°/ms | The penultimate heading is unchanged. The last vector alone rotates. |

The angular L1 code calculates length-weighted absolute changes of **XY segment headings**. It averages after taking absolute values. A Methods summary calling these local-bend changes needs correction. Whole-tail XY measures weighted base-translated point displacement per ms, divided by recording median tail arc length, in tail lengths/ms. Neither alternative is the selected paper metric.

### The reference is usually stable and occasionally moves {#reference-scan}

The blinded scan of three recordings found median and 95th-percentile circular logged-vs-XY step errors below 0.001° in all three. Some departures are larger.

| Recording | Adjacent matched derivatives | Inferred reference step >0.01° | Absolute logged-vs-XY step error >1° / >5° / >10° | Largest error |
|---|---:|---:|---:|---:|
| Trace 20230306_01 | 8,374,380 | 192,345 | 66,913 / 2,656 / 244 | 36.475° |
| Control 20221115_09 | 8,298,694 | 196,167 | 95,041 / 1,365 / 239 | 74.674° |
| Delay 20221115_07 | 8,330,131 | 136,255 | 64,079 / 1,489 / 148 | 31.207° |

For Delay frames 2114309→2114310, the inferred reference moved **+7.646°**. The tip heading changed **+31.617°** and the logged sum **+23.971°**. Correcting for the inferred reference shift closes the difference to **0.000375°**. At frame 1358736 the inferred reference stays near 180°, while the final segment lengthens from **14.87 to 20.21 px** and logged angle14 differs from the XY-derived bend by **−31.21°**. The adjacent frames return to ~14.87 px with geometry closure. This is a discrepancy between the acquired tracking channels. The route checks recording-level mean error and pooled comparison coverage, so publication can pass in the presence of sparse large residuals. Use the logged-angles definition when interpreting the selected metric. Substitution of XY heading or per-frame rejection of logged/XY disagreements requires an author-reviewed measurement or eligibility change.

On the **3,429,694** Delay moving rows, the circular logged-vs-XY step difference exceeded 1° on **26,814** rows (0.782%), 5° on **738**, and 10° on **98**. The median absolute difference between the two absolute speeds was **0.0000905 deg/ms**. The maximum was **21.925 deg/ms**, at the channel disagreement above. After accounting for the changing reference, the absolute pose discrepancy exceeded 1° on 6,989 moving rows and 10° on 49.

## Trace examples and sustained control bouts {#cases}

The independent reviewer authenticated both raw-point parquet inputs, reconstructed headings and replayed the detector without the drafting conversation. Values below follow the saved native bout IDs.

| Fish and CS (bout) | Native bout frames | Direction reversals among interior steps | Peak / mean speed (deg/ms) | Max error in logged vs XY distal step | Frames after one-tip replacement |
|---|---:|---:|---:|---:|---:|
| Trace 20230306_01 CS45 (15344) | 58 | 66.1% | 8.489 / 3.228 | 0.000546° | 48 |
| Trace 20230306_01 CS5 (4251) | 66 | 71.9% | 8.052 / 3.038 | 0.000552° | 66 |
| Control 20221115_09 CS27 (3693) | 168 | 17.5% | 15.949 / 5.854 | 0.000598° | 168 |
| Control 20221115_09 CS1 (146) | 196 | 11.9% | 17.555 / 6.497 | 0.000684° | 196 |

Across each of these bouts, the span of `wrap(h0 − angle0)` was below 0.00047°. The Trace reference is near −177.990° and the two control bouts near +178.091°. At Trace CS45 frame **4720213**, the logged step was −12.082°, with point 14 and tip y changing +1.492 and +4.693 px. At CS5 frame **1491534**, the step was −11.461°, with −0.669 and +2.368 px respectively. Terminal versus penultimate step RMS was 5.62° vs 3.56°, then 5.24° vs 3.22°. Controls showed larger and more sustained excursions with terminal vs penultimate RMS of 9.68° vs 7.53° and 10.93° vs 8.90°.

The one-frame test replaced the tip at the largest step with the mean of its two neighbouring coordinates, then recomputed the last segment’s contribution for both adjacent derivatives. It removed 10 frames (**14.23 ms**) from the end of CS45, leaving its onset and 48 frames intact. CS5 and both sustained controls kept their boundaries. This intervention probes leverage. Without synchronized images, these coordinates cannot distinguish distal biological flicks from tracking jitter.

![Saved raw-point segment diagnostic for Trace CS45 and CS5. The plotted tail segments and frame steps illustrate the large contribution of the last segment to the logged sum.](trace-segment-motion.png)

## Dispositions {#dispositions}

| Finding | Disposition |
|---|---|
| Wrapped sum and fixed-clock derivative | **Correct as implemented** for the selected logged-angle metric on Delay. Distal heading relative to the logged reference is the geometric interpretation where the logged bends and reference relation hold. |
| Cancellation, terminal point leverage and sensitivity to body/reference rotation | **Scientific choice requiring author decision** only if changing the paper estimand. Keep the current selected definition for this audit. Tip clipping, extra smoothing, robust multi-segment heading or body-relative bending would change it. |
| Legacy filtering and detector conventions | **Documented scientific choices.** The matched Delay effects isolate filtering from grid and bout selection. Detector support, thresholds, merge rule and smoothing remain subject to the existing detector review. |
| Coverage-invalid finite speed enters the shared detector’s rolling windows | **Reproducible bug.** With the actual 7/21/401 window sizes, changing one subsequently coverage-invalid row from 0 to 5 deg/ms creates a 44-frame bout on adjacent valid rows. Proposed test verifies invariance to that excluded value. Pre-mask derivative-valid, finite and angular-coverage-qualified input before smoothing in production and sensitivity paths. This makes the full support requirement explicit. No finite low-coverage eligible derivative occurred in the six saved capture screens (45,837,549 rows). |
| Zero-length XY segment counted as a valid heading | **Reproducible bug** in the alternative L1 metric and its shared angular coverage. A coincident previous pair with otherwise constant +Y headings produces 0.10472 rad/ms and 100% coverage instead of 0 and 14/15. Mark zero-length headings undefined before differencing, retain represented weights only for the coverage denominator, test both endpoints and chunk carry. The selected logged-angle speed stays zero in this fixture. |
| Wording for angular L1 | **Reproducible documentation mismatch.** Correct Methods and metadata to say change in XY-derived segment headings. An L1 of logged intersegment bends would be a different alternative. |
| Recorded reference changes and sparse log/XY geometry mismatches | **Unresolved measurement provenance.** The current calculation faithfully uses the logged channels. A switch of measurement or additional pointwise eligibility needs an author decision. |
| Physical meaning of incomplete or unstable tracking geometry | **Unresolved.** Exact raw logger reference provenance and whether each Trace excursion is biological need evidence beyond these coordinate excerpts. |

## Editable evidence and reproduction {#evidence}

Run the scripts from the isolated detached worktree at `705f53afc27fe9199a1efaed8377316124e90f14`. Set `PYTHONPATH` to that worktree’s `src` and use the Analysis environment. All writes target this audit directory.

- [Delay fixed-mask script](audit_tail.py), [numerical results](delay-results.json), [matched bin table](delay-bins.csv) and [verified input hashes](delay-input-hashes.json)
- [Archived and numbered replay script](replay_saved.py), [archived-panel bin table](archived-panel-replay.csv), [archive verification](archived-replay.json), [numbered legacy bin table](legacy-own-grid-bins.csv) and [legacy verification](legacy-replay.json)
- [Blinded case reconstruction](cc-step2-independent.py), [case results](cc-step2-independent.json), [coverage screen](cc-step2-independent-coverage.py) and [synthetic regression reproductions](cc-step2-independent-edgecases.py)
- [Recording-wide reference scan](cc-step2-independent-ref-support.py), [numerical results](cc-step2-independent-ref-support.jsonl), [reference frame examples](cc-step2-independent-ref-cases.jsonl), [local-bend mismatch examples](cc-step2-independent-local-geometry.jsonl) and [editable Trace excerpt](native-points.csv)
- [Delay moving-row geometry check](cc-step2-independent-delay-moving.py) and [results](cc-step2-independent-delay-moving.json)

The four examples describe two animals. The Delay replay identifies processing differences on one animal. The six-file screen bounds observed exposure to one bug on these saved recording supports. Neither scope estimates how often tracker artifacts occur across the entire paper cohort.
