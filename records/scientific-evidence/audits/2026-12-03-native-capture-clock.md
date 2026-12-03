# Native capture time for new behavioral analyses — 3 December 2026

The supported production clock is `native-capture-clock-v1`. Every retained frame keeps its camera ID. A single fit maps IDs to fractional milliseconds relative to a stable camera reference. The intake retains logged arrival times. A failed relative fit prevents clock-dependent outcomes for that recording. A supported relative fit can still lack the epoch evidence needed for an event-aligned outcome. These are recording-level processing results. Fish eligibility is a separate Plan 02 decision.

## What the camera and stimulus logs establish

The paper Methods identify the camera as an Allied Vision Mako U-029B and describe host arrival timestamps and host receipt of Arduino messages. The public tracker forwards frame IDs. The exact acquisition callback, firmware and physical exposure-to-stimulus calibration were unavailable. Consecutive frame IDs delivered irregularly can support regular acquisition with buffered delivery. An absolute camera epoch aligned to the protocol log estimates placement relative to a **logged** stimulus. It does not measure optical or electrical latency. [Acquisition evidence and independent replay](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-native-capture-clock-independent-review/review.md>)

The fit checks the original camera ID sequence and elapsed timestamps before skipping 13,999 startup rows for anchor selection. Stable triplets within 0.005 ms of the median arrival interval identify the endpoints. Twelve internal recording blocks must each supply a separate stable triplet within one fitted frame of the predicted elapsed time. The epoch check additionally flags clock reversal or an absolute-versus-elapsed discrepancy greater than 2 ms at a checkpoint. Trailing support stops at the last recorded ID or 700 frames after the final anchor, whichever comes first. The triplet, residual and extrapolation thresholds describe operational acceptance. The historical 700-frame buffer model has no session-specific hardware calibration. Sparse checks cannot exclude shorter undetected disturbances. [Production fit](../../../src/classical_conditioning/preprocessing/frame_clock.py)

## Recording inventory

The corrected workbook contains 526 roster entries. One row has two camera variants, yielding 527 ledger rows. There were 494 recoverable camera paths (187,554,570,829 bytes, 493 distinct SHA-256 values) and one unresolved source identity. All 340 available intake manifests agreed with the original camera and protocol hashes.

| Result per source entry | Count | Consequence |
|---|---:|---|
| Relative cadence passed | 485 | Movement analysis can proceed on supported native frames. |
| Held-out residual exceeded one native frame | 4 | Relative timing unavailable. |
| Buffer-capacity criterion failed | 3 | Relative timing unavailable. |
| Truncated final camera row | 2 | Raw input malformed. Both fixed 10 s Trace originals lack a complete final timestamp. |
| Missing authenticated camera | 1 | No fit for 20251123_03. |

All 485 passing cameras passed the host-epoch checks. Two corresponding stimulus logs had coarse time text and cannot support frame-level alignment. Among the remaining 483 source entries, 95 had all logged CS and US edges within camera support. For 388, at least one edge lay outside support. The ledger reports counts before the reference and after the last supported frame. Event-specific tracking coverage still comes from the recording's alignment sidecar.

Of 297 workbook rows marked **Used**, 294 passed relative timing. Three failed the held-out residual gate: fixed 3 s Trace 20230310_05 and 20230310_08, and fixed 10 s Trace 20230310_07. Delay 20221122_03 had a usable relative clock and coarse stimulus times. Plan 01 owns source recovery or stronger acquisition evidence for these cases. Plan 02 owns any later cohort disposition. The cutover itself changed no roster.

[Per-source suitability ledger](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/recording-clock-ledger.csv>) · [Inputs, definitions and reproduction](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/README.md>) · [Detailed replay of five camera logs](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/example-camera-edges.csv>)

Direct replay counted how often the first native camera ID at a logged CS or US boundary changed. These rows cover every logged onset and end on the camera series alone. The Figure 1G test below adds tracking and detector measurements.

| Recording | Logged edges within support | Edges assigned a different first frame | Largest shift in frames |
|---|---:|---:|---:|
| Delay 20221115_07 | 344 | 328 | 17 |
| Delay control 20221115_09 | 344 | 331 | 67 |
| Trace control 20230227_03 | 344 | 249 | 53 |
| Trace 20230306_01 | 344 | 224 | 56 |
| Fixed 10 s Trace 20250715_08 | 212 | 203 | 79 |

The first reinforcer onset and end preceded support in each example. The fixed 10 s Trace recording had 53 logged CSs. Its replay used the observed protocol.

## Figure 1G Delay fish 20221115_07

The reconstructed interval is 1.423342629 ms (702.571524 Hz), anchored at frame 443456. Independent preprocessing verification matched all 8,330,132 retained frames. Of 534 tested event and window edges, 532 matched the expected ID and fractional offset. Both edges of the first US precede capture support. All 94 CSs kept their original identity. At CS 51 the first frame changed from 5384108 to 5384119. Across CSs the two clocks differ on 199 response-window frame memberships. [Independent boundary table](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-native-capture-clock-independent-review/cs-boundaries.csv>)

| Response-window comparison across 94 CSs | Frame rows | Detector-valid rows | Bout starts |
|---|---:|---:|---:|
| Arrival clock, arrival window membership | 594,452 | 188,544 | 754 |
| Arrival derivatives and detector on the fixed capture-window rows | 594,373 | 188,511 | 754 |
| Reconstructed derivatives on those rows, detector sample widths held fixed | 594,373 | 594,373 | 1,955 |
| Production capture clock, detector widths set from reconstructed cadence | 594,373 | 594,373 | 1,954 |

The last two rows have identical frame membership. The one-start difference follows the detector's time-to-sample conversion. The table measures a change in detector output. Detector accuracy requires an independent behavioral reference. Of 46 paired US onsets, 34 were logged before the nominal nine-second endpoint. The capture windows include 73 frames at or after logged US onset in 31 trials before detector masking. The biological window remains unchanged. [Per-trial results](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-delay-frame-clock/window-results.csv>) · [Production replay verification](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-delay-capture-production/golden-verification.log>)

## Production and regeneration

The Delay run reached trial outputs and figure inputs through the normal CLI. Its direct-log paper heatmap input covered 90 display trials by 40 one-second bins, with 3,507 finite cells. Every finite pooled bin in the one-fish cohort equaled the corresponding fish bin. Clean resume reused all five numerical stages. A mixed movement artifact failed authentication. Corrupting an alignment sidecar triggered a rebuild. A missing camera ID and a persistent elapsed-clock step blocked the relative fit. An epoch-only step retained movement but blocked stimulus-aligned analysis. [Run and resume evidence](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-delay-capture-production/resume.log>) · [Figure inputs and hashes](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/figure-input-verification.json>)

The independent same-root migration test retained exact hashes for all 56 historical fixture files, including 19 PNGs and their 19 sidecars. A reused historical analysis ID was rejected before writes. The independent valid-silence fixture also distinguished 9,000 valid silent frames from zero detector support and from moving frames without finite vigor. The Delay CLI completed 24 figure jobs. Nine further jobs were blocked by missing cohort or model inputs for this single recording. No figure job errored. [Independent follow-up](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-native-capture-clock-independent-review/review.md>)

For a new capture-clock result, reuse authenticated acquisition files, intake and the logged protocol schedule. Regenerate frame derivatives, exposure and detector state, per-event and trial outcomes, movement-dependent fish assessments, temporal bins, group tables and derived statistics. This includes Figure 1 frame traces and heatmaps, Figure 2 group panels and fitted inputs, and Figure 3–4 estimates, classifications and displays derived from those trial tables. Saved historical learner labels remain attributable to their original inputs. Review a proposed paper replacement against the accepted panel and cohort before updating any selection. Native-frame pooling uses common elapsed-time bins and equal-fish weighting where specified. A common 700 Hz frame grid remains a separate scientific experiment.

## Verification record

Verification used Analysis HEAD `f7fab724e9e5f3527bd6049badfb251593e014cf` plus the working-tree changes listed by hash. Implementation and inventory scanning proceeded concurrently in the working tree. The final ledger evaluated the production fitter against the completed source audit. Ledger SHA-256 is `62a95c78be5c6005be18c7d64ec965b007cecba47f23cdfd0e29c14c2a9e465c`. When the external evidence SSD disconnected, the scan resumed from authenticated checkpoints on the internal drive. The published results were read back and checked against their digests. [Verification source hashes](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/verification-source-hashes.json>) · [Evidence file hashes](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/audit-evidence-sha256.json>)

The focused clock and historical-helper run passed 106 tests. After updating the remaining fixtures, 38 comparison, protocol and Figure 4 integration tests and eight figure-receipt and batch tests passed. The repository structure check reported zero issues. The 862-test discovery run was not clean. Rechecks account for superseded fixtures, the discovery import path, Windows UTF-8 handling and a Git attribute check that passed in isolation. Two assertions also failed against an isolated copy of the pre-change commit: the incomplete raw protocol fixture expects PASS despite its protocol warning, and the historical presentation contract differs from the active one. [Focused regression log](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/capture-regression-utf8.log>) · [Integration rerun](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/rechecked-integration.log>) · [Full discovery](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/full-regression-final.log>) · [Pre-change comparison](<J:/Analysis + Paper/Maintenance/repository-history/2026-12-03-paper-clock-audit/baseline-unrelated.log>)
