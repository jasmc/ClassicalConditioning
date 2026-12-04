# Behavioral method decisions for joint review

The author selected the common 700 Hz grid. The CR/baseline timing margin was selected on 4 December 2026.

| Decision | Evidence for joint review | Status |
|---|---|---|
| Which angular-speed measure describes vigor inside a swim? | [Six-fish guided vigor atlas](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/guided-atlas/atlas.html>), [three-trace pilot samples](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/selected-hybrid/three-traces.parquet>) and [author discussion](thread://01a24080-6ae2-7212-a524-97f2cf0020a6?hostId=local) | [Selected on 4 December](../../../docs/paper/decisions.md#within-bout-angular-vigor-on-the-700-hz-grid--4-december-2026). Legacy spatial plus temporal SG, followed by absolute wrapped first differences, applied to 864 fixed bouts in six pilot fish. Full legacy is the sensitivity. |
| Which samples belong to each swim? | [Anonymous timeline review](<J:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/2026-12-04-guided-detector-review/choose-bars.html>), [prior tracking evidence](2026-12-04-figures-1-2-native-bout-pilot.md) and [detector chat](thread://01a24080-6f01-7623-bd30-2a453bb6834d?hostId=local) | Choose among three reordered bout timelines and annotate each excerpt. The key opens after the completed review. The interruption exercise uses an imposed gap. Author selection is pending. |
| How much time should be omitted near a possibly mistimed stimulus? | [Timing study and trial ledgers](<J:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/2026-12-04-stimulus-timing-margins/study.html>) and [camera-clock audit](2026-12-03-native-capture-clock.md) | The author specified physical stimulus timing as the reason for the margin. A crossing bout contributes eligible samples on either side. Physical latency is uncalibrated in the available records. The author selected the [100 ms primary margin and 0 ms sensitivity check](../../../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026) for CR/baseline ratio reanalysis. |

After both visual decisions, recompute the reviewed fish with the selected combination and inspect cases where a changed boundary includes or removes a fast bend. Review the resolved configuration and fish provenance with the author before replacing paper results.

## Reported vigor lock verification

Reconstructed each spatial endpoint from cumulative headings, convolved it with the seven fixed SG weights and recomputed the wrapped first differences. All stored hybrid values and grid indices matched the independent calculation on the common interior (absolute tolerances 1e-10 degrees and 1e-11 rad/ms). The source geometry and window files matched the atlas manifest. These counts describe the six-fish pilot.

| Three-trace output on JOAQUIM | Intervals | Eligible speed samples | SHA-256 |
|---|---:|---:|---|
| [Fixed bouts](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/selected-hybrid/three-traces.parquet>) | 864 | 165,673 | `c09861daed2961ae5ed73894b3d3bab68098fa8cb54fed4e99921179e709c356` |
| [Detector-negative references](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/selected-hybrid/non-bout/three-traces.parquet>) | 864 | 77,760 | `b6d23ce438d8f383212f21e9678f1f3da1ef5071de6ae1212ef475a25a89a14b` |

## 100 ms pilot

The [0 versus 100 ms pilot](<J:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/2026-12-04-stimulus-timing-margins/100ms-three-assays/study.html>) applied both policies to the same 700 Hz data in Delay, 3 s Trace and 10 s Trace. No paired training ratio crossed one among the 135 trials defined under both policies. The 100 ms allowance made one additional 3 s Trace trial undefined because all 44 eligible response samples fell immediately after CS onset. The comparison covers one conditioned fish per assay. The author adopted this comparison for reanalysis, with 100 ms primary.

## Stimulus log intervals

The [stimulus-log interval distributions](<J:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/2026-12-04-stimulus-log-intervals/study.html>) measure CS/US durations and training latency on 277 complete, millisecond-resolved Used recordings. All 6,716 conditioned training pairs fell within 63 ms of the intended CS-to-US interval. The 24 duration deviations exceeding 250 ms all came from early edges in control 20240624_03. Inspect those raw edges before using affected windows. These measurements constrain relative log timing. The absolute camera-to-light offset remains open.
