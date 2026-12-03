# Native raw-angle bout detector verification, 3 December 2026

New capture-time analyses share one final movement mask and one bout ID across all vigor metrics. The detector generation is `native-raw-bout-boundaries-v1`. Its complete definition is in [Methods](../../../docs/paper/methods/activity-and-bouts.md#current-shared-detector-reference).

| Recording | Whole-recording bouts | Starts within CS response windows |
| --- | ---: | ---: |
| 20221115_07 | 10,284 | 827 |
| 20221115_09 | 7,998 | 600 |
| 20230306_01 | 461 | 25 |
| 20230316_02 | 8,599 | 879 |
| 20230426_01 | 5,226 | 606 |
| 20250715_08 | 1,955 | 290 |

The six replays used the authenticated native-frame inputs, reconstructed clock and response windows of the resampling study. Each replay checked the final movement mask against the saved raw-boundary ledger. Every frame from an established single or shared interval was retained. A time span in the old ledger could cover several separate raw excursions. Its two outer edges alone cannot verify the internal gaps.

One additional interval in 20230426_01 warranted inspection. The earlier ledger marked a confirmation as censored because one of its two raw excursions reached the local search boundary. A separate calculation on the original tracked angles verified the full extent of the first excursion (frames 2662460 through 2662494, inclusive) and the incomplete boundary of the second. The production detector counts the supported 35-frame excursion once. A regression test covers the same case.

For Delay fish 20221115_07 the standard pipeline completed from raw recording inputs. Across all 8,330,132 frames the valid mask and every integer bout ID matched the compact replay byte for byte. The final trial table contained 827 starts across 94 CS response windows. The Figure 1 heatmap producer consumed the final movement artifact and produced 3,600 one-second bins for the 90 displayed trials. Its pooling step rejected capture bins missing detector-generation provenance.

These are checks of processing and counting. The recordings were scored from tracked coordinates. Physical first and last bends still require independent video observations. Previously selected paper results retain their recorded methods.

The [verification directory](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies/2026-12-03-production-raw-bouts/>) contains the six recording summaries, detector replay, local boundary check, pipeline log, configuration and end-to-end verification.
