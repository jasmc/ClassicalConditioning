# Figure 3 · reprocessed Delay expression draft

The [new draft and legend](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/preview.html>) and its [individual atlas](<J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/atlas.pdf>) are a retained exploratory version. The October draft used 29 paired and 28 control fish. The December draft uses the observational QC pool from 5 December. The fish roster, processing, response window and shock screen differ. Direct changes in scores between editions cannot be attributed to one of these changes.

The [input manifest](<F:/Digested Data/paper-behavioral-reanalysis/delay-pooled-observations-20261205-v1/snapshots/81029c7f57a870f747d4eefe45f6f9cf6969b49f1c630eb52f8cd1546095466e/manifest.json>) has SHA-256 `9d5f961462f6e60f6353688fe166da1ce1ee3f63783c2cff12e387ff8862ab4e`. Of 48 paired and 46 control acquisitions, 44 and 37 passed for observation. The inventory preserves the other 13 and their reasons. Whole-fish adjudication and Gate L remain open.

## What changed in the analysis

The response window ends at 8 s. The previous 9 s window would intersect logged shocks on 363/1,100 paired and 166/925 control late-training trials. Applying the same screen to the new window removes 0/1,100 and 156/925. For each trial, calculate the median natural log of positive in-bout legacy distal angular speed across eligible 700 Hz samples during [0,8) s minus the same quantity in [−15,0) s. Reject a trial outcome when either window could overlap a logged shock. Compare median trial contrasts within a fish, Pre (acquisition CS 5–14) minus late Train (40–64). Positive scores indicate increased cue-associated suppression. Movement uses the percentage of detector-valid time spent moving in the same windows. Test 65–94 does not contribute to either score.

| Descriptive result | Paired Delay | Unpaired control |
|---|---:|---:|
| Vigor score available | 42/44 | 35/37 |
| Median score, natural-log units | +0.1419 | −0.00002 |
| Range | −0.232 to +0.913 | −0.253 to +0.735 |
| Median movement change, percentage points | +2.03 (44/44) | −0.79 (37/37) |
| Vigor score with ≥6 measured trials in both epochs | 33/44 | 27/37 |
| Disjoint-half rank correlation | 0.626 (38 fish) | 0.453 (32 fish) |

Half scores use CS 5–9 and 40–51 versus CS 10–14 and 52–64. Both the baseline observations and the late observations differ between halves. Serial dependence, acquisition dynamics and availability affect the correlations. Each source experiment showed a larger median score in paired fish (2022, +0.198 versus +0.018; zero-dose 2024, +0.100 versus −0.007). Large positive scores also occur in unpaired fish. For the near-median paired example, only 3/10 Pre and 2/25 late trials have measurable vigor. Neither the sign of a score nor its rank supplies a calibrated learner flag.

## Verification and recovery

The [historical builder snapshot](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/sources/1da5773434a916c997e45ede278aa588e0f19d5eb936b6fa73435d0824185018.py>) verifies the sample-based calculations against all 7,290 previously saved nine-second trial outcomes and reconciles positive-sample counts with the one-second bins. Independent replay agreed on all 7,290 eight-second trial outcomes and all 81 fish-level primary, movement and sensitivity results within absolute tolerance 1e−12. The bundle records the exact source identities, all 94 inventory entries, trial and bin tables, executable source snapshots, individual scores, source-series controls and examples. The [parent plan](../../../Plans/04_FIGURE_3_LEARNER_ANALYSIS.md) and [alternative-analysis plan](../../../Plans/04.1_FIGURE_3_ALTERNATIVE_ANALYSES.md) record the recommended validation design and conditions for a future classification.
