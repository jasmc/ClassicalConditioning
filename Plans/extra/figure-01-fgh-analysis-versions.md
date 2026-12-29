# Figure 1 F–H analysis versions

Use this reference when deciding which historical analyses to rerun. The version numbers, descriptions and shared-analysis relationships come from the October comparison record. The original source bindings remain in the [numbered comparison record](<../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/figure-reviews/fgh-version-numbering-2026-10-13.json>).

## December reference

The [6 December Figure 1 review](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/Figure-1.html>) uses 1 s log-vigor medians from the December 700 Hz processing generation. Per-trial scores subtract the median of finite baseline-bin values over [−15, 0) s and divide by the baseline median absolute deviation divided by 0.6744897501960817. The display scale saturates at ±2. E uses the matching H colours. See the [saved inputs and verification](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/verification.json>).

The [accepted October F–H selection](../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json) is a separate historical freeze. Check the analysis and display version before reusing a result. For new calculations use the [December processing boundary](../../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026).

## Numbered analyses and presentations

| Version | Saved title | Saved analysis description | Shares analysis with |
|---|---|---|---|
| #01 | Original recipe V1 C | Complete-bout log medians repeated on eligible frames; sample-timed display. Baseline: sample P50 over [−15,0). Divide by (P90−P10)/2; numerical clipping to ±1. 269/270 trials defined. | — |
| #02 | Original recipe V1 D | Same bout summaries and sample baseline as #01. Denominator changes to max(P50−P10, P90−P50); numerical clipping to ±1. 269/270 defined. | — |
| #03 | Original recipe V2 | Direct eligible log-frame means in 0.5 s bins. Baseline: median of finite baseline-bin means over [−15,0), one vote per bin. Half P10–P90 width scaling; numerical clipping to ±1. 269/270 defined. | — |
| #04 | V4: direct bin medians | Direct eligible log-frame medians in 0.5 s bins. Subtract median of finite baseline-bin medians over [−15,0). No percentile scaling or numerical clipping; physical log units, displayed range ±0.25. 270/270 baseline references defined. | — |
| #07 | V4: quarter-second means | Non-bout/invalid samples return to NaN. Direct eligible log-frame means in 0.25 s bins; subtract mean of finite baseline-bin means over [−20,0), one vote per bin. No percentile scaling or numerical clipping; physical log range ±0.25. 270/270 defined. | — |
| #08 | V5: one-second means | Same processing as #07, with 1 s bins instead of 0.25 s. Baseline remains the equal-bin arithmetic mean over [−20,0); no percentile scaling or numerical clipping; physical log range ±0.25. | — |
| #09 | V6: five percentile classes | Direct eligible log-frame means in 1 s bins; finite-bin reference over [−20,0). Classify using each trial’s baseline P25/P45/P55/P75. Exact ties enter the upper class. 270/270 defined. | — |
| #10 | V6: second saved variant | No analysis difference from #09: identical source values, baseline and percentile classes. | #09 |
| #11 | V7: frame-centred reference | Original eligible log-frame baseline median over [−15,0); bout medians repeated on eligible frames and then averaged within 0.5 s bins. No subsequent bin-median recentering, so the displayed baseline-bin median need not be zero. No percentile amplitude scaling; physical log range ±0.25. | — |
| #12 | V7: bin-centred physical values | Same bout-summary/0.5 s bin-mean construction as #11; additionally subtract the median of finite baseline bins [−15,0). No percentile amplitude scaling or numerical clipping; physical log range ±0.25. 270/270 defined. | — |
| #13 | V7: separately scaled baseline sides | Use #12 physical bins. Fit separate lower/upper P10/P90 stretches with a symmetric median-preserving centre; baseline anchors at ±0.7. Minimum 10 finite baseline bins; 257/270 defined. Numerical values remain unclipped; displayed range ±1. | — |
| #14 | V8: full baseline-side stretch | Divide #13 values by 0.7. The separate-side baseline anchors reach ±1; source bins, baseline reference and undefined-trial mask are unchanged. Numerical values remain unclipped; displayed range ±1. | — |
| #15 | V9: five fixed classes | Underlying analysis is unchanged from #13. Its scaled values are displayed in five fixed classes separated at −0.5, −0.1, +0.1, +0.5; exact ties enter the upper class. Same 257 defined trials. | #13 |
| #16 | V10: three fixed classes | Underlying analysis is unchanged from #13. Its scaled values are displayed in three fixed classes separated at −0.1 and +0.1. Same 257 defined trials. | #13 |
| #17 | V11: direct bin medians; full symmetric spread | Direct eligible log-frame medians in 0.5 s bins; subtract median of finite baseline-bin medians over [−15,0). Divide by one max(−P10,P90) denominator shared by both signs. The wider baseline side reaches magnitude 1; the narrower side need not. Minimum 10 finite baseline bins; 257/270 defined. No numerical clipping; displayed range ±1. | — |
| #18 | Accepted F–H recipe V12 | Same physical bins, baseline and symmetric denominator as #17; multiply by 0.7. The wider baseline side reaches magnitude 0.7. Same missingness and 257 defined trials; numerical values remain unclipped; displayed range ±1. | — |
| #19 | Figure 1 draft v10 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #20 | Figure 1 draft v11 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #21 | Figure 1 draft v12 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #22 | Figure 1 draft v13 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #23 | Figure 1 draft v14 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #24 | Figure 1 draft v15 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #25 | Current Figure 1 draft v16 · F–H | No analysis difference from #18: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. This row consolidates the two previously duplicated current-v16 views. | #18 |
| #26 | Magma alternative | No analysis difference from #18 or #25: the same V12 physical bins, baseline, 0.7 symmetric scaling and missingness. | #18 |
| #27 | New cyan–charcoal–muted-grey candidate | Same analysis as #17. Relative to #18, remove the 0.7 multiplier: every finite value is V12/0.7. Retain the direct 0.5 s log-bin medians, [−15,0) bin-median baseline, single symmetric denominator and missingness. The wider baseline side reaches magnitude 1; values remain numerically unclipped; displayed range ±1. | #17 |

## Rerun from the saved evidence

1. Pick a numbered version and look up its source ID, exact file hash, entry and legend in the numbered comparison record. The [supplementary comparison record](<../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/figure-reviews/fgh-all-versions-comparison-2026-10-13.json>) preserves additional source and display context.
2. Use the [recovery manifest](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-14-figure-01-fgh-retirement/plan.json>) to recover the original recipe, renderer, sidecars and inputs at their recorded hashes. The manifest also identifies the separate packages below. Keep the software environment and recording IDs fixed for a historical reproduction.
3. For a fresh analysis from current data, bind the current processed output, trial windows, eligibility and missingness before running the historical method. Record any differences in processing or selected fish. Compare the saved analysis definitions before interpreting the result.

## Separate packages retired from Outputs

- `fgh-all-options-baseline-colour-centred-20261007`
- `fgh-baseline-yellow-explanation-20261007`
- `fgh-late-trace-diagnostic-20261007`
- `fgh-quantile-history-review-20261007`
- `fgh-rebuild-panel-e-contract-20261007`
- `fgh-sample-display-bin-baseline-20261008`
- `fgh-trial-baseline-bin-centred-20261007`
- `fgh_D_samples_and_direct_bins_20261009`
- `fgh_all_versions_20261009`
- `fgh_c_bout_vs_bins_20261008`
- `fgh_candidate_palette_versions_20261009`
- `fgh_colour_binning_candidates_20261009`
- `fgh_direct_bins_own_reference_20261009`
- `fgh_full_bouts_baseline_samples_20261009`
- `fgh_halfsecond_fresh_20261008`
- `fgh_latest_summary_20261009`
- `fgh_legacy_layout_20261009`
- `fgh_palette_brainstorm_20261009`
- `fgh_v1_trace20230310_08_20261009`
- `fgh_version10_three_colours_20261009`
- `fgh_version4_baseline20_20261009`
- `fgh_version4_bin_medians_20261009`
- `fgh_version4_means_baseline20_20261009`
- `fgh_version4_quartersecond_means_20261009`
- `fgh_version5_onesecond_means_20261009`
- `fgh_version6_onesecond_centralband_20261009`
- `fgh_version6_softer_high_20261009`
- `fgh_version6_trial_centralband_20261009`
- `fgh_version6_trial_quartiles_20261009`
- `fgh_version7_unpooled_recipe_20261009`
- `fgh_version8_percentile_endpoints_20261009`
- `fgh_version9_discrete_version7_20261009`
- `fgh_versions_1_to_6_20261009`
- `figure-01-panels-fgh-current`
