# Figure 3 · Individual Delay response dynamics

24 December 2026 · exploratory study · delay-dynamics-20261224-v01

[Open the offline reader](study.html) · [Numerical outputs](<@@path@@/>) · [Stage identities](evidence.json)

## Scientific reading

Use the paired traces to inspect how a fish expresses a cue response. Keep magnitude continuous, keep swimming opportunity visible, and use direct observed period contrasts for quantitative comparisons. A robust local-level curve is useful for inspection. The observations support several smoothers. The evidence leaves the adoption of a method, a meaningful biological margin, whole-fish adjudication and Gate L open. This study makes no change to the selected figures or paper.

The provisional Figure 2 Delay roster has 40 paired and 35 corresponding unpaired fish. The broader observational sensitivity includes 44 and 37. The inventory includes 13 additional acquisitions without measurements here. The broad roster adds five records outside the provisional roster plus a separate-clock diagnostic case. Neither a retained export nor absence from one roster settles biological eligibility. Keep 20221122_03 diagnostic. Keep the unmatched corrected-delay schedule separate. See [inventory](<@@path@@/observations/inventory.csv>) and [roster checks](<@@path@@/observations/check.json>).

### Direct observation comes first

Each trial compares the cue to its own baseline. Vigor is the median of the natural log of positive speed during swimming, measured in rad/ms. The second contrast uses percentage of valid time moving. Subtract the trial contrast from its fish's median Pre contrast. Rising means greater relative suppression. The original signed quantities remain in [scheduled.parquet](<@@path@@/observations/scheduled.parquet>). The 700 Hz sample grid uses left-closed, right-open windows from −15 to −0.1 seconds and +0.1 seconds to 0.1 seconds before the scheduled or logged endpoint. Require 90% detector-valid exposure in both windows and exclude unrelated shocks. No moving time gives a valid movement value and undefined conditional speed. Moving and positive-speed frame counts may differ.

For each period, use the median of measured trials with at least three observations there and in Pre CS5–14. Average fish within arm, recording day, series, dose and schedule. Subtract Control from Delay within matched cells and weight days equally. Bounds below are 2.5th and 97.5th percentiles over 3,000 day resamples. They describe sampling sensitivity under the recorded availability pattern. They do not address arbitrary informative loss or multiplicity.

| Primary period | Delay / Control | Days | Vigor difference, ln | Day resampling bounds |
|---|---:|---:|---:|---:|
| CS16–25 | 29 / 26 | 15 | 0.072 | 0.012 to 0.128 |
| CS35–44 | 30 / 28 | 15 | 0.083 | −0.001 to 0.155 |
| CS55–64 | 29 / 24 | 13 | 0.145 | 0.084 to 0.208 |
| CS65–69 | 28 / 24 | 14 | 0.124 | 0.067 to 0.186 |
| CS85–94 | 27 / 23 | 13 | −0.004 | −0.075 to 0.060 |

The primary roster has sufficient Pre support for centered vigor in 35 of 40 Delay fish and 32 of 35 controls. Of these, 33 and 29 have measurable late periods and 32 and 26 have measurable early Test periods before requiring a matched day. See the [direct fish summaries](<@@path@@/trajectories/profiles.csv>) for the raw method. Do not equate an undefined trajectory with absence of learning.

The late-versus-early training change within the same fish is 0.059 ln (0.013 to 0.113, 27 Delay and 22 controls across 13 days). Early versus final Test gives 0.123 ln (0.027 to 0.231, 27 and 21 across 13 days). At late training the stillness difference is 4.92 percentage points (1.44 to 8.43), then 2.39 (−0.68 to 5.35) at early Test, with 37 and 33 across 16 days. Conditional vigor and stillness have different observable populations. A similar direction across series and the broader roster does not demonstrate universal learning.

[Direct contrasts and sensitivities](<@@path@@/comparison/contrasts.csv>) · [Within-fish changes and complete cases](<@@path@@/robustness/paired-change.csv>) · [Independent recalculation](<@@path@@/audit/independent.csv>) · [Series](<@@path@@/audit/by-series.csv>)

CS15 is a separate opportunity before pairing. In CS16–64, 280 of 1,715 control opportunities overlap an unrelated shock versus 0 of 1,960 paired. Another seven control overlaps occur on CS15. Transferring matched other-day control overlap masks to Delay yields a late contrast of 0.150 ln. Restricting to 10% moving yields 0.119 ln on 11 matched days. The untrimmed sensitivity is 0.137 ln. Conditioning on observing vigor may itself select a response state. Mask transfer addresses one schedule difference only.

[Missing observations](<@@path@@/comparison/coverage.csv>) · [Day deletion](<@@path@@/comparison/deletions.csv>) · [Per-fish periods](<@@path@@/robustness/fish-intervals.csv>)

### Precision and time course

The supplied Figure 2 vigor-confidence document informed the diagnostics. Existing bins and medians are preserved. Physical bout identifiers link windows. Resample intact bouts 5,000 times, with common draws for crossing bouts, and compare 1,000 draws of successive pairs. Deletion recomputes the original medians and the entire row normalization for one-second bins. Single-bout and degenerate cases lack an estimable bootstrap SE. For a cue window with ≤0.25 s swimming in the primary Delay sample, only 49 of 147 windows with an observable trial contrast have a usable SE. A small available SE can therefore be misleading. The disjoint-bout exercise estimates disagreement with another noisy subset. Never interpret it as absolute error against truth. Whole-bout intervals undercovered in sparse and serially correlated simulations.

[Duration](<@@path@@/robustness/duration.csv>) · [Windows](<@@path@@/precision/windows.parquet>) · [Contrast precision](<@@path@@/precision/trial-precision.parquet>) · [Heatmap sensitivity](<@@path@@/robustness/deletion.parquet>) · [Calibration](<@@path@@/calibration/calibration.csv>) · [Median simulations](<@@path@@/calibration/median-coverage.csv>)

Compare independent phase fits for Pre, CS15, post-pairing training, the first five Test cues and later Test. The reference averages control trajectories by day after excluding the focal recording day, matching the series, dose and schedule. No treatment-specific prior enters fish trajectories. The model family uses fixed working scales and independent fits, including Gaussian random coefficients, a single change with a penalty, and approximate robust state smoothing. Bands use a local Gaussian variance with a Pre median approximation. Gaps contribute no observations. Neither interpolation nor a fitted band establishes persistence, abrupt onset or recovery in a gap.

For held-out training trials on common support, robust local level gave mean absolute error 0.09943 ln versus 0.09922 with bout weighting. The paired reduction was 0.00021 ln (day resampling −0.00038 to 0.00080). A straight trend also passed the one-standard-error screen. Keep a direct summary and the unweighted robust curve available. Fixing weighting or onset by group separation would test the prior expectation against itself. The 1,000-cohort simulations vary masks, shape, amplitude and cue opportunity on the contrast scale. They test selected candidates with fixed assumptions. They do not replicate the full frame-generating process, joint channel dependence, or model selection.

[Curves](<@@path@@/trajectories/curves.parquet>) · [Per-fish exploratory features](<@@path@@/trajectories/profiles.csv>) · [Native and common scores](<@@path@@/trajectories/scores.csv>) · [Paired method errors](<@@path@@/robustness/paired.csv>) · [Simulation](<@@path@@/simulation/recovery.csv>)

### Do classes explain more?

Test the first five Test responses within arm using a distinct Pre half from the one used for training predictors. Reverse the halves as a sensitivity. Forecasting uses day-held folds, with a separate series transport check. The intercept and training normalizations are fitted inside each fold. The ridge penalty is fixed at 10. Fit two diagonal Gaussian components only on training summaries, assigning component probabilities below 0.20 and above 0.80 with an open middle. These are exploratory component indicators. The component ordering follows stronger mean suppression.

On the same 25 primary Delay fish across 16 days, the continuous vigor forecast had error 0.07816 ln. A late summary gave 0.07765 and adding categories to continuous features gave 0.07049. Improvement from adding categories was 0.00767 (−0.00016 to 0.01614). On reversing the halves the improvement became −0.00403. Replacing the trajectory with categories looked more favorable in the first split and substantially worse in the reverse split. The mixture also lost held-out density to a single correlated Gaussian on the primary day folds. A component can absorb feature correlations when its individual covariance is constrained. The eligible set is small and excludes sparse responders. This retrospective internal comparison does not justify naming biological classes.

[Errors and eligible counts](<@@path@@/forecast/errors.csv>) · [Out-of-fold predictions](<@@path@@/forecast/predictions.csv>) · [Mixture stability](<@@path@@/forecast/stability.csv>) · [Correlated alternative](<@@path@@/audit/correlated.csv>)

Recompute the existing repeated-Test target and its training-block corroboration in each roster separately. The primary roster supports assessment in two paired fish and no controls. The broader roster supports ten paired and eight controls. Repeated Test flags six and one respectively, with training corroboration in one and zero. These are rule outputs among assessable fish. The primary false-positive rate is undefined. The expectation of many learners in Delay and few controls remains an unverified hypothesis about individuals.

[Rule denominators](<@@path@@/comparison/fractions.csv>) · [Individual rule inputs and references](<@@path@@/comparison/legacy.csv>)

### Reproducibility

Stage order is extract, support, calibration, trajectory, simulation, forecast, comparison, robustness, audit and atlas. Run each as a module under scripts.paper.figure_03.delay_dynamics with the project interpreter from Analysis. Every completed stage rejects overwrites. For a new computation use a distinct revision in common.py. Each manifest binds inputs and a source snapshot. Start records preserve the actual interpreter and command. Analytical arrays retain full precision and the offline viewer rounds its embedded values. The reader needs current Edge or Chrome for local decompression. No network access is required.

[Producer and file identities](manifest.json) · [Cross-checks](<@@path@@/audit/checks.json>) · [Study inputs](<@@path@@/observations/manifest.json>)
