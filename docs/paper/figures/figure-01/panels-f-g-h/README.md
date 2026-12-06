# Figure 1 F/G/H

## Historical reader routes on the PC

- [Retained F/G/H working review](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/versions/figure-01-panels-fgh-current/figure-01-panels-fgh-current.html>)
- [One-second frozen source artwork](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/versions/figure-01-fgh-historical-one-second-managua-freeze-2026-10-13/selected-original.svg>)
- [Bout versus bin comparison manifest](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/versions/fgh_c_bout_vs_bins_20261008/outputs/manifest.json>)
- [Complete-bout baseline samples](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/versions/fgh_full_bouts_baseline_samples_20261009/PanelF_complete_bout_sample_data.parquet>)

For earlier colour, binning, V1 and V7–V10 layout experiments, search their original `fgh_` names in the [dated catalogue](<F:/Analysis + Paper/Maintenance/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html>). The corresponding local `reviews/fgh_*` folders held only cached Python bytecode at inspection. Use the selection below to map historical F/G/H source labels onto displayed panels.

## Frozen scientific definition

Current scoped freeze: 2026-10-13, 1 s direct natural-log frame medians; subtract
the median of finite baseline-bin medians over [-15,0), no amplitude scaling.
Native managua_r, limits ±0.25, zero midpoint, black missing values. One finite
baseline bin suffices; all 90 baseline references are defined in each fish.

[Selection](../../../../../configs/paper-figures/selections/figure1-fgh-historical-one-second-managua-freeze-20261013.json)
retains frozen source F=Delay 20221115_07, G=3sTrace 20230307_12 and
H=Control 20221115_09. The current [presentation state](../current-state.json)
maps those immutable sources to displayed F=Control, G=Delay and H=3sTrace.

E's accepted [raw-frame selection](../../../../../configs/paper-figures/selections/figure1-panel-e-raw-frame-freeze-20261013.json)
copies exact frozen source F rows (Delay, now displayed as G) into its colour
bands; its unbinned black traces use their separate accepted normalization.
Historical V12 remains preserved. These scoped freezes do not freeze the whole
Figure 1 assembly.
