# Figure 1 F/G/H

## Analysis descriptions and reruns

See [Figure 1 F–H analysis versions and reruns](../../../../../Plans/extra/figure-01-fgh-analysis-versions.md) for the numbered descriptions and recovery references.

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
