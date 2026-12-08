# Figure 1 US-aligned example heatmaps, 5 December 2026

The companion uses the three recordings and exact input generation from the
[4 December Figure 1 review](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/index.html>).
The authenticated draft receipt binds the SVG, CS matrices and input ledger.
The per-fish summaries bind the frame-activity, movement-state, protocol and
capture-alignment tables. The reconstruction aligns to logged events on the
700 Hz capture clock.

The author selected acquisition USs in recorded order. Each example has 63
displayed events, with Pre US 16–18, Train US 19–64 and Test US 65–78. The
companion excludes priming US 1–15 and terminal viability US 79. All displayed
onsets are supported. The conditioned recordings each have 46 corresponding
training CS events. The control retains all 46 unpaired training pulses.

The fixed, US-relative baseline is [−25, −10) s for Control and Delay and
[−28, −13) s for 3sTrace. The display spans [−20, +20) s, with the full
baseline computed before cropping. Colors use the draft's dimensionless ±2
robust z-score scale. The table counts finite display cells whose absolute
score exceeds 2.

| Example | Defined cells of 2,520 | Outside ±2 | Rows with baseline CS overlap |
|---|---:|---:|---:|
| Control 20221115_09 | 1,582 | 382 (24.1%) | 10 |
| Delay 20221115_07 | 1,956 | 813 (41.6%) | 0 |
| 3sTrace 20230419_10 | 1,665 | 524 (31.5%) | 46 |

No baseline overlapped another logged US. In 3sTrace the 46 training baseline
windows each intersected the logged CS for 16–26 ms at the end of the last bin.
The baseline windows were applied as specified and each row had a finite,
positive scale.

A separate full-frame read and boolean-mask replay agreed for US 16, 19, 41,
64 and 78 in all three recordings. Defined baselines were checked for median
zero and normal-calibrated MAD one. Exact-boundary fixtures covered the
half-open edges, out-of-view baseline bins, flat baseline and unsupported
onsets. The 10,800 CS cells were checked against the three draft rasters, and
all 200 E strip colours matched the corresponding H cells. The comparison and
standalone SVGs use the same US raster payloads. Both were inspected in Edge at
183 mm and all text fit within their viewports.

The [builder](../../../scripts/paper/figure_01/panels_f_g_h/build_us_companion.py)
accepts the bound draft directory with `--draft` and a new destination with
`--output`. Its bundle contains the comparison, standalone SVG, legend, event
and bin tables, and SHA-256 verification. The companion was delivered from the
local visualization workspace because the JOAQUIM figure-library path was
inaccessible. The review uses the existing draft as evidence. Manuscript
placement and selection remain open.
