# Figure 1 US-aligned example heatmaps, 5 December 2026

## 29 December 2026 · Recheck against the corrected cohort

**Run, descriptive companion v02.** [Study, both views and legend](<../../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/supplements/figure-01-us-companion-20261229-v02/README.md>) · [Reconstruction record](<../../../../Processed Data/paper-behavioral-reanalysis/figure-01-us-companion-20261229-v02/manifest.json>) · [All-row verification](<../../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/supplements/figure-01-us-companion-20261229-v02/verification.json>).

The [builder](../../../scripts/paper/figure_01/panels_f_g_h/refresh_us_companion.py) required the same three full acquisition keys in the main panels and the US supplement in [catalogue v05](<../../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v05/panel-fish.tsv>). The [corrected reader](../../../scripts/paper/figure_02/population.py) admitted the same protocol digests and assignments, with 0, 46 and 46 paired training cues for Control, Delay and Trace respectively. The zero-dose Trace example has the complete schedule. The Figure 1 selection specifies the examples. The corrected Figure 2 roster checks their schedule and source identities. The recording ledger flags all three for whole-fish adjudication and blocks release.

The 5 December compact products bind the protocol, raw-source digests, event alignment, stage completion records and recorded 700 Hz runs. The [27 December replay](<../../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/supplements/schedule-and-swimming-20261227-v01/replay.json>) records different frame-activity hashes and matching movement-state hashes. Rebuilding the bins from the compact positive speeds reproduced the archived counts, missing values, log medians and z-scores within an absolute tolerance of 10⁻¹⁰. The independent [integer-clock check](../../../scripts/paper/figure_01/panels_f_g_h/verify_us_companion.py) reconstructed the measurements for all displayed events. The check sampled the frozen rasters in their original H/F/G source order to recover display F/G/H and checked all E strips. The current [fish review](<../../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v05/fish-review.tsv>) leaves the complete processing chain unverified.

An independent reader checked full fish keys, reinforcement, zero-dose status, historical discard scope and the v05 supplement source. The earlier all-trial exports cover only the two November recordings. The US comparison uses authenticated compact products for all three. No membership decision was required to reproduce this descriptive study. The author owns final eligibility and placement.

**Catalogue replay, 29 December 2026.** The saved v02 run uses v05. The [v06 panel index](<../../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v06/panel-fish.tsv>) and [v07 panel index](<../../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v07/panel-fish.tsv>) have the same SHA-256 as v05. The same holds for membership evidence, processing, the fish catalogue, examples and fish review. All three acquisition keys and the zero-dose assignment agree. The whole-fish holds still apply.

Run `.venv/Scripts/python.exe -B -X utf8 scripts/paper/figure_01/panels_f_g_h/verify_us_companion.py --version figure-01-us-companion-20261229-v02` from Analysis with the full Git history. The [catalogue regression tests](../../../tests/test_figure1_us_companion.py) exercise the active index and reject changed evidence. The checker reads the saved builder from commit `1ea0a9f10e5e0c4d9a4c43bc794ad82e9a03f428` and checks its SHA-256 against the [numerical manifest](<../../../../Processed Data/paper-behavioral-reanalysis/figure-01-us-companion-20261229-v02/manifest.json>). It authenticates the updated selector separately. The [saved check](<../../../../Paper Figures/Workspace/Figures/figure-01/assembly/studies/supplements/figure-01-us-companion-20261229-v02/verification.json>) records the original verifier. Its SHA-256 matches the verifier in that same commit.

I ran the integer-clock replay with the catalogue selector set to v06 and repeated it with the live v07 index. Both reports matched the archived fish summaries and artwork hashes. The 189 US events, 7,560 displayed US cells, 10,800 CS cells and 200 linked E colours passed. The [event ledger](<../../../../Processed Data/paper-behavioral-reanalysis/figure-01-us-companion-20261229-v02/us-events.csv>) shows cue overlap in 10 Control, 0 Delay and 46 Trace baselines. All 189 onsets had support. No other US entered a baseline. The original measurements, figures and verification record retain their saved hashes.

## 5 December 2026 · Original comparison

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
