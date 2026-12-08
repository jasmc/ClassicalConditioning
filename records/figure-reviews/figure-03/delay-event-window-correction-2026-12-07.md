# Figure 3 Delay event-window correction

The [timing decision](../../../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026) applies to the observational Delay draft. Each trial uses the logged CS onset. The paired endpoint is the logged onset of the matched US. All unpaired and catch trials use the 9 s Delay endpoint. The 100 ms primary analysis uses [−15, −0.10) s and [+0.10, E−0.10) s. The companion uses [−15, 0) s and [0, E) s. Both use the same acquisitions and detector outputs and report overlap with unrelated logged US from the same clock.

The 5 December draft remains a separate retained exploratory version. The corrected Figure 3 draft preserves its Pre (CS 5–14) minus late Train (CS 40–64) fish score and its observed log-median vigor contrast. The draft's arithmetic response-to-baseline ratio is separately available for analysis, with finite zero speed included inside supported bouts. Move to that ratio as a plotted outcome only if the author selects it. Movement percentages use exact detector-valid and moving exposure at each window, including valid quiet exposure in the denominator. The displayed scores exclude a trial with an unrelated US overlapping either measurement window. The tables retain both the unmasked and screened quantities.

The heatmaps use the [standing single-fish median/MAD normalization](../../../docs/paper/decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps) on the saved one-second log-vigor bins. The retained December 5 edition used baseline-centred log-vigor differences with colour limits ±0.25 ln units. Both use the same palette polarity, with positive cells showing greater vigor than the baseline median. This revision uses dimensionless colour limits ±2, as in the reviewed normalized Figure 2 B comparison. The rescaling applies to heatmap cells only.

The observation inventory retains acquisition QC status and source membership. The estimands remain descriptive. The individual learner, cohort adjudication and final score gates remain open.

## Executed Delay observations

The [pinned observation snapshot](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-pooled-observations-20261205-v1/snapshots/81029c7f57a870f747d4eefe45f6f9cf6969b49f1c630eb52f8cd1546095466e/manifest.json>) holds 94 acquisitions, with 44 paired and 37 unpaired control acquisitions eligible for these observations. The [locked run manifest](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-cs-us-event-window-shard-20261207-v1/input-provenance.json>) binds the exact producer receipts, sample digests and 7,290 acquisition-trial rows in [the saved trial shard](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-cs-us-event-window-shard-20261207-v1/trials.parquet>). The pooled source series retain their cohort status. One case, `20221122_03`, uses the retained diagnostic alignment and its sample-level clock review rather than ordinary production alignment.

The reader reproduced all saved legacy 9 s log medians and reconciled positive, moving and valid sample counts with the saved one-second bins. For 75 acquisitions the reader authenticated compact positive-speed exports and exact valid/bout edges. Locked SG support identifies which in-bout nodes carry finite speed, including zeros omitted by the export. One ordinary compact export was cross-checked against the full signal and state grids. The remaining six used authenticated full grids. The range of logged paired endpoints was 8.965–9.038 s across 2,024 paired trial rows. The remaining trial endpoints were 9 s.

The first execution recorded source digests at exit, after the shared module obtained equivalent finite-support helpers and an additional legacy-column fallback. The [locked exact replay](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-cs-us-event-window-shard-20261207-v1-replay.json>) bound its source files and lock before and after the calculation. It used the final shared helpers and matched all 7,290 trial rows, 291,600 bins and 94 acquisition inventory rows from the same authenticated inputs. The canonical union additionally matched cue and paired US identities, baseline and response log medians, their difference, and unrelated US ordinal lists across all 13,500 common Figure 2 and Figure 3 Delay fish/trial/margin rows.

| Late Train arithmetic ratio | Paired Delay | Unpaired control |
|---|---:|---:|
| Scheduled | 1,100 | 925 |
| Defined at 100 ms / at 0 ms / at both | 886 / 888 / 886 | 757 / 761 / 757 |
| Median ratio on common-defined trials at 100 ms / at 0 ms | 0.896716 / 0.900402 | 1.013773 / 1.011910 |
| Crossed 1 on common-defined trials | 12 | 15 |
| Unrelated US overlap at 100 ms / at 0 ms | 0 / 0 | 163 / 166 |
| Defined after unrelated-US screen at 100 ms / at 0 ms / at both | 886 / 888 / 886 | 625 / 624 / 622 |

Across each protocol's full trial schedule, the unmasked arithmetic ratio at 100 ms, at 0 ms and under both was defined on 3,080 / 3,085 / 3,080 paired and 2,521 / 2,529 / 2,521 unpaired trial rows. The paired endpoint excludes the matched US itself by construction. The overlap count describes unrelated pulses that can intersect a measurement window, including baseline pulses.

The corrected plotted log-vigor fish scores have medians +0.1372 ln units (42/44 paired fish) and +0.0076 ln units (35/37 control fish). The movement fish score medians are +1.960 and −0.594 percentage points, respectively (44/44 and 37/37). The trial-ratio division was independently reproduced from the two saved arithmetic means under both margins. The two displayed fish scores were independently reconstructed from the stored trial values and trial ordinals. The heatmap normalization has 5,849 defined fish/trial rows, with minimum positive normal-scaled baseline MAD 0.001113 ln units. Trial plots keep their original ln-vigor estimand even though the heatmap has a normalized colour scale.

## Retained revision

The [updated assembly and legend](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.html>)
read the [canonical event-window ledger](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1/manifest.json>).
The [assembly manifest](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.json>) binds 27 bundle members and five input files. All digests matched after publication. The rendered artwork, atlas samples and the atlas roster were checked. The atlas has one page per observationally eligible fish. The 5 December bundle's 19 recorded member digests also matched.

The [Figure 3 index](../../../docs/paper/figures/figure-03/README.md), [review library](../../../docs/paper/figures/review-library.md#figure-3) and [PC landing](<F:/Analysis + Paper/START-HERE.html>) link both dated Delay drafts. The PC landing's separate 6 December Figure 2 subset link is labelled as retained because its recorded runtime hashes differ from the current checkout. Its own manifest authenticated the linked HTML and legend. The gateway still requires freshness evidence for a current label. The [guarded refresh receipt](<F:/Analysis + Paper/Maintenance/repository-history/2026-12-06-pc-working-storage/reader-refresh-originals-c3xswont/receipt.json>) verifies the published and recoverable original reader bytes.
