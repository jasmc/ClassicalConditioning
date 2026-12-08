# Superseded 29-fish Delay pool and 5 December timing-gate replay

This verification is bound to the **superseded** snapshot `8093981038bdf28ac1b68ca50a395ed4cc81d4caea7626c749c3aa246ae9a26b`, manifest SHA-256 `1f808d5e3131a29ca18e93ae8cbb9b4eded50c61a67069dc69d68b4f531dab4f`. It is not the final pool under the current QC decision. The separate [F: verification bundle](<F:/Digested Data/paper-behavioral-reanalysis/delay-pool-independent-audit-80939810-v1/>) contains independent executable replays, full-precision per-fish bin and trial values, all 94 source-order timing-gate rows, conditioned-pair rows, undefined-bootstrap counts and machine-readable result.

## Numerical replay

All **88 referenced input hashes**, the snapshot output hashes and the exact manifest were checked. Independently aggregating the per-fish tables reproduced all **7,200** equal-fish pooled means, coverage/node counts, baseline medians, robust scales and z-scores, and all **180** fish-median trajectories, pointwise 5,000-draw whole-fish percentile intervals and defined-resample counts at `1e-12` tolerance. The producing version records NumPy 2.3.5, pandas 2.3.3 and seed 10; the independent replay used those same versions. The selected 29 identities are unique, with 22 Delay and 7 Control. They all retain `pending author adjudication`.

For Delay acquisition CS 40, +2–3 s, the equal-fish centred log-bin mean is **−0.10925993846414099**, with 15/22 fish, baseline median **−0.006536302369734541**, normal-calibrated MAD **0.04649373786299405** and robust z **−2.2094079937626976**. The bin contains 15,400 valid, 3,617 moving and 3,520 positive-vigor nodes. The distinct G-style trial median is **−0.1179148836050598**, 20/22 fish, with pointwise resample interval **[−0.3501439412704279, −0.0474398085142482]**.

There are 64 undefined heatmap cells, all with zero contributing centred fish. **19 nevertheless contain positive-vigor nodes**, because the fish supplying them lack a defined trial baseline; absence of a colour is not equivalent to no movement. For example, Delay CS 15 at +13–14 s contains 236 positive-vigor nodes in `20221125_06`, but no defined centred value. Of finite robust-z cells, 998/3,538 Delay and 562/3,598 Control are beyond the ±2 display range; saved values remain unclipped. There are 22 all-undefined Control bootstrap draws, at CS 16/18/94 (6/12/4 of 5,000); percentiles condition on defined draws. No Delay bootstrap draws were all undefined. These pointwise small-cohort intervals do not establish simultaneous or confirmatory inference.

The 29-fish inventory has 17 labeled historically Used and 12 labeled processed outside the Figure 2A freeze with raw paths in `Excluded` (11 Delay, one Control). Historical labels are provenance for author review; they are neither an automatic current exclusion nor approval of current inclusion.

## Disposition under the updated logged-timing rules

The pool's asserted zero potentially passing outstanding cases used superseded 90–110 ms Train warning logic. Independently rereading all **94 selected raw stimulus logs**, each freshly matching its inventory SHA-256, with source-order event identities and the current author decision shows:

| Test | Result across all 94 | Result in old 29 |
| --- | --- | --- |
| 94 nominal 10 s CS durations, inclusive 9,800–10,200 ms | 93 pass, one flagged | 29 pass |
| Train US 19–64, inclusive 75–125 ms | 83 pass, 11 flagged | 29 pass |
| Identified terminal US >475 ms | 93 pass, one flagged | 29 pass |
| Conditioned actual CS/US source-order pairs, −1,000 ms gap ±200 ms inclusive | 48/48 conditioned maps pass; 46 controls exempt | 22/22 conditioned maps pass; seven controls exempt |

**53 of the 65 unpooled acquisitions pass all four logged-timing tests**: 23 Delay and 30 Control. Their statuses in the superseded inventory are 42 awaiting signal checks, eight checks complete but flagged, two processing and one clock review. Passing these logged-time checks does not establish source identity, onset support, complete tracking, movement, historical disposition or whole-fish inclusion. Conversely, pre-existing flags generated under the narrower Train band do not establish current-rule exclusion. `20240618_01` has a terminal duration exactly 475 ms and fails the strict floor; `20240624_03` has eight logged CS durations far outside the nominal range. Across all 94, 15 fish have at least one of the first 18 short pre-training pulses outside 25–75 ms or with a coarse edge; six are in the old pool. The first 15 are formally priming and US 16–18 pre-training; these are diagnostic early-pulse issues, separate from the training-response decision.

The updated selector and any replacement pool require their own source, behavior, historical-scope and numerical verification. No fish disposition, primary cohort or paper freeze follows from this audit.

As a separate check on the source-order conditioned pair map, every one of the 48 conditioned files was searched for all logged US onsets within 0–20.2 s after each of its 50 Train CSs. Each non-catch CS has exactly its corresponding US 19–64; each of four catch CSs has none in that window. All 2,400 CS checks pass, and the maximum absolute difference between the observed logged US-onset-minus-CS-end gap and the expected −1 s is 39 ms. This is still logged-timing evidence, not proof of physical delivery. The 46 controls are exempt from pairing checks.

Of the 53 unpooled acquisitions passing all current logged-timing gates, 31 are labeled historical `Used` and 22 processed outside the Figure 2A freeze. Eight are already marked `checks complete, flagged` solely with older narrow Train-duration reasons: `20221115_04`, `20221115_07`, `20221116_02`, `20221117_04`, `20221118_03`, `20221118_04`, `20221122_05`, and `20221122_12`. Recheck the retained timing and five-second movement evidence under the new gates; do not infer an author disposition from those historical flags or from their removal.
