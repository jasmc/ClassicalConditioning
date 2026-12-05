# Terminal viability evidence · 5 December 2026

The [author decision](../../../docs/paper/decisions.md) applies to an identified terminal pulse in the selected stimulus log. Duration is strictly greater than 400 ms. Automatic passage also requires supported onset, valid tracking throughout the five-second half-open window and detected movement overlapping that window. [Plan 02](../../../Plans/02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) owns whole-fish adjudication.

## What changes in the review inventory

One row per physical acquisition gives 361 candidates across 393 assay memberships. The catalog identified 318 acquisitions (350 memberships) with the full standard schedule, 94 CS, 79 US and no partial reinforcement. For each of these, the audit hashed the selected D: log, parsed its events, checked the counts and joined US 79 back to every applicable historical membership row by onset, duration and source digest. Fourteen selected logs in this group are catalogued as corrected working logs. Recorded duration ranged from 475 to 522 ms. All 318 clear the current duration criterion. The historical inclusive 490–510 ms band flagged eight distinct acquisitions, each with a single membership.

| Acquisition | Logged ms | Available terminal evidence |
|---|---:|---|
| 20221118_07 | 487 | Signal review pending |
| 20221122_05 | 517 | Pass, 3,500 valid nodes and 1,033 moving |
| 20221125_06 | 516 | Signal review pending |
| 20230306_11 | 516 | Signal review pending |
| 20230419_10 | 481 | Pass, 3,500 valid nodes and 1,403 moving |
| 20240610_07 | 485 | Signal review pending |
| 20240618_01 | 475 | Signal review pending |
| 20240626_01 | 522 | Signal review pending |

For `20230419_10`, I also shifted the five-second window on the *same current movement mask* from current onset grid ID 8,234,985 to 8,234,958, the ordinal reported by the historical marker replay. This moves the analysis window 27 grid nodes earlier (38.57 ms). The 27 nodes entering and the 27 leaving the window were all supported and quiet. Both windows contained 1,403 moving nodes from the same four bouts, IDs 8254–8257. This checks sensitivity to marker placement with the signal held fixed. Historical detector output was outside this comparison.

Across the 318, **37 acquisitions** (40 memberships) had completed retained signal evidence in the sentinel or QC directories. All 37 pass this terminal check. Five were moving across onset, verified from the same supported bout ID on the last pre-onset and first in-window nodes. The other 32 show movement in-window without a bout crossing that pair. For the other 281 standard acquisitions the run did not establish window support and movement. For the remaining 43 candidates the terminal role was left pending, including 37 partially reinforced acquisitions and six with other schedule or count differences. This screen assigns no whole-fish inclusion or exclusion.

The [per-acquisition table](<F:/Digested Data/behavioral-reanalysis-review-20261204/terminal-rule-audit-20261205/terminal-by-acquisition.csv>) includes source paths, pulse bounds, support, ongoing movement and trace locations. The [replay](<F:/Digested Data/behavioral-reanalysis-review-20261204/terminal-rule-audit-20261205/audit.py>) reads the original review directory without modifying its receipts. It joined selected source hashes to the recording's saved source receipt and global hash ledger for signal checks. For compact bundles it authenticated the pulse table, sparse signal, clock, edge sidecar and source receipt against the file inventory. For full bundles it recomputed counts from the saved movement state. Camera and tracking hashes on D: were not recomputed across the roster.

For integer logged onset relative to epoch, the first included grid ID is the ceiling of onset in ms multiplied by 7/10. The first excluded ID is computed the same way at onset plus 5,000 ms. Their difference is exactly 3,500 across all ten integer-ms phase residues. Independent counts of valid and moving grid nodes and their edge status agreed with all 37 retained pulse rows. Synthetic duration checks covered 399, 400, 401 and 800 ms, alongside quiet, incomplete and unsupported windows. A fully observed quiet window routes to personal trace review. Movement with incomplete tracking remains unresolved. Zero real quiet windows in these 37 supplies no estimate of the prevalence among the remaining candidates.

## Consumers of the old rule

| Route | Finding and consequence |
|---|---|
| [F: pulse-list builder](<F:/Digested Data/behavioral-reanalysis-review-20261204/list_pulses.py:20>) and [catalog builder](<F:/Digested Data/behavioral-reanalysis-review-20261204/review_catalog.py:55>) | The first evaluates inclusive 490–510 ms and writes the pulse CSV. The second propagates those flags, counts and policy name into the catalog. A catalog-based packet or candidate sheet inherits the old fields. |
| [Ten-fish verifier](<F:/Digested Data/behavioral-reanalysis-review-20261204/verify_ten_fish_qc.py:171>) and [expanded supervisor](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure_inputs_qc_batch.py:87>) | The supervisor calls the verifier's window function and persists its duration-flag count. For 20221122_05 the expanded verification says three duration flags. Two Train pulses, 88 and 89 ms, still trigger the provisional Train warning. Terminal US 79 at 517 ms accounts for the third. The old flag only affected reporting in the inspected code. |
| [Review index](<F:/Digested Data/behavioral-reanalysis-review-20261204/review_qc_batches.py:62>) | Independently recomputes terminal warnings using duration ≤400 ms and inspects onset, coverage and motion. Its link to the ten-fish verification can expose an older flag policy alongside the current page. |
| [Review packet builder](<F:/Digested Data/behavioral-reanalysis-review-20261204/build_review_packet.py:11>) | Copies old catalog and pulse fields to the packet and per-assay sheets. The ±5/±10 ms table is a descriptive summary of proximity to nominal duration. Saved packet sources and old receipts document the policy in force at generation. |
| [Routine assessment](../../../src/classical_conditioning/analysis/discarding.py#L175), [legacy proxy](../../../src/classical_conditioning/analysis/inference/panel_g_legacy.py#L97) and [original helper](../../../legacy/scripts/1_Preprocessing_IndividualFishPlotting_ProtocolPlotting_Discarding.py#L1484) | Inclusive 0.4 s/400 ms and the historical last-observed-US and bout-window semantics remain reachable as exploratory or historical checks. The ordinary pipeline publishes observation evidence. These paths do not apply the new primary terminal decision. |
| [Nominal protocol check](../../../src/classical_conditioning/ingestion/protocol_verification.py#L123) | The ordinary verifier warns for any departure from the programmed 500 ms. Its configured tolerance is zero. It correctly preserves a nominal-duration warning for the 481 ms example even though the terminal check passes. |

The active review scripts inspected were the F: generation tools and their imports, plus the Analysis Python sources, legacy scripts, tests and scoped Paper sources. The versioned table supplies corrected evidence now. A future batch still needs its verifier and catalog routed to the current rule under a new generation identity. Historical evidence remains available for replay. Train tolerance, latency and primary membership await their separate reviews.

An independent reviewer recounted the table and reproduced valid and moving node counts from Parquet for both newly passing windows. The 37 evaluated windows comprise 32 compact cases, two other full QC cases and three standard-schedule sentinels. Source fingerprints for the audit inputs are catalog `ed8797ddd33539b4afafc5c97407a585d8644797d1bb1a4f1a49e55246caecc2`, global hash ledger `489ab0f7574e854aea7c5d942641a7a087c92a2662ce70a2139223b4a0e759fa` and historical pulse list `86c52ef7c9c1db905ee8ec601d4bda1f4968f68faa57f6fb776b2ac677056b3a`. The output CSV SHA-256 is `76f3c374d333a627b7d0c127d797a1d8651e401eb5f656cadb222207e6c4f739`.
