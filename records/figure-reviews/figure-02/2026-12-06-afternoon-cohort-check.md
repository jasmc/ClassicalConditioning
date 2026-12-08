# Figure 2 cohort check, 6 December 2026

Reviewed 2026-12-06 16:28 UTC. The 15:33 UTC untreated-assay snapshot contains 361 acquisitions. All 308 previously passing rows match the earlier snapshot field for field. The selected figure uses 289 unique fish and 314 assay memberships. The producer receipts and both saved numerical products were rehashed for every included fish (289 receipts and 578 compact tables).

Earlier acquisition snapshot SHA-256 `6a07f10a2d86f4295ef0b3b6bba8e10acedef0850976318346a34f2b9fbad008`. Latest acquisition snapshot SHA-256 `b5a572a8ae9d4ad8409477c248583268d422f9d95d78ef3f86b0deacb774f0ed`. Selected figure lock SHA-256 `19a3f71aeca1dcce3fc4ae2a36ec534c10bf2331ad566e88b078112a0da27030`.

The latest catalog records completed checks for 30 fish previously awaiting signal checks and two previously processing. All 32 were flagged. The current totals are 308 passing, 48 flagged and five in clock or camera review. Among the 308 passing fish, 18 are excluded by the raw-run date criterion and one has a diagnostic-only clock result.

| Fish | Previous status | Current QC finding |
|---|---|---|
| 20221116_11 | awaiting signal checks | Training US duration: 33 (72 ms) |
| 20221117_07 | awaiting signal checks | Training US duration: 49 (72 ms) |
| 20221124_03 | awaiting signal checks | Training US duration: 21 (139 ms) |
| 20230307_07 | awaiting signal checks | Training US duration: 21 (128 ms) |
| 20230310_01 | awaiting signal checks | Training US duration: 31 (71 ms) |
| 20230310_03 | awaiting signal checks | Training US duration: 41 (54 ms), 59 (69 ms) |
| 20230310_04 | awaiting signal checks | Training US duration: 58 (128 ms) |
| 20230310_09 | awaiting signal checks | Training US duration: 58 (53 ms) |
| 20230314_11 | awaiting signal checks | Training US duration: 31 (74 ms) |
| 20230315_05 | awaiting signal checks | Training US duration: 42 (49 ms) |
| 20230315_08 | awaiting signal checks | Training US duration: 42 (67 ms) |
| 20230315_10 | awaiting signal checks | Training US duration: 28 (52 ms) |
| 20230316_08 | awaiting signal checks | Training US duration: 47 (53 ms) |
| 20230419_12 | awaiting signal checks | Training US duration: 43 (73 ms), 53 (73 ms) |
| 20230420_10 | awaiting signal checks | Training US duration: 23 (57 ms) |
| 20230421_10 | awaiting signal checks | Training US duration: 52 (74 ms)  /  Unsupported, incomplete or quiet US windows: 19, 20, 39, 40, 50, 64 |
| 20230425_08 | awaiting signal checks | Training US duration: 42 (50 ms) |
| 20230516_03 | awaiting signal checks | Training US duration: 33 (71 ms) |
| 20230516_06 | awaiting signal checks | Training US duration: 26 (68 ms), 59 (3 ms) |
| 20230516_12 | awaiting signal checks | Training US duration: 24 (48 ms) |
| 20230517_01 | awaiting signal checks | Training US duration: 23 (131 ms), 25 (141 ms), 44 (134 ms) |
| 20230517_10 | awaiting signal checks | Training US duration: 63 (128 ms) |
| 20230803_05 | awaiting signal checks | Training US duration: 44 (72 ms) |
| 20240618_01 | processing | Training US duration: 26 (19 ms), 32 (154 ms), 37 (17 ms), 48 (129 ms), 50 (12 ms), 56 (160 ms)  /  Terminal duration: 79 (475 ms) |
| 20240618_02 | processing | Training US duration: 20 (74 ms) |
| 20240618_08 | awaiting signal checks | Training US duration: 59 (59 ms) |
| 20240621_03 | awaiting signal checks | Training US duration: 49 (126 ms) |
| 20240703_07 | awaiting signal checks | Training US duration: 29 (74 ms), 31 (71 ms), 61 (69 ms) |
| 20250714_02 | awaiting signal checks | Training US duration: 32 (71 ms) |
| 20250715_04 | awaiting signal checks | Training US duration: 20 (55 ms), 55 (74 ms) |
| 20250715_05 | awaiting signal checks | Training US duration: 52 (53 ms) |
| 20250715_09 | awaiting signal checks | Training US duration: 34 (128 ms) |

All 32 changed acquisitions have matching producer receipt hashes and completed routine pipeline records dated 6 December. The separate Delay inventory export only summarizes an existing snapshot. MK-801 zero-dose checks reuse catalog acquisitions, and positive-dose runs are outside the untreated scope of Figure 2. The puromycin queues supply no additional eligible untreated recordings. No raw triplets were opened or processed.

## Independent check of the cohort statement

A [fresh Codex chat](thread://01a24d50-074d-7953-a80e-1a02cab1e372?hostId=local) independently recovered the roster and matched its memberships to the saved fish-trials table. All 25 controls in the 10 s Trace assay also appear in the 3 s Trace assay. The identity used for counting fish is the recording ID. The contribution table shows seven Delay memberships without an eligible block-panel observation in D, two in E for 3 s Trace, and one in F for 10 s Trace. These findings support the presentation roster counts. Sample sizes for individual statistics depend on eligible observations, and whole-fish adjudication remains pending.

Repeat the digest and count checks with `python -m scripts.reviews.check_figure2_cohort_claim` from Analysis. The independent panel coverage check used the presentation's saved contribution table separately.

A separate reviewer followed the locked source bindings and rehashed all 289 selected producer receipts and 578 compact numerical tables. All 867 hashes matched. This verifies the identities of the saved inputs used in the review.
