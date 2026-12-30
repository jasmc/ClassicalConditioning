# Acquisition and behavior synchronization for 20240910_02

For this 15-plane top recording, show which TIFF pages belong to each logged cue, which contain usable fluorescence and how certain the mapping is. This supports the [regional comparison during conditioning](../../docs/paper/decisions.md#imaging-during-conditioning). Tracking individual neurons across visits is optional.

**Review sequence agreed with Joaquim.** Reconstruct the behavior clock and test the first TIFF image, then compare one whole conditioning cue under both candidate origins. The full recording now has a comparison under both origins, including all 15 slots and 14 additional cues. No response definition or final phase has been adopted.

## In scope

- Migrate the legacy acquisition and synchronization logic step by step. Compare the relevant versions with the current readers and check each interpretation against the original files, read-only.
- Keep the existing behavior clock, event IDs, cue and reinforcement intervals, and behavior outputs unchanged. Start with whole cues.
- Treat a galvo peak as the start of an image under the working assumption. Check which return maps to the first saved page separately. Preserve plausible alternatives and uncertainty.
- Keep timing, PMT blanking, recorded plane movements and anatomical assignment distinct. Retain signed Z and stack indices where supported.
- Use a fresh independent reviewer at each step. Explain discrepancies and proposed fixes, and keep the catalog, fish and experiment Markdown, and [Plan 11](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#current-migration-status-and-next-comparison) current as evidence changes.

## First checkpoint for review

**29 December 2026 · first checkpoint reviewed.** Joaquim approved checking the behavior clock and first TIFF image. The [raw rerun](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/manifest.json>) reproduces all 280 behavior boundaries. The [recording note and images](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/20240910_02.md#behavior-clock-and-first-image>) explain the [legacy calculation](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/methods.md#startup-method>), the page 4 and 5 alternatives, [conditional support](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/pages.csv>) and PMT trend. The [catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/top-startup.tsv>) carries the first ten rows. See [review findings](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#behavior-clock-and-first-image-for-20240910_02). Keep the observed +407 ms transient as a candidate, no behavior link for the first page, and no inferred times for pages 2 and 3. No new cue trace or production adoption at this checkpoint.

**Agreed comparison.** Carry page 4 as the leading assignment and page 5 as the sensitivity check into one whole cue. Keep the plan open for remaining decisions.

**What the existing pilot suggests.** In the [exploratory run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/manifest.json>), time zero is the first nonempty LabVIEW sample. Page numbers start at 1. The [clock comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/corroboration.json>) places the startup peak 9.165 s after the first camera receipt and 12.790 s before the fitted capture reference under the provisional one-hour conversion. The camera can already be sending frames while the fitted clock still lacks support.

| Observation | Working interpretation to verify |
| --- | --- |
| Startup peak at +407 ms | Candidate marker for page 1. Preserve the observed time and the legacy backfilled estimate separately. |
| First regular upward crossing at +1,903 ms | The [pilot comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/origin-comparison.csv>) favors page 4. Retain page 5 as an alternative. Both bracket all 66 reinforcement events before drift correction, so PMT blanking alone cannot decide. |
| Pages 2 and 3 | Keep the pages. Mark their times unresolved unless the original data support a specific marker. |

### Migration steps and review boundary

1. **Verify the recording.** Match the full fish key, camera, tracking, stimulus logs, LabVIEW feedback and TIFF to the pilot sources. Check file identities and units. Flag missing or inconsistent inputs before using them.
2. **Reproduce the behavior clock.** Reuse the [existing capture fit](../../src/classical_conditioning/preprocessing/frame_clock.py). Identify its supported frame range. Compare raw receipt times, fitted times and logged events. Test that enabling imaging leaves the same behavior records and times.
3. **Replay the legacy first-page calculation.** Trace the relevant code versions on the same input. Show which peaks were observed, skipped or backfilled. Compare the legacy estimate with the startup signal and the spacing and count of regular returns across the full recording.
4. **Test each assignment independently.** Check the early TIFF pages, the brightness change within page 2 and the last recorded return. Use PMT blanking across the session to check relative drift. Distinguish a consistent page order from proof of the exact scan phase.
5. **Stop for review.** Present the aligned startup traces, early TIFF images and a short table of page numbers, candidate times, behavior support and unresolved alternatives. Include a repeatable migration test, reviewer findings and links to the run, catalog and updated recording and experiment notes.

**What counts as success.** Another reader can reproduce the comparison and see why each proposed time is supported or unknown. A page may have a candidate galvo time and still lack a supported behavior frame. Keep that page with an empty behavior link. Explain any difference from the legacy result before adopting a change. A unique first-page assignment is not required for this review.

## One complete conditioning cue

**29 December 2026 · comparison complete.** [CS 45 and US 37](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/20240910_02.md#conditioning-cue-45>) form the first archived reinforced target. [All 160 images](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/archive.csv>) reproduce the historical read, including its byte offset error. Fifteen common complete pages remain outside blanking, with an approximately half-second timing difference between models. Page 4 better matches the remembered protection delays. Keep both origins. The plane and drift-correction logs end before this cue. [Evidence and reviewer findings](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#one-reinforced-cue-for-20240910_02) · [catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/top-cue-45.tsv>).

## Compare CS 5 and CS 45

**30 December 2026 · comparison complete.** The [paired images](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v01/top/20240910_02.md#cs-5-and-cs-45>) compare the same nominal slot under both assignments. CS 5 has no logged pulse. Only the pulse in CS 45 defines the common 8.996 s comparison boundary. The first 15 clear physical pages per cue that finish before that boundary in both models show overlapping tissue. Their centers differ by about 100 ms across visits. The stack favors index 26 for CS 5 and 25 or 26 for CS 45. The historical absolute brightness check would discard nine early images that the archive kept. Carry these uncertainties forward. [Comparison and review](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#cs-5-and-cs-45-in-20240910_02) · [Run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/manifest.json>) · [Catalog rows](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v01/top-cue-pair.tsv>).

## Complete slot 1 with CS 6 and CS 46

**30 December 2026 · comparison complete.** The [four trials](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v02/top/20240910_02.md#four-trials-in-slot-1>) show overlapping tissue. The displacement learned on CS 5 and 45 carries to CS 6 and 46. The stricter shared interval is 0.843–7.613 s. Keep the two clock assignments, separate depth estimates and missing fluorescence. The archived mask accepted a scan with 56 gated rows. Variable trial lengths, repeated pages, a different onset classification and mixed PMT scans must all survive the migration. [Evidence and review](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#four-trials-in-slot-1-of-20240910_02) · [Run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/manifest.json>) · [Catalog rows](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v02/top-slot-1.tsv>).

## Full recording under both origins

**30 December 2026 · reviewed.** [Every cue and image comparison](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v04/top/20240910_02.md#full-recording>) · [Plan 11 comparison](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#full-recording-of-20240910_02) · [Physical evidence](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/manifest.json>) · [Historical windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-02-20261230-v01/windows.csv>) · [Catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v04/top-session-planes.tsv>).

Replaying the raw behavior and feedback reproduced the saved startup tables. The migration now preserves every cue and US, the actual historical groups, both sets of page intervals and explicit missing-signal flags in the review output. The 15 planned positions recur in order. The independent XY comparison favors nearby fields for slots 12 and 13, with CS 27 sensitive to the time window. Preserve both visits and signed Z. No trial was dropped or reassigned.

**Proposed next steps**

1. [Both assignments tested on 20240910_03](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#full-recording-of-20240910_03). Investigate differences in tissue across visits before combining regions. Compare downstream behavior-only scores when available. Resolve support by time rather than matching image ordinals.
2. Review the usable time and anatomical precision needed for regional comparisons before adopting a timing model or acceptance limits. Then test other recordings. Keep cell identity optional.

## Open questions for the later cue analysis

- Which timing and coverage limits, if any, should determine acceptance? Keep the measurements visible before choosing cutoffs. The first review can proceed without a cutoff.

## Planning references

[Behavior clock and first image](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#behavior-clock-and-first-image-for-20240910_02) · [Whole-cue coverage](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#whole-cue-coverage-in-the-first-top-recording)
