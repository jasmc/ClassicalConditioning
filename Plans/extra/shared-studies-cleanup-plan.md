# Shared Studies cleanup and access for future chats

Make the studies folder smaller and easier to browse. A new project chat should find the relevant discussion from the question alone, trace decisions to evidence and recognize what remains uncertain.

## Outcome on 27 December 2026

Start with the [paper topic guide](../../docs/paper/review.md). Both the Analysis and Manuscript discovery checks found the thesis questions, margin rationale and cohort rules. The guide links directly to the pilot because the historical audit uses an old drive path. See the [link and placement checks](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/discovery.json>).

- The [inventory](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/inventory.csv>) covered 1,312 files in 27 top-level entries. The [final check](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/final-checks.json>) found 1,194 files in 20 entries. Files elsewhere in the workspace are outside these counts.
- Removed the working copies of two October Nature notes and the paper agenda, their three library copies and five empty logs. The archived notes match exactly. Six empty logs retain distinct names and hashes in the record and share one empty file for historical recovery.
- Moved 110 files to [operational history](<../../../Paper Figures/Recovery/Scientific Archive/repository-history/shared-studies-operations-202610>). Use the [path record](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/disposition.json>) for old bookmarks. Trace file lists document transfer checks and the response window used for the rebuild. The script audit distinguishes reusable helpers from dated commands. The storage audit separates historical handoffs from recovery inputs. None of those October recommendations approves a current deletion.
- The [28 December cleanup](shared-studies-retention-and-panel-reviews.md#figure-1-and-shared-studies-dependency-review--28-december) retired the 17 October audit files and the intermediate HTML requirement. Use the [recorded dispositions](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-26-storage-disposition-review/>).
- Keep the detector review with its [frozen evidence](../../records/frozen-analyses/shared/bout-detector-20261204/manifest.json). Working scripts still read local inputs. Maintain the Figure 3 hold and the Figure 2 evidence dependencies from [Plan 20](../20_ANALYSIS_CODEBASE_CLEANUP.md#item-16--shared-studies-shortcuts).
- The [trial](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/trial-checks.json>) and final checks verified 121 affected lookups and unchanged viewer selections. Seven existing Figure 1 E/F direct links remain unresolved. The active package check covered the reading files and viewers. It did not rebuild scientific outputs or audit every unrelated external asset.
- The deleted files totalled 55,246 logical bytes. Moving files reorganized the workspace. The new storage manifest and audit records used more space than deletion recovered.

## In scope

- Review every file in [Shared Studies/studies](<../../../Paper Figures/Workspace/Shared Studies/studies>). Use text for scientific content and file records for dependencies. Leave figure content out of the review.
- **Find material automatically by topic.** A chat starting in Analysis or Manuscript should reach the relevant notes without a folder path, previous conversation or full reading list.
- **Summarize older studies by topic.** Surface useful findings, reasoning, caveats and unresolved questions as short, paraphrased bullets. Follow source links for verification or deeper investigation.
- **Organize the files themselves.** Aim for one working copy per active study. Identify which originals can leave the folder and which files can be deleted without losing evidence. Get a decision on each group before moving or deleting anything.
- **Update dependent tools and records.** Include scripts, registries, guides, viewer links and tests needed to retire obsolete paths. Preserve immutable historical records.
- **Prevent new clutter.** Finish by making the rules for future writes part of the project workflow and testing them from both checkouts.

## How a chat finds the right record

Use the existing [paper review guide](../../docs/paper/review.md) as the topic map. Follow the [one record per subject](../../docs/project-maintenance/analysis-and-paper.md#one-record-per-subject) rule. Keep each point in one place and link to it from the guides that need it.

| Example request | Route | What the chat should distinguish |
| --- | --- | --- |
| What should we discuss about learning? | [Writing notes](../../../Manuscript/docs/notes.md) or paper review → [thesis discussion](<../../../Paper Figures/Workspace/Shared Studies/studies/thesis-discussion/study.md>) | Ideas from Chapter 3 and the General Discussion still need checking against current results. |
| Why use a 100 ms margin? | [Timing decision](../../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026) → [pilot evidence](<../../../Paper Figures/Workspace/Shared Studies/studies/2026-12-04-stimulus-timing-margins/100ms-three-assays/study.md>) | Separate the primary rule from the sensitivity check and the reason for testing it. |
| How do we decide which fish qualify? | [Eligibility plan](../02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) → [review worksheet](<../../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>) | Separate approved rules from open thresholds and individual decisions. |

Read the paper review guide directly. The [study registry](../../docs/paper/study-sources.json#L206) also uses its path to retrieve the older paper review agenda. Test the guide and the [registered source lookup](../../tests/test_study_sources.py#L27) separately. Historical readers now retrieve the verified archive source.

## Folder decisions

Use the [existing project locations](../../docs/project-maintenance/structure.md#routing-generated-outputs). Avoid a second catalogue or an archive inside the working folder.

| Material | Treatment |
| --- | --- |
| Active studies | Keep each study’s editable notes and required assets together under its topic. Keep stable paths such as `thesis-discussion/` and `fish-discarding-review/`. Make the local README a short pointer to the topic guide. |
| Older scientific discussions | Carry useful points into the relevant record once. Remove redundant working copies after verifying the exact retained source and updating its readers. If unique evidence still needs a home, propose the existing Scientific Archive. |
| Cleanup reports, inventories and transfer logs | Check which are historical maintenance records and which are live inputs. Route the former to Maintenance Records when needed. Review duplicates and empty files for deletion. |
| Generated copies and superseded drafts | Propose deletion where a retained copy or tested rebuild covers everything needed. Check for manual edits, unique discussion and links first. Avoid making a new archive copy by default. |
| Protected or unresolved material | Keep frozen packages, active manifests, files under review and unique evidence intact. Separate the frozen detector package from working comparisons before assessing duplicates. Record what blocks each change. |

The [six editorial copies](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/review.json>) were retired after checking [Plan 20, items 5 and 6](../20_ANALYSIS_CODEBASE_CLEANUP.md#item-5--nature-guidance-consolidated) and updating the registry and library. Presentation files and archived snapshots remain unchanged.

## Approved procedure

1. **Check coverage.** Compare the live folder with the [existing catalogue](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/files.csv>). Account for additions. Review everything under `studies/`. Treat sibling folders as dependencies. Respect [Plan 20’s navigation decisions](../20_ANALYSIS_CODEBASE_CLEANUP.md#item-16--shared-studies-shortcuts).
2. **Preserve useful knowledge.** Map each study to its current subject. Capture unique points, conflicting accounts and missing evidence before retiring anything. Distinguish accepted decisions from exploratory work. Link to a source that will remain accessible.
3. **Connect the guides.** Check the path from both checkouts’ startup instructions through the [paper guide](../../docs/paper/README.md). Fill missing topic links. Confirm each study’s recorded file hash and reading route, including the thesis note. If a chat cannot find the map unaided, add a short instruction at the relevant entry point.
4. **Test with fresh chats.** Try the questions above from each checkout without giving paths. Check the source reached, the status of the answer and the evidence cited. An unrelated request should skip the studies.
5. **Present decisions by group.** List exact files, sizes, proposed destinations, recovery evidence, affected readers and what would be lost. Check the registry, scripts, hard links, frozen analyses and viewers. Distinguish files ready for removal from those needing changes to readers. Record unresolved items.
6. **Apply approved changes in small groups.** Verify recovery and capture the starting state. Migrate affected scripts, registry entries, manifests and links together. Preserve historical lookups. Run the relevant tests before publishing new paths. Run the [viewer and recovery checks](../../docs/project-maintenance/storage.md#paper-figure-cleanup-checks) with the old paths temporarily absent and again after publication. Check direct links, version selectors, saved bookmarks and scripts. Restore the group if a check fails.
7. **Verify the result.** Repeat the topic tests. Reconcile every original path with a retained location, approved deletion or documented hold. Show the folder before and after, files moved and deleted, actual space recovered and unresolved dependencies.
8. **Set the rules for future chats.** Use the cleaned folder to check the rules below against real examples. Publish them in the existing project instructions and test them before closing the cleanup.

## How future chats should save work

Keep one set of instructions in the [study policy](../../docs/project-maintenance/review-artifacts.md#panel-study-and-discussion-folders). Correct its older Windows path example. Link to it from the [shared startup procedure](../../docs/project-maintenance/analysis-and-paper.md#start-with-the-requested-work) and the short folder README. Check that the instructions work from Analysis and Manuscript even if startup hooks are disabled.

1. **Decide whether anything needs saving.** Leave quick explanations in chat. Put a distinct comparison in the [existing comparison log](../../docs/project-maintenance/analysis-and-paper.md#markdown-comparison-log). Keep approved decisions with their scope and evidence in the decision record.
2. **Look for an existing topic first.** Search the guide and existing studies by scientific question, including alternate names. For a requested update, reread the current source, check for concurrent edits and add only new points. Preserve manual notes. Skip unchanged material.
3. **Create a shared study only for a requested, lasting discussion that spans scopes and has no suitable home.** Use `Shared Studies/studies/<topic>/study.md`. Choose a stable topic name. Avoid a new folder for each chat, date or revision. Keep only required supporting files with the study. Add HTML only when requested or required by a reader.
4. **Route other outputs to their owners.** Single-figure studies belong with the figure or panel. Shared artwork and layout comparisons use `Shared Studies/cross-figure-reviews/<version>/`. Numerical runs go to Processed Data. Audits and cleanup logs go to Maintenance Records. Follow the [routing table](../../docs/project-maintenance/structure.md#routing-generated-outputs) for other cases.
5. **Verify the write.** Check the proposed destination before writing. Reopen the result, verify sources and links, refresh the registered identity and reading route where applicable, and record the receipt. Confirm that another chat can find the note. Review redundant drafts separately before removing anything.

### Checks before closing

- Extend the [location check](../../scripts/maintenance/check_work_locations.py#L71) and [tests](../../tests/test_work_locations.py#L24) for new writes. Reject loose study reports and misplaced outputs. Keep the managed README, valid topic paths and historical readers working. Use topic review to catch duplicate subjects that a path check cannot detect.
- Test a follow-up to the thesis discussion and a repeated request. Both should select the existing topic. Repeating the same information should create no new file or duplicate bullet.
- Test a new shared discussion, a panel note, a layout review, a numerical run, a cleanup log and a quick question. Verify the destination or the decision to save nothing. Use isolated tests and read-only routing exercises to avoid leaving test files in the live collection.
- Report which checks passed, any exceptions and where future chats can find the rules.
