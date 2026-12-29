---
name: chat-artifact-review
description: Record Analysis + Paper outputs and review a specific chat before archiving. Use for handoffs, "what did this chat create?", misplaced code, data, figures or clutter, and cleanup recommendations.
---

# Chat artifact review

Use the project interpreter from the Analysis root. The helper is `.agents/skills/chat-artifact-review/scripts/receipts.py`. It records compact receipts in one SQLite ledger under the active project home (F: on the author's PC), at `Analysis + Paper/Paper Figures/Recovery/Maintenance Records/chat-artifact-review/`. On an unavailable mount, list the unrecorded outputs in the chat or handoff. Never fabricate a replacement mount.

## Review a chat before archiving

Check each delivered path against [folder roles and naming](../../../docs/project-maintenance/folder-roles.md), including ignored and external work. Report unassigned destinations, naming conflicts and the responsible reader. A finding alone never authorizes relocation or deletion.

Start read-only from Analysis. Use the current chat or add `--chat ID` for another chat. The compact view is a first pass. Use the same command with `--json` to inspect exact members, evidence, Git state, unresolved paths and digest groups.

```text
.venv/Scripts/python.exe -B -X utf8 .agents/skills/chat-artifact-review/scripts/receipts.py closeout
```

On the author's PC this checks the enrolled F: home without the historical resolver. It reads the idle ledger, checks direct writes, expands receipt manifests and discovers matching `chat` fields in `Paper Figures/Recovery/Maintenance Records/repository-history/*/manifest.json`. Local receipts are self-reported. Check them against successful actions. Their presence does not repair the ledger. The helper also lists unassigned siblings in those folders and current Analysis Git changes. A member can be a retained input. A path match does not establish who made the current edit.

The default per-file hash limit is 64 MiB. Increase `--hash-mib` only for permitted, relevant files. Report skipped checks. Do not follow excluded paths. If the author forbids access to a disk, skip any resolver, catalogue scan, location check, receipt writer or test that could probe it, even for metadata. Use permitted local evidence and mark gaps.

Reconcile successful chat writes, child jobs, commits, ignored outputs in known destinations and off-repository work with the report. Check earlier receipts and later removal records before calling an absent file lost. Check retries against the actual successful command and retained inputs. Do not reconstruct retired analyses to satisfy obsolete readers when the author accepted loss of replay. Use the experiment and pipeline names in the current plan. Keep unrelated work separate.

For chats with Manuscript outputs, follow the sibling's `AGENTS.md` for ownership. The draft selector `Manuscript/variants/delay-trace/manifest.json` is a configuration file. Closeout checks its recorded hash without following replacements. It identifies receipts for `Manuscript/build/main.pdf` and `Manuscript/build/delay-trace.pdf` separately. Compare the proofs actually produced with the command, source revision and hashes. Record only verified outputs of this chat. A matching PDF alone cannot establish that the current text built successfully. Leave unrelated drafts alone. Closeout never builds or publishes a draft.

Give a short handoff with these headings, grouping large inventories by purpose and linking exact evidence. Say which areas were unchecked.

1. **Completed work** — outcomes and evidence, separating attempted work from successful writes.
2. **Permanent deliverables** — what to keep, where it belongs and who uses it.
3. **Code** — committed, staged, modified, untracked and ignored work. Separate other writers and uncertain attribution.
4. **Data and figures** — runs, panels, studies, galleries and shared inputs. Protect raw data everywhere, latest runs, frozen and current figures.
5. **Misplaced artifacts** — compare with [output routing](../../../docs/project-maintenance/structure.md#routing-generated-outputs). Give the intended destination and affected links before proposing a move.
6. **Possible clutter** — distinguish caches, helper retries, duplicate bytes and deliberate copies. Give a keep, hold, move or proposed deletion recommendation, evidence, size, dependencies and loss. Hash matches alone give no authority.
7. **Outstanding work** — conflicts, missing evidence, pending jobs and decisions with an owner or next check.
8. **Chat readiness** — ready, ready after cleanup, or blocked. Explain the reason. The helper cannot certify completeness. An optional cleanup can remain open if its handoff is durable. Readiness never authorizes chat archiving or file changes.

Before declaring a chat ready, follow [Maintain the reading guide](../../../docs/project-maintenance/analysis-and-paper.md#maintain-the-reading-guide). Compare the chat’s actual changes, including external files, with the affected chapters, review queue and dated change entry. Check `guide_review` in the JSON report and use `--milestone` before publication. Report updated pages or why none were affected, any overdue review and the owner of each gap. A material undocumented change blocks readiness until corrected or explicitly handed off with its evidence and next step. A read-only review cannot edit the guide or authorize archiving.

## Record as work happens

Before recording a publication manually, check whether the producer already registered its manifest under the initiating chat. On receipt failure verify the committed digest and record the existing manifest without rerunning the producer. After creating or modifying any unrecorded durable deliverable, record its exact output path and evidence from this chat. For a many-file publication, record its manifest with member hashes and identify the bundle. Retain the producer, inputs, environment lock, command/run identity and any presentation or science decision in the owning manifest. Distinguish a saved-view rebuild from a model refit. Use a short description and exact pointers. Keep transcripts, credentials and unrelated user paths out of the ledger.

```text
python .agents/skills/chat-artifact-review/scripts/receipts.py record --operation created --evidence "producer and run or action that wrote this file" --group "Panel preview" path/to/output
python .agents/skills/chat-artifact-review/scripts/receipts.py report
```

The current chat ID defaults from `CODEX_THREAD_ID`. Use `--operation modified` for pre-existing files and `--before-sha256` for a known starting identity. Use `observed` for possible associations. Record completed background publications under their initiating run when evidence supports attribution. A write receipt records authorship evidence and observed bytes. It grants no cleanup authority.

### Reconcile historical repository receipts

Only when reconciliation is requested, inspect `closeout --json` first. For an omitted write by this chat, verify the exact bytes against its producer and use `record`. For a path later changed by others, verify the earlier version in Git or the original receipt, the subsequent change and the current hash. For an absent path, verify the approved retirement or rename and retained evidence. Leave uncertain cases open.

Use `receipts.py reconcile --original-sha256 HASH --state STATE --evidence "revision and disposition" PATH` for one direct receipt in Analysis or Manuscript. Supply the latest local receipt hash, an absolute or project-home relative path, and the verified successor SHA-256 or `retired` for a confirmed absence. This appends a review note to the ledger. It preserves the original writer, never changes files and never grants deletion authority. Closeout checks the observed state again. Changed bytes, inaccessible paths and conflicts with a bundle still require review.

Keep temporary plotting caches and retries outside durable bundles from the start. Never silently omit existing members. When a ledger write is unsafe and the approved maintenance destination is available, use one local `manifest.json` in the task's repository-history folder. Include `chat`, time, operation, group, evidence, reason for deferral and `files` mapping absolute project paths to SHA-256. Verify on readback. Do not overwrite an existing receipt. The helper also accepts plain digest maps and lists of path and SHA-256 pairs under `members`, `files` or `outputs`. Use manifest-relative names or project-root paths. Check custom producer formats separately.

In the report, `analysis_head` (legacy field `head`) identifies the checkout running the helper. Record the producing repository and revision in the evidence when they differ. `other_writing_chats` lists recorded writers at the same host and path. `possible_alias_writers` finds other recorded paths with the same host, device and file ID. A reused file ID can also match. Older receipts lack file IDs, and another host can name the same storage differently. Check manifests, shared paths and hard links before acting on a writer list.

## Review earlier drafts

After verifying and recording a new figure or panel revision, compare it with prior drafts in the same scope before the [author handoff](../../../docs/project-maintenance/analysis-and-paper.md#author-handoff). Repeat at freeze or when the author requests cleanup. Do not start a repository-wide sweep for an ordinary revision.

1. Identify the predecessor, exports and generated previews by version ID, exact path and digest. Check all consumers, including other figures, frozen panels, legends, source packages, manifests, publication inventories, saved bookmarks and static and dynamic readers. Resolve historical paths against retained copies and record unavailable sources. Historical path labels alone do not establish that local files are obsolete. Do not seek lost drafts unless asked.
2. Before proposing removal, register each substantive difference once in the owning [comparison entry](../../../docs/project-maintenance/analysis-and-paper.md#comparison-entry). A changed response window merits an entry. An unchanged analysis exported in another format only needs its receipt. Preserve original evidence even when a summary exists.
3. Offer one grouped recommendation for superseded drafts with the exact members, total size, retained evidence, losses and blockers. If none qualify, say why. Protect frozen artwork, individually frozen panels, accepted selections, matched legends, required evidence, unique manual edits and unresolved dependencies. Reuse an existing decision for its exact scope. A publication or freeze never grants deletion authority.
4. Follow the review below. For an approved removal, recheck hashes, validate proposed storage mappings and reader identities, and test reversible absence using the project interpreter. Compare selected IDs, exact source and legend bindings and expected link changes. Restore on failure. After removal verify the readers again and record the disposition. Report removed, proposed and retained items separately.

## Review and ask

For physical cleanup, report the gallery, Analysis, Processed Data and Paper Figures separately, including unchanged areas. Removing a menu entry changes visibility only. Distinguish deleted files, shared storage, evidence retained elsewhere and bytes actually reclaimed. Before recommending deletion, trace every retained method and freeze through its producer, source versions, input tables, environment lock, manifests, matched legend, shared consumers and rebuild commands. Rehearse the proposed mapping read-only against the retained readers. Keep unresolved dependencies. After approval test reversible absence and recheck the same readers and identities after removal. State whether verification used saved results, regeneration or a full refit.

For Paper Figures, include [dynamic viewer checks](../../../docs/project-maintenance/storage.md#paper-figure-cleanup-checks) in the consumer review and repeat them after any authorized cleanup. Record unresolved targets and changes to selected versions.

1. Read the [catalogue](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html>), scoped figure state and [storage procedure](../../../docs/project-maintenance/storage.md). Use the host’s project-home equivalent on Mac. A dated catalogue supplies history. Verify current paths and exact identities separately. D:\ and the physical paper raw-data HDD are permanently read-only, including aliases. Exclude both from archive, quarantine and deletion proposals.
2. Supplement `closeout` with `report` when external resolution is permitted. Compare each current digest, registered writers and catalogue membership. Check processing lineage against the [December decision](../../../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). Expand manifests and original recovery plans, including code that reconstructs paths. Check references and holds, and identify unique manual edits, pending runs and independent recoverability. Older chats may have no receipts. Their tool results and publication manifests can still establish attribution. Dates, an untracked path, shared edits and filenames alone are insufficient. An empty ledger report means no recorded items. Report a clean chat only after checking the chat's actions.
3. Group by deliverable or major decision. Include item count, representative paths, logical bytes, verified recovery/consumer evidence, what is unresolved, proposed action and the consequence of keeping, archiving or deleting. Keep artwork, source data, code, environment, matched legend and sidecars linked. Show exact members before deletion. For unique or expensive products, verify independent recovery or replay. Leave live, held, changed or unattributed items pending.
4. Ask interactively for one decision per major group. In plain language, say what the group contains, why it exists, what space or confusion the change removes, and anything the author would lose. Offer keep/defer choices. If the tradeoff is unclear, hold the files and explain the practical consequence before considering another question. Record the author's exact scope. A request to review, queue or check is review-only. Before any separately authorized disposition, recheck hashes, current consumers, jobs and holds, then follow the existing storage procedure. This skill has no mutation command for reviewed files.

Do not create archives or review copies by default. Protect scientific evidence, matched legends, frozen material and drafts under [retention holds](../../../docs/paper/figures/README.md#analysis-and-comparison-records). Keep repository-wide cleanup candidates in their own review. For fish-derived outputs, group by verified processing run and panel version, including mixed or unknown lineage.
