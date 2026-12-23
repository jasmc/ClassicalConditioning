---
name: chat-artifact-review
description: Record outputs generated in an Analysis + Paper chat and review which drafts, data products and scratch files to keep, archive or propose for deletion. Use at project artifact generation, chat handoff, or an author-requested cleanup review.
---

# Chat artifact review

Use the project interpreter from the Analysis root. The helper is `.agents/skills/chat-artifact-review/scripts/receipts.py`. It records compact receipts in one SQLite ledger under the active project home (F: on the author's PC), at `Analysis + Paper/Paper Figures/Recovery/Maintenance Records/chat-artifact-review/`. On an unavailable mount, list the unrecorded outputs in the chat or handoff. Never fabricate a replacement mount.

## Record as work happens

Check the ledger for an automatic receipt before recording the same publication manually. The Delay expression summary records its new manifest for the initiating chat. On receipt failure verify the committed digest and record the existing manifest without rerunning the producer. After creating or modifying any unrecorded durable deliverable, record its exact output path and evidence from this chat. For a many-file publication, record its manifest with member hashes and identify the bundle. Retain the producer, inputs, environment lock, command/run identity and any presentation or science decision in the owning manifest. Distinguish a saved-view rebuild from a model refit. Use a short description and exact pointers. Keep transcripts, credentials and unrelated user paths out of the ledger.

```text
python .agents/skills/chat-artifact-review/scripts/receipts.py record --operation created --evidence "producer and run or action that wrote this file" --group "Figure 2 preview" path/to/output
python .agents/skills/chat-artifact-review/scripts/receipts.py report
```

The current chat ID defaults from `CODEX_THREAD_ID`. Supply `--chat ID` after the subcommand when reviewing a named earlier chat. Use `--operation modified` for pre-existing files and `--before-sha256` for a known starting identity. Use `observed` for possible associations. Capture direct outputs at creation, then reconcile at handoff with the chat's successful writes, producer manifests (including their members), child jobs, Git states and external destinations. Record completed background publications under their initiating run when evidence supports attribution. A write receipt records authorship evidence and observed bytes. It grants no cleanup authority.

In the report, `analysis_head` (legacy field `head`) identifies the checkout running the helper. Record the producing repository and revision in the evidence when they differ. `other_writing_chats` lists recorded writers at the same host and path. `possible_alias_writers` finds other recorded paths with the same host, device and file ID. A reused file ID can also match. Older receipts lack file IDs, and another host can name the same storage differently. Check manifests, shared paths and hard links before acting on a writer list.

## Review earlier drafts

After verifying and recording a new figure or panel revision, compare it with prior drafts in the same scope before the [author handoff](../../../docs/project-maintenance/analysis-and-paper.md#author-handoff). Repeat at freeze or when the author requests cleanup. Do not start a repository-wide sweep for an ordinary revision.

1. Identify the predecessor, exports and generated previews by version ID, exact path and digest. Check all consumers, including other figures, frozen panels, legends, source packages, manifests, publication inventories, saved bookmarks and static and dynamic readers. Treat the formatted JOAQUIM SSD as unavailable. Historical path labels alone do not establish that local files are obsolete. Do not seek lost drafts unless asked.
2. Before proposing removal, register each substantive difference once in the owning [comparison entry](../../../docs/project-maintenance/analysis-and-paper.md#comparison-entry). A changed response window merits an entry. An unchanged analysis exported in another format only needs its receipt. Preserve original evidence even when a summary exists.
3. Offer one grouped recommendation for superseded drafts with the exact members, total size, retained evidence, losses and blockers. If none qualify, say why. Protect frozen artwork, individually frozen panels, accepted selections, matched legends, required evidence, unique manual edits and unresolved dependencies. Reuse an existing decision for its exact scope. A publication or freeze never grants deletion authority.
4. Follow the review below. For an approved removal, recheck hashes, validate proposed storage mappings and reader identities, and test reversible absence using the project interpreter. Compare selected IDs, exact source and legend bindings and expected link changes. Restore on failure. After removal verify the readers again and record the disposition. Report removed, proposed and retained items separately.

## Review and ask

For Paper Figures, include [dynamic viewer checks](../../../docs/project-maintenance/storage.md#paper-figure-cleanup-checks) in the consumer review and repeat them after any authorized cleanup. Record unresolved targets and changes to selected versions.

1. Read the [catalogue](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html>), scoped figure state and [storage procedure](../../../docs/project-maintenance/storage.md). Use the host’s project-home equivalent on Mac. A dated catalogue supplies history. Verify current paths and exact identities separately. D:\ and the physical paper raw-data HDD are permanently read-only, including aliases. Exclude both from archive, quarantine and deletion proposals.
2. Run `report` for the specified chat. Compare each current digest, registered writers and catalogue membership. Check processing lineage against the [December decision](../../../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). Expand manifests and original recovery plans, including code that reconstructs paths. Check references and holds, and identify unique manual edits, pending runs and independent recoverability. Older chats may have no receipts. Their tool results and publication manifests can still establish attribution. Dates, an untracked path, shared edits and filenames alone are insufficient. An empty ledger report means no recorded items. Report a clean chat only after checking the chat's actions.
3. Group by deliverable or major decision. Include item count, representative paths, logical bytes, verified recovery/consumer evidence, what is unresolved, proposed action and the consequence of keeping, archiving or deleting. Keep artwork, source data, code, environment, matched legend and sidecars linked. Show exact members before deletion. For unique or expensive products, verify independent recovery or replay. Leave live, held, changed or unattributed items pending.
4. Ask interactively for one decision per major group. In plain language, say what the group contains, why it exists, what space or confusion the change removes, and anything the author would lose. Offer keep/defer choices. If the tradeoff is unclear, hold the files and explain the practical consequence before considering another question. Record the author's exact scope. A request to review, queue or check is review-only. Before any separately authorized disposition, recheck hashes, current consumers, jobs and holds, then follow the existing storage procedure. This skill has no mutation command for reviewed files.

At chat closeout, give a concrete keep, archive, move or delete recommendation for outputs attributable to that chat. Start with one group and explain what would be lost. Ask only for an outstanding decision. If every output is required, say which dependencies justify keeping them. Keep repository-wide cleanup candidates in their own review. For fish-derived outputs, group by verified processing run and panel version, including mixed or unknown lineage.
