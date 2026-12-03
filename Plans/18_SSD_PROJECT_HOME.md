# JOAQUIM project home and physical consolidation

The target is one `Analysis + Paper` home containing five distinct storage roles. The analysis checkout is also called Analysis on another computer. ClassicalConditioningPaper is its manuscript companion. Both repositories keep their own instructions. Current progress belongs in the [implementation index](IMPLEMENTATION_STEP_INDEX.md).

## Evidence to use before each move

On JOAQUIM, open `Analysis + Paper/Maintenance/repository-history/2026-11-21-project-home/`. The role-path inventory maps observed files to proposed destinations. The repository-path-consumers inventory identifies literal references in the two checkouts. It is a starting list: trace constructed paths, environment settings, external launchers, notebook origins and direct filesystem readers separately. The navigation manifests and receipts record the published entry points and their starting bytes. The workflow-dispositions inventory gives an individual recommendation for each item in the earlier workflow pilot.

| Destination under Analysis + Paper | Dependency to resolve | Required demonstration |
|---|---|---|
| Maintenance | Recovery instructions and historical records address specific old paths, including maintenance evidence itself. | Start with one bounded bundle. Resolve it by exact historical reference and hash on each supported host. Reopen the original receipt and verify the restoration procedure. |
| Archive | Git objects, archived controls and prior scientific inputs have recovery value. | Restore a sample into an isolated checkout and verify an exact Figure 1 historical input through the supported resolver. Preserve original object IDs, manifests and manual holds. |
| Outputs | The figure library, selection records, embedded links and browser notes depend on file locations. | Exercise display, study source resolution, saved notes, a disposable write and version navigation for the affected scope. Verify selected artwork and legend hashes. |
| Digested Data | Producers and consumers include recorded Windows paths. Some processed outputs may be expensive or impossible to reproduce exactly. | Bind actual source and output hashes for the batch. Run its reader and a disposable writer, including its Windows entry point. Preserve the manifests as written. |
| Raw Data | Acquisition files may be the only verified originals. Moving within this SSD provides no independent recovery. | Establish an independent recoverable copy, verify a restore and hash the full proposed batch. Resolve a recording from its original manifest on both machines. Move originals last. |

## Cutover and retirement

1. Select one bounded batch and document its readers, writers, capacity requirements, holds and rollback location. Test a missing drive and a wrong hash. Check the genuine mounted volume before any write.
2. Stage and verify all bytes, or rehearse an explicitly reversible same-volume rename with separately verified recovery. Keep one authoritative writer. Switch readers only after old references resolve exactly and incompatible direct readers have a tested migration. Avoid broad path substitutions in scientific records.
3. Reopen the batch through its normal entry points on both systems. Recheck selection, evidence hashes, writable destinations and offline behavior. On failure, stop writes, restore the previous paths and routing, and replay those checks.
4. Record the batch receipt in Maintenance. Review any redundant copy separately with an exact list, retention reasons, verified recovery and author disposition. Candidate scratch dependencies require a recreation test before pruning.
5. If compatibility costs exceed the benefit for a role, record a decision to retain its physical root behind the common landing page. Close this plan when every role has a verified cutover or a recorded retention decision and outstanding work has a maintained owner. Remove its active navigation and preserve the committed account.

## Browser-source cleanup disposition queue

The author approved the first batch and it was completed on 2 December. The [implementation index](IMPLEMENTATION_STEP_INDEX.md) records the outcome. The [pilot recovery record](../records/repository-history/README.md) links the archive, restore command and exact manifest. The table below preserves the rationale for choosing this batch.

The 2 December `Maintenance/repository-history/2026-12-02-browser-source-classification/classification.csv` is the exact path, size and SHA-256 inventory for this queue. It classifies **514 files, 65,399,239 logical bytes**, all readable at capture; it is not a deletion list. Consumer searches were limited to the other classified files and cannot establish absence of dependencies. Revalidate each path, hash, size, hold and consumer before a disposition. No deletion, move or release of a hold follows from this plan.

| Classified group | Files | Logical bytes | Proposed disposition and gate |
|---|---:|---:|---|
| Figure selection, freeze or publication evidence | 5 | 37,878,290 | Retain in place with scoped state and frozen evidence; authenticate exact bindings and recovery before any relocation. |
| Historical archive payload or transaction evidence | 76 | 11,850,116 | Retain immutable payloads, inventories and transaction evidence; resolve historical references and holds and verify exact recovery before any relocation. |
| Scientific reproduction dependency | 13 | 85,090 | Retain scripts and environment/input bindings; demonstrate exact reproduction and inspect consumers and author holds before considering a redundant copy. |
| Scientific study provenance or QA | 13 | 9,761,282 | Retain with its study and source hashes; verify linked reader and provenance before any relocation. |
| Scientific study tabular output | 10 | 1,102,273 | Retain with its study and reproduction inputs; compare exact outputs and consumers before proposing any duplicate disposition. |
| Study source, reader or provenance | 3 | 40,260 | Retain together and verify reader, notes and source resolution before any relocation. |
| Workflow pilot evidence or fixture | 14 | 21,043 | Retain pilot, diagnostics and fixtures; inspect patches and logs for unique edits and reproduction dependencies, then document exact recovery and author disposition for any redundant material. |
| Workflow pilot runtime dependency | 44 | 749,726 | Candidate for later removal only after identifying the full dependency and interpreter, recording a reproducible installation and successfully rebuilding and exercising the pilot in isolation. |
| Workflow pilot schema dependency | 329 | 3,865,700 | Candidate for later removal only after recording the exact generator/version and inputs, regenerating the complete file set and comparing hashes and pilot behavior. |
| Workflow pilot skill snapshot | 7 | 45,459 | Candidate for later removal after rechecking the full file set and hashes against the committed project skill, inspecting intervening edits and confirming no historical consumer or hold. |

The pilot is under `ClassicalConditioning Outputs/shared/workflow-20261121/`. Its `pilot.json` binds a saved Figure 2 audit and altered fixtures; `discovery.py` exercises skill discovery, while `validator-install.log` records a macOS Python 3.9 PyYAML 6.0.3 wheel. The earlier `2026-11-21-project-home/workflow-dispositions.csv` records the seven-file skill match, but neither that dated match nor the install log proves current identity or complete recreation. Schema generation is not established by that log. The pilot also contains patches, fixtures and logs that require individual inspection; do not infer disposability from directory names. Preserve any manual-review holds unless the author explicitly releases them.

The three candidate groups total **380 files and 4,660,885 logical bytes** (about 4.45 MiB), an upper bound only if every gate and the author's exact disposition are satisfied. Actual physical savings are unknown and may differ from logical bytes. All other 134 classified files, totaling 60,738,354 logical bytes, are recommended for retention pending the specific checks above. Same-volume relocation alone saves no capacity and is not an independent backup.

Five **additional**, later frame/collection evidence files are listed separately in `reconciliation-request.json`: two frame evidence JSONs and the three pre-refresh collection history files. They are outside the 514-file classification, total 23,065,049 logical bytes, and must remain bound to the guarded publication and recovery history. Do not count them as the five figure-evidence entries in the table. Four older historical hashes remain unrecovered; do not treat later files as replacements without exact hash verification.

**Recommended first cleanup batch.** Retire the expanded pilot dependency tree as
one unit when its consumers permit it. A read-only compression rehearsal on
2 December packed all 380 candidate files in memory under their original relative
paths. It produced 814,557 bytes with ZIP deflate and read back 380 matching SHA-256
hashes. One retained archive would replace 380 loose files and reduce their logical
size by about 3.67 MiB. No archive from the rehearsal was written to disk.
For this option, stage the actual archive with a manifest and required file
metadata, restore it into a clean directory, exercise the pilot and verify the
retained browser references and backup. Then seek disposition of the exact
expanded copies. Removal without a retained archive requires the separate
recreation evidence in the table. Keep the 14 small pilot results and fixtures
individually readable.

The corrected historical experiment and fish inventory workbook added to the
Figure 2 behavioral fish source study later on 2 December is a separate active
study file. It is registered under Figure 2 supporting material and excluded
from this pilot cleanup batch.

Execution order for a future authorized cleanup: (1) authenticate the mounted volume and capture a fresh exact inventory, current consumers, holds and browser state; (2) retain and independently verify required evidence and recovery, including both hosts where applicable; (3) isolate and rehearse pilot runtime/schema recreation, compare file sets and hashes, and recheck the skill snapshot; (4) present the author with an exact per-path disposition and expected logical savings, preserving unresolved items; (5) only after author disposition, use a separately verified transaction with collision, changed-source and missing-destination guards, verify recovery and normal readers, then update navigation and publish its state pointer last. Stop the affected batch on a mismatch. Preserve the immutable inventories and record exact results and any unavailable evidence in Maintenance.
