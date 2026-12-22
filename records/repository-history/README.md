# Repository history

Open the [PC figure and analysis workspace](<F:/Analysis + Paper/START-HERE.html>) for current figures and the searchable catalogue. The [verified PC transfer record](2026-12-06-pc-working-storage.md) describes the packages, historical reader and processing checks.


Completed structural assessments, historical handoffs and migration evidence. Current rules live under docs/project-maintenance.

Use [project documentation](../../docs/README.md) for current guidance. Historical relative paths resolve through the repository relocation map.

- [2026-10-13-paper-structure](2026-10-13-paper-structure/)
- [transfers](transfers/)

- [Structure implementation review](README.md#retired-maintenance-prose): plan coverage, corrected omissions and pending SSD separation.

- [17 October organization reconciliation](README.md#retired-maintenance-prose): authority pointers, preservation validation, document ownership and retained script inventory.

- [23 October script lifecycle and CI](README.md#retired-maintenance-prose): completes the pending script assessment, records dispositions and adds portable local CI checks.

- [23 October repository and SSD review organization](README.md#retired-maintenance-prose): full project/output inventory, repaired maintained indexes and the portable figure-review reading library.

- [Transfer record navigation](transfers/INDEX.md): current transfer procedure and preserved dated handoffs.

- [23 October study-artifact policy and personal skill adaptation](2026-10-23-study-artifact-policy.json): SSD-owned study Markdown/HTML, exact personal-skill backups and the planned dependency-aware migration.

- [26 October JOAQUIM disposition review](README.md#retired-maintenance-prose): drive-map structure, fresh targeted checks and proposed deletion/consolidation/archive scopes; no existing payload changed.

- [28 October SSD portability reconciliation](2026-10-28-ssd-portability/README.md): authenticated Mac/PC source preservation, restored consolidation safeguards, portable storage and byte protection, verification and remaining native-platform coverage.

- [27 October storage consolidation](README.md#retired-maintenance-prose): completed storage/recovery evidence.
- [28 October offline-cache retirement](2026-10-28-offline-cache-retirement/README.md): retained SSD versions and exact recovery.
- [28 October folder-audit implementation](2026-10-28-folder-audit-implementation/README.md): requirements preservation, rule adoption, scoped successors and validation.

## Cross-drive inventory, 6 December 2026

Open the [searchable catalogue](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html>) for artwork families and file paths. The [panel crosswalk](2026-12-06-panel-catalog.md) maps current letters, assemblies, code and manuscript use. The [pipeline inventory](2026-12-06-pipeline-families.md) distinguishes historical, active and stopped runs. [Plan 18](2026-12-06-plan-retirement/18_SSD_PROJECT_HOME.md#cross-drive-cleanup-and-chat-closeout) records the proposed dispositions and chat closeout pilot.

The directory walk recorded 310,751 files under 101 roots from 11:31 to 11:33 UTC. Counts include working trees, runtime dependencies and copies on other volumes. Sizes are logical bytes. F: and J: were live during the walk. Panel and pipeline bindings use recorded evidence. Unassigned files remain searchable by physical path. The searchable reader groups embedded views by their recorded figure scope, which can refer to an entire assembly.

| Volume | Files | Scope |
|---|---:|---|
| C: | 66,162 | Analysis and Paper, registered worktrees and identified project scratch directories under Local Temp |
| D: | 20,806 | Dated experimental roots, imaging, 2P Data and WIP |
| E: | 9,385 | Dated pilots and historical conditioning |
| F: | 117,963 | All five project directories, including 84,736 files in Digested Data |
| G: | 5,668 | Dated experiment mirror roots |
| H: | 27,616 | Results (paper), figure input QC scratch and 2-P imaging |
| J: | 51,279 | The complete Analysis + Paper tree, excluding the new catalogue itself |
| L: | 11,872 | Dated experiment mirror roots |

The [SQLite catalogue](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-cross-drive-catalogue/catalogue.sqlite>) preserves paths, directories, logical sizes, timestamps, nine Git checkout heads and statuses, indexed Git blobs, and the full artwork metadata from SSD browser SHA-256 `200e0e208daf89a020c18c2a4438edbb8673ef14d8694ea14902214fe72fdeb0`. The `gaps` table lists six intentionally skipped Git-internal directories. Git history, other computers, unmounted media, unrelated personal folders, locations outside the identified project roots and members inside archive containers were outside the physical walk. Most file rows contain filesystem metadata only. Use exact hash checks and resolver-based consumer checks for a disposition. A raw or mirrored acquisition belongs outside a cleanup batch unless separately reviewed.

The 6,406 browser views represent 4,513 distinct artwork digests. The publication records 1,986 missing legend associations and one documented Figure 1 F–H V3 gap. The physical walk does not establish an unrecorded panel attribution. The [panel crosswalk](2026-12-06-panel-catalog.md) includes the Figure 2 G–I checkpoint published during the audit. Local structure verification reported ten uncatalogued scripts in the existing command registry. Their physical paths are included in this census.

The strongest first physical candidate comprises five fixed-3s interrupted-intake Parquet files (2,066,816,698 bytes). Each staged path had one filesystem link and matched the published file by SHA-256. The [five exact path pairs and hashes](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-cross-drive-catalogue/fixed-3s-staging-comparison.json>) define the proposed batch. Keep the three differing sidecars and the interruption marker available. A separate local comparison found 173 of 234 files in two equal-sized Figure 1 browser profiles matched. Their preferences, journals and cache state differed. The untracked Delay preview tree held 373 files and 64,374,924 bytes including scripts, artwork and statistics.

## Retired maintenance prose

The complete eight-folder audit (reports, instruction drafts and reconciliation)
is retained at preservation commit `5ace30c3e3edf93497891f2dcdcd8260f8938233`, under
`records/repository-history/2026-10-28-eight-folder-audit/`.
Read an original with `git show COMMIT:PATH`, or restore that directory in a
disposable checkout to preserve its relative-link context. The verified Git bundle
is recorded in the repository-organization receipt. Current rules remain in docs.

Additional retired completed-report paths at the same preservation commit:

- `records/repository-history/2026-10-13-paper-structure/README.md`
- `records/repository-history/2026-10-13-paper-structure-review/README.md`
- `records/repository-history/2026-10-17-organization-reconciliation/README.md`
- `records/repository-history/2026-10-18-pc-output-cleanup/README.md`
- `records/repository-history/2026-10-23-repository-output-review/README.md`
- `records/repository-history/2026-10-23-script-lifecycle/README.md`
- `records/repository-history/2026-10-24-joaquim-storage-audit/README.md`
- `records/repository-history/2026-10-24-scripts-audit/README.md`
- `records/repository-history/2026-10-25-ci-removal/README.md`
- `records/repository-history/2026-10-26-storage-disposition-review/README.md`
- `records/repository-history/2026-10-27-instruction-audit/README.md`
- `records/repository-history/2026-10-27-ordered-figure-library/README.md`
- `records/repository-history/2026-10-27-storage-consolidation/README.md`
- `Plans/13_SCRIPT_COMMAND_ORGANIZATION.md`
- `Plans/15_REPOSITORY_FOLDER_AUDIT_FOLLOW_UP.md`

## Project-scoped Codex workflow

21 November 2026. Recover Plan 17 from commit `38081ab`, path `Plans/17_CODEX_WORKFLOW.md`. Fresh Codex sessions found both project skills through ClassicalConditioning and its Analysis alias and neither in Paper or an unrelated checkout. Paper companion instructions are in that repository at commit `b054d4a`.

The G/H/I and BLUP historical guide manifests bind `~/.codex/skills/analysis-review-guide/assets/review-notebook.js` (SHA-256 `a218c508cf20877828378e8486c3f463504aa64f3be5e7e10d3b537a6e51b036`). Only this compatibility asset remains at the old location. The original package, personal instructions and hashes are in `JOAQUIM/ClassicalConditioning-Archive/workflow-20261121/`. New builds use the repository asset. For recovery compare the inventory first and restore the package and corresponding instructions together if rolling back discovery.

The [evidence-review pilot](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/shared/workflow-20261121/pilot.json>) traced three saved claims and detected two altered fixture claims. Nine reader/source tests passed, both builders rejected an incorrect notebook hash, and both historical notebook bindings verified. The local structure check retained its two previously uncatalogued scripts. Scientific, rendered-reader and manuscript release checks retain their own scopes.

The pilot's 329 protocol schemas, 44 validator runtime files and seven skill
snapshot files are recoverable from the [pilot dependency ZIP](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning-Archive/repository-history/workflow-pilot-20261121/pilot-dependencies.zip>).
Its embedded manifest records the original relative paths, hashes and filesystem
metadata. To restore the historical environment, run the [restore tool](</Volumes/JOAQUIM/Analysis + Paper/Maintenance/repository-history/2026-12-02-pilot-dependency-cleanup/restore.py>)
with the ZIP path and a new destination directory. The [transfer manifest](</Volumes/JOAQUIM/Analysis + Paper/Maintenance/repository-history/2026-12-02-pilot-dependency-cleanup/manifest.json>)
also records the independent Windows backup. The pilot results, fixtures and
discovery records remain readable in their original study folder.
