# External storage and archive procedure

The author's Windows D:\ and the physical volume labelled `paper raw data HDD` are permanently read-only for project work, including via mount aliases. Preserve every file there. Inventory, hashing and reading a source to copy elsewhere are permitted. Keep cleanup plans, temporary files, logs, receipts, restored copies and generated outputs on other volumes.

D: is the home for original raw acquisitions. The PC activation manifest redirects approved historical raw paths to their exact D: originals, verified by size and SHA-256 in the [raw retirement audit](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-joaquim-raw-retirement/>). It binds each file separately because names and bytes can differ between copies. Use the current per-fish receipt and output bindings to identify December processed results on F:. A later file copy or export date does not supersede a producing run.

Before bulk hashing a cleanup batch, trace one representative item through its normal reader. In an isolated test, check whether that reader can open and verify a retained copy when its original path is absent. If the reader requires the original path, classify the batch as dependent on that path until a compatibility route passes the same check. Report potential recovery separately from space ready to reclaim.

Before retiring intake staging, check original and recovery plans, event logs, preservation inventories and code that reconstructs per-fish paths. Literal path searches and identical published copies can miss a historical replay dependency. Report that dependency and what a restore would require in the author's disposition question.

On the author's Windows PC, use [the project home](<F:/Analysis + Paper/START-HERE.html>), [Processed Data](<F:/Analysis + Paper/Processed Data>), [Analysis](<F:/Analysis + Paper/Analysis/>) and [Manuscript](<F:/Analysis + Paper/Manuscript/>). Use the physical Processed Data path for new workers. The resolver recognizes historical locators and verifies retained copies. Preserve frozen paths in evidence and report unavailable material where no retained copy verifies. The [data cutover](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-data-root-cutover.json>) and [Paper cutover](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-06-paper-root-cutover.json>) bind the root identities.

For older processed data and drafts, ask **“Why would I want to keep this later?”** Name the current or frozen result it supports, the decision or manual work it preserves, or the specific comparison or replay it enables. If there is no supported use and the result can be rebuilt or safely given up, propose removing the bulky copy and retaining any evidence that still matters. When the value is unclear, ask the author by group and explain what would be lost and what space would be recovered. Temporary archival custody during a move leaves the retention decision open.

For Figures 1 and 2, the author selected the latest December versions for retention and authorized cleanup of superseded work produced before 4 December 2026. Trace each candidate to its processing or rendering version. Preserve inputs, artwork, code and legends still needed by the December versions, including older components. Review shared data under the scopes that consume it. The [pipeline disposition record](../../records/repository-history/2026-12-06-pipeline-families.md) tracks completed groups and their practical consequences.

Use the PC start page to find retained versions and current work. The former landing page is preserved as an exact [historical review record](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-07-joaquim-landing-retirement/START-HERE.original.html>).

The [7 December PC cutover](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-07-joaquim-project-retirement/readers-verified.json>) verified F: copies of Digested Data, Outputs, the archive, and Maintenance and tested supported readers with JOAQUIM unavailable to the resolver. Windows repaired the JOAQUIM exFAT allocation bitmap. All four J: copies were removed after matching each file's SHA-256 to its retained F: counterpart, and Windows confirmed that the volume was clean after removal. The [retirement receipt](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Maintenance%20Records/repository-history/2026-12-07-joaquim-project-retirement/summary-project-folders.json>) records the outcome and measured space recovered. The retirement plan and per-folder journals in the same directory retain the exact paths, hashes and dispositions.

Current media, HTML reviews and figure-specific numerical payloads on this PC belong in its figure workspace. Earlier JOAQUIM packages and superseded candidate code keep their historical role until disposition. One self-contained review embeds requested versions, legends and provenance; one recorded working SVG per frozen/draft state is permitted by the figure workflow. Temporary previews are removed after verification.

Editable study/discussion/comparison Markdown belongs beside its HTML under the [study-artifact policy](review-artifacts.md). On this PC, save new studies using the [physical output routes](structure.md#routing-generated-outputs). Use the registered source for existing historical studies. Plans remain in
Git; instructions, approved definitions, operating documentation and compact
authority/recovery records retain their repository roles. Existing source and
notebook migrations follow [Figure 2 G/H/I audit](../paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up).

Use an explicit external destination or `CLASSICAL_CONDITIONING_ARTIFACT_ROOT`; the configured directory must exist outside the repository. Never fabricate a missing mount. `CLASSICAL_CONDITIONING_ARCHIVE_ROOT` can identify a verified archive.

`Raw Data` holds acquisition originals. `Processed Data` holds processed pipeline
projects, including reusable recording/cohort/analysis tables, processing
metadata, quality checks and run-generated figures. `ClassicalConditioning
Outputs` holds figure and paper workspaces: artwork, legends, figure-specific
results, studies and retained versions. Figure work references required
processed datasets through recorded paths and hashes; it does not duplicate
complete data projects. `Archive` holds preserved
historical material and recovery evidence. Existing frozen and path-bound
dependencies remain protected. The [pipeline directory contract](../running-analysis/outputs-and-provenance.md#directory-contract)
defines the contents of each processed project.

The 2 December 2026 retirement decision for historical `Raw Data/incTrace` applied to the former JOAQUIM volume. Historical manifests identify those recordings. Fixed 3sTrace and fixed 10sTrace are distinct protocols.

The former JOAQUIM SSD was formatted. On this Windows PC, use the mapping in
[`.pc-working-storage.json`](../../../.pc-working-storage.json) and the project
resolver for historical paths. Leave `CLASSICAL_CONDITIONING_JOAQUIM_ROOT`
unset on this PC. Do not mount the old SSD to follow a historical reference.
If the resolver cannot verify a retained copy, report the gap. Check any
reader that opens the old path directly before changing its destination.
The physical role folders are under `Analysis + Paper/`. On a different host
that uses a verified historical volume, the override identifies the volume root
above those folders.

On this Windows PC, save figure packages under
`Analysis + Paper/Paper Figures/Workspace/Figures/figure-NN/`. Open
`Analysis + Paper/START-HERE.html` for the Explorer shelf.
The activation maps stable logical role names to the physical folders.
Preserve historical path literals in hash-bound records.

## PC index and retained audits

For the PC index, use [read_storage_manifest](../../src/classical_conditioning/pc_working_storage.py#L195) with the path and pointer from `.pc-working-storage.json`. Bind both files when a base digest is present. Older readers that parse the pointed JSON directly need updating. For a small retirement or catalogue correction, use `storage_update` with the original full index and the complete intended state. Publish a fresh cumulative update beside that index, pin both digests, reopen and compare the expanded index before retiring anything. Keep one level of updates. A change to roots, new paths or historical destinations requires a separate full publication.

The October storage report was retired. Use the [recorded dispositions](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-26-storage-disposition-review/>). Open the [24 October drive audit](<../../../Paper Figures/Recovery/Scientific Archive/repository-history/shared-studies-operations-202610/repository/ssd-audit-2026-10-24/SSD-AUDIT.html>) directly. The [transfer catalogue](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-shared-studies-cleanup/operations.csv>) records its identity.

Each populated assembly, individual panel or inseparable joint-panel scope owns
`current/`, `versions/` and `studies/` as needed. Shared studies and cross-figure
reviews live under `Paper Figures/Workspace/Shared Studies/` on this PC. Scoped repository state still selects
current work; directory names and dates do not select science. A dated snapshot
or archived source can supply an accepted panel.

Published archives under `Archive/` preserve `payload/<original-path>` and immutable transfer inventories. Control records are local under [repository archive](../../records/repository-archive/README.md). Resolve old references with `resolve_artifact(reference, expected_sha256=...)`; explicit hashes select exact recovered bytes and mismatches fail.

Storage consolidation can relocate those payloads without editing historical
inventories. Exact `external_moves` and uniform `external_directory_moves` in
the existing relocation index authenticate the new destinations. Strict archive
verification follows exact aliases and still rejects missing or corrupt bytes;
it does not treat a relocation as permission to omit a payload.

For an existing transaction:

```sh
.venv/bin/python scripts/repository_archive.py dry-run --manifest <transfer-inventory.json>
.venv/bin/python scripts/repository_archive.py transfer --manifest <transfer-inventory.json>
.venv/bin/python scripts/repository_archive.py verify --manifest <transfer-inventory.json>
.venv/bin/python scripts/repository_archive.py prune --manifest <transfer-inventory.json>
.venv/bin/python scripts/repository_archive.py check
```

Transfer copies/verifies without removal. Prune rechecks all originals and published bytes first. Missing/corrupt destinations, changed originals and collisions fail. Keep originals until verification; use an independent manifest and destination for new transactions. Never overwrite a published checkpoint or rewrite historical frozen paths.

After a new freeze, prepare a scoped prior-version inventory and recommendations. The author chooses dispositions; the freeze request alone authorizes no archiving/deletion. Preserve shared active dependencies and pending versions. Historical transfers and dated handoffs remain recoverable through records.

`check_repository_structure.py --external` is a read-only archive audit. It
authenticates the completed disposition records bound in the structure policy
and recognizes only their exact deleted path/hash/size triples. Other missing
or corrupt payloads fail. The transfer inventories stay immutable, and
`repository_archive.py verify`, transfer and prune still require every payload;
audit exceptions cannot weaken those mutation safeguards.

## Figure-led storage and lifecycle

For a new saved trial, use its figure and panel or assembly folder, then name
the version for the change being compared. For example, a new Figure 2 G trial
comparing confidence bands could live under
`figures/figure-02/panel-g/versions/2026-12-02-confidence-bands/`.
Keep its artwork, legend and inputs identifiable together using the owning
figure procedure. Historical names and browser IDs remain valid references.
Record a change of working or frozen status in its scoped state or selection.

Author approved these conventions on 27 October 2026:

- Organize permanent work under Outputs by figure, assembly, individual panel
  or inseparable panel group, with populated `current/`, `versions/` and
  `studies/` roles. Computer origin is provenance, not a parallel workspace.
- Maintain one working home per scoped state. Preserve distinct historical
  versions and their labels, legends and scientific/source bindings. Dates,
  matching pictures and folder placement never select current work.
- Store shared material once and link it from every relevant scope. Preserve
  physical copies required by protected bundles.
- Treat handoffs as temporary packaging. Reconcile unique edits and Git history,
  integrate useful instructions into their single maintained home, and verify
  recovery and consumers before retiring obsolete packaging.
- Establish redundancy through bytes, scientific bindings and dependencies.
  Verify saved notes before retiring reading routes, preserve notebook and
  revision identities, and respect explicit manual-review holds.
- Name movable artwork by figure, panel and version; matching representations
  share a base name. Keep immutable historical filenames and authenticated aliases.
- Always keep every retained figure/panel version reachable from the main
  `ClassicalConditioning Outputs/START-HERE.html`, through its ordered figure,
  panel and version controls. Refresh the supported browser once at task completion after retaining or
  publishing versions, including versions embedded in HTML or archives. Scratch
  previews are not retained versions. Use incremental registration for fresh
  bundles; explicit full builds own archive-wide discovery and reconciliation.
  Account explicitly for supporting illustrations, aliases, known gaps and
  unresolved ownership. Show one version at a time with its saved context and sources.
- Keep this upkeep token-efficient: use the supported builder and checker to
  generate links from recorded metadata. Do not manually enumerate every version
  in model instructions, replies or the home page. Keep the home page as the
  compact gateway to figure pages; do not embed the complete catalogue in agent
  instructions or routinely read/emit generated HTML. Save verbose tool reports
  to files and inspect bounded summaries and affected entries.

Maintain these procedures here rather than copying them into handoff documents.
They authorize no automatic deletion, scientific approval, restyling or freeze.

## Find retained reviews

Open `F:/Analysis + Paper/START-HERE.html`. Figure folders collect
artwork, legends, all distinct saved versions and studies across former computer
sources. The maintained [review library](../paper/figures/review-library.md) owns
curated reading links; its JSON catalogue supplies verified external identities.
The author confirmed on 27 October that no notes or selections had been added.
The former notebook routes were retired after verifying their retained copies
and preserving notebook identities; no browser import/reload is claimed.

The [consolidation record](../../records/repository-history/README.md#retired-maintenance-prose)
binds the inventory, recovery snapshot, manifest and publication/pruning receipts.
`scripts/maintenance/storage_migration.py` separates inventory, ZIP-member
recovery, exclusive copying, consumer publication and pruning. Unexpected files,
changed bytes, collisions and state-lock conflicts stop the affected operation.
Full inventories and maintenance evidence follow their verified storage routes.
Supported code, tests and compact recovery pointers remain in the repository.

## Host configuration and verification

Use the existing Python 3.13 environment: `.venv\Scripts\python.exe` on Windows,
`.venv/bin/python` on macOS. `uv sync --locked --extra analysis` prepares the
declared environment when needed. The directly used `threadpoolctl` dependency
is declared and locked. Run from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts/check_repository_structure.py --external
.\.venv\Scripts\python.exe -m unittest tests.test_external_volume_portability tests.test_repository_archive tests.test_repository_structure tests.test_study_sources tests.test_storage_migration tests.test_figure_workspace tests.test_main_paper_figures tests.test_panel_g_review_repairs tests.test_figure_version_browser tests.test_command_organization
```

Use the same arguments with `.venv/bin/python` on macOS and the platform's
verified project storage. Readers require the recorded SHA-256 for historical
artifacts. `CLASSICAL_CONDITIONING_ARTIFACT_ROOT` identifies an existing
destination for new outputs. `CLASSICAL_CONDITIONING_ARCHIVE_ROOT` can select an
existing verified archive. Scientific versions are chosen through scoped state.

`scripts/main_paper_figures.py display-target` verifies the recovered collection.
The `recover` command is for an existing storage-only completion receipt and its
hash-authenticated saved builder; it rejects changed sources, rendering logic,
embedded artwork or legends. Supply `--receipt`, `--receipt-sha256`,
`--builder-source` and a new repository `--evidence` path. Existing recovery
evidence is retained. Subsequent requested builds bind their current sources
and retire the obsolete recovery binding while preserving its evidence.

The portability tests exercise every path in `.gitattributes` using disposable
Git workspaces with `core.autocrlf=true`/`core.eol=crlf` and
`core.autocrlf=false`/`core.eol=lf`. They compare checkout bytes with indexed blobs
and check that the original index is unchanged. Do not renormalize protected
files. Independent edits require reconciliation; only indexed, authenticated
line-ending-only differences may be restored.

Analysis run locks use exclusive non-blocking OS locks; figure publication keeps
its existing lock and atomic pointer workflow. Native Windows and macOS process
contention and error release are tested. The [authority reconciliation records](../../records/figure-reviews/authority-reconciliation-20261025/)
contain the historical portability checks and their source identities. Use
current checks for current acceptance.
Allocated-space metrics are `null` where `st_blocks` is unavailable; logical size
is not a physical-space measurement.

The [offline-cache retirement](../../records/repository-history/2026-10-28-offline-cache-retirement/README.md)
records the consolidation of the dated Mac artwork package, its original
source mappings and the retired Mac and PC handoffs.

## Drive-wide audit

The [24 October storage audit](../../records/repository-history/README.md#retired-maintenance-prose)
records folder sizes, processed-data status, archive integrity and the roles of
the PC and Mac handoff packets at the time. Machine names and old dates do not by
themselves identify disposable data: the Delay baseline still supplies figure
inputs. At that audit's capture, selected Figure 2 G resolved through the old
Mac packet. The later consolidation migrates those exact exports and reconciles
source history before retiring packaging. The audit itself moved or pruned no
folders and is historical evidence rather than current folder authority.

The subsequent [implementation record](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-24-storage-organization/implementation.json>)
records the drive-root `README.md` and `START-HERE.html` map and the verified
quarantine of the interrupted intake staging. That transfer preserved eight
original files, including AppleDouble metadata, under the archive quarantine; the
complete published recording was authenticated before staging removal. No
scientific bytes were discarded or capacity reclaimed by this same-drive move.
The root map distinguishes live data, reading artifacts, recovery archives and
dated handoffs without moving path-bound Figure 2 G dependencies.

On 26 October the author explicitly authorized disposal of those eight redundant
staging files after another raw/complete-input hash check, exact partial-tracking
prefix comparison and camera-table equality check. The
[completed disposition](../../records/repository-archive/intake-quarantine-20261024/disposition.json)
records 1,723,733,906 logical bytes removed. Complete intake files and original raw
inputs remain; original transfer inventories and receipts retain their bytes.
The live recovery index no longer advertises the deleted staging, and the existing
external-audit policy recognizes only the disposition's exact path/hash/size
absences. Strict transfer/verify/prune behavior is unchanged.

## Maintenance evidence and preservation receipts

`F:/Analysis + Paper/Paper Figures/Recovery/Maintenance Records/repository-history/<dated-task>/`
owns verbose repository-maintenance inventories, logs and exact pre-change
source/dependency snapshots. Keep compact discovery, requirements mapping and
hash-bound completion receipts in repository history. This explicit control home
is outside the artwork browser's `ClassicalConditioning Outputs` and
`ClassicalConditioning-Archive` source trees; it does not select science or artwork.

Keep every audit and published transfer checkpoint at its recorded identity.
Do not move older audit evidence merely to normalize this layout. A source
snapshot preserves its full original dependency tree and environment declarations;
verify exact recovery, not just the existence of a copy, before replacing a
source-bound driver. Originals with unresolved consumers remain retained.

Do not introduce generic maintenance-directory exclusions into artwork discovery.
Supporting artwork and source snapshots inside an inventoried root must remain
visible to its existing completeness checks. New control files use the separate
maintenance home; adding an exclusion would require an exact reviewed inventory
and evidence that no relevant content becomes hidden. Historical narrowly scoped
exclusions retain their existing contracts. A same-drive archive is not an
independent backup; this organization makes no new backup claim.

## Maintenance retention

Follow the [single maintenance-retention policy](structure.md#maintenance-retention)
for Git-only retirement, accessible controls and minimal compatibility pointers.
This storage guide owns verified external transfer and exact recovery.

## Paper figure cleanup checks

For any move, retirement, deduplication or link repair affecting Paper Figures, run the following read-only check from Analysis with the project interpreter. Save its JSON output before changing paths, while the original paths are unavailable in the reversible trial, and after publication.

```sh
python -B -m scripts.reviews.browser_links
python -B -m scripts.reviews.browser_links --static
```

The second command also checks the direct links in each viewer, including “All retained files”. It counts each local target once per page and distinguishes folder links ending in a slash from files. Remote links, bookmark fragments and JavaScript behavior need separate review. Compare the issue lists as well as the counts before and after each change. A working version picker can coexist with broken direct links.

Check all four figure viewers and Shared Studies, including unselected versions. The command authenticates viewer pages against the publication and resolves the embedded artwork or iframe URL, original source and legend relative to each page. An explicitly unavailable original may have no source URL. A missing required target, unreadable catalogue or incomplete check blocks sign-off. For an existing gap, record the baseline, repair it or document the approved retirement, and verify again before completing cleanup.

Compare selected IDs and reference counts with the baseline. Explain every change and check saved version bookmarks for affected IDs. Test new JavaScript routing or new link fields in the rendered browser and extend the checker when the viewer changes. Keep the static link, hash, frozen dependency, replay and catalogue checks. Run normal readers with the old paths absent. Restore the prior state if a change breaks a reader.
