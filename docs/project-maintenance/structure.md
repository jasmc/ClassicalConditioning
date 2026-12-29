# Folder structure and ownership

Use the [current placement rules](folder-roles.md#keep-the-repository-focused-on-current-work) for new work. The `records/` rows describe existing readers and compatibility obligations only.

| Location | Owns | Does not own |
|---|---|---|
| `docs/paper/figures/` | Figure purpose, selected panel navigation, legends, current state, review navigation and scoped concerns, figure-specific assembly | Duplicated shared methods, frozen code, generated media |
| `docs/paper/methods/` | Shared scientific definitions and contracts, including individual learning; full candidate-method study texts live in the managed study workspace | A separate folder per scientific workstream, commands or progress |
| `docs/paper/decisions.md`, `review.md` | Current scoped choices and cross-paper concerns | Copies of all audit evidence |
| `docs/running-analysis/` | Running the supported code, parameters, interfaces, outputs, troubleshooting | Scientific approval or repository cleanup |
| `docs/project-maintenance/` | Current organization, governance and storage procedures | Historical inventories and completed cleanup reports |
| `records/frozen-analyses/` | Exact accepted records, scoped by figure/panel/date/role | Editable paper guidance |
| `records/scientific-evidence/` | Dated audits, approval support, conditional design evidence and legacy descriptions | Another live progress board |
| `records/figure-history/`, `figure-reviews/` | Past recipes and version-bound review evidence | Competing latest presentation pointers |
| `records/repository-archive/`, `repository-history/` | Archive/recovery control records and completed maintenance evidence | Archived media payloads |
| `Plans/` | Numbered future work and README/index. The [Figure 3 learning notes](../paper/figures/figure-03/learning-notes.md) own learner-analysis planning | Decisions, audits, historical plans |
| `configs/` | Reusable executable settings and scientific selection pointers | Payloads or implicit scientific approval |
| `src/`, `scripts/`, `tests/` | Supported implementation, tools and tests | Superseded one-off candidate code |
| `legacy/` | Inherited reference/comparison source | Default supported execution |
| `.agents/skills/`, root `AGENTS.md` | Repository-specific assistant workflows and instructions | Personal/plugin skill installations or scientific authority |
| External storage | Permanent media, review HTML, recorded working SVGs, numerical payloads, superseded candidate code | New repository-local permanent exports |

One topic has one canonical home. Create a panel or joint-panel folder only when separate work warrants it; joint records are linked rather than duplicated. Learner analysis is a shared-method topic and Figure 3/4 concern, not a special documentation branch.

Author direction, 23 October 2026: full study/discussion/comparison manuscripts
belong with their HTML in the managed study workspace, including Markdown. Use the [Windows project paths](#windows-project-paths) for new PC outputs and the registered source for an existing study. The [study-artifact policy](review-artifacts.md)
distinguishes them from plans, approved definitions, instructions and operational
documentation. Ordinary study manuscripts now resolve through the external source registry.
Protected historical originals remain local compatibility evidence; reader,
notebook and print verification remains in the
[Figure 2 G/H/I audit](../paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up). Preserved
byte-sensitive records are not moved or weakened automatically.

Scientific status (accepted/proposed/superseded), presentation status (frozen display/active draft) and storage role (local record/external archive) are independent. Age and filenames do not establish authority. `current-state.json` is the sole scoped presentation pointer. Other JSON evidence is version-bound. Existing indexes may be mutable; frozen records and published transfer checkpoints are not.

Existing `history/` and `lineage/` paths preserve earlier freezes, selection pointers and corrections. Keep active scientific selections in `configs/paper-figures/selections/`. Bind new freeze evidence to the owning version outside Git. If a publisher requires an old repository path, migrate and verify that dependency first.

The original element specification and two linked source reviews retain their byte-sensitive paths under `docs/analysis/figures/`. The [maintained element explanation](../paper/figures/shared/iteration-workflow.md#scientific-element-identities) owns the later supported extension; exact historical hashes resolve preserved originals. Six brief compatibility pages preserve historical links; they are registered exceptions, not an active parallel hierarchy.

Use `python scripts/check_repository_structure.py` for read-only ownership, active-link, relocation and immutable-hash checks; add `--external` to verify current bound external artifacts and archive transactions. Do not replace missing storage with an older artifact.

The [migration record](../../records/repository-history/README.md#retired-maintenance-prose) records every source disposition, original hashes and preserved uncommitted state. Update supported consumers and navigation for new moves, preserving byte-sensitive aliases and old checkpoint bytes.

The supporting F/G/H correction pointer retains its original selection path because the immutable element specification links it directly. Its role is indexed under `selections/lineage/`; V12 remains preserved as superseded scoped evidence. Current selections resolve through the freeze index. The old artifact-index path is a redirect to records for the same reason.

The [implementation review](../../records/repository-history/README.md#retired-maintenance-prose) distinguishes completed repository separation from pending historical version dispositions. Operational guides must not contain future command-framework or pilot-progress chapters; those belong in plans or preserved design evidence. The checker also verifies local Markdown heading fragments and preserved originals from subsequent migration records.

Author exception, 2026-10-13: `to_implement.md` is retained at the repository root as the author's working request notes. It is not the plan-status index or a scientific decision register. Its historical source remains in the archive records.

Live recovery indexes can evolve while their migration-original bytes remain
preserved under repository history. `mutable_index_originals` identifies those
exact originals; it never relaxes a frozen-record requirement. Published
transfer inventories remain unchanged. Read-only external audits recognize only
exact path/hash/size absences from authenticated completed author dispositions;
transfer verification and pruning remain strict. See the [reconciliation](../../records/repository-history/README.md#retired-maintenance-prose).

## Safe maintenance and folder guidance

Classify each item by purpose, authority and lifecycle before choosing its home.
Current guidance, future work, dated evidence, supported code, inherited source
and generated artifacts have different owners. Age, filename similarity and
absence of text references do not prove that material is obsolete.

Before replacing, shortening, merging or retiring anything, account for every
relevant requirement, behavior, dependency and historical identity. Record where
each survives, verify recovery and affected behavior, and retain unresolved
originals. A preserved file that cannot be found or used is not sufficient
completion evidence. Keep exact historical bytes and required compatibility
aliases separate from the maintained successor. Do not normalize protected
line endings or treat a byte-preserving relocation as scientific approval.

Classify documentation by purpose: maintained definitions and explicit decisions
belong in paper guidance, executable usage in running-analysis, and repository
procedures in project-maintenance. Keep future work in Plans and completed
evidence in records; full study manuscripts follow the external study policy.
Link to the canonical owner instead of repeating its rules or current status.
When updating a command example, verify its current path, dispatch stage and
defaults against source. Preserve registered historical/byte-sensitive pages.

Folder guides specialize this policy rather than copy shared procedures:
[configs](../../configs/README.md), [legacy](../../legacy/README.md),
[plans](../../Plans/README.md), [records](../../records/README.md),
[source](../../src/README.md) and [tests](../../tests/README.md).
Use the [script lifecycle](script-lifecycle.md) for commands. Preserve the tracked
`Plans/` spelling across hosts; a case-insensitive checkout can conceal its
lowercase filesystem spelling.

Retired Plan 13/15 accounts resolve through preserved Git context and the
existing archive aliases. Current navigation points to maintained verification
and requirements records; no old-path plan stubs are needed.

## Maintenance retention

Completed maintenance prose does not remain in the working tree by default.
Preserve its exact committed version, account for outstanding requirements and
verify recovery and consumers before retirement. Keep current authority and
operational dependencies accessible; Git-only history is not a runtime fallback.
Use one canonical owner and retain old-path pointers only for demonstrated
current readers. Scope figure-specific material by assembly, panel or joint scope;
shared material has one home. Routine communication belongs in chat.

For current, frozen and historical figure versions, protect the evidence that
traces each retained result back to its producer. Keep the matched legend,
source code, analysis inputs, configuration and environment records, execution
logs, review decisions and exact path/hash bindings that establish that chain.
An archive cleanup proposal must locate and verify the retained evidence and
its reader paths before proposing removal of duplicate or superseded exports.
Keep unique logs, source and provenance records in place when that chain
cannot be verified.

For the paper figure collection, keep the current frozen releases of Figures 1
and 2 and the dependencies that authenticate or reproduce them. Retain the
Figure 3 and 4 drafts, including their checkpoints, version legends and
scientific provenance. Historical Figure 1 and 2 exports outside that scope
may be retired after checking shared inputs and readers. Keep method comparison
records that preserve a distinct analysis recipe or document a selection decision.

For each new Archive copy, record the reader or exact recovery purpose and the
retained identity. Use current folder names for new work. Preserve legacy names
in immutable records and resolver aliases. A retirement proposal identifies each
physical file, its retained source or disposition, the affected readers, and the
results of testing with the former path unavailable. Treat a whole-layout rollback
snapshot as its own recovery decision. Keep its transfer and verification records
when the snapshot itself is retired.

## Check the checkout and its evidence

Run `python scripts/check_repository_structure.py` from Analysis with the project interpreter. This checks local files, named commands, links, identities and the [evidence routes](../../configs/evidence-routes.json) without requiring project storage. The report lists deferred links. A checkout pass cannot confirm an external file or a scientific result.

On the enrolled project disk, add `--project-evidence` to check the routed files and sibling links. An absent, redirected or changed file blocks its use. For a moved record, keep its logical identity and digest, give it one project-relative destination and update the [existing resolver](../../src/classical_conditioning/external_artifacts.py) mapping in the same change. Test the actual consumer with the old path unavailable. Preserve immutable historical references. Never change a hash to clear a mismatch.

Run `python scripts/reviews/fish_catalogue_memberships.py --verify-saved` to check the historical membership baseline against the relocated workbook inputs. This does not rebuild the export or change the [current catalogue](../../README.md#fish-and-experiment-catalogue).

## Routing generated outputs

Start with the [folder map](folder-roles.md) for directory ownership, inherited roles and naming. The table below specifies the physical destinations and publication procedures.

### Windows project paths

Follow [Locate the workspace](analysis-and-paper.md#locate-the-workspace) for the read-only [PC location check](../../scripts/maintenance/check_work_locations.py). Run producers from the owning Git root. The following table governs where their results are saved.

Start at `F:/Analysis + Paper/`. Choose the owning scope before the first durable write. The paths below are relative to that project home. Substitute the actual figure, joint panel, topic, acquisition and publisher-issued revision. On other hosts use the storage procedure and its verified host resolver.

| Deliverable | Physical destination on this PC |
|---|---|
| Code, configs, tests and current guidance | `Analysis/`, in the existing owning module or documentation directory. Keep generated files and historical snapshots outside the repository. |
| Manuscript text, bibliography and figures consumed by TeX | `Manuscript/`. Follow `main.tex` to the active section, bibliography and graphics paths. |
| Figure or panel artwork, including its matching legend | `Paper Figures/Workspace/Figures/<figure>/<scope>/versions/<revision>/`. Use the figure publisher and existing scope, such as `figure-02/panel-g`, `figure-02/panels-g-h-i` or `figure-02/assembly`. Only its publisher advances the state pointer. |
| Study or reading packet | `Paper Figures/Workspace/Figures/<figure>/<scope>/studies/<topic>/`. Keep editable source, HTML and required assets together. The [Figure 2G timing packet](review-artifacts.md#panel-study-and-discussion-folders) lives in the panel workspace. Use `Paper Figures/Workspace/Shared Studies/studies/<topic>/` for a genuinely cross-scope study. |
| Cross-figure artwork or layout comparison | `Paper Figures/Workspace/Shared Studies/cross-figure-reviews/<version>/`. A panel-specific comparison stays with its panel. |
| Explorer figure library and frozen Figures 1–2 HTML | `Paper Figures/`. Open `START-HERE.html` or navigate by figure folder. The shelf contains verified artwork and legend copies and `all-paper-figures.html`. Keep migration evidence and generated manifests in Paper Figures/Recovery/Maintenance Records. |
| Computed numbers, per-fish runs and exported tables | `Processed Data/<existing project>/<run or snapshot>/`. Follow its producer's layout, including `cases/<acquisition>/` where used. A panel's display CSV can accompany the figure version with a binding to the numerical source. |
| Storage audit, chat receipt or verified archive | Audit evidence goes in `Paper Figures/Recovery/Maintenance Records/repository-history/<date>-<event>/`. Use the Analysis receipt helper to record the durable output or its manifest in `Paper Figures/Recovery/Maintenance Records/chat-artifact-review/receipts.sqlite`. Use the storage procedure and the appropriate `Paper Figures/Recovery/Scientific Archive/` scope for approved archival work. |

Resolve the actual parent and existing writer before creating a new topic or revision. Use the [storage procedure](storage.md) to verify external storage. If the intended durable destination is unavailable, report the gap. A preview in chat, attachment staging or Windows Temp can serve the current turn. For delivery, open the saved copy from its canonical path, verify its source, assets and inputs, record the receipt, and give the author that path. The rules below cover naming, retention, temporary outputs and cases where a chat answer needs no file.

Before creating a folder, identify the reader or writer, the files that must travel together, and when its use ends. Reuse the parent when the same reader and retention rules apply. Joint panels share one package. Record a separate numerical export only when it has its own consumer, publisher or revision history. Keep unique diagnostics or notes from a failed job with the run that needs them.

| Output and reader | Save when and where · naming/version rule | Retention and recreation evidence |
|---|---|---|
| Reusable analysis code, scripts, tests and config | Edit the owning tracked file in Analysis. Preserve task changes and record the actual producing Git revision. For uncommitted execution preserve the exact diff, untracked producer or source snapshot in the run evidence. Keep existing external run-bound scripts at their recorded paths. | Git recovers committed bytes. A branch name or clean HEAD alone cannot reconstruct a locally edited run. Promote reusable improvements through the supported entry point. |
| Manuscript, bibliography, release graphics and PDF | Edit Paper's active section or `main.bib`. Record Paper revision and Analysis selection/export digest. Use Paper's existing graphic path when required by TeX. Retain the verified final PDF and release manifest for an explicit release. | Preserve manual prose, supplied graphics and release bytes. Draft PDF and LaTeX auxiliaries are rebuildable after a clean toolchain/build check. An exported graphic is a bound consumer copy. |
| Figure, panel, legend, layout evidence | Publish a requested revision in its existing scope. Keep SVG, matched legend/review HTML, inputs and required evidence together. Use the publisher's version ID, current filenames and state path. | Keep working artwork, manual changes, retained versions and frozen dependencies. Explicit freeze uses the scoped freeze procedure. A successful render or receipt does not approve science. |
| Editable study, notebook, review notes, HTML or shared comparison | For a substantial requested study save one canonical `study.md` and add `study.html` only when requested or required by its reader, together under the owning scope's `studies/<topic>/`, with assets and notebook sources as applicable. Cross-scope studies use `Paper Figures/Workspace/Shared Studies/studies/<topic>/`. Register the source digest and reading route. | Preserve editable sources, revisions, exported notes, section IDs and origins. Test clean rebuild, relative assets and note import. Generated library reading copies are disposable only after checking their consumers. |
| Reading packet for later study, review or discussion | Use the [panel study and discussion route](review-artifacts.md#panel-study-and-discussion-folders) under the owning scope's `studies/<topic>/`. | Verify the reading index, evidence links and any relocated plan links. |
| Numerical export, model fit, table, spreadsheet or chart | Publish at the owning processed project and run/snapshot, with units, schema, selection, parameters and input/member hashes. Keep panel-specific display exports in the figure version with a binding to the numerical source. Preserve existing producer filenames. | Save numbers used in a claim, manual spreadsheet corrections, expensive fits and exact evidence. Demonstrate deterministic export from the identified fit separately from refitting the model. |
| Per-fish processing, cohort and pool | Use existing run family, case/acquisition ID, publication and manifest layout on F:. Keep assignment, QC, missingness/failures, clock evidence, environment, case and pool membership, and snapshot pointer with their producers. | Preserve accepted, disputed, expensive and partial/resumable cases. Reuse only after input, producer and output identity checks. One fish can have multiple assay memberships. Current claims require the [December lineage decision](../paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). Label unverified ancestry unknown and older pipelines historical. |
| Provenance, review and decisions | Keep manifests, measurements and run audits with the run in Processed Data. Bind figure reviews to the owning Workspace package or study. Record adopted decisions in the existing scoped register with evidence links. Put maintenance evidence in `Paper Figures/Recovery/Maintenance Records/repository-history/<date>-<event>/`. | Preserve original evidence, dissent, author holds and the exact versions reviewed. Only the relevant decision or selection record grants approval. |
| Preview, screenshot, image, video or slide for discussion | A transient display can stay in chat. If requested for reuse, used for sign-off, or manually edited, save the original/ editable source and rendered view in the relevant figure version, study or review package before delivery. Use descriptive role and scope, e.g. `<panel>-final-scale.png`. | Preserve evidence of what the author saw. Regenerate convenience views only after comparing against the retained source and checking old links. |
| Logs and diagnostics | Keep producer logs in the run. Preserve command, exit status, environment, actionable errors, retry identity and any unique evidence of a failed or accepted run. Keep one dated maintenance receipt for a completed migration. | Routine successful debug chatter can be scratch. Retain diagnostics explaining exclusion, repair, resume, numerical differences or decisions until those dependencies are reviewed. |
| Chat receipt and handoff | Record each durable output or hashed bundle manifest in the existing F: ledger. For handoff give goal, verified paths/IDs, decisions, open issues, uncommitted work and next action in chat. Persist only ongoing work in its owning plan/index, or a substantial checkpoint alongside its study. | Keep the small receipt and evidence pointers. Reconcile background work to its initiating chat/run. Never make transcripts, credentials or per-chat folders a dependency. |
| Archive and exact recovery | Use the existing archive role and transfer inventories. Record original path, Git object or SHA-256, byte length, preserved metadata, recovery command, restored identity and dependent readers. | Preserve frozen originals and unresolved consumers. Rehearse on an isolated allowed volume. A same-disk archive saves space but cannot recover from loss of F:. |
| Disposable render/build/test scratch | Use an exclusively created per-attempt child of the owning producer's existing scratch location. For small local-only tests use a scoped temporary directory. Give it a unique job/attempt ID, owner and intended lifetime. | Close handles at run exit. Record any unique diagnostics or manual edits first. A failed or interrupted job enters the recovery procedure below. |
| Machine-managed cache and attachment staging | Let the application manage package/browser caches, session files, attachment uploads and internal staging. If a visualization or attachment becomes a deliverable, export its editable source and necessary assets to the corresponding owner, record a digest, and link there. | Leave cache eviction to its owner. Keep a user-provided original when it is a unique input. A chat attachment can remain as a transport copy. Project retention and cleanup never sweep a profile, Temp or visualization root. |

On the Windows PC, open the [project home](<../../../START-HERE.html>) for frozen releases, drafts, panel methods and shared studies. Under Workspace, use Figures for figure packages, Shared Studies for work spanning figures, and Review Library for the current generated catalogue. Under Recovery, Scientific Archive holds historical inputs and Maintenance Records holds receipts and migration history. Keep logical identifiers in source records unchanged.

## Output filenames and versions

Use the smallest set of files needed by the requested reader and the existing publisher. For new figure revisions, use the same scope, topic, date and revision across the set. For example, `figure-02-panel-g-event-windows-20261207-v01.svg` and `figure-02-panel-g-event-windows-20261207-v01-legend.md` belong together. Add a review HTML, PNG, PDF or editable source only when requested or required by that route. For the shareable PNG use the matching `-legend.txt` where the publisher permits. Preserve established filenames and manually edited files. Check for collisions before writing and use the next unused revision for a distinct new version. Never overwrite an earlier draft to declutter.

- Use the root [project home](<../../../START-HERE.html>) as the single overview. Do not create duplicate HTML, review copies or archives by default; link to the canonical artifact in its owning scope. Keep methods notes organized by panel in the existing owning notes. Link existing artwork, matching legends and the owning Markdown notes there. Avoid additional HTML menus and per-draft wrappers. Keep a separate HTML page when the author requests it, an interactive reader needs it or verification binds its exact bytes. When shareable copies are requested, put dated PNGs and matching plain-text legends in `Paper Figures/Workspace/Figures/Draft Review/figure-NN/`. Keep code, technical records, shortcuts and old versions outside these folders. Verify sources, preserve edited copies and update the home guide hashes and catalogue when refreshing.

- Use lowercase, hyphen-separated names for new outputs. Put the recorded publication date (`YYYYMMDD`) and a two-digit revision such as `v01` in the filename of every figure and panel version. Use `figure-02-event-windows-20261207-v01.svg` for an assembly, `figure-02-panel-g-event-windows-20261207-v01.svg` for a single panel, and `figure-02-panels-g-h-i-event-windows-20261207-v01.svg` for joint panels.
- Share the version stem across artwork, reviews and legends. Use role suffixes such as `-review.html` and `-legend.md`. Give supporting outputs consistent role names and preserve fixed names required by publishers and readers, including `manifest.json` and `current-state.json`.
- Restore broken recorded paths after verifying a SHA-256 match. Before a broader rename, prepare a dry-run manifest with old and new paths, SHA-256 hashes and affected readers for review. Preserve paths required by frozen records and use consistent display labels in the indexes.

- Keep dated working exports and paired review links at the figure root. Use only populated frozen/, studies/ and archive/ for new subdivisions. Keep dependent packages intact. Preserve documented legacy paths until their readers and recovery records have migrated.
- Keep working figure, frozen assembly, frozen panels, alternatives, studies and archive distinct in INDEX.html. The guide is a dated view. Consult scoped state and freeze records for selections. Refresh the guide and verify its member hashes when publishing new working exports. Preserve local edits and publish the catalogue pointer last.

- Keep `Paper Figures/` compact. Use verified regular-file copies of the selected frozen assemblies, panels and legends for Figures 1 and 2, and ordinary HTML links for the selected Figure 3 and 4 drafts and their methods. Keep editable packages and technical indexes in `Paper Figures/Workspace/`. Verify the displayed copy and every changed link against the scoped selection. Treat additional or edited files as user work until reviewed.

Allocate the version exclusively and retry on collision. A corrective edit after publication gets a new identity. Store full UTC times in records. Reserve `current` for the owning publisher's pointer. Preserve historical spelling, case, IDs and frozen bytes. Avoid Windows reserved names, trailing dots/spaces and timestamps containing colons. Quote paths containing spaces or plus signs and test them from PowerShell.
