# Plan 20 — Comprehensive Analysis codebase cleanup and consolidation

25 December 2026 · Analysis + Paper · [Implementation status](IMPLEMENTATION_STEP_INDEX.md) · [Coordinator](codex://threads/01a2ac9f-619c-71f2-abe5-8bcb02a77e6e)

## Archive handoff · 29 December 2026

**Plan 20 stays open as the handoff record.** Joaquim approved archiving the coordinator and the original [20A](codex://threads/01a2acb9-2561-7372-a230-308f418101cd), [20D](codex://threads/01a2acb9-5600-7f82-9725-65fc7289d82f) and [20F](codex://threads/01a2acb9-8310-75f3-a016-681031d584a3) chats. The [original assignments](#dedicated-chats) remain available for lookup. This handoff supersedes the older work queue and schedule. Experiment E, all ongoing figure work and imaging continue in their own chats.

| Outstanding work | Owner and next action |
|---|---|
| 20A · Experiment E only | [Experiment E](codex://threads/01a2b8ca-7233-7e93-8775-7b43775441b2) owns the [Plan 02 review](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md). The [execution ledger](<../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/experiment-E-training-only-20261229-v1/analysis.json>) matched its [manifest](<../../Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1/experiment-E-training-only-20261229-v1/manifest.json>). All 96 blocks were computed and all 48 fish awaited Joaquim’s eligibility review at this check. Keep that decision with Joaquim. |
| Wider scientific review | On hold. Keep the 24 December generation stopped and preserve its checkpoints. Its source set changed. Disregard the original A chat’s unchanged-resume proposal. Keep the general matching candidate separate. Reopen only on Joaquim’s instruction for drug pairing, protocol and eligibility checks, assessment of earlier results and independent review under [A1–A3](#a1-drug-condition-matching). Reruns require separate authorization. |
| 20D · Current navigation | [Figure 2](../docs/paper/figures/figure-02/README.md) retains five deferred G/H/I destinations. [Figure 3](codex://threads/01a2add7-4278-7222-973d-8102d509a62b) owns the missing individual-learning HTML wrapper. Use the [verified Markdown](<../../Paper Figures/Workspace/Shared Studies/studies/individual-learning-review.md>). Coordinate any future publication with the owners. Preserve all versions, inputs, guides and access routes for Figure 2 G/H/I and Figure 3. |
| 20D · Historical recovery | Parked with [Main](codex://threads/01a2a981-93f1-7721-87f6-1a20b7a876e9). Keep the [Trace replay gap](#d4-resolve-the-10-second-trace-historical-reader), [26 unresolved registrations, earlier reader gaps and two deferred catalogue changes](#d5-strengthen-checks) on record. The latter concern the Figure 2 starting state and archive README identity. Revisit for a blocked current reader or verified original. Do not rebuild missing files, create HTML or repeat the historical inventory. |
| 20F · Implementation complete | Keep [regression results and limits](#required-verification) with their tested revisions. Three symlink cases need a capable Windows environment. Three general matching cases stay with 20A. Retain both environments and the [export and replay restrictions](#f4-tests). Full external verification remains incomplete. |
| Active integration | [Study command catalogue](../scripts/README.md#study-commands-under-review) and [imaging plan link](backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#four-visits-compared-with-anatomy-in-20241015_01) updated by Main. [US-aligned heatmaps](codex://threads/01a246af-0567-7cf1-9acc-13b6782aa339), [Imaging](codex://threads/01a23796-fbd2-7fc0-9920-b1d98b081de8) and [Experiment E](codex://threads/01a2b8ca-7233-7e93-8775-7b43775441b2) own their active sources. The [layout manifest](<../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/manifest.json>) pins the block-range renderer by path and digest. Keep it with its reader until migration is verified. Each owner should verify the final paths at commit and keep the catalogue aligned. |
| Configuration dependency | Before integrating the spaced Delay changes, the experiment owner should resolve the import cycle between [experiment selection](../src/classical_conditioning/config/experiments.py) and [spaced Delay](../src/classical_conditioning/config/spaced_delay.py). Check alias and dose handling without changing eligibility, then rerun the [dependency tests](../tests/test_command_dependencies.py). |
| Placement | Main reviewed the [folder rules](../docs/project-maintenance/folder-roles.md#keep-the-repository-focused-on-current-work). Migrate the historical workbook and its reconciliation inputs together before retiring the old location. Separate live resolver tables and frozen inputs from past reports before moving any record. Keep the existing paths until the readers pass without them. |
| Retention | Main owns storage. Keep the [item 9 disposition](#item-9--historical-folder-tree), underlying catalogue, linked observation labels, bound Delay pilot and rollback controls. Leave records simplification and other item-level proposals parked. Preserve the 71 caches and personal artwork holds. Keep raw storage and aliases read-only and the December-only processing policy in force. Ask Joaquim before any further deletion. |

**Checks at handoff.** At `0a5c20d` with concurrent working changes, `scripts/review_library.py audit-navigation --summary` and its detailed report identified 11 warnings for six distinct missing targets. Five occurred in both the catalogue and Workspace index, plus the single Figure 3 wrapper. All five viewers passed across 1,721 version entries and 9,441 local link targets counted per viewer. The seven earlier Figure 1 E/F destinations remain absent but no longer caused viewer warnings. All 187 [protected hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/protected-recheck.json>) matched. A repeat of `scripts/check_repository_structure.py` reported only the nine uncatalogued scripts above. The list changed during concurrent work, including the disappearance of the `imaging_ca8_planes.py` warning. Recheck before acting. The December 27 checks below are historical snapshots.

**Archive evidence.** The [regression and retention manifest](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/manifest.json>) verified and the 20 temporary folders were absent. The chat review reported changed or conflicting identities on 35 paths and multiple recorded versions on three. Preserve their histories. Check the current owner and exact version before reuse or cleanup. All 576 listed outputs across the three older manifests verified using their own hash fields. Keep the linked homepage review folders, prior checks and receipts. No new cleanup was authorized by this handoff.

**29 December 2026 · Plan 20A reopened for experiment E only.** [Joaquim’s authorization](codex://threads/01a2b8ca-7233-7e93-8775-7b43775441b2) supersedes the older A holds below solely for the [E roster and workflow](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#experiment-e--29-december-2026). Experiment E means spaced Delay in the 5 mg/L study, distinct from Plan 20 workstream E. Keep every other hold and the December 24 checkpoint intact.

The audit describes an earlier snapshot of the same revision. The [pre-edit inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-plan-20/before.json>) records 27 modified and 24 untracked paths at launch. Its sibling `before.zip` preserves their exact working bytes and supporting guides. Preserve concurrent edits independently. The [December 23 review](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-23-analysis-codebase-cleanup/README.md>) supplies the previous folder baseline.

## 1. Objectives

Make Analysis easier to understand, maintain, execute and reproduce, while preserving scientific correctness, historical evidence, manual work and recoverability.

The project should finish with:

- One authoritative location for each type of decision.
- Reliable, reproducible execution from the current computer.
- A clearly organized codebase separating supported tools, historical reproduction and experimental work.
- Working references between Analysis, Processed Data, Paper Figures and the project guides.
- Existing development safely incorporated into version control.
- Unnecessary files removed only after confirming their dependencies and recovery requirements.
- Automated checks capable of detecting the problems identified in this audit.

The cleanup must preserve the distinction between scientific approval, implementation, presentation selection, historical evidence and storage location.

## 2. Parallel agent organization

### Three parallel packages · 27 December

**Keep all surviving Figure 2 G, H and I versions and all Figure 3 work.** Joaquim’s instruction covers standalone panels, mixed assemblies, model alternatives, explanatory guides, old previews, archived and shared studies, checkpoints, matched legends, source code, numerical inputs and existing access paths. This overrides earlier retirement proposals throughout Plan 20, including items 2, 5–7, 16–17 and 21–25. Preserve a whole package whenever separation is uncertain. Apply the December-only processing policy to current analysis eligibility. Keep older protected evidence out of routine cleanup. No historical reconstruction for display or change of scientific selection.

**Where to find them.** Use the [Figure 2 G/H/I options chat](codex://threads/01a2a2ce-e3b8-7c43-a7c3-5cf514cf3206), [G methods comparison](<../../Paper Figures/Workspace/Figures/figure-02/panel-g/studies/december-version-review/study.html>), [matched styles](<../../Paper Figures/Workspace/Figures/figure-02/panel-g/studies/frozen-style-comparison/study.html>), [GAMM band study](<../../Paper Figures/Workspace/Figures/figure-02/panel-g/studies/gamm-band-20261225-v1/study.html>), [G–I record](../docs/paper/figures/figure-02/panels-g-h-i/current-state.json) and [Figure 2 viewer](<../../Paper Figures/Workspace/Figures/figure-02/INDEX.html>) including “All retained files”. For Figure 3 preserve the [study guide](../docs/paper/figures/figure-03/README.md), [draft shelf](<../../Paper Figures/figure-03/index.html>) and [individual-learning chat](codex://threads/01a2add7-4278-7222-973d-8102d509a62b). A version can be absent from the picker and still be wanted.

**Retirement investigation closed for the three proposed Figure 2 folders. Keep all 25 files.** The [original inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/historical-retirement.json>) tested dependencies of the frozen selection. The [panel and link checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-version-protection/protected-versions.json>) show why the alternatives matter. The October 31 HTML contains the exact starting SVG for both December 5 comparisons. The D statistics HTML contains a changed G and the exact source SVG used by the December 6 Trace comparison. The other December 5 folder retains a distinct G input, renderer and legend. Its render remains unverified. Keep both sets of [verified numerical inputs and transfer records](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-version-protection/recovery.json>). The 6,797-entry transfer manifest can be recovered byte for byte from the proposal and script. The separate verification receipt remains unverified. The [December 25 decision](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-figure-02-g-retirement/decision.json>) was separate. Its 188 retained files still matched at this check and the 68 previously retired paths were absent. Do not extend that authorization.

**Earlier work queue · 27 December · superseded by the [archive handoff](#archive-handoff--29-december-2026)**

1. **20D · Current navigation implemented.** Use the [review guide](../docs/paper/figures/review-library.md) for studies and the [frozen reader](<../../Paper Figures/all-paper-figures.html>) for Figures 1 and 2. [13 missing destinations](#d3-repair-workspace-navigation) remain visible. Seven older E/F links are inside existing HTML, five Figure 2 targets are deferred and one Figure 3 wrapper needs owner coordination. Use the verified Markdown in the meantime. Do not rebuild the stale collection or reopen the 576-path review.
2. **Retention with Main** · [Item 9 is closed](#item-9--historical-folder-tree). Only the old folder browser was removed. Keep the underlying catalogue, the archived review chain connecting G/H questions and Figure 3, and the bound Delay pilot and relocation controls. Review any remaining unprotected document copies and registry differences under their item numbers. See [item 22](#item-22--maintenance-records) for corrected storage findings.
3. **20F · Implementation closed on 27 December.** [Regression, recovery and exceptions](#f4-tests) are recorded below. No further code cleanup is queued for F. Preserve all Figure 2 G/H/I and Figure 3 versions and their dependencies.
4. **Plan 20 stays open.** [The remaining 900 tests](#required-verification) were checked in both Python environments. Keep historical 20D and records simplification parked and retain the 20A hold outside experiment E. The [26 registrations and earlier reader gaps](#d5-strengthen-checks), missing Trace evidence and two catalogue changes remain exceptions. Ask Joaquim before any further deletion.

**Joaquim’s scope clarification · 27 December.** Do not recreate any deleted file, create HTML, or retain historical analyses or old data figures for their own sake. This supersedes older recovery proposals in this plan. Keep all surviving Figure 2 G/H/I and Figure 3 versions and their dependencies. Protect current and frozen work and raw data. Preserve the December-only processed-data rule. Do not republish, rebuild missing targets or change protected versions. Ask Joaquim before deleting anything. [Main](codex://threads/01a2a981-93f1-7721-87f6-1a20b7a876e9) owns storage cleanup.

**27 December · What is safe to open.** The [dynamic check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/after.json>) still passes all 1,721 picker entries. The [direct check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/static-after.json>) still flags seven Figure 1 pages. The [frozen Panel E history](<../../Paper Figures/Workspace/Figures/figure-01/panel-e/versions/frozen-panel-e-heatmap-rows-20261009/PanelE_frozen_and_version_history.html>) contains the first SVG from each of the three held reviews. [All three drawing hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/figure-01.json>) matched after reinstating CRLF in memory. Those previews cannot replace the original HTML. The [protection check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/protected-recheck.json>) matched the previous 187 files and tested the Figure 3 Markdown link in memory only. No publication, change of selection, scientific run or deletion.

**20D · Direct links and workbook repair, 27 December.** [The viewer check](../docs/project-maintenance/storage.md#paper-figure-cleanup-checks) now accepts `--static`. The [corrected baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/static-folders.json>) separates 30 working folder links from missing files. The [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/trial.json>) and [publication](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/publication.json>) changed one duplicate link in Figure 2’s “All retained files” list to the [verified workbook](<../../Processed Data/paper-behavioral-reanalysis/catalogue-inputs-20261202-v01/Historical experiment and fish inventory - corrected 2026-12-02.xlsx>) used by the main shortcut. One supporting row now carries a hash-checked reading path. The original archive reference remains unresolved. [Originals](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/before.zip>) and the prior activation remain available. [All 1,721 picker entries](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/after.json>) passed the dynamic link check. The [protected file check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/protected-recheck.json>) rehashed 187 distinct files. No scientific selection changed.

**Unresolved routes.** [Direct link check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/static-after.json>) returned exit 1 for seven Figure 1 E/F links across 9,612 local targets counted separately per viewer. The [evidence](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/gaps.json>) records four KEEP navigation files and three HOLD review pages. Only the index has an exact verified fallback here and it still points at missing pages. Preserve the references. Separately, eight earlier Figure 2 reading copies match their saved hashes, including three G/H/I pairs. None of their 42 local targets resolve in recovery storage. Keep those copies and the original records. Do not repoint the links or run a whole-library rebuild on that basis. The scoped workbook check left the historical reader and external verification gaps open.

The [eight chat handoffs](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/continuity.json>) remain attached to their [original assignments](#dedicated-chats). B, C, E, G and H remain archived and retrievable. The coordinator retains the parked D exceptions and the completed F handoff. **20A is limited to experiment E.** Eligibility decisions remain with Joaquim. Main closed routine Processed Data cleanup in [Batch 20](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-20/README.md>). Keep raw data and aliases protected, all Figure 3 work intact, the five Figure 2 references deferred, records simplification parked and existing cache and personal artwork holds in force.

**1. Files and documentation · coordinator with B, C, G and H handoffs.** [Exact comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/recovery-comparison.json>) confirm Git recovery for all four copies of each discussion in items 5–7. The six working and reading copies total 55,246 bytes. The two plain Nature migration registries (5,627,554 bytes) match their corresponding source registries after removing one final line feed from the latter. Keep the source and semantic registries. Before any retirement, migrate authenticated paths, the reading index and source registry, prove retrieval through supported readers with old paths absent and reconcile archive obligations with Main. These are logical sizes, not independently reclaimable space.

Keep all 24 incremental ledgers under [item 24](#item-24--generated-catalogue). Keep both catalogue readers under item 14, including the PC reader used by the cleanup procedure. The [publication hook](../scripts/reviews/publication_hook.py) still depends on the item 10 publisher. Maintain [item 16](#item-16--shared-studies-shortcuts), [archive](#item-21--scientific-archive) and [maintenance](#item-22--maintenance-records) holds. See [item 9](#item-9--historical-folder-tree) for the approved single-file retirement.

**2. Code and generators · F with E compatibility review.** [Display scope and resolution](../src/classical_conditioning/figure_display.py) now belong to the package. The working-copy command exposes its existing names and Figure 1 default. The editor no longer imports the command. The [source and import comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/dependency-review.json>) verified all three moved function bodies and found zero direct package-to-script edges in the inspected Python graph. Cyclic edges fell from 26 to 23. [60 focused tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/focused.json>) passed. Validate the selected scope before issuing a new edit ticket if a pre-change ticket fails its source check. Keep existing numerical code pinned. Both [pipeline](../src/classical_conditioning/pipeline.py#L147) and [heatmap](../src/classical_conditioning/figures/population_heatmap.py#L159) hash the kernel source. A future extraction must explicitly preserve or version these fingerprints. Continue the [lifecycle review](../docs/project-maintenance/script-lifecycle.md#package-review-and-extraction-order) without guessing legacy input identities.

**3. Verification and recovery · D with G and H evidence.** [Route tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/routes.json>) distinguish six live Workspace gaps from two additional stale links in the Shared Studies index. In memory, linking directly to the authenticated individual-learning Markdown left only the five deferred Figure 2 gaps. A proposed Shared Studies index linked the maintained guides and retained both worksheet routes with all six destinations present. Neither change is live. Coordinate with the Figure 3 and publication owners first. The exact former HTML wrapper and the relocated migration version each have 13 paths, with only two distinct file identities overall. The former still uses an obsolete relative link. Protect both identities in the December 24 migration review. See [D4](#d4-resolve-the-10-second-trace-historical-reader) for the separate unresolved render record.

### Continuing ownership after the 25 December handoff

The eight links below preserve the original assignments. For current work use this table and the [implementation index](IMPLEMENTATION_STEP_INDEX.md#plan-20-follow-up). Only the coordinator writes the shared Git index and coordinates decisions with Joaquim. Retiring a chat changes no file, hold, scientific decision or publication authority.

| Continuing owner | Responsibility and conditions for closure |
|---|---|
| Coordinator · B and C | Preserve the launch snapshot and both Delay generations. Reconcile concurrent Figure 2, Plan 07 and storage changes with their owners before staging. Keep scientific decisions, Methods, roster evidence and the single editable worksheet distinct. Recheck guide links, hook launch assumptions and catalogue scope after integration. |
| A · scientific correctness · **experiment E only** | Verify assigned dose and block matching, stimulus timing and the E-only 700 Hz run. Preserve prior records. Keep wider integration, including Trace and MK-801, on hold. |
| D · navigation, including G preview dependencies | The Workspace checks and [Trace disposition](#d4-resolve-the-10-second-trace-historical-reader) are recorded. Keep the five Figure 2 gaps deferred with the [figure chat](codex://threads/01a2a2ce-e3b8-7c43-a7c3-5cf514cf3206). Preserve the 54-fish originals and respect the separate 56-fish retirement. Require verified replacements, publication controls and viewer checks before any future publication. |
| F · architecture, E environment and H compatibility | [F implementation closed](#f4-tests). Retain both locked environments and the existing readers. The coordinator retains live compatibility checks for interpreter differences, PowerShell policy, real acquisition selection, catalogue generation, historical learners and preprocessing parity with required optional dependencies. |
| Coordinator · G and H retention | Keep local caches, empty logs, both preview trees, MK-801 staging inputs, workbooks, discrepancies, manual and historical material under their recorded holds. Reconcile overlapping decisions with the latest inventory. Recheck writers, readers, recovery and author disposition before any physical cleanup. Preserve failed checks, archive indexes and legacy sources. |
| [Main](codex://threads/01a2a981-93f1-7721-87f6-1a20b7a876e9) · external storage | Main recorded [Batch 22](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-22/README.md>). Carry forward prior holds and dependencies here. Coordinate historical reader and storage changes with their owners. Keep linked files immutable. Obtain the final disposition and rerun external checks against stable publication controls before closing Plan 20. |

Bring choices affecting scientific use, live runs, deletion, shared publication or conflicting author instructions directly to Joaquim. Keep independent checks moving while those choices are pending.

### Dedicated chats

| Chat | Responsibility | Priority | Suggested lead |
|---|---|---|---|
| **00 — Cleanup coordination** | Integration, dependencies, progress and final acceptance | Continuous | Astra |
| [A — Scientific correctness](codex://threads/01a2acb9-2561-7372-a230-308f418101cd) | Protocols, drug comparisons, eligibility and scientific code | On hold | Astra |
| [B — Git and active development](codex://threads/01a2acb9-320f-7891-805d-1817f537d27c) | Preserve and organize existing changes | Critical | Astra |
| [C — Decisions and documentation](codex://threads/01a2acb9-415f-7e91-883a-7d310b29de93) | Canonical decisions, guides, plans and duplication | High | Astra |
| [D — Navigation and recovery](codex://threads/01a2acb9-5600-7f82-9725-65fc7289d82f) | Missing references, study sources and historical readers | High | Astra |
| [E — Execution environment](codex://threads/01a2acb9-6f2f-72f0-9074-f8c8e6ea94b6) | Dependencies, configuration, paths and reproducibility | High | Sol |
| [F — Code architecture](codex://threads/01a2acb9-8310-75f3-a016-681031d584a3) | Refactoring, script organization and maintainability | High | Astra |
| [G — Repository clutter](codex://threads/01a2acb9-9cbe-7c91-91a2-92349eb49853) | Generated files, local staging and safe removal | Medium | Sol |
| [H — Historical consolidation](codex://threads/01a2acb9-ab44-7b63-ad90-19e4e29e07ca) | Records, archives, historical utilities and retention | Medium | Astra |

The existing external storage chat retains ownership of its Batch 2, Batch 3 and subsequent storage cleanup operations.

### Subagent allocation

Each workstream lead should use up to three concurrent subagents within the available execution capacity. More independent tasks can be queued as agents finish.

| Stream | Subagent 1 | Subagent 2 | Subagent 3 |
|---|---|---|---|
| A | Drug definitions and matching | Protocol and eligibility policies | Independent scientific reviewer |
| B | Git inventory and recovery | Active producer dependencies | Commit and change-set reviewer |
| C | Scientific decisions | Root guides and studies | Plans, instructions and consistency |
| D | Missing manuscripts | Figure and HTML navigation | Independent recovery verification |
| E | Python and dependencies | Windows workflows and paths | Configuration and guard tests |
| F | Source architecture | Scripts and command lifecycle | Regression and dependency analysis |
| G | Caches and hidden folders | Local outputs and previews | Independent deletion-safety review |
| H | Repository history | Frozen and compatibility records | Historical recovery testing |

Subagents should receive bounded assignments, explicit file ownership and an expected evidence-based return.

Independent reviewers must assess the actual work without relying solely on the implementing agent's conclusions.

### Coordinator responsibilities

The coordinator will:

1. Create the eight project chats with their specific assignments when execution begins.
2. Maintain links to each chat, its owner, dependencies and pending decisions.
3. Monitor progress and collect findings without requiring Joaquim to relay information between chats.
4. Allocate shared files to a single writer.
5. Approve technical integration after reviewing evidence.
6. Coordinate requests for author decisions and cleanup approvals.
7. Perform final cross-stream verification.
8. Keep independent work progressing whenever one stream is blocked.

Use the actual F: checkout throughout. Do not create additional working copies or parallel project trees.

### Parallel execution rules

- Keep A on hold outside experiment E and historical D parked. F implementation is complete. Use the continuing ownership table for archived assignments.
- Multiple streams may implement simultaneously when their files and dependencies are independent.
- Only one agent may edit a particular shared file at a time.
- Only the integration owner may stage and commit shared changes.
- Only one authorized publisher may update shared navigation or storage registries at a time.
- Serialize expensive disk-intensive checks when concurrent execution would interfere with ongoing analysis.
- Do not modify code used by an active producer until its source identities and execution state have been reviewed.

## 3. Workstream A — Scientific correctness

**Reopened for experiment E only on 29 December.** Use the [E producer](../scripts/workflows/delay/experiment_e.py) and [scoped matching tests](../tests/test_experiment_e_matching.py). The assay-specific matcher checks assigned dose within each physical block. Exposure timing comes from workbook 13. Keep the general candidate separate. The wider acceptance criteria below remain pending.

Resolve scientific implementation risks before broader refactoring.

### A1. Drug condition matching

At audit time the puromycin condition definitions allowed opposite-dose groups to pass the generic matched-condition check.

Starting evidence:

- [Experiment definitions](<../src/classical_conditioning/config/experiments.py#L194>)
- [Spaced Delay definitions](<../src/classical_conditioning/config/spaced_delay.py>)
- [Pipeline consumer](<../src/classical_conditioning/pipeline.py#L482>)

Tasks:

- Introduce explicit treatment identity, dose and concentration units.
- Preserve existing MK-801 compatibility.
- Require matching treatment, dose, assay and relevant experimental block.
- Preserve legitimate untreated comparisons.
- Check every consumer of condition matching, including heatmaps and learning onset.
- Examine historical outputs for actual exposure to this defect.
- Preserve the existing drug PDF and its renderer pending that assessment.

### A2. Protocol verification

Audit and test:

- Fixed Trace puromycin.
- Both spaced Delay blocks.
- Training and retraining schedules.
- Catch-trial mappings.
- Condition aliases and recording-name interpretation.
- Independent recording clocks and phase boundaries.
- Missing or malformed protocol events.
- Explicit separation of pilot and approved experimental groups.

### A3. Discarding and eligibility

Reconcile the approved timing policy across implementation and documentation.

- Terminal pulse strictly greater than 475 ms.
- Nominal 100 ms pulses within 75–125 ms.
- Nominal 50 ms pulses within 25–75 ms.
- CS duration and pairing tolerances.
- Five-second tracking and movement requirements.
- Missing observations, detector uncertainty and visual-review requirements.

Preserve author-controlled exclusions and the approved processing-generation boundary.

### Acceptance

- Every valid and invalid drug pairing has a regression test.
- Independent review confirms the implementation matches the approved scientific definitions.
- Existing valid comparisons remain unchanged.
- Any affected historical result is identified explicitly.
- Scientific reruns and new eligibility decisions remain separately authorized.

## 4. Workstream B — Git and active development

Protect existing work before changing repository structure.

The original audit baseline is commit `fd1b61579d49fd5ae5ec8a8e2bcd16ef291c8f35`, with 24 modified tracked files and 24 untracked files.

### B1. Establish a recoverable baseline

- Reinventory tracked, modified, untracked and ignored material.
- Record hashes of changes and relevant source files.
- Identify active producers and their exact source dependencies.
- Preserve local edits and untracked source bytes through verified recovery.
- Check line-ending differences and Git object identities.
- Coordinate with the external-storage chat before touching archive indexes.

### B2. Separate existing changes into coherent packages

| Package | Contents |
|---|---|
| B1 | Project routing, launch instructions, hooks and receipt changes |
| B2 | Location checker and its tests |
| B3 | Fish catalogue publishers, scientific audit and README references |
| B4 | Puromycin configuration and protocol verification |
| B5 | Figure 3 Delay dynamics package and tests |
| B6 | Figure 2 alternative studies, plans and navigation |
| B7 | Historical MK-801 replay command |
| B8 | Archive relocations and verified recovery indexes |

Review each package against the actual working tree before committing.

### B3. Preserve version-specific verification

The Delay dynamics package contains two distinct verification stages.

- [Original verification](<../../Processed Data/paper-behavioral-reanalysis/delay-dynamics-20261224-v01/verification/unittest.json>) recorded six tests.
- [Corrected export verification](<../../Processed Data/paper-behavioral-reanalysis/delay-dynamics-20261224-v01/comparison-corrected/unittest.json>) recorded seven tests.

Preserve both source generations and their corresponding results. Establish the corrected export as the appropriate current reading route.

### Acceptance

- Every pre-existing change has an identified owner and disposition.
- Untracked scientific and maintenance code is recoverable.
- No active producer loses its original source identity.
- Reviewed local commits are independently recoverable.
- No blanket staging, reset, forced checkout or automatic push.

## 5. Workstream C — Decisions, guides and documentation

Establish one maintained authority for each question.

### C1. Canonical ownership

| Information | Authoritative location |
|---|---|
| Scientific decisions | `docs/paper/decisions.md` |
| Shared scientific definitions | `docs/paper/methods/` |
| Accepted scientific selections | Scoped selection files and frozen-analysis records |
| Current artwork | Scoped presentation state |
| Individual fish decisions | Reviewed cohort manifests and evidence |
| Fish catalogue | Current dated catalogue under Processed Data |
| Implementation requirements | Owning numbered plan |
| Implementation progress | `Plans/IMPLEMENTATION_STEP_INDEX.md` |
| Execution instructions | `docs/running-analysis/` |
| Repository procedures | `docs/project-maintenance/` |
| Editable studies and worksheets | Paper Figures Workspace |
| Original execution evidence | Versioned numerical run |
| Historical evidence | Records and verified recovery packages |
| Accessible project explanation | Root project guides |

### C2. Resolve known contradictions

1. Correct Plan 02’s current 400 ms instruction and annotate the superseded interview wording.
2. Reconcile the root guide’s spaced Delay B hold with the December 24 authorization.
3. Preserve the December 23 admission decision as historical evidence.
4. Keep pilot C deferred and whole-fish eligibility unresolved where applicable.
5. Reconcile current catalogue membership, historical membership and manuscript eligibility.
6. Check all remaining decisions for similar supersession problems.

### C3. Eliminate competing editable documents

At audit time the [root discarding chapter](<../../02 Discarding and shared methods.md>) and [external worksheet](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>) reproduced the same 27 decision rows. Verify the later [guide revision](<../../Analysis changes.md>) before changing either.

- Keep the external worksheet as the single editable interview document.
- Retain stable row IDs and author wording.
- Summarize the policy and link to the worksheet from the root chapter.
- Preserve deferred rows and unresolved decisions.
- Transfer approved standing choices into the decision register.
- Keep run-specific decisions in their original manifests.

### C4. Review the entire documentation hierarchy

Cover:

- All five root chapters and the main guide.
- `docs/paper`, including every figure folder and Methods.
- `docs/project-maintenance` and `docs/running-analysis`.
- Compatibility pages under `docs/analysis` and `docs/maintenance`.
- All numbered plans, backlog and Figure 3 learning notes.
- Repository instructions, project skills and publication hooks.
- Root README and command documentation.

Protect `Plans/extra/` and `to_implement.md`.

### Acceptance

- Every maintained decision has one unambiguous owner.
- Historical decisions remain recoverable with their original scope.
- Current instructions do not contradict approved policy.
- No competing editable worksheet remains.
- Root guides remain useful and readable without becoming another decision register.

## 6. Workstream D — Navigation and historical recovery

Repair broken references and strengthen verification before cleanup.

### D1. Recover four missing registered manuscripts

| Manuscript | Existing recovery evidence |
|---|---|
| Figure 1 review agenda | Verified scientific archive and Git history |
| Figure 2 review agenda | Verified scientific archive and Git history |
| Figure 2 G independent review, October 14 | Verified scientific archive and Git history |
| Figure 2 G implementation review, October 15 | Verified scientific archive and Git history |

**Complete · 27 December.** The [study-source registry](<../docs/paper/study-sources.json>) classifies all four as archived study sources. The [route audit](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/routes.json>) and [independent recheck](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/follow-up.json>) verified the saved hashes of all 30 registered sources, including these four. Their historical routes work. Keep the current guides as the editing locations.

### D2. Resolve six missing review HTML targets

The six original entries have dispositions. One was removed from navigation and five remain deferred.

- `g-draft`
- `h-descriptive`
- `h-model`
- `i-render` resolved by removal from navigation under D3a, item 2
- `i-range`
- `i-pooling`

**Five deferred by Joaquim.** Keep these five entries open and preserve every alternative. Separately, a [trial on eight earlier reading copies](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/figure-02.json>) matched 21 of 42 target paths by identity, covering 98 of 174 link occurrences. The remaining 21 paths require 20 distinct hashes. No page had all its targets. Keep the original readers, including the G/H/I pairs. No trial routes were published.

The retained alternative for `i-render` remains separate. Never substitute equivalent content for an authenticated original.

### D3. Repair Workspace navigation

**27 December · Reader access and warning counts.** The [review guide](../docs/paper/figures/review-library.md#check-the-catalogue-without-publishing) now puts the studies before maintenance commands and links the [individual learning methods](<../../Paper Figures/Workspace/Shared Studies/studies/individual-learning-review.md>) directly. The [guide check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/guide-check.json>) verified all 29 destinations and preserved the existing links and bookmarks. The source matches both registries and the saved Markdown. The published index and every figure version remain unchanged.

The [navigation summary](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/navigation-summary.json>) reports 18 warnings. [Comparing paths](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/route-check.json>) identifies 13 distinct missing destinations. Five Figure 2 targets appear in both the catalogue and Workspace index. The index also references the absent Figure 3 wrapper. The remaining seven are Figure 1 E/F viewer links. The [full before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/navigation-before.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/navigation-after.json>) reports match exactly. Both modes retain the failing status. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/checks.json>) passed all 1,721 picker entries and [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/protected.json>) retained their hashes.

**27 December · Current figure access implemented.** The [figure guide](../docs/paper/figures/README.md) opens the existing frozen Figures 1 and 2 reader. The [Figure 1 guide](../docs/paper/figures/figure-01/README.md) links the December assembly, D/E and F/G/H directly. [All six artwork and legend hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/routes.json>) matched the selected state. The earlier E/F labels belong to a different arrangement. Keep the October selections accessible in their own scope.

The [separate collection check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/collection.json>) correctly refused a stale publication. Its source states advanced. Do not run a publisher to browse saved figures. [Viewer checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/checks.json>) matched the previous 1,721 picker entries and the seven broken direct links inside the unchanged viewer. No substitutes were assigned to those links. [All 187 protected file hashes and controls](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/protected.json>) matched. Preserve every Figure 2 G/H/I and Figure 3 version.

- The original 11-link count is superseded. The [current Workspace check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/routes.json>) found six gaps in 59 links. Five are D2. The remaining Figure 3 HTML wrapper is absent. The [saved Markdown](<../../Paper Figures/Workspace/Review Library/9d895eb15a358f2a/reading/outputs/shared/studies/individual-learning-review.md>) matches the maintained study and both registries. [Testing that link](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/protected-recheck.json>) left only D2. Leave the live reference intact under item 3 pending coordination with the Figure 3 and publication owners.
- The Workspace README landing link passed. No repair is needed there.
- Check root navigation, Markdown links, library entries, generated indexes and bookmarks.
- Preserve notebook identities, annotations, manual edits and original review versions.
- Check every affected Figure 2 alternative study against the December 24 retention decision.

### D3a. Simplify the project homepage one item at a time

**Joaquim’s decision, 25 December 2026.** Keep [the project homepage](<../../START-HERE.html>) as the single entry point. Start the clutter review at `F:/Analysis + Paper/START-HERE.html`. Follow its actual links through the figure and Shared Studies viewers, generated menus, reading bookmarks and nested indexes. Compare this inventory with the underlying versions and folders to catch duplicate, stale and unlinked material.

1. For each item, show Joaquim what it contains, why it exists, the exact version, its readers and whether a successor covers it. Record his decision before advancing. Start with the seven [Workspace references](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-plan-20-df/review-links.md>). The homepage is item 1. Do not repair the rest in bulk.
2. Keep the visible scientific choices to verified frozen work and alternatives that are both maintained and actively under study. Require a current question, owner, latest update and next action for alternatives. Review ordinary drafts, old checkpoints, historical menus, shared discussions, recovery links and duplicated guides for removal from the homepage by default. Keep useful methods and provenance reachable from the relevant figure.
3. For any current data display, require December 2026 processed data from the [approved pipeline generation](../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). Verify input hashes and processing records. Raw recording dates, later renders and copy dates do not establish this. Flag older or unverified inputs even in frozen figures. Preserve the frozen original and ask Joaquim about conflicts before changing visibility or proposing a replacement.
4. Separate removing a menu entry, retiring a study and deleting stored files. Check embedded artwork, manual notes, notebook identities, scientific records and downstream readers. Keep unique evidence and recovery paths. Route proposed storage changes to Main for a separate author decision.
5. Update generators and publication controls together. Preserve required bookmarks and test the actual master page, all viewers and retained links before, during and after a reversible trial. Compare selections, source hashes and frozen dependencies. Record each outcome in the [implementation index](IMPLEMENTATION_STEP_INDEX.md#plan-20-follow-up). Keep 20A and the five deferred Figure 2 links on hold.

#### Item 2 · October 10-second Trace draft

**25 December, B approved.** Removed the [four entries](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/trace-retirement/removed.json>) from the catalogue and Workspace list, including the three cards present on START-HERE. Preserve the individual viewer selections, unrelated range and pooling alternatives and historical snapshots pending separate decisions. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/trace-retirement/after.json>) matched the baseline.

**Physical cleanup mandate for every homepage item.** Use START-HERE.html to identify actual files for deletion. Follow links, embedded content and generated copies to the packages, inputs and archives behind them. Inventory paths, hashes, duplicate identities, manual work and readers. Pre-December 2026 processed data is designated for deletion. Identify it by processing lineage even inside figure packages. Never infer age from recording dates or filenames. Protect raw data everywhere, including D: and aliases. Separate research notes and artwork from processed inputs. Main owns removal after a reviewed file list, dependency resolution, rollback checks and author confirmation.

**Protected as a panel I dependency.** Keep the package and its routes. The following investigation may establish lineage only. The [file inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/trace-retirement/files.json>) covers the October package. Prioritize fish outputs, windows, pooled bins, statistics, trajectories, model products and bootstrap draws. Trace the old `all10sTrace-full-v1` inputs to their present locations or verified prior disposition. Do not remove a whole package by date. Resolve the [six pinned records](../docs/paper/figures/figure-02/current-state.json#L1141), D/E corrections, missing evidence in D4, [assembly](../scripts/paper/figure_02/assembly/explore_figure2_columns.py#L96), [pooling](../scripts/paper/figure_02/assembly/figure2_median_pooling.py#L100) and [Figures 3/4 readers](../scripts/paper/shared/trace10/analyze_figures34_trace10.py#L42). Check shared controls, archive copies and frozen dependencies before retirement. No physical deletion in this step.

#### Item 3 · Figure 3 methods discussion on hold

The [Figure 3 synthesis chat](codex://threads/01a2add7-4278-7222-973d-8102d509a62b) owns consolidation of the four original discussions and related plans into [one working account](<../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md>). Follow the [Figure 3 retention decision](../docs/paper/figures/figure-03/README.md). Leave the [shared methods note](<../../Paper Figures/Workspace/Shared Studies/studies/individual-learning-review.md>), snapshot and Workspace references intact. Item 17 supersedes the homepage link only. The [Figure 3 guide](../docs/paper/figures/figure-03/README.md#earlier-studies-and-discussions) now links directly to the note. Verify coverage of unique methods, caveats and citations with that chat before considering further consolidation. Flag any pre-December processed inputs for Main without removing dependencies during this hold. The discussion itself is methodological text.

Source chats for continuity are [Reopen the criteria](codex://threads/01a25082-b741-7bb1-817f-59171fc863e7), [Biology first](codex://threads/01a25082-a7c2-7f11-9685-cddefde1042b), [Learner detection strategies](codex://threads/01a250f2-f94d-7801-bc49-073e6002ad56) and [Figure 3](codex://threads/01a2489d-6f85-7d33-89e0-c88107b4d8ed). Keep [later critiques and dynamics](codex://threads/01a2a2cd-b29a-7cd3-9d01-f73053a84fda) distinct. Joaquim manages archiving those chats.

#### Item 4 · Figure review agenda retired

26 December 2026, B approved. Removed the agenda from START-HERE, the figure catalogue, Workspace list, Shared Studies viewer and README, file index and active reading manifest. Deleted the editable and reading copies after a reversible trial. The [retirement record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/agenda-retirement/retirement.json>) identifies both paths, the retained archive and the verified routes. The [final viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/agenda-retirement/final.json>) matched the baseline. This was editorial text. No processed data or artwork changed.

Keep the [archived original](<../../Paper Figures/Recovery/Scientific Archive/repository-history/study-source-originals/source-migration-2026-10-23/payload/docs/paper/figures/shared/review.md>). The [historical legend builder](../scripts/paper/shared/build_legend_review.py#L796) still reads the repository stub. The source registry and both historical source routes resolve to the archive. Keep published historical manifests intact. Item 5 is the 16 October Nature comparison cited by [Plan 07](07_FIGURE_BUILD_TOOLS.md#5-nature-main-figure-presentation-profile).

#### Item 5 · Nature guidance consolidated

26 December 2026, C approved for consolidation and removal assessment. The [maintained figure guide](../docs/paper/figures/shared/iteration-workflow.md#nature-source-comparison) now records the dated production conflicts, delivery checks and sources. Plan 07 directs readers there. The October comparison is off START-HERE, the curated catalogue and Workspace reading list. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-guidance-review/after.json>) matched the baseline. File inventories still list the physical sources. No files were deleted.

**Removal assessment.** The [four verified copies](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-guidance-review/dependencies.json>) comprise the editable text, reading copy, 18 October source snapshot and 23 October migration archive. [Git recovery](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-guidance-review/recovery-check.json>) matched the exact bytes at `c6415dd11427e6ccda51622d6b49c1a69c15b37e:records/figure-reviews/nature-guidance-20261016.md`. The [registry and route inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-guidance-review/source-check.json>) identifies dependency paths. No figure version in the live model references this note by name or digest. The transfer inventory binds the archive by hash. Removing the files alone would break study resolution, the active reading manifest and registered archive routes.

**Pending for Main and 20D.** Keep the files pending author disposition. To remove the working pair, retire the Shared Studies listing and update the reader manifest, file indexes, registry and activation routes together. For complete removal also provide verified Git recovery to historical readers, reconcile both archive paths with a separate disposition record and check snapshot integrity. Preserve historical manifests. Test the normal readers with the paths absent before deletion. Limit any proposal to the Markdown copies. Never infer permission to remove the presentation package.

#### Item 6 · Nature migration audit

26 December 2026, C approved for consolidation and investigation. The [figure guide](../docs/paper/figures/shared/iteration-workflow.md#october-migration-and-the-black-review-box) now records the box-only clarification and preservation of existing sizing and typography. Plan 07 directs readers there. The interrupted handoff is off START-HERE, the curated catalogue and Workspace reading list. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/after.json>) matched the pre-change baseline. The [Batch 9 checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/batch9-guards.json>) reconcile three older activation hashes against Main’s recorded publication. No migration files were deleted.

**Discussion.** All [four Markdown copies](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/discussion.json>) match Git at `c6415dd11427e6ccda51622d6b49c1a69c15b37e:records/figure-reviews/nature-main-migration-20261017.md`. Main and 20D can review them alongside item 5. First migrate the registry, reading manifest, Shared Studies list and storage routes, prove historical access to the exact Git bytes and account explicitly for both archive inventories. Keep historical records intact.

**Package.** The [file-by-file audit](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/audit.csv>) covers all 58 files present (100,149,620 logical bytes). [Disposition and limits](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/disposition.json>) · [Reader and identity matches](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/assessed.json>) · [Repository scan](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/repo.json>) · [Workspace and manuscript scan](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/external.json>).

- Review the two plain `figure-0N-registry.json` files first (5,627,554 bytes). Each corresponding `source-registry.json` adds only a final LF. Preserve source registries and semantic registries. Verify reconstruction and update exact path and digest records before any retirement. Review eight geometry, style and text reports separately (3,244,532 bytes). Check dynamic readers and unique measurements.
- Keep six files behind eight unselected viewer IDs, ten historical workflow files and 32 evidence or history files. The [Figure 1](../docs/paper/figures/figure-01/current-state.json#L1372) and [Figure 2](../docs/paper/figures/figure-02/current-state.json#L661) states bind two [evidence records with ten supporting files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/evidence.json>). Figure 3 records the prior state hashes. The [Trace reader](../scripts/paper/figure_02/trace3/assemble_figure2_trace3_matched.py#L38) names the Figure 2 semantic registry. No direct package or digest hits appeared in the scanned December freeze folders. Indirect dependencies remain possible.
- [29 catalogue paths](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/nature-migration-review/former-paths.json>) are absent from this folder. One Figure 2 source resolves to an exact Figure 3 reference. The other 28 original routes failed, including the Figure 1 source SVG. The methods text matches Git with LF endings. Preserve the historical gap and avoid claiming full replay. For any proposed removal, get author disposition and test the retained readers with paths absent.

#### Item 7 · Paper review agenda consolidated

26 December 2026, C approved for consolidation and removal assessment. The [paper review page](../docs/paper/review.md) now routes readers to the owners below. Removed the old agenda from START-HERE, the curated catalogue and Workspace reading list. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/paper-agenda-review/after.json>) matched the baseline. This review changes no data, scientific decisions or frozen selections.

| Original question | Owner and December reconciliation |
|---|---|
| 1. Protocol timing | [Plan 05](05_FIGURE_4_CR_PROFILES.md#timing-and-independent-evaluation). Check corrected events and actual pairings. Distinguish CS duration, logged pairing gap and nominal endpoint. The [clock discussion](codex://threads/01a24d5c-00ff-7bb2-b0a8-2ca64cc9aaef) leaves physical latency uncertain. |
| 2. Recording and cohort | [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#from-recording-to-eligible-fish). Whole-fish adjudication and shared identities apply. The [drug discussion](codex://threads/01a2a4fe-9c18-7a13-a287-43e92b8768b5) and 24 December processing permission do not settle eligibility. Keep 20A paused. |
| 3. Vigor and bouts | [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#from-recording-to-eligible-fish) binds the December detector and within-bout filter. Do not reopen the old metric contest. |
| 4. Examples and pooling | [Plan 07](07_FIGURE_BUILD_TOOLS.md#from-example-fish-to-population-panels). Preserve illustrative selection, trial mapping and fish weighting separately. The [alternative main figures](codex://threads/01a2b44f-fb2a-7e33-9267-9ea41c4779f0) remain a proposal. |
| 5. Empty bins | [Plan 06](06_ANALYSIS_AND_STATISTICS.md#observations-and-claims). Distinguish observable stillness, undefined intensity, missing tracking and interpolation. |
| 6. Learning and extinction | [Plan 06](06_ANALYSIS_AND_STATISTICS.md#observations-and-claims). The [Figure 2 comparisons](codex://threads/01a2a2ce-e3b8-7c43-a7c3-5cf514cf3206) do not select a new model or date onset and extinction. |
| 7. Individual learning | [Plan 06](06_ANALYSIS_AND_STATISTICS.md#observations-and-claims) and the [Figure 3 discussion](codex://threads/01a2add7-4278-7222-973d-8102d509a62b). Joaquim considered both hypothetical fish potential learners with less confidence in B. Keep that example separate from a validated classifier, the two reporting targets and any training-only prediction. Leave Figure 3 materials intact. |
| 8. Response timing | [Plan 05](05_FIGURE_4_CR_PROFILES.md#december-observational-drafts) separates [Figure 4](codex://threads/01a24893-545d-74d2-a7fa-79f4716882d8) probe and block drafts from proposed scaled-activity profiles. Independent evaluation and treatment of unmeasurable responses remain open. |
| 9. Release | [Plan 08](08_FIRST_RELEASE_FIGURES_1_TO_4.md#panel-evidence-handoff). Main Figures 1–4 require their supporting evidence. Supplementary composition remains separate. |

**Physical disposition pending.** The [four copies and historical routes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/paper-agenda-review/agenda.json>) match Git at `c6415dd11427e6ccda51622d6b49c1a69c15b37e:docs/paper/review.md`. Main and 20D should preserve the current repository review page, which is now a different document. Historical resolution still expects the original. Before retiring the editable and reading copies migrate the source registry, reader manifest, Shared Studies listing and file indexes. Before removing the 18 October snapshot and 23 October original, verify historical recovery from Git, reconcile the transfer inventory and activation routes, and test with paths absent. Preserve the prior inventories. Do not remove material on the basis of the December processing rule. These are editorial records. No physical deletion approved here.

#### Item 8 · Fish worksheet navigation

**C implemented.** Removed the two fish-discarding links from [START-HERE](<../../START-HERE.html>) and its [catalogue](../docs/paper/figures/review-library.json). Keep the [editable worksheet](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.md>), [reading view](<../../Paper Figures/Workspace/Shared Studies/studies/fish-discarding-review/study.html>) and provenance together in Shared Studies. [Plan 02](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md#fish-decision-worksheet) opens both. The [source registry](../docs/paper/study-sources.json) records the new routes.

- Rows 17–22 are accessible from [Plan 06](06_ANALYSIS_AND_STATISTICS.md#deferred-discarding-questions-rows-1722) and the [Plan 3.1 entry point](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md#cohort-and-comparison-eligibility).
- Rows 23–27 are accessible from the [Figure 3 learning notes](../docs/paper/figures/figure-03/learning-notes.md#eligibility-and-denominators), [Plan 05](05_FIGURE_4_CR_PROFILES.md#timing-and-independent-evaluation) and [Plan 5.1](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md#consequences-of-learner-eligibility-for-figure-4). The interview stays paused at row 17. No cohort or model decision changed.

[All 27 rows and 162 cells matched](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/worksheet-navigation/item-8.json>). The [before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/worksheet-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/worksheet-navigation/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/worksheet-navigation/after.json>) viewer checks agreed across five pages and 1,721 versions. The trial was reversed before publication. [Recovery and file identities](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/worksheet-navigation/change.json>) cover the navigation change. No physical deletion.

#### Item 9 · Historical folder tree

**C implemented for navigation.** Removed the directory search from [START-HERE](<../../START-HERE.html>) and [the route generator](../scripts/reviews/folder_routes.py). Kept the section anchor and shortened its heading. All other homepage links stayed in order. The [route test](../tests/test_folder_publication.py) builds without the directory search and checks repeat publication. The [isolated check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/rebuilt.json>) passed. A live rebuild still encounters the missing historical Figure 2D 54-fish SVG. Keep that separate hold. The live page was updated directly with [guarded rollback](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/change.json>). [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/trial.json>) and [published viewer checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/after.json>) agree across five pages and 1,721 versions.

**27 December · Retirement complete.** Joaquim approved removal of only `2026-12-06-folder-review.html` after [Main](codex://threads/01a2a981-93f1-7721-87f6-1a20b7a876e9) found no active rollback dependency. The [removal record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/removed.json>) identifies 1,460,763 logical bytes. No other copy of the old search interface was verified. Its search and inferred purposes are lost. Preserve the catalogue and [observation labels](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/observation-labels.json>).

The [dependency review](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/retention.json>) found no literal name or digest in 21 checked readers and controls. The [reversible trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/trial.json>) and [final check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/retirement-verified.json>) matched the pre-removal checks across five viewers and 1,721 entries. All seven existing Figure 1 static link gaps remained unchanged. The 187 protected file hashes, 11 catalogue files, five Delay pilot files and four relocation snapshots matched. Keep the pilot while its publication hook depends on it and the relocation snapshots for protected figure rollback.

The retired [Plan 18.1](../records/repository-history/2026-12-06-plan-retirement/18.1_AI_OUTPUT_POLICY.md), 15 saved homepage snapshots and [six verified ZIP members](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/disposition-request.json>) refer to the removed interface. Their old links will fail if restored. Preserve the records as written. Do not recreate the browser.

**27 December · What the browser contained.** The [read-only comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/folder-data.json>) matched all 44,766 catalogued directory names exactly to the SQLite capture. The folder page embedded names and status flags. It had no links to the listed folders and did not fetch their contents. Its search and inferred purposes are historical. The [observation record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/folder-tree-navigation/observation-labels.json>) preserves 91 extra observations, 93 also catalogued and 14 navigation labels.

Keep the [catalogue](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-06-cross-drive-catalogue/>) and item 14 readers. Its file table records paths, sizes and times for 310,751 entries. The capture has six gaps. It cannot certify file equivalence, restore contents or establish current processing eligibility. The [receipt helper](../.agents/skills/chat-artifact-review/scripts/receipts.py#L123) queries catalogue membership. The [processing inventory builder](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-06-cross-drive-catalogue/build_fish_processing_versions.py>) queries these rows and the [fish membership reader](../scripts/reviews/fish_catalogue_memberships.py#L91) uses its verified index. No raw or historical directories were opened from the tree.

#### Item 10 · Delay inventory pilot

**C implemented for navigation.** Removed the pilot and empty historical section from [START-HERE](<../../START-HERE.html>), removed the generator route and removed the study and export links from the review guide. The script catalogue retains the required technical entry for the live receipt dependency. The [shared methods guide](<../../02 Discarding and shared methods.md>) now checks the original December inventory directly against its snapshot manifest. Preserve that snapshot and the pooled observations. The [reconciliation](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/item-10.json>) matches all 94 unique recording IDs grouped by status to the export, Markdown and HTML. These counts describe recording QC only.

**Retirement assessment for Main and 20D.** [Exact files and copy search](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/inventory.json>) and [remaining dependencies](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/retirement.json>) identify three separate tasks. No physical removal approved here.

1. The Shared Studies pilot contains the page, Markdown and publication manifest. No duplicate package verified. Retire only after migrating all three activation bindings and regenerating the version inventory and file index. Keep historical audit and rollback records intact.
2. The two-file export contains a reproducible status table and its own manifest. The study manifest binds both. Preserve the [verified publication evidence](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/dependencies.json>), including the original producer source and input identities, before considering joint retirement. The current script differs from the embedded source. The original inventory is outside the removal scope.
3. The [publication hook](../scripts/reviews/publication_hook.py) imports the dedicated publisher on Windows Stop and relevant PostToolUse events. Preserve the startup hook, session and digest checks, manifest and input verification, safe publication and receipt recovery with their [tests](../tests/test_folder_publication.py). Both receipts exist under historical paths. The [previous lookup](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/pilot-before.json>) missed both current paths. On 27 December the [receipt helper](../scripts/reviews/delay_inventory_publication.py#L104) began resolving the historical and current names on both sides. [Read-only verification](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/pilot-after.json>) found both receipts under both names. [Hook tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/hook-tests.json>) retain the session, digest, operation and path checks. No receipt replay or publication. Do not recover existing receipts again. Remove the dedicated code only after decoupling the hook and tests. The earlier script copy in C-drive recovery stays with Main.

[Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/trial.json>) and [published checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/after.json>) agree. [Route check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/rebuilt.json>) excludes the pilot. Live regeneration still encounters the separate historical Figure 2D preview hold. Keep the existing Figure 2 and Figure 3 holds.

#### Item 11 · Figure 3 event-window draft

**B implemented.** Removed only the 7 December Delay event-window draft entry from Recent reviews on [START-HERE](<../../START-HERE.html>) and its [generator](../scripts/reviews/pc_landing.py). The [route comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/route.json>) confirms all other links stayed in order. Preserve the embedded provenance reference, entire package, [Figure 3 guide](../docs/paper/figures/figure-03/README.md) access and frozen display. The [16 December release and reader checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/delay-pilot-navigation/item-11.json>) explain why the underlying material remains necessary.

[Both December packages and guide links](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/packages.json>) were verified against the [pre-change hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/retained.json>). [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-event-window-navigation/after.json>) viewer results agreed. No scientific edits or deletions. The [Figure 3 chat](codex://threads/01a2add7-4278-7222-973d-8102d509a62b) continues to own the individual-fish and control comparisons. Its [working synthesis](<../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/figure-03-synthesis-2026-12-25.md>) distinguishes Test evidence from training support. Cleanup does not settle those criteria.

#### Item 12 · Figure 3 fixed-window draft

**B implemented.** Removed the 5 December draft shortcut and the now-empty Recent reviews section from [START-HERE](<../../START-HERE.html>). The [generator](../scripts/reviews/pc_landing.py) omits both dated draft links and the heading. It keeps its other Figure 1 and 2 links and emits no list when empty. [Route check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/route.json>) confirms all other live links stayed in order.

[Package checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/packages.json>) cover the 5 and 7 December drafts and [Figure 3 guide](../docs/paper/figures/figure-03/README.md) links. [Retained file hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/retained.json>) include both complete packages, the [comparison reader](../scripts/paper/figure_03/delay_direct_methods.py), guide, Figure 3 state and frozen display. [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/figure-03-fixed-window-navigation/after.json>) viewer results agreed. No scientific changes, reruns or files removed. Leave the [Figure 3 discussion](codex://threads/01a2add7-4278-7222-973d-8102d509a62b) in charge of interpretation.

#### Item 13 · Processed Data navigation and audit

**C implemented for navigation.** [START-HERE](<../../START-HERE.html>) retains the main [Processed data](<../../Processed Data/>) shortcut. Removed only the duplicate in Review history and storage records and aligned the generator with the main label. [Route check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/processed-data-navigation/route.json>) confirms the destination and unchanged order of all other links. [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/processed-data-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/processed-data-navigation/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/processed-data-navigation/after.json>) viewer results agreed. No data removed or archived.

**Routine storage cleanup closed by Main.** The [starting four-directory inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/processed-data-navigation/scope.json>) describes the original scope. [Batch 20](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-20/README.md>) closed the routine review. The [remaining inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-20/remaining.json>) covers behavioral review and paper reanalysis. Keep both. Use the rows below for provenance and dependency checks when a specific superseded run, uncertain lineage or changed reader is identified. Main owns storage actions, historical replay and shared-file accounting. No new routine deletion batch. The inventory alone cannot establish scientific eligibility.

**December 2026 processed data only.** Identify pre-December processed products for retirement, wherever embedded or copied. Separately flag December products that predate or fail the [4 December pipeline with applicable 5 December refinements](../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). Only verified eligible inputs can support current claims. A December filename, copy, render, or analysis of an old table does not qualify it. Mark uncertain or mixed lineage unresolved. Protect raw acquisitions and copies everywhere, including D: and aliases, TXT files in scratch and QC areas, and any raw content discovered within runs. Preserve scientific decisions, receipts and frozen originals. Escalate conflicts with reproducibility or frozen dependencies to Joaquim.

| Audit stream | Scope and first checks |
| --- | --- |
| 1. Fixed 10 s Trace | Closed in [Batch 19](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-19/README.md>). Joaquim accepted loss of historical replay. The December 2 trial map and its remaining derivatives were deleted after current and frozen dependency checks. Preserve raw sources, current runs and figures. |
| [2. Behavioral review](<../../Processed Data/behavioral-reanalysis-review-20261204/>) | Separate independent QC, author review packets, sentinel tests, Figure 1 examples, decisions and active snapshots from stopped jobs, duplicate derivatives and caches. Reconcile [batch 11](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-26-batch-11/README.md>) and [batch 14](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-26-batch-14/README.md>) with current pointers, permissions, hard links and writers. Respect cache holds. |
| 3. Historical timing | Main retired the timing comparisons in [Batch 20](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-20/removal.json>). No historical rebuild. |
| [4. Paper reanalysis](<../../Processed Data/paper-behavioral-reanalysis/>) | Trace runs and snapshots through manifests, logs, cohorts, fish catalogues, clock and eligibility rules, model and figure inputs, live pointers and readers. Check interrupted exports, abandoned intermediates and scratch separately. Reconcile [MK-801 replacements](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-26-batch-12/README.md>), verification inputs and the protected item 10 inventory. |

**Handoff and completion.** Return one reconciled inventory to Main. For each run or file group record path, owner, source digests, producer version, execution record, processing generation, downstream readers and tests, hard-link identity, logical and independently reclaimable bytes, proposed disposition and holds. Reconcile all paths and count shared bytes once. Report current December work, pre-December retirement candidates, other obsolete December products, unresolved dependencies and protected material separately. Require verified replacements or an explicit reproducibility decision, reversible absence and reader checks, rollback evidence and Joaquim’s disposition before Main removes anything. Record final paths and exceptions in Plan 20.

#### Item 14 · Historical catalogue readers

**C implemented for navigation.** Removed both 6 December catalogue links and the empty Review history and storage records section from [START-HERE](<../../START-HERE.html>). The [landing generator](../scripts/reviews/pc_landing.py) still verifies copies and registers reader routes without advertising them. [Route check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/route.json>) confirms the remaining links, main Processed data shortcut and embedded workspace guide were preserved. [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/after.json>) viewer results agreed. [All catalogue files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/retained.json>) including SQLite, scientific evidence and both readers retained their hashes. No physical deletion.

**Retirement assessment for Main and 20D.** Keep both readers for now. [Reader and code audit](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/retirement.json>) confirms identical inventory payloads with different navigation. The [Figure 4 guide](../docs/paper/figures/figure-04/README.md) uses the PC reader for the grouped export family. Its four static panel bookmarks resolve. Its old library link points to a missing Paper Figures/START-HERE.html. Record that gap without changing the historical file.

1. Before retiring pc-index.html, preserve its route maps, migrate the Figure 4 reference and verify the grouped family and its legends. [Rebuilding in memory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/cross-drive-navigation/navigation-diff.json>) matched the saved bytes only after reusing both saved PC maps and applying five static link changes and one dynamic link change. The original HTML alone is insufficient.
2. Before retiring index.html or the two archived build_reader scripts, separate the catalogue dependency in build, publish, refresh, validation and the [cutover](../scripts/maintenance/publish_figure_library_cutover.py) and [rehearsal](../scripts/maintenance/rehearse_figure_library_cutover.py) checks. Preserve independent link verification, activation and rollback. Test with both readers absent and verify the live guide and all affected tools before asking for disposition. Leave historical references and recovery records intact.
3. Keep the database, its builder, fish-processing inventories and builder, assessments and scientific evidence outside this retirement scope. [Fish membership code](../scripts/reviews/fish_catalogue_memberships.py) reads the processing inventory. No reader retirement is authorized here.

#### Item 15 · Catalogue introduction

**C implemented.** Replaced the homepage self-link and outdated figure status paragraph in [the guide source](<../../Paper Figures/Workspace/Review Library/guide-00.json>) and [START-HERE](<../../START-HERE.html>) with instructions for Current panels and Find a topic. [The other links and six legend checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/catalogue-introduction/route.json>) are unchanged. The guide refresh reproduces the saved homepage exactly. [Baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/catalogue-introduction/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/catalogue-introduction/trial.json>) and [published](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/catalogue-introduction/after.json>) viewer results agreed. The root folder questions are recorded separately under G1 and H1. Nothing deleted.

#### Item 16 · Shared studies shortcuts

**27 December · C implemented for navigation.** Removed the main menu link, the [catalogue introduction link](<../../Paper Figures/Workspace/Review Library/guide-00.json>) and “Browse shared/reference artwork” from [START-HERE](<../../START-HERE.html>). Updated [both generator paths](../scripts/reviews/ordered_library.py#L426), publication hashes and the activation manifest. [Change record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/change.json>) confirms all other links, guide refresh and legend checks. [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/before.json>), [reversible trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/trial.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/after.json>) agree across five viewers and 1,721 versions. [Regression tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/tests.json>) ran 55 cases with one skip. No studies, viewer files, processed data or historical evidence removed.

**Browser retirement investigation.** Keep [the reader](<../../Paper Figures/Workspace/Shared Studies/INDEX.html>) pending migration. Its [929 rows](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/audit.json>) have no selected flag set. This says nothing about work outside the catalogue. The four figure pages reuse [the renderer](../scripts/reviews/versions.py#L671). Retire only the shared page branches in [full builds](../scripts/reviews/ordered_library.py#L387), [incremental refresh](../scripts/reviews/incremental.py#L411) and [archive repair](../scripts/reviews/archive_supporting.py#L79) after replacing URL, source, legend and bookmark validation for every shared row. Migrate publication and activation bindings, generated file lists, [browser checks](../scripts/reviews/browser_links.py#L32), tests and [storage guidance](../docs/project-maintenance/storage.md#paper-figure-cleanup-checks) together. Prove coverage and rollback with the page absent. Preserve shared study registration.

**File review for Main and 20D.** [Per-path catalogue](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/files.csv>) covers all 2,672 Shared Studies files (1,139,537,848 logical bytes), 3,848 Scientific Archive files and 15 other linked files. [Link breakdown](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/recovery.json>) separates 484 direct archive targets of version rows, 41 additional static targets and 3,323 further markup targets. Of those further targets, 3,284 also appear in other figure viewers. Treat them as dependencies. The 123 repeated hash groups involving Shared Studies are comparison leads. Check identity, hard links, manual edits, raw/processed lineage, recovery, active readers and holds per bundle. Static discovery does not settle dynamic references or nested archive contents. No deletion clearance.

1. [Numerical leads](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/dependencies.json>) include the September learner comparison pinned by the [Figure 2 guide builder](../scripts/paper/figure_02/panel_g/build_study_guide.py#L50) and nine manifest-matched Parquet files in the two October 3s/10s Trace packages. Check producer lineage and shared controls against the December rule. Keep [Figure 3 on hold](../docs/paper/figures/figure-03/README.md) and preserve [Figure 4 readers](../scripts/paper/figure_04/trace3_model_draft/build_figure4_3strace_model_draft.py#L139). Send confirmed older processed files to Main only after dependency resolution and author review.
2. Keep the 474 old Delay targets together. The 418 previews and 56 reports match the [transfer inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-18-pc-output-cleanup/old-delay-run-records-and-previews-transfer-inventory.json>) and their originals appear in the [prune record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-18-pc-output-cleanup/Results_refactored-archived-prune.json>). Check the other ten direct targets separately. Preserve six Figure 2 evidence assets, three configuration recovery objects and the aliased collection HTML pending replacement of all bindings.
3. Review the [stale study index](<../../Paper Figures/Workspace/Shared Studies/studies/README.md>) and empty transfer logs separately. Carry forward items 3 and 5–10, including the worksheet and inventory. Protect the [26 December layout study](<../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261226-v01/manifest.json>), December methods and timing checks, collection state and offline dependencies. H1 records simplification is parked.

#### Item 17 · Studies and comparisons

**27 December · C implemented.** Removed the Studies shortcut and the entire 12-link section from [START-HERE](<../../START-HERE.html>) and its [generator](../scripts/reviews/pc_landing.py#L120). Preserve verified routes for the historical catalogue. The [publication record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/change.json>) confirms the embedded catalogue and every other link stayed unchanged, including three separate references to the same destinations. [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/trial.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/after.json>) viewer results agree. [Tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/tests.json>) ran 59 cases with one Windows symlink privilege skip.

**Access and ownership.** All [12 original files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-shared-studies/item-17.json>) match their saved hashes and registry entries. [Direct guide links verified](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-studies-menu/routes.json>) for [Figure 3](../docs/paper/figures/figure-03/README.md#earlier-studies-and-discussions) including the shared methods discussion, and [Figure 4](../docs/paper/figures/figure-04/README.md#earlier-planning-and-review). Sent the [Figure 3 chat](codex://threads/01a2add7-4278-7222-973d-8102d509a62b) the handoff. Its synthesis remains first. Only the item 3 homepage instruction changed. Keep the Figure 3 hold, all sources, viewer registrations and historical copies.

**Figure 4 consolidation.** Use the guide to connect the nine historical questions to Plans 05 and 05.1. Retain the preference for blocks before pooled catches and the learner-specific Figure 2G proposal as historical context. The Markdown extraction omits five source snapshots verified in the HTML against the [preservation record](<../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/figure-reviews/chat-planning-20261023.json>). The archived agenda is a checklist. Its old relative links and the Markdown’s sibling record link are unreliable from Workspace. Use the guide’s maintained links. Preserve all three files unchanged. No new method or release decision.

#### Item 18 · Paper Figures folder

**27 December · C, keep the shortcut.** The [project homepage](<../../START-HERE.html>) opens [Paper Figures](<../../Paper Figures/>). Joaquim added `Figures.svg` and `Figures-1.png` through `Figures-24.png` himself. Leave this personal artwork in place and exclude it from cleanup, duplicate searches and further investigation. This instruction supersedes the earlier identification request. No homepage or library changes in this audit.

**Coverage.** The [recursive inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/tree.json>) counted 36,464 files at the first scan, excluding the personal artwork and this audit’s output directory. [Recount and screening](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/screening.json>) found one additional file in live Maintenance Records. Counts and names cover the whole tree. Content checks focused on the public files and dependencies below. The 65 empty files and 74 flagged names include recovery shortcuts, cached code and metadata. Check each bundle’s transfer, rollback and active readers before proposing any action. Keep the existing cache holds. No files cleared for deletion.

| Location | Finding and follow-up |
|---|---|
| Figures 1 and 2 | Keep all [20 verified shelf files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/shelf.json>). The public artwork and legends match the release manifests and Workspace sources. All are linked from the homepage. Preserve direct access to assemblies and panel groups. |
| Figures 3 and 4 | All [12 draft-page links](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/routes.json>) resolve. Keep Figure 3 on hold. The [Figure 4 page](<../../Paper Figures/figure-04/index.html>) calls a November assembly and October models current. Check the [December alternatives](../docs/paper/figures/figure-04/README.md), active questions and processed input lineage with the owner before changing labels or visibility. |
| Workspace | Preserve the working packages, shared studies and catalogue controls. [REVIEW-LIBRARY.md](<../../Paper Figures/Workspace/REVIEW-LIBRARY.md>) still has the five deferred Figure 2 destinations and a missing shared-methods HTML wrapper. The retained Markdown snapshot matches the source. Keep access through the [Figure 3 guide](../docs/paper/figures/figure-03/README.md#earlier-studies-and-discussions). Carry the wrapper forward under item 3. |
| Recovery | Keep both branches out of routine browsing. See [item 21](#item-21--scientific-archive) for the archive audit and [item 22](#item-22--maintenance-records) for three missing handoff destinations after Batch 19. |

The [five-viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/viewers.json>) found no dynamic viewer issues. [Ordinary navigation checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/routes.json>) identified the separate Markdown gaps above. Keep the folder structure stable. Audit recovery and working packages by their existing owners and dispositions.

#### Item 19 · Combined frozen figure reader

**27 December · C, keep the shortcut and reader.** The [Paper figure exports link](<../../START-HERE.html#figure-exports>) opens [all-paper-figures.html](<../../Paper Figures/all-paper-figures.html>). [Embedded artwork and caption checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/item-19.json>) match both December releases. [Historical bindings](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-paper-figures-root/historical-bindings.json>) match earlier Git versions. Current state files and builder differ, while the frozen SVG, legend and freeze-manifest identities and six rendering functions agree. This checks presentation only. The [Figure 2 state](../docs/paper/figures/figure-02/current-state.json#L28) retains provisional scientific status. Keep the existing file and homepage label while they match the approved scope.

**Standing maintenance requirement.** At each new freeze or revision, the figure owner checks whether the approved whole-figure artwork or matching legend changed. Refresh the combined reader as part of that release whenever the approved content or membership changes. A panel-only freeze or draft does not admit a whole figure. Add Figures 3 and 4 individually only after Joaquim approves their respective whole-figure freezes. Update the homepage label to name exactly the included figures.

The [staging tool](../scripts/paper/shared/build_frozen_explorer.py#L18) currently lists Figures 1 and 2 explicitly. This is a release checklist requirement. No automatic refresh was installed. On a change, verify the release manifest, December processing lineage and scientific status for each figure. Stage separately, compare the embedded artwork and captions against the approved originals, check offline display and print layout, and verify the link and viewer controls before and after publication. Preserve the previous working reader until verification succeeds. Never sweep the folder or replace personal artwork.

#### Item 20 · Release folder shortcuts

**27 December · C, completed.** Removed both “Release folder” shortcuts from [Paper figure exports](<../../START-HERE.html#figure-exports>). Keep the [Figure 1](<../../Paper Figures/figure-01/>) and [Figure 2](<../../Paper Figures/figure-02/>) folders, every individual link, the main Paper Figures shortcut and the [combined reader](<../../Paper Figures/all-paper-figures.html>). The [release check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/releases.json>) matched the 12 Figure 1 files and 8 Figure 2 files to the frozen Workspace originals and release manifests. All 20 have distinct contents and direct links. No stale extra files found. Keep both the public copies and their sources.

The [change record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/change.json>) identifies both removed entries and the publication controls. Refreshing the embedded guide preserved the edit. The [baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/trial.json>) and [published check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/after.json>) agree across five viewers and 1,721 versions. The [earlier Explorer shortcuts](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/review-leads.json>) include 20 matching release names. These are rollback records. No Windows shortcuts were followed or removed.

#### Item 21 · Scientific archive

**27 December · C, navigation and six-folder audit completed.** Removed the Scientific archive shortcut from [Paper figure exports](<../../START-HERE.html#figure-exports>). The [recovery note](<../../Paper Figures/Recovery/Scientific Archive/README.md>) now maps all six folders and links to the [storage guide](../docs/project-maintenance/storage.md). The [publication record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/change.json>) confirms all other links, individual releases and the combined reader were preserved. The [baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/trial.json>) and [final](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/after.json>) viewer results agree. No archive contents were retired.

The [archive inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/item-21.json>) counted 19,429 files (22,049,025,200 logical bytes). The comparison hashed 13,366 files, including all repeated sizes. The [809 nonempty duplicate groups](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/duplicate-groups.json>) contain 2,690 files and 252,353,680 repeated logical bytes. This counts one copy per group as retained and says nothing about recoverable disk space. Viewer catalogues directly reference 489 archive paths. Tracked files mention 658 of the repeated hashes. Neither check covers all indirect readers.

- [Migration copies and rollback records](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/review-leads.json>) identify two identical archived Nature migration discussions. Route these to [item 6](#item-6--nature-migration-audit) and check the [recovery index](../records/repository-archive/verified-artifact-locations.json#L836) before combining anything. Keep the two authenticated copies of the earlier archive README while their recovery references remain.
- The [rollback comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-release-shortcuts/rollback-check.json>) matched 28 of 181 December 21 paths at their mapped destinations. All 37 distinct hashes across the other 153 have surviving matches. This establishes content availability only. Consolidate the explanation of the five attempts first. Preserve the distinct cutover scripts and test restoration before retiring any repeated controls.
- Start with October relocation snapshots. The largest repeated group has four identical 10,713,538-byte copies from successive operations. Compare their rollback obligations before proposing one shared source. Preserve the two matching Figure 2 review HTML files pending checks of the [guide builder](../scripts/paper/figure_02/panel_g/build_study_guide.py#L49) and recovery inventory. Keep the 16 matching legend files under [distinct recorded paths](../records/repository-archive/relocations.json#L37636) and the archived Figure 1 legend that matches the December release.

**Handoff to Main.** [File catalogue](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/archive.csv>) and [scope and limits](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/audit.json>) cover all 19,428 files below the six folders, excluding the note itself. Of these, 16,727 nonempty files have unique contents within this archive. The screen combines current paths and sizes, the preceding duplicate comparison, activation records, direct viewer references and selected code and state checks. Missing matches do not establish independence. Use the [candidate paths and comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/candidates.json>) and [viewer and replay bindings](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/bindings.json>) for the following checks.

| Folder | Disposition to investigate |
|---|---|
| figures | First review the [October 13 superseded input cache](../records/repository-archive/singlefish-heatmaps-20261013/transfer-inventory.json#L39). Five unique Parquets total 4,210,085,838 bytes. The [Figure 1 state](../docs/paper/figures/figure-01/current-state.json#L2540) records the historical package. All five paths occur in the version inventory despite zero direct viewer targets. Check actual dependencies and inventory updates. Separate the three [December 3 replay groups](<../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/figure_01_archive_inputs.py#L19>) covering 267 files from this October cache. Protect current and frozen work and Figure 3 in progress. |
| repository-history | Protect all eight files in the December 7 variants package, including [raw tracking data](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-07-joaquim-project-retirement/20230316_02-tracking-backup.json>). Review 36 unique Parquets (591,907,922 bytes) in October F/G/H studies under the December 14 move. The [version collector](../scripts/reviews/versions.py#L86) includes these trees. Four pairs of HTML files match after line ending normalization. Check separate bindings before merging. Verify object coverage before considering eight temporary Git pack files. |
| shared | Compare the October storage review Markdown and HTML with current guidance. Merge remaining useful decisions. Preserve the October 27 collection referenced by the viewer and check the offline artwork sources with [item 16](#item-16--shared-studies-shortcuts). |
| transactions | Of 53 files in two October 31 guide payloads, 38 match reachable Git blobs byte for byte, including 16 unique inside this archive. Verify transfer obligations before reducing those copies. Keep the 15 without matches and the inventories and receipts. |
| maintenance | Consolidate the explanation of the five attempts. Keep distinct scripts and the earlier viewer pages separate from repeated controls. |
| workflow-20261121 | All seven listed skill files match their hashes. Check [legacy notebook dependencies](../records/repository-history/README.md#project-scoped-codex-workflow) before reducing the former tool bundle. Keep the instructions and hashes with any required copy. |

Main was notified of both numerical groups and the raw-data exclusion. Apply the December-only processed data rule by production lineage. For obsolete analyses follow [Batch 19](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-batch-19/README.md>) and retain brief history without rebuilding or rearchiving them. Check aliases, current and frozen readers, latest inputs, hard links and transfer obligations. Present exact losses and scoped changes for Joaquim’s decision before any deletion. No space savings assumed.

#### Item 22 · Maintenance records

**27 December · C, homepage and guide changes completed.** Removed the [Maintenance records shortcut](<../../START-HERE.html#figure-exports>). The [change record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/change.json>) confirms the other 147 references and combined reader were unchanged. The [baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/trial.json>) and [final](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/after.json>) viewer results agree. The [setup guide](../docs/project-maintenance/analysis-and-paper.md#set-up-either-computer) now covers verification in both checkouts and uncommitted changes. The [storage guide](../docs/project-maintenance/storage.md) covers the formatted SSD and the Windows resolver. Do not revive the [three missing destinations](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-scientific-archive/item-22.json>) or superseded processing claims.

**Seven handoffs.** [Audit and recorded dependencies](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/audit.json>). All seven versions differ. The current `Computer handoff.md` is the first retirement candidate. Remove its inherited guard in a future controlled publication, test the other readers and check saved shortcuts before deleting. Review the three December 2 versions and December 21 original with their historical activation records for now. Review the December 24 before and after copies with their applied migration. Preserve the two dated receipts. No deletion authorized by this audit.

**Maintenance Records audit.** The [file list](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/maintenance.csv>) and [folder counts](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/inventory.json>) cover the existing tree at the inventory time, excluding this audit itself. Across 8,873 files (5,539,301,344 logical bytes), 6,781 were hashed, including every repeated size. [1,142 nonempty duplicate groups](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/matches.json>) account for 915,833,649 repeated logical bytes. Space savings depend on hard links, actual readers and rollback obligations. The screen identifies work by package and file. It does not certify individual deletions.

1. **Correction from the [December 24 file comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-version-protection/maintenance.json>).** All 559 files labelled as a rehearsal match write destinations in the applied migration journal. The success record and verifier cover Figure 2 G/H/I and Figure 3 material. Removing the saved files would narrow the original HTML checks. Keep the before and after files, scripts, journal and prior verifier together. The 93 Parquet and NPZ paths resolve to 50 physical file identities. All 25 repeated groups are hard links within each group. Removing the 43 extra names alone would recover zero payload bytes. Do not count the 85,410,167 logical bytes as savings. Check lineage separately with Main. Leave the 17 repeated reader builds under their package controls pending comparison.
2. Compare repeated version catalogues and activation snapshots with the successful cutover records. Keep active controls, receipts and the minimum evidence for required rollback. Consolidate overlapping explanations into brief histories. Preserve the acquisition source package, raw material anywhere, the December catalogue, the receipt ledger and current or frozen inputs.
3. Check whether the [October Git bundle](<../../Paper Figures/Recovery/Maintenance Records/repository-history/transfer-evidence/repository-organization-20261029/receipt.json#L4>) still provides necessary independent recovery. Local reachability alone cannot answer that question. Ask Joaquim before retiring any package.

#### Item 23 · Study reading

**27 December · C, reading section removed.** The [homepage](<../../START-HERE.html>) now keeps only small bookmark links for the 13 documents and their former section. Old addresses forward to retained sources and guides. The same links are available when scripts are disabled by opening the bookmark and following its visible target. [Publication record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/change.json>) and [source comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/reading-audit.json>) cover the change. The generated catalogue, combined reader, figure viewers, Workspace index and all Figure 3 files were left alone.

**Scientific handoff.** The [Figure 1 guide](../docs/paper/figures/figure-01/README.md#reviewing-the-selected-version) consolidates the agenda with the December example labels. The [Figure 2 guide](../docs/paper/figures/figure-02/README.md) separates the December presentation from provisional analysis and October comparisons. It distinguishes a gap at a trial, change from Pre and learning onset. The [methods guide](../docs/paper/methods/individual-learning.md#interpreting-individual-evidence) records the distinction between individual expression, prediction and class membership. No scientific selection changed. Preserve the [Figure 3 hold](#item-3--figure-3-methods-discussion-on-hold).

**Retirement review.** Nine destinations match the publication Markdown byte for byte, and H and I match after line-ending normalization. The maintained [G guide](../docs/paper/figures/figure-02/panel-g/README.md) keeps the exploratory designs retired. The [Plan 03 study](<../../Paper Figures/Workspace/Figures/figure-02/panel-g/studies/delay-timing/03_FIGURE_2_LEARNING_ONSET.md>) includes the later Plan 03.1 route. Keep the 13 publication copies while the manifest and activation records refer to them. Investigate retiring 12 with the snapshot as a unit after checking all readers. Exclude the shared learner review and its copies. The [original comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-maintenance-records/item-23.json>) documents the two stale G links. Compare the October 18 source snapshots of the two agendas and three G comparisons against their October 23 migration records. Protect the registered destinations and the statistical audit. No files deleted.

**Verification.** [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/trial.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/after.json>) viewer results agree. The [bookmark test](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/published-bookmarks.json>) exercises initial loads and hash changes with a simulated DOM and real local file paths. [Focused tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/focused-tests.json>) cover the landing page and bookmark validation. The separate [six pre-existing Workspace gaps](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/routes-before.json>) are unchanged, including the deferred Figure 2 links and the missing shared-methods HTML wrapper.

#### Item 24 · Generated catalogue

**27 December · C, completed.** [Figure viewers](<../../START-HERE.html#workspace-catalogue>) replaces the [55 visible cards](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-study-reading/item-24.json>) with four direct viewer links and a search box. Results appear on demand. All 53 distinct destinations remain searchable, including a single entry for the triplicated Figure 2 audit. Removed the empty discussions heading, inventory footer and inconsistent counts from the homepage. The [library guide](../docs/paper/figures/review-library.md) retains the routes to inventory and legends.

**Regeneration and verification.** The [ordered publisher](../scripts/reviews/ordered_library.py) now generates compact navigation. [Pages-only refresh](../scripts/reviews/figure_shelf.py) verifies the legend inputs without restoring the old guide. The [legacy refresh](../scripts/reviews/pc_landing.py) refuses to overwrite an integrated homepage. Fixed the Windows return link in the [viewer generator](../scripts/reviews/versions.py) after the [initial test](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/focused-tests.json>) rejected a relative parent path. See the [final tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/release-tests.json>) for the symlink privilege skip. Published only the [homepage and its controls](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/change.json>). [Search](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/published-search.json>) and [bookmark](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/published-bookmarks.json>) checks used a simulated DOM and real file targets. All 16 catalogue IDs remain. [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/trial.json>) and [final](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/after.json>) viewer results agree. The [package check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/package-after.json>) covers navigation and published identities. The [six older Workspace gaps](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/routes-before.json>) remain separate.

**Retirement investigation.** The [file and reader audit](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/retirement.json>) identifies five of 24 incremental ledgers (6,376,107 logical bytes) without a matching current activation file hash or current publication name. [Eight earlier publication controls](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/rollback-ledgers.json>) authenticate those five ledgers by name and hash. Retain all five for rollback and keep the other 19 under their existing bindings. The 8,323,437-byte inventory HTML remains bound to the publication and activation. Check its appended historical references before considering retirement with its generator. All five viewers reference `versions.json`. Keep that inventory, the six bound legends, the review snapshots and reader controls. The old standalone renderer still serves other layouts. Retain the shared generator and test coverage. No physical files retired.

#### Item 25 · Draft and checkpoint visibility

**27 December · C, completed.** The [homepage](<../../START-HERE.html#author-review>) now links the [Figure 3 guide](../docs/paper/figures/figure-03/README.md) and [Figure 4 guide](../docs/paper/figures/figure-04/README.md) directly from their cards. Removed the [four earlier Figure 1 shortcuts and both draft tables](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-compact-navigation/item-25.json>). Each guide still opens its draft shelf. Promote an individual alternative only with confirmation that it is still maintained and under study, and with eligible December lineage where applicable. None was confirmed for display. Keep the entire [active Figure 3 investigation](codex://threads/01a2add7-4278-7222-973d-8102d509a62b), all checkpoints, frozen releases and study files. No scientific change or file retirement.

**Bookmark and publication checks.** All 51 IDs survive. Old Figure 3 panel links open the [December presentation](<../../Paper Figures/Workspace/Figures/figure-03/INDEX.html#figure-03-frozen-december>) because its generic panel table still shows October work. The scientific record bookmark opens the authenticated [December receipt](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-16-figure-03-presentation-check/figure-03-delay-expression-cs-us-20261216-v01-release.json>). Figure 4 panel bookmarks open the corresponding viewer rows. The [first trial rolled back](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/rollback.json>) on a JSON comparison error. After checking the original bytes we repeated the same candidate with a corrected comparison. The [publication record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/publication.json>) covers retained files, release links and target checks. The [bookmark](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/final-published-bookmarks.json>) and [search](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/final-published-search.json>) checks used Node with a simulated DOM. The [before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/before.json>), [trial](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/final-trial.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/final-after.json>) viewer reports agree. The cards sit outside the generated catalogue. The [regression test](../tests/test_figure_version_browser.py#L468) covers preservation on full publication and incremental refresh. [Focused tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-draft-visibility/release-tests.json>) include one Windows symlink privilege skip.

**Homepage decisions complete.** Remaining work follows the existing owners.

- **20D** · D1 and the Workspace route audit are complete. Keep the five Figure 2 references deferred and coordinate the remaining wrapper and Figure 3 viewer labels with its owner. D4 is parked pending exact evidence.
- **20F** · [Implementation closed](#f4-tests). Keep both environments and the recorded verification limits.
- **Retention and closeout** · The earlier item-level investigations stay recorded. Consolidate only verified redundancies, present scoped dispositions before removal and run the cross-stream checks under Required verification. Keep 20A on hold, records simplification parked and existing cache, raw-data and figure protections intact.

### D4. Resolve the 10-second Trace historical reader

**27 December · recovery gap recorded.** The [identity and reader check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/trace.json>) confirms the missing 3,446-byte `DE-corrections/render/render-evidence.json` against the relocation, inventory and assembly records. The [22 December deletion journal](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-22-maintenance-rollback-retirement/deletion-journal.jsonl>) identifies a separate rollback copy. A [saved verification](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-22-repository-consistency/final-trace10.json>) succeeded later that day. The [25 December reader](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-plan-20/D/trace-reader.json>) failed. Both current resolution checks still fail. Neither that snapshot removal nor Batch 19 establishes what happened to the live file.

Keep the renderer, reader and compatibility commands. Reopen if the exact bytes surface. Verify the [entire input set](../scripts/paper/figure_02/trace10/assemble_figure2_trace10.py#L45), including corrected artwork, legend, statistics and both registries, before claiming replay. Do not substitute regenerated material.

### D5. Strengthen checks

**27 December · 576 archive registrations reviewed.** [Path-by-path evidence](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/review.json>) confirms 576 missing paths covering 378 distinct hashes. None was present at the expected archive or workspace location. The [20 December journal](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-20-figure-02-rollback-duplicate-cleanup/removal-journal.jsonl>) named all 576 as retained targets. It does not establish when each disappeared. Removing references would reclaim no payload space. Keep the inventory and protection ledger together. No restoration, HTML change, publication or deletion. Ask Joaquim before any deletion.

| Paths | Disposition |
|---:|---|
| 230 | Protect 193 G and 37 G–I registrations and all associated studies. |
| 194 | Keep assembly and provenance records, including the deferred median-pooling link and the [verified December inventory](<../../Processed Data/paper-behavioral-reanalysis/catalogue-inputs-20261202-v01/Historical experiment and fish inventory - corrected 2026-12-02.xlsx>). |
| 2 | One A–C and one D–F reader share artwork with surviving entries. Preserve the associations. |
| 149 | Three A and 146 D–F rows have relocation and retention records. The [adjacent file check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/sidecars.json>) matched each digest across 243 files searched. A match alone does not establish current use. |
| 1 | The [derivative manifest](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/dependencies.json>) pairs the A–C reading copy with the original above. Preserve the verified alternate, without recreating the old path. |

The [22 December crosswalk](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-22-figure-retirement-review/version-crosswalk.csv>) linked 1,475 earlier IDs by source or preserved container and exact hash. None remains a current ID. Six container paths nevertheless connect to 13 artwork hashes in 40 live entries, including frozen G. All 22 distinct preview files verified. This is why a missing ID or direct hash alone cannot clear a registration. No change to Figure 3 or any G/H/I version.

**Implementation.** Use the [shared study, artwork and legend](../docs/paper/figures/figure-02/README.md#figure-2-gi-presentation). The [direct reader checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/direct-after.json>) still verify 54 of 59 study IDs with only the same five deferred gaps. All three G/H/I study IDs point to one verified target. The [viewer check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/checks.json>) matched all 1,721 picker entries and the seven known direct link failures. [187 protected files and controls](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/protected.json>) matched. Full external verification remains pending.

**27 December · Catalogue comparison.** Start with the [figure guides and compact check](../docs/paper/figures/review-library.md#check-the-catalogue-without-publishing). The [summary](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/summary.json>) counts exact path and SHA-256 pairs across all 2,288 saved versions and the protection ledger. Registration alone establishes neither current use nor permission to retire a file.

| Registration | Pairs | Handled by reconciliation | Checked directly | Failed direct checks |
|---|---:|---:|---:|---:|
| Version only | 698 | 1 | 697 | 1 |
| Version and ledger | 2,006 | 3 | 2,003 | 0 |
| Ledger only | 1,665 | 20 | 1,645 | 969 |
| Total | 4,369 | 24 | 4,345 | 970 |

The [full check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/final-full.json>) still fails. Two recovery errors refer to one Figure 2 starting state. The [comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/full-comparison.json>) matched all 972 earlier diagnostics in order and all four declared gaps. The [group check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/groups.json>) traces the one version-only failure and two ledger aliases to [standalone G](../docs/paper/figures/figure-02/panel-g/exploratory/current-state.json). Git revision `ffd5a4c` matches the requested version state. Only history, previous versions and retired draft fields changed since that state. Its frozen display and SVG hash still match. Leave the state, legend, ZIP, G–I group and all other versions untouched.

**Ledger-only breakdown.** Of the 969 failures, 576 belong to the completed Figure 2 package review above, 259 to the earlier investigation, 75 to shared reviews, 35 to the former archive root, 16 to J-drive references, two to G state aliases and six to other paths including the G legend. Keep these separate from physical cleanup. Any future retirement needs a single consistent inventory, ledger and reader change with explicit approval.

**27 December · Follow-up on 122 registrations and 51 dependencies.** The [file-by-file findings](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/findings.json>) cover both sets. The other 83 protected or mixed paths and three earlier E/F gaps retain their previous dispositions. All 173 requested paths still fail [exact source resolution](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/resolution.json>). Only 171 appear in the inventory. All 173 remain in the source ledger. Removing inventory rows alone would leave the failures in [the package verifier](../scripts/reviews/ordered_library.py) and would change the published catalogue hash. No records removed, exemptions added or missing files recreated.

**Current access.** The [display checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/display.json>) resolved frozen Figures 1, 2 and 3, the Figure 2 G/H/I group and standalone G. Two older Figure 1 Trace drafts and the standalone Figure 2 A page failed. A’s [selected SVG](<../../Paper Figures/Workspace/Figures/figure-02/panel-a/versions/figure-02-a-pooled/figure-02-a-pooled.svg>) matched the state. Its review is missing and its stored legend hash differs from the current figure legend. The [panel guide](../docs/paper/figures/figure-02/panel-a/README.md) now gives direct artwork access. Leave the frozen state, legend and selection unchanged.

| 122 registration paths, grouped once by follow-up | Count | Evidence and action |
|---|---:|---|
| Old Figure 1 assembly inputs | 4 | Strict preflight passed A–D and blocked E–H. Keep the [recipe](../docs/paper/figures/figure-01/assembly.md#rebuild) marked historical. |
| Conflicting identities | 20 | The [Trace3 candidate script](../scripts/paper/figure_01/panels_f_g_h/analyze_figure1_trace3_learner_candidates.py) names the former V16 path with a conflicting relocation record. Seventeen other names or stems conflict with recorded hashes and two more have distinct surviving files. The [accepted Figure 2 D/E sources](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/identity.json>) resolved exactly and differ from the missing namesakes. |
| Secondary navigation only in this grouping | 5 | The [read-only page scan](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/attributes.json>) found seven links in an old trace contents page. One overlaps the four assembly inputs and one belongs to the 51. These differ from the seven E/F warnings in the primary viewer check. Leave the page alone. |
| Other legacy roles | 6 | Two earlier Trace10 comparison files, two Trace3 outputs, one assembly output and one earlier print-reader hold. Keep the Trace10 versions separate from the pair the shared replay checks. |
| Linked metadata after the above groups | 61 | 35 adjacent metadata files and 26 other matches. Across all groups, 74 of 122 paths share hashes with [linked metadata](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/linked-evidence.json>), including [larger files checked separately](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/large-metadata.json>). A digest mention alone does not establish a reader. |
| No match in linked metadata after the earlier groups | 26 | The [family check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/remaining.json>) found nine legacy assembly or QC items, six panel E comparisons, three Trace10 history files, three D/E comparisons, two F/G/H reviews and one each for print export, H options and an earlier A working copy. Other removals relied on 22 of these paths. No direct read was established for the missing originals. Leave their status unresolved. |

**51 dependency paths.** Six correspond to five identities requested by the three standalone displays above. Two paths refer to the same Figure 2 A review bytes. Three more are auxiliary learner presentation files. Eleven are the nine polished [Figure 1 layout checks](../records/frozen-analyses/figure-01/panels-f-g-h/history/2026-10-09-version-01-layout/code/register_freeze.py) and two [style references](../records/frozen-analyses/figure-01/panels-f-g-h/history/2026-10-09-version-01-layout/code/freeze_and_style.py). The remaining 31 document outputs or previous selections in the checked flows. These include 28 D/E renderings in the source manifest. The [Version B preparer](../records/frozen-analyses/figure-02/panels-d-e/2026-10-09-version-b/code/prepare_figure2_B_freeze.py) authenticates four numerical inputs there. No replay was run.

**Cross-figure dependencies.** The [shared Figure 3/4 Trace10 script](../scripts/paper/shared/trace10/analyze_figures34_trace10.py) checks the Figure 1 candidate comparison SVG and HTML. The [older Figure 2 assembly](../scripts/paper/figure_02/assembly/build.py) requires a panel A source whose hash also occurs in the pooled style reference. These historical checks do not establish a failure of the current numerical analyses or figures. Protect surviving dependencies. Do not run [verify_bout_review](../scripts/paper/figure_02/panels_d_e/reproduction/verify_bout_review.py) as a read-only check. It writes the comparison page and manifest.

**259 references investigated · 27 December.** The [path-by-path audit](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/audit.json>) covers 126 Figure 1 and 133 Figure 2 warnings. The older KEEP and HOLD labels predate further cleanup. [Main’s handoff](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-batch-4/prior-chats.json>) identifies [Clean up 1](codex://threads/01a29f92-8ec0-7752-9383-1f8732b4878d). Its execution records confirm later draft removals. All 259 paths were absent by the [December 25 baseline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-cleanup-continuation/baseline-external.json>).

**What changed.** All 259 paths and hashes were registered under `ClassicalConditioning Technical` in the verified six-preview manifest. The later working manifest and Batch 4 retained only three. The frozen-landing manifest was changed in place after its original receipt. Its folder date cannot date each removal. The [older Outputs aliases](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/timeline.json>) use a different namespace. A self-reference there cannot establish a deletion. We cannot assign every file to a particular deletion batch. Earlier disposal of other copies relied on 111 of these Workspace paths. None of those findings calls for reconstruction.

| Earlier classification · 122 and 51 follow-up completed above | Paths | Disposition |
|---|---:|---|
| Figure 2 G/H/I families and mixed assemblies | 83 | Protect all surviving versions, shared inputs and remaining routes. The two former selection associations concern the exploratory G and CS-guides drawings. The earlier four-SVG batch changed those selections. The current frozen G and whole-figure SVGs matched their registered hashes. |
| Other paths with matching hashes in code or records | 51 | Dependencies classified. Preserve the [panel A review binding](../docs/paper/figures/figure-02/panel-a/current-state.json) and the [D/E frozen source manifest](../records/frozen-analyses/figure-02/panels-d-e/2026-10-09-version-b/manifests/authenticated-source-manifest.json). |
| Three earlier Figure 1 E/F gaps | 3 | The archived execution named these before the later draft removals. Leave them absent. They account for three of the seven direct link warnings. |
| Earlier obsolete registration candidates | 122 | Classified above. Keep 26 unresolved. No waiver or removal follows from a digest search. |

These are mutually exclusive actions. The source ledger still expects all 259 paths and the inventory still contains 255 exact entries. None matched a current version ID from the old review, exact source binding or artwork hash. The [viewer checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/checks.json>) passed all 1,721 dynamic entries. Seven direct links still fail. The [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/protected.json>) and publication controls matched. No HTML, publication, new archive, analysis, data or figure changes. No full external rerun.

**27 December · Scoped verification resumed.** [Navigation checks](../scripts/reviews/library.py) now include direct links. The [package verifier](../scripts/reviews/ordered_library.py) reports a missing historical copy and continues independent source checks. Strict reconciliation still fails. Changed bytes still stop the check. The [reconciliation check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/reconciliation.json>) identified two references to one unavailable Figure 2 starting state, four previously declared gaps and 4,345 other source identities to check. The [source check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/source-check.json>) returned the two failures plus 970 source diagnostics. This scoped check does not replace the full external run below.

**Earlier screening.** The [source inventory](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/source-triage.json>) grouped 970 diagnostics into 728 distinct content hashes. Of those diagnostics, 145 matched HOLD and 114 matched KEEP by logical path and digest in the December 22 review. The later investigation above supersedes that provisional classification.

The [Batch 4 comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/comparison.json>) found all 968 earlier source names, including all 259 above. The only two additional names are the Figure 2 G exploratory legend and state. The [December 25 ZIP check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/panel-g.json>) verified both exact originals. The [earlier state records](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/follow-up.json>) also identify Git blobs for both requested state hashes across three path aliases. Keep the ZIP, Git evidence and live choices intact. Authenticate complete dependencies separately before any publication.

**27 December · external check incomplete.** The [full run](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/external.json>) returned exit 1. Its [comparison to Batch 4](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/external-comparison.json>) lists 4,387 diagnostics and eight unavailable-evidence messages. Do not treat the reduction from 5,238 as progress. The [browser verifier](../scripts/reviews/ordered_library.py#L224) returned early at historical reconciliation. That skipped the source comparisons which previously reported 968 diagnostics and prevented the four historical gaps from being reported. The 136 additions comprise 115 uninventoried sources, 19 changed resolution messages, a stale archive README identity and the failed reconciliation. These are diagnostic differences, not counts of lost files. The check overlapped local code and documentation changes. The active pointer, catalogue, version inventory and homepage matched their original hashes at both endpoints.

**Two catalogue changes deferred.** [Exact recovery test](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/reconciliation-check.json>) found two independently stored, hash-matched 63,008-byte copies of the missing Figure 2 starting state. Simulating the same verified replacement for its two references allowed reconciliation to return 28 identities and the four known gaps. This is separate from the missing D4 render record and the five deferred Figure 2 links. Item 21 changed the archive README but left the old digest in the inventory. The original 911 bytes were verified inside the earlier rollback package. Leave both live references unchanged under the [version protection decision](#three-parallel-packages--27-december). The filesystem check cannot read the Git copy directly.

27 December · [Local structure](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/structure.json>) and [viewer checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/after.json>) passed. [104 distinct tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/test-summary.json>) passed across the [figure and dependency](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/focused.json>), [compatibility](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/compatibility.json>) and [hook](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-three-packages/hook-tests.json>) checks. Eleven dependency tests ran twice. These are scoped checks. Historical replay and the full suite remain separate.

**30 December · Historical source check.** The [updated evidence](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-30-historical-gap-check/overview.md>) separates missing exact versions from broken paths. An exact alias now resolves both Figure 2 starting-state references. The earlier Figure 4 export-state file exists in maintenance evidence. The registered lookup leaves three historical gaps. The Figure 1 single-fish example opens again. The learner comparison, Figure 2A standalone review, candidate canvas review and five earlier G/H/I reading links remain unavailable. Keep protected packages and selections unchanged. Full external verification is still open.

The audit baseline was:

| Check | Baseline |
|---|---:|
| Registered study sources resolving normally | 26/30 |
| Direct review catalogue entries passing | 59/69 |
| Workspace Markdown links with existing targets | 56/67 |

Extend checks to distinguish local structural validity, external source availability, exact recovery and working browser navigation.

### Acceptance

- All active study and catalogue targets resolve correctly.
- Every historical gap has an explicit supported disposition.
- All affected links work through normal readers.
- Dynamic viewer checks pass before, during and after route changes.
- Scientific selections and manual artwork remain unchanged.

## 7. Workstream E — Execution environment and configuration

Make supported analyses reproducible from the verified project home.

### E1. Python environments

- Verify `.venv` and `.venv-trace` separately.
- Inventory locked packages, optional dependencies and executable consumers.
- Resolve the undeclared `openpyxl` requirement for the December 24 catalogue publisher.
- Verify catalogue generation in an isolated test destination.
- Determine which historical workflows still require Python 3.12.
- Retain both environments until equivalence and dependency requirements are demonstrated.

### E2. Windows configurations

Review the supported Delay and Trace configurations and all Windows launchers.

- Replace unavailable machine-specific defaults in supported workflows.
- Preserve historical J: assumptions in dated reproduction records.
- Resolve raw inputs through verified read-only acquisition paths.
- Route generated run configurations and preflight evidence into versioned run locations.
- Prevent a failed preflight from deleting a tracked configuration.
- Preserve the existing protection against accidentally launching a stale selection.

Update the [Trace preparation tests](<../tests/test_trace_preparation.py>) to exercise the revised behavior.

### E3. Location and storage protection

Extend the location checker to reject inappropriate destinations, including:

- `.codex-remote-attachments`
- `.venv-trace`
- `outputs`
- Other generated, environment and staging directories inappropriate for code.

Test junctions, aliases, redirected directories and protected physical volumes.

Preserve permanent read-only protection for D: and the raw-data HDD.

### E4. Development configuration

Review the editor settings, workspace file, dependency declarations, environment instructions, hooks and receipt tooling for consistency.

### Acceptance

- Supported commands use verified current paths.
- The documented environment contains required dependencies.
- Generated runtime artifacts do not unexpectedly alter tracked scientific configurations.
- Positive and negative location tests pass.
- Historical execution environments remain recoverable.

## 8. Workstream F — Code architecture and maintainability

Simplify the supported code without breaking scientific behavior or historical replay.

### F1. Source package

**27 December · Storage loop resolved.** [The import graph](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/dependencies.json>) went from two cyclic edges to zero. [Protected storage](../src/classical_conditioning/protected_storage.py) owns the PC and raw volume identifiers and the unchanged Windows volume lookup. [PC working storage](../src/classical_conditioning/pc_working_storage.py) still exposes those names and calls the guard for writes. The guard no longer imports the routing code.

One safety correction accompanied the move. If an F: mount reports the raw volume identifier, reject it immediately even when other names are unavailable. The [original](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/guard-before.json>) and [revised](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/guard-after.json>) checks compared 95 synthetic combinations, including inconsistent device responses. Eight outcomes changed from allow to reject, all for the known raw identifier. No rejection became an allowance. The real F: maintenance route passed its read-only location check. No real remount or raw write was attempted.

**27 December · Panel G calculations separated from reporting.** [All seven Panel G edges](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/dependencies.json>) left the set of cycles. No new cyclic edge appeared. [Marginal calibration](../src/classical_conditioning/analysis/inference/panel_g_marginal.py) and [covariance sensitivity](../src/classical_conditioning/analysis/inference/panel_g_hyperparameters.py) now use [shared simulation code](../src/classical_conditioning/analysis/inference/panel_g_simulation.py). [Review extensions](../src/classical_conditioning/analysis/inference/panel_g_review_extensions.py) still exposes the original names. Both functions moved unchanged. [Fresh interpreter checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/runtime.json>) confirmed that calibration leaves the runner and reporting modules unloaded.

**Existing versions and future runs.** [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/provenance-before.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/provenance-final.json>) checks preserve the December G study’s exact `panel_g_review.py` input and the existing Figure 3 BLUP records. Git revision `e34e68f` contains the exact LF bytes for the three edited modules and the unchanged follow-up report recorded in the BLUP snapshot. Its runner hash already differed. This is a partial source match, not a full replay. [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/protected.json>) retained their recorded hashes.

New Panel G stages include the helper through the existing [source snapshot and resume checks](../src/classical_conditioning/analysis/inference/panel_g_run.py). Prior calibration progress requires the original source list and hashes. Do not rebind saved checkpoints. Future Figure 3 BLUP analysis and guide commands also include the helper and no longer reach four Panel G reporting modules through calibration. All original files and version records stay in place.

**27 December · Analysis and configuration imports.** All 12 targeted edges [left the set of cycles](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/dependencies-final.json>). No new cyclic edge appeared. Readers still use the same scientific functions and the public configuration API remains available.

- [Trial outcomes](../src/classical_conditioning/analysis/trial_outcomes.py) and [temporal profiles](../src/classical_conditioning/analysis/temporal_profiles.py) import the experiment lookups from their defining module. The configuration exporter can still read stage settings on demand.
- [Shared verification](../src/classical_conditioning/analysis/candidate_verification.py) owns the two unchanged artifact checks. The [runner](../src/classical_conditioning/analysis/candidate_runner.py) still exposes them. [Metric comparison](../src/classical_conditioning/analysis/metric_comparison.py) now reaches the verifier directly. Grid700 still checks upstream artifacts, clock and trial map.
- A [fresh process](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/intake-check.json>) also loaded the runner through intake, figure initialization and example traces. [Intake](../src/classical_conditioning/intake.py) now imports the theme only inside its three plots. The [final import checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/imports.json>) found neither the exporter nor runner loaded by any of the four readers in either environment.

The original source is available at `6fc8518`, including the exact trial-outcome source in the [December window audit](<../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/audits/2026-12-07-cs-us-window-regression.json>). New runs that fingerprint the changed files will record different hashes. Keep existing execution and figure records tied to their original inputs. [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/protected.json>) retained their recorded hashes.

**27 December · Calculations separated from output.** Public signatures stayed the same. The comparisons use the exact source at `794dc0a` and synthetic inputs. With the fitter enabled, both implementations gave identical learning-onset tables and metadata for [a constant baseline with failed fits](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/onset-fit.json>) and [a varying baseline with successful fits](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/onset-varied.json>). The second case included all six fish omissions and three bootstrap replicates. This small check tests software behavior only.

- [Learning onset](../src/classical_conditioning/analysis/inference/learning_onset.py) computes tables, formulas and onset metadata independently of cohort loading, staging and publication. [All 21 tables](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/boundaries.json>) matched exactly with complete support and with one unsupported response, using simulated failed fits. The omission test checks influence by experiment and fish. The [cohort loader](../src/classical_conditioning/analysis/cohort_outcomes.py) applies the [bout-only aliases](../src/classical_conditioning/analysis/bout_vigor.py) before eligibility and fitting.
- [Movement sensitivity](../src/classical_conditioning/analysis/movement_state.py) compares the selected detector and smoothing windows independently of report writing. [48 comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/movement-equivalence.json>) matched across alignment, missing samples, detector support and window choices.
- [Cohort plots](../src/classical_conditioning/figures/cohort_response.py) share preparation of medians, quartiles and fish counts. Trial and event plots share drawing while keeping their distinct ordering. [Nine comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/cohort-equivalence.json>) matched drawing calls, labels and mappings across three plot types, reversed rows and missing quartiles. No pixels were rendered.

The [source comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/boundaries.json>) records the prior and revised hashes. The existing [collection record](../docs/paper/figures/main-paper-current-state.json) identifies the earlier learning-onset source exactly. Its other two source hashes already differed. Keep prior records bound to their original inputs. New runs that fingerprint these modules will record new hashes. [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/protected.json>) matched their recorded hashes. No historical 20D work, figure changes or deletion.

**27 December · Intake retry logic separated.** [Intake](../src/classical_conditioning/intake.py) now decides what to do with a recording before the batch updates its ledger. An unchanged failure stays skipped unless retry or overwrite is requested. Retry permits verified reuse. Overwrite forces processing for complete triplets. The [comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/retry-equivalence.json>) matched the original implementation across 192 synthetic combinations, including the ledger except timestamps and calls to the mocked verifier, digest reader and producer. No real intake ran. The source hash changed. Keep existing execution records bound to their original code.

**27 December · One recording discovery routine.** [Inventory](../src/classical_conditioning/inventory.py) owns filename parsing, component suffixes and the recursive scan. [Intake](../src/classical_conditioning/intake.py) keeps its import names and rejects duplicate components. Inventory still reports incomplete and ambiguous groups. The [dependency comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/dependencies.json>) found 21 cyclic edges, down from 23, with no added cyclic edges. Both directions of the old exception are out of the [regression allowance](../tests/test_command_dependencies.py). Future [fixed-10-second Trace run records](../scripts/workflows/trace/ingest_fixed10_additions.py) include the inventory source hash alongside intake and trial outcomes. Existing receipts and numerical outputs stay unchanged.

Audit every package and subpackage under `src/classical_conditioning`.

| Area | Planned treatment |
|---|---|
| `analysis` | Separate large inference and orchestration modules into independently tested responsibilities. |
| `config` | Integrate the reviewed scientific definitions from Stream A. |
| `ingestion` | Preserve authentication, timing and protocol responsibilities. |
| `preprocessing` | Consolidate verified duplicate numerical helpers where safe. |
| `figures` | Separate rendering, presentation state and publication responsibilities. |
| `operations` | Consolidate shared operational helpers. |
| `reviews` | Keep reusable evidence and review functionality independent of command scripts. |

The [cycle regression test](../tests/test_command_dependencies.py) now requires an acyclic graph including deferred imports. Keep raw storage permanently read-only, including aliases. Preserve all Figure 2 G/H/I and Figure 3 versions and their shared dependencies. Use the [lifecycle guide](../docs/project-maintenance/script-lifecycle.md) for command and reader compatibility.

**27 December · Tracking helpers consolidated.** [Corrected preprocessing](../src/classical_conditioning/preprocessing/corrected_frame_preprocessing.py) now imports both `_tracking_columns` and `_extract_arrays` from the existing [metric kernel](../src/classical_conditioning/preprocessing/candidate_metric_kernel.py), as the adapter already did. The kernel, detector and fingerprint readers stayed byte-identical. [51 synthetic cases](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/tracking.json>) matched the original results or errors, including column order, missing values and duplicate labels. All three metric hashes matched the [pipeline](../src/classical_conditioning/pipeline.py#L147) and [heatmap](../src/classical_conditioning/figures/population_heatmap.py#L159) definitions. The corrected preprocessing source hash changed. Keep existing run records tied to their original source. No experiment or producer migration from the [independent pipeline audit](codex://threads/01a2b7ae-cc48-7781-8d41-e8aec4b58f29) was undertaken.

The [presentation dependency](#three-parallel-packages--27-december) was removed. Keep the package boundary and cycle regression checks in [the import tests](../tests/test_command_dependencies.py).

**20F · Command interface, 27 December.** [The command parser](../src/classical_conditioning/cli.py) now registers 13 groups in order and shares intake row options. The [original](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/cli-before.json>) and [final](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/cli-final.json>) comparisons cover all 49 subcommands, help text, argument contracts and empty invocations. Expanding the registration helpers reproduced the original parser statements. Dispatch stayed unchanged. [Regression run](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/regression.json>) passed 67 tests with one Windows symlink permission skip. This is interface coverage. No numerical producer ran. In the Trace environment, [plain discovery](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/trace-compatibility.json>) could not import the checkout package. [All 15 focused tests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-viewer-links-and-cli/trace-source.json>) passed on Python 3.12.14 with the checkout’s `src` on `PYTHONPATH` for that process only. Neither interpreter installation changed.

### F2. Script lifecycle

The [script lifecycle guide](../docs/project-maintenance/script-lifecycle.md#command-roles-and-readers) records the current classification. Apply the following roles when adding commands or resolving exceptions.

1. Maintained command.
2. Shared implementation.
3. Supported historical reproduction.
4. Experimental or study-specific producer.
5. Compatibility entry point.
6. Completed migration or transaction utility.
7. Retirement candidate with unresolved dependencies.

Apply the classification to maintenance, workflows, reviews, all four figure folders, shared figure tools and root command facades.

### F3. Figure-specific organization

- **Figure 1:** preserve scoped panel commands and historical recipes.
- **Figure 2** · [Direct imports](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/figure-roles.json>) show that assembly uses Figure 1 normalization and Trace3 still depends on three reproduction modules for statistics and plotting. Retain all G/H/I alternatives, shared assemblies and readers. See [command roles](../docs/project-maintenance/script-lifecycle.md#command-roles-and-readers) for the assembly, review and publication routes.
- **Figure 3** · All 41 top-level tools matched one responsibility each in the [command map](../scripts/README.md#figure-3-command-map). The [static dependency check](../tests/test_command_dependencies.py) reports wildcard imports and modules outside direct stage snapshots without importing the stages. [Twelve manifests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/delay.json>) cover the 14 current Delay modules and study test across generations. The original comparison and robustness stages used an earlier comparison module. Verification binds the earlier test and reaches audit, forecast and models via the audit manifest. Preserve those differences. Replace the 12 wildcard imports and move thread settings to the child launcher only in a successor study.
- **Figure 4** · [Full-window verification](../scripts/paper/figure_04/exports/verify_full_window.py) checks each panel separately from file handling and stops before writing if the SVG changes. [16 synthetic comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/geometry-final.json>) agreed with the original. The [locked October package](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/locked-final.json>) matched its saved coordinate report for both panels. Its original verification source is the LF Git blob at `d87c274`. Future reports use the revised source hash. The two J: model drafts and their checks remain on hold without authenticated replacement inputs.
- **Shared tools:** retain common rendering, publication, layout and verification responsibilities.

### F4. Tests

**27 December · 20F implementation closed.** At `bb3d528`, [13 earlier manifests](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/implementation.json>) matched all 285 listed member hashes. All 39 recorded commit entries were reachable and 41 Python files matched their latest receipts. The only subsequent code change in this closeout was the [saved-draft test import](../tests/test_saved_draft_reconciliation.py). The shared fixture now imports in both package and bare-module discovery. No production code, figure, data, selection or publication changed in this closeout.

**Regression.** [Both environments](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/regression.json>) found the same 1,180 distinct cases through both discovery routes after the fix. In each, 277 passed and three condition-matching tests stayed skipped under the 20A hold. The 280 selected cases include seven isolated Delay tests. All 23 repeated import checks passed after the fixture fix. The remaining 900 were addressed in [plan-wide verification](#required-verification).

**External checks.** [All 187 protected files and 16 controls](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/protected.json>) matched. [Eight lookups](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/recovery.json>) resolved four archived versions by exact hash with superseded paths absent and portable discovery disabled. This tested read access without restoring files. [Five existing viewers](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/navigation.json>) exposed 1,721 version entries with no target errors. The seven static link diagnostics were unchanged. This check read viewer data without launching a browser.

**External verification remains incomplete.** The [full run](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/external.json>) returned exit 1. [All 5,651 diagnostics](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20f-closeout/comparison.json>) came from the review library. Compared with the earlier full run, the checker now reached 970 source diagnostics that match the earlier scoped check. The inventory also gained 306 warnings and lost 12 amid concurrent work. The same eight unavailable-evidence messages remain, including the unavailable archive. These are diagnostic counts. No archive transaction was verified. Historical reconciliation, catalogue publication, workbook and browser checks stay with the coordinator under parked 20D. Do not rebuild missing files.

**Other limits.** Keep the [six pre-existing spaced-delay export failures](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/config-final.json>) separate from regression results. Keep general export off for those two specifications. Retain the [Panel G calibration and historical runner restrictions](#f1-source-package). Leave the 12 Delay wildcard imports and thread settings for a successor study. [Figure 4 replay](#f3-figure-specific-organization) still needs authenticated inputs. The coordinator retains live replay, physical restoration and compatibility checks. No change to 20A, retention decisions or scientific approval.

#### Earlier verification by change

**27 December · Tracking and figures.** [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/regression.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/trace-regression.json>) each passed 62 focused tests, including the changed-SVG guard and the import graph check. [187 protected files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-tracking-and-figures/protected.json>) retained their recorded hashes. The Figure 4 readback used the saved arrays and SVG. No fresh rendering, study execution or publication. Full discovery and external recovery checks remain separate.

**27 December · Storage checks.** [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/combined.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/trace-combined.json>) each passed 34 focused tests covering storage guards, imports, intake and command parsing. [All 187 protected file hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-storage-imports/protected.json>) matched. Simulated drive checks do not replace full discovery or external storage and recovery verification.

**27 December · Panel G regression checks.** Before extraction, 20 tests passed in both [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/baseline.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/trace-baseline.json>). The final [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/combined.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/trace-combined.json>) suites each passed 41 tests including dependency checks, original imports, missing observations, failed bands and supplement integrity before rendering. [Numerical comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-panel-g-imports/parity.json>) matched all 11 synthetic scenarios with two seeds each and five covariance cases in Analysis. This checks software behavior only. No real cohort run, checkpoint resume, rendering, HTML or publication. Full discovery and external checks remain open.

**27 December · Import checks.** [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/regression.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/trace-regression.json>) each passed 66 focused tests, including a fresh interpreter check for implicit package imports. [99 synthetic verification cases](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/verification.json>) matched the prior outcomes and clock calls across three recipes. File reads, hashes and clocks were simulated. Full discovery, rendering, real runs and external storage verification remain separate.

**Configuration export limit.** [In-memory comparisons](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-analysis-imports/config-final.json>) matched the old code across eight experiment IDs and three recipes in each environment. For six standard experiments, all 18 sets of configuration, trial map and report payloads matched. The two [measurement-only spaced-delay specifications](../src/classical_conditioning/config/spaced_delay.py) failed all six general export attempts in both revisions. The [exporter](../src/classical_conditioning/config/export.py) would write the configuration before [trial pairing](../src/classical_conditioning/config/trial_map.py) fails. Avoid general export for these two IDs. No files were exported. Leave experiment definitions and scope with 20A on hold.

**27 December · Calculation checks.** Seven new tests bring the focused calculation suite from 52 to 59 passing in both [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/contracts.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/trace-contracts.json>). A further 31 command, dependency, discovery and intake tests passed in [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/combined.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-calculation-boundaries/trace-combined.json>). Trace used the checkout source on the process path. These checks exclude file-producing heatmap tests, real cohort replay, rendering, full discovery and external storage verification.

**27 December · Navigation and retry coverage.** The [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/combined.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/trace-combined.json>) environments each passed 50 focused tests, including summary output, exit status, source mismatches and retry handling. The additional [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/contracts.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-retries/trace-contracts.json>) checks each passed 52 tests covering learning onset, movement state, tracking and cohort summaries. The heatmap writing test was excluded. These checks do not replace full discovery or production replay.

**27 December · Catalogue validation split.** [Reading targets, publication checks and inventory checks](../scripts/reviews/library.py) now have separate functions. A classified row without a path reports an issue and later checks still run. The [before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/direct-before.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/direct-after.json>) results matched for all 59 direct study IDs, including the same five unavailable Figure 2 targets. The [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/combined.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-navigation-and-checks/trace-combined.json>) environments each passed 41 focused tests. Synthetic discovery tests exercised complete, incomplete, duplicate, generated and malformed names. No raw-data scan, production intake, figure rebuild or full external replay ran.

**27 December · Shared study and historical commands.** The [catalogue](../scripts/reviews/library.py) checks for conflicting hashes on a shared study even offline and computes the digest once per read. All panel IDs and reader failures remain visible. The same 27 focused tests passed in [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/tests.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/trace-tests.json>). The [launcher scan](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-review-payload/dependencies.json>) covered 652 tracked paths. Literal searches cannot rule out indirect readers. The [G guide](../scripts/paper/figure_02/panel_g/build_study_guide.py) requires five missing report SVGs. Separately, the [atlas verifier](../src/classical_conditioning/analysis/review/individual_atlas.py) expects five G report inputs. Four matched and one recording inventory was absent there. This is a replay limitation outside the 576, without any conclusion about saved Figure 3 results. Do not run the old publishers.

**27 December · Shared version checks.** [One iterator](../scripts/reviews/versions.py) now feeds the earlier and live source checks and the supporting archive veto. It retains path-only references for the veto. [Main environment](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/final-tests.json>) and [Trace environment](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/trace-final-tests.json>) each passed the same 23 focused tests. The [reader check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/checks.json>) matched 1,721 picker entries and the same seven broken direct links. [Protected hashes](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-catalogue/protected.json>) matched for 187 files and the publication controls. These scoped checks leave the full external run open.

**27 December · Script constants.** The [launcher comparison](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/launchers.json>) adds the [Figure 1C test](../tests/test_figure1_panel_c.py) and its builder to the two earlier script leads. Require a single earlier module assignment with a literal path under a recognized root. Ignore competing bindings, computed paths and wildcard imports. The same 17 dependency tests passed in the [main](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/dependency-tests.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-registration-dependencies/trace-dependency-tests.json>) environments. No panel builder was executed.

**27 December · Direct script launches.** The [dependency checker](../tests/test_command_dependencies.py) now distinguishes literal script paths from module commands and imports. The [two verified script lookups](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/launchers.json>) connect the freeze and Figure 1 panel B tests to the scripts they call. Both were absent from the import graph. The same 15 dependency tests passed in the [main environment](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/dependency-tests.json>) and [Trace environment](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-retirement-audit/trace-dependency-tests.json>). These are static leads. No producer was launched. Computed names and staged scripts such as the [historical trial checker](../scripts/workflows/verify_historical_trials.py) still require inspection.

**27 December · Command lookup.** The [lifecycle guide](../docs/project-maintenance/script-lifecycle.md) and [dependency checks](../tests/test_command_dependencies.py) now report literal Python module commands separately from imports. The [atlas lookup](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/atlas.json>) finds its isolated worker. The [worker lookup](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/worker.json>) identifies both the atlas and learner comparison. The comparison also imports the worker’s script table. The [verified run](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/regression-verified.json>) had 94 passes and two Windows symlink permission skips across 96 tests. The [Trace environment](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/trace-source.json>) passed 16 overlapping checks with checkout source enabled for that process. These checks do not execute the scientific workflows. The [earlier test assumption](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reader-recovery/regression-final.json>) that neither caller imported the worker was corrected against the [comparison source](../src/classical_conditioning/analysis/legacy_learners.py).

- Preserve independent characterization tests.
- Organize tests around observable behavior.
- Add missing coverage for active new producers.
- Check relative and dynamic imports alongside static imports.
- Preserve historical test invocations where required by execution evidence.
- Document browser checks outside ordinary Python discovery.

### Acceptance

- No new import cycles or unresolved imports.
- Supported CLI interfaces and compatibility facades continue working.
- Scientific inputs, definitions, outputs and provenance are compared before and after each substantive refactor.
- Changed source hashes are accounted for.
- Refactoring proceeds in independently reversible changes.

## 9. Workstream G — Repository clutter and local outputs

Identify genuinely disposable material without destroying unique evidence.

### G1. Local generated material

Inspect individually:

| Location | Initial disposition |
|---|---|
| `.git` | Preserve Git-managed state |
| `.agents`, `.codex` | Preserve active workflows and hooks |
| `.codex-remote-attachments` | Review empty staging directories |
| `.vscode` | Retain project settings pending environment review |
| `.venv`, `.venv-trace` | Preserve pending Stream E |
| `.cache` | Separate scripts, preserved-input records and disposable logs |
| `__pycache__` | Classify source-backed and source-less bytecode |
| `Archive` | Hold 20 historical bytecode files |
| `reviews` | [24 approved caches](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/approved.json>) removed on 27 December. |
| `src/*.egg-info` | Review generated installation metadata |
| Root trace logs | Check original execution and retained equivalents |

**Root reviews retired, 27 December.** Joaquim approved only the ignored root directory. [Regeneration checks](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/preflight.json>) reproduced 19 caches directly and five with CRLF restored in memory. All source hashes verified. [Before](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/before.json>), [temporary absence](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/absent.json>) and [after](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/after.json>) checks passed structure validation, 65 reader tests and unchanged viewer results. [Removal record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/removed.json>) covers 24 caches, 365,872 logical bytes and 23 directories including the root. Physical space reclaimed was not measured. Keep the separate 71-cache hold, source packages, [review tools](../scripts/reviews/) and [figure review evidence](../records/figure-reviews/README.md).

### G2. Ignored outputs

The current `outputs/` inventory contains 337 non-bytecode files.

Review separately:

- The December 2 catalogue workbook and correction script.
- The November MK-801 working folder.
- Five staging Parquets consumed by `check_blocks.py`.
- Layout previews, browser checks, reproduction helpers and partial-run records.
- Empty staging directories and remaining scratch material.

Resolve active dependencies before recommending removal.

### G3. Temporary Delay preview

Treat `tmp-delay-preview-c68ec860` as a protected historical package until reconciliation is complete.

The baseline contains:

- 32 tracked files.
- Nine ignored artwork files.
- Two compiled caches.
- 22 tracked files whose historical identities differ through line endings.

Tasks:

1. Reconcile all files against the original processing inventory.
2. Recover missing artwork in the 54- and 56-fish packages.
3. Preserve the original and checked-out textual identities where relevant.
4. Verify the embedded SVG recovery.
5. Test the historical publication utility and landing-page dependencies.
6. Prepare an exact retention or retirement proposal.

### Acceptance

Every proposed removal must identify:

- Exact physical path.
- File size and SHA-256 where applicable.
- Unique content or verified replacement.
- Readers and active writers.
- Recovery mechanism.
- Results with the original path absent.
- Consequence of removal.
- Author authorization.

No deletion based solely on age, filename, matching size, extension or ignored Git status.

## 10. Workstream H — Historical records and preservation

Reduce maintenance clutter while keeping reconstruction possible.

### H1. Repository records

**27 December · file-by-file simplification audit.** Joaquim chose C. [All 641 files](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/records-audit.csv>) matched the [26 December catalogue](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-homepage-review/catalogue-introduction/records.json>) at `b275f0d`. The [audit summary](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-reviews-records/audit-summary.json>) covers 87,749,579 logical bytes across six families plus the root README. Each row records working and Git identities, preservation checks, relocation destinations, reference leads, duplication and proposed treatment. Content review focused on the merge candidates. No records moved, merged or retired.

| Family | Files | Next action |
|---|---:|---|
| [Frozen analyses](../records/frozen-analyses/figure-01/README.md) | 105 | **H1a.** Fold the three F/G/H panel README bodies, identical apart from headings, into the [joint page](../records/frozen-analyses/figure-01/panels-f-g-h/README.md). Preserve panel G’s fish change. Correct the parent’s “Current joint V12” and stale E label. Link the [16 December selection](../docs/paper/figures/figure-01/README.md) and date the October versions. V12 still supplies [element metadata](../scripts/paper/shared/working_copy.py#L201). Check [historical digest references](<../../Paper Figures/Recovery/Maintenance Records/repository-history/transfer-evidence/script-organization-20261024/authority-before.json#L35>) before retiring any stub. |
| [Figure history](../records/figure-history/README.md) | 39 | **H1b.** Test folding the [single-entry Figure 4 index](../records/figure-history/figure-04/INDEX.md) into a family section first. Repeat for Figures 1, 2 and shared only if easier to browse. Preserve individual recipes and migration originals. |
| [Scientific evidence](../records/scientific-evidence/README.md) | 79 | **H1b.** Move the [three decision pointers](../records/scientific-evidence/decisions/INDEX.md) into the family guide. Point the [audit index](../records/scientific-evidence/audits/INDEX.md#analysis-audits) to [maintained decisions](../docs/paper/decisions.md). Leave the dated evidence and preserved README intact. Change [active navigation](../docs/project-maintenance/structure-policy.json#L69) and incoming links together for both H1b families. |
| [Repository history](../records/repository-history/README.md) | 190 | **H1c.** Combine [Trace intake](<../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/trace10-additions-2026-10-18.md>), [launch](<../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/trace10-additions-2026-10-18-processing.md>) and [recovery](<../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/trace10-additions-2026-10-19-recovery.md>) at the intake path. Preserve the destination change, author scope, run IDs and evidence paths in dated sections. Launch and recovery notes cannot establish completed processing. |
| [Figure reviews](../records/figure-reviews/README.md) | 119 | **H1d.** Keep version bindings. Five distinct Figure 2 reports repeat the same normalized `measured_presentation` value. For future variants, test one shared payload with a digest and a separate change record per version. Require standalone reconstruction and reader parity before using it. |
| [Repository archive](../records/repository-archive/README.md) | 108 | **H1e.** Keep [live recovery controls](../scripts/maintenance/check_structure.py#L116) with the checkout. Check narrative overlap alongside completed repository maintenance reports. Even the folder-audit follow-up README has a [verification digest](../records/repository-history/2026-10-28-folder-audit-implementation/verification.json#L497). Preserve the two mutable indexes and their independently checked originals. |

**Decision order.** H1a–c cover 11 documents and could eliminate up to ten paths. H1d found four exact duplicate groups with 1,832,061 repeated logical bytes. All have separate [migration](../records/repository-history/2026-10-13-paper-structure/migration.json) or [frozen index](../records/frozen-analyses/index.json) obligations. Group their navigation only. Screen the 71 H1e files for unique failures, instructions and receipts before proposing any further retirements. These are unrelated to the 71 held caches.

**Storage and safety.** Keep the checkout on F:. Moving tracked evidence to an HDD would leave Git history in place and break local validation or recovery. No HDD transfer proposed. D: and the raw disk including aliases stay read-only. For genuinely redundant prose, test reconstruction from a pinned Git revision before making another archive. Git matches 363 files directly and 278 after restoring CRLF. Preserve historical hashes in their original format. Reserve any separately approved non-raw backup disk for bulky external payloads with tested restoration.

Before each batch, compare unique content and exceptions, check dynamic readers and external references, verify historical recovery, and present exact paths and consequences for Joaquim’s decision. A blank reference column cannot clear a file for removal. After approval, update links and policy, test temporary absence, run structure and reader checks and verify rollback. Keep the December processed-data review separate.

### H2. Historical source and compatibility

- Preserve `legacy/helpers`, `legacy/modules` and `legacy/scripts`.
- Verify the original learner comparison pathway.
- Preserve registered documentation compatibility pages.
- Review historical command facades against actual readers.
- Distinguish archived source snapshots from supported current implementations.
- Review completed migration drivers separately from their immutable transaction records.

### H3. Coordinate external retention

Use the [December 25 storage disposition](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-25-batch-2-3/README.md>) as an existing constraint.

The recorded disposition identifies 21 consolidated historical files and 46 independently retained files that failed compatibility checks.

- Treat shared hard-linked files as immutable.
- Preserve the 46 held files while compatibility remains unresolved.
- Respect Batch 3 assembly, sidecar and HTML holds.
- Do not repeat external-storage changes already owned by the other chat.
- Preserve original manifests and failed compatibility evidence.

### Acceptance

- Historical records remain discoverable through their owning readers.
- No dependency-bearing original is retired without verified recovery.
- Completed maintenance reports are consolidated only when their evidence survives.
- Frozen bytes, author decisions and manual work remain intact.

## 11. Execution schedule

The table records the original schedule. Baseline, handoff and F implementation are complete. Historical D is parked. Do not restart archived streams or 20A. The current queue at the top governs implementation and holds.

| Wave | Parallel work | Required outcome |
|---|---|---|
| **0 — Establish control** | Coordinator and B establish baseline. A–H begin read-only investigations. | Current state, ownership and recovery established |
| **1 — Immediate corrections** | A scientific fixes, C documentation reconciliation, D recovery investigation, E environment fixes. F–H continue inventory. | Critical risks understood and corrected where authorized |
| **2 — Integration** | B integrates reviewed changes. D repairs navigation. E validates supported execution. F begins independent refactoring. | Stable code, decisions and reader contracts |
| **3 — Consolidation** | F architecture improvements, G clutter review, H historical consolidation. | Verified cleanup catalogues and tested replacements |
| **4 — Authorized cleanup** | Approved removal batches executed by designated writers. Other agents independently verify. | Recoverable cleanup with post-change evidence |
| **5 — Final acceptance** | Cross-stream verification, independent reviewers and coordinator reconciliation. | Complete handoff with remaining explicit holds |

No stream must wait for an unrelated stream to finish.

### Shared-file ownership

| Shared resource | Writer |
|---|---|
| Git index and commits | Coordinator |
| Scientific definitions | A, on hold |
| Scientific decision register and root guides | Coordinator after A review and author decision where required |
| Study registry and review catalogue | D |
| Python environment and supported configuration | F |
| Shared code structure and script catalogue | F |
| Repository-local removal batches | Coordinator after author authorization |
| Historical recovery controls | Main for external storage, coordinator for repository records |
| Implementation index and overall progress | Coordinator |

When a file spans multiple responsibilities, the designated writer integrates reviewed contributions from the other streams.

## 12. Verification and release criteria

### Baseline to preserve and improve

The December 25 audit established the following starting evidence.

| Measure | Baseline |
|---|---:|
| Folder paths under the December 23 inventory boundaries | 491 |
| Tracked Git paths | 1,427 |
| Modified tracked files | 24 |
| Untracked files | 24 |
| Python source files parsed | 533 |
| Python command modules reviewed for import cycles | 250 |
| Static command import cycles detected | 0 |
| Protected files checked locally | 369 |
| Presentation states checked locally | 11 |
| Focused tests passed | 10 |

Implementation has started. Keep the original baseline above for comparison and capture current paths, identities and concurrent edits before each batch.

### Required verification

The [follow-up check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/structure-followup.json>) also found three unresolved links to work in progress in `main-pipeline-20261227-v01`. The Figure 2 and Figure 3 owners should verify those links when their study packages are ready. Keep active work intact and do not recreate missing targets for this check.

**Concurrent work · 27 December.** The [local structure check](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/structure-final.json>) reported three untracked scripts added during the review. The owners of `paper/figure_02/assembly/review_main_windows.py`, `paper/figure_04/exports/review_profiles.py` and `reviews/main_event_panels.py` under `scripts/` should confirm their final paths and catalogue entries before integration. Rerun the structure check then. No other issues were reported by this local check.

**27 December · Remaining 900 cases.** The [case-by-case record](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/regression.json>) follows the original 900 IDs from 20F. In each environment 897 passed, three were skipped and none remained failing. Together with the 280 earlier cases that accounts for 1,174 passes and six skips per environment across separate runs. The tests cover timing and missing observations, reuse of verified inputs, recovery from damaged outputs, figure assembly and presentation checks, catalogue and viewer behavior, storage boundaries and rollback. Later additions by other chats are outside this count.

**How to read the results.** Counts use the last targeted outcome for each case. The first run exposed restrictions on test paths inside Analysis. The retries used fresh external fixture folders, isolated test pages with Joaquim’s approval and a normal Python command line for child processes. The [synthetic pipeline](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/integration.json>) exercised reruns and deliberate damage to temporary results. The Git checkout test reached its 90-second limit and the index changed during the first run. [Analysis](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/isolated.json>) and [Trace](<../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-27-plan-20-regression-retention/trace-isolated.json>) verified all 543 protected inputs under both line-ending settings with the temporary checkout watcher disabled and up to 360 seconds per scratch command. Trace also disabled extra disk flushing for disposable Git objects. No project configuration changed. The original block-statistics cases passed again after the concurrent edit. The [approved browser retirement](#item-9--historical-folder-tree) was the only deletion of existing project material. All temporary test folders were checked absent after execution.

**Remaining checks.** Windows denied symbolic link creation in three tests. Preserve these as skips pending a capable environment. Keep the three separate condition-matching skips with 20A. The earlier [external verification](#f4-tests) remains incomplete. Synthetic checks do not authorize a live rerun, release or change to frozen inputs.

Run the appropriate checks after each scoped change and the complete applicable suite before closeout.

- Local repository structure.
- External repository structure and authenticated recovery.
- Command organization and import dependencies.
- Full applicable Python test discovery.
- Protocol, condition-matching and eligibility regression tests.
- Catalogue publication and workbook reconciliation.
- Historical replay checks.
- Current figure-state and frozen dependency checks.
- Dynamic browser checks for all figures and Shared Studies.
- Root guide and Workspace navigation.
- Exact recovery with superseded paths absent.
- Independent review of consequential scientific changes.

Record pre-existing failures separately from new regressions. Do not weaken existing guards to obtain passing results.

### Recovery procedure

For each consequential change:

1. Record the original identity.
2. Verify the recovery path.
3. Make the smallest scoped change.
4. Test through the normal consumer.
5. Check independent evidence.
6. Publish shared pointers last.
7. Restore the original state if verification fails.

Physical deletion requires the applicable author-approved catalogue and exact scope. Scientific adoption, disputed exclusions, freezes and release remain Joaquim's decisions.

## 13. Plan storage, reporting and completion

Use the [implementation index](IMPLEMENTATION_STEP_INDEX.md) for all progress reports.

Keep detailed inventories, verification output and cleanup receipts under the appropriate dated maintenance records in Paper Figures/Recovery.

Avoid creating competing progress documents in each chat.

Each workstream must return:

- Scope reviewed.
- Findings and priorities.
- Exact changes.
- Tests and saved evidence.
- Dependencies and recovery checks.
- Unresolved contradictions.
- Author decisions required.
- Remaining work.

The coordinator will maintain a consolidated overview and report periodically.

The plan can be retired only after every promised outcome is verified or explicitly transferred to an appropriate continuing workstream. Preserve the completed plan and evidence according to the existing plan lifecycle.

## 14. Assumptions and boundaries

- SAP agents are interpreted as parallel subagents working under dedicated workstream leads.
- Reviewed local commits are the default integration method. No automatic push.
- The current F: project home remains the single working copy.
- D: and every alias of the physical raw-data disk remain permanently read-only.
- No manuscript changes are included.
- No automatic scientific reruns, new exclusions or changes to accepted figures.
- Existing external storage cleanup remains with its current owner.
- All author-protected notes, historical holds and manual edits are preserved.
- The audit is the starting evidence. Newly discovered problems enter the appropriate stream without requiring a new overall plan.

**Success means a smaller, clearer and more reliable project whose analyses, scientific decisions and historical evidence remain independently understandable and recoverable.**
