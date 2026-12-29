# Script lifecycle

## Command roles and readers

Use the [catalogue](../../scripts/README.md) for individual links. This December 2026 classification covers the retained scripts, including browser, PowerShell and R tools. Apply the specific exceptions before the folder defaults. A role describes purpose. It grants no scientific approval, permission to replay a transaction or authority to retire files.

| Scope under `scripts/` | Primary role | Exceptions and readers |
|---|---|---|
| Root Python files | Compatibility entry points | `finish_trace10_example.py` is historical reproduction. `render_trace10_example.py` supplies shared implementation to the scoped publisher. Keep both paths. |
| `maintenance/` | Maintained commands | The stage, rehearse and publish figure-library cutover scripts are completed migration utilities. `storage_migration.py` is a guarded operation with separate phases. |
| `workflows/` | Maintained commands | `reproduction/`, `replay_mk801_historical.py` and `macos/run_legacy_with_paths.py` support historical reproduction. `windows/common.ps1` and `windows/stages/` support the Windows entry points. Treat metric comparisons, pooling and detector studies in `metrics/` as study-specific, with `verify_*` as maintained checks. Preserve sealed restart identities. |
| `reviews/` | Maintained commands | Shared implementation includes `delay_cases`, `figure2_evidence`, `figure_shelf`, `frozen_navigation`, `incremental`, `legacy_exports`, `ordered_library`, `panel_defaults` and `versions`. Historical reproduction includes `check_pc_union_links`, `pc_union_reader`, `reconstruct_pc_review`, `folder_routes` and `pc_browser_repair`. Preserve the publication hook and catalogue readers. |
| All figure `reproduction/` directories | Supported historical reproduction | Includes helpers imported by other tools. Preserve the full chain even when a renderer's original output is historical. |
| `paper/figure_01/` | Maintained scoped panel commands | Candidate ranking, comparison, runner-up review and panel H options are study-specific. Keep trace10 publication and the audit separate. The saved heatmap and trace loaders also serve Figure 2 recovery. |
| `paper/figure_02/` | Study-specific producers and variants | Maintained operations include `check_provisional_freshness.py`, `assembly/build.py`, `trace10/finalize.py` and `trace10/publish_spacing.py`. `assembly/replay_event_windows.py` is reproduction. Panel G independent review and sensitivity have separate inputs from assembly. `trace3/analyze_figure2_trace3_matched.py` imports the historical log-median, phase and metric LME renderers. `trace3/build_figure2_trace3_panels.py` uses their bootstrap helper. |
| `paper/figure_03/` | Study-specific producers, readers and checks | See the [responsibility map](../../scripts/README.md#figure-3-command-map). Shared implementation includes `delay_event_windows`, `delay_study_evidence`, `delay_study_profiles`, `render_delay_scores` and the dynamics package initializer, common code, models and viewer assets. |
| `paper/figure_04/` | Study-specific producers and checks | `exports/catch_inputs.py`, `catch_lineage.py` and `catch_shock_overlap.py` supply shared implementation. The two model draft folders are historical reproduction on hold. |
| `paper/shared/` | Maintained assembly, state, publication and browser commands | `trace3/` and `trace10/` are study-specific. Keep layout measurement and rendering separate from explicit application and publication. |

No tool is designated a retirement candidate on import evidence alone. Unresolved readers block retirement. For a live lookup from the Analysis root substitute any repository-relative tool path below.

```powershell
.\.venv\Scripts\python.exe -B -m tests.test_command_dependencies scripts/paper/shared/working_copy.py
.\.venv\Scripts\python.exe -B -m tests.test_command_dependencies src/classical_conditioning/analysis/legacy_learner_worker.py
.\.venv\Scripts\python.exe -B -m unittest tests.test_command_dependencies tests.test_command_organization
```

The [dependency checks](../../tests/test_command_dependencies.py) parse Python under scripts, src and tests without importing the producers. They resolve absolute and relative module imports, package children, nested imports and literal module or script loaders. The lookup also searches source filenames in both directions, including browser and platform files. Filename matches can be ambiguous. Computed names, injected paths, symbols exported by wildcards, implicit package initialization, external readers and historical bindings still require source and manifest inspection. In particular inspect the external verifier and `run_pilots` in the historical MK-801 replay and the isolated legacy learner loader.

Look under `Possible Python -m callers` and `Possible Python -m targets` for commands that cross process boundaries. For example, the [individual atlas](../../src/classical_conditioning/analysis/review/individual_atlas.py) and [legacy learner comparison](../../src/classical_conditioning/analysis/legacy_learners.py) both build commands for the [isolated worker](../../src/classical_conditioning/analysis/legacy_learner_worker.py). The lookup recognizes lists and tuples starting with `sys.executable`, `-m` and a literal module name in the inventory. It cannot establish that a command ran. Check computed arguments, interpreter flags and shell scripts separately.

Use `Possible Python script callers` and `Possible Python script targets` for direct script commands. Looking up [freeze_figure.py](../../scripts/freeze_figure.py) finds [the freeze tests](../../tests/test_figure_freeze.py). The lookup accepts a repository-relative literal or literal path segments joined to `ROOT`, `REPO` or `REPO_ROOT`, including a surrounding `str()`. It also follows a single earlier uppercase module assignment such as `BUILDER` in the [Figure 1C test](../../tests/test_figure1_panel_c.py). It skips ambiguous assignments and wildcard imports when following constants. Only inventoried scripts are listed. Inspect computed names, interpreter flags and staged copies manually.

The scripts-only and wider Python import graphs must remain acyclic, including deferred imports. The fresh interpreter test also checks implicit package imports. Keep Windows volume identification in `protected_storage.py` so the write guard stays independent of PC path routing. Check aliases and remounts with `tests.test_pc_working_storage.StorageGuardTests` using simulated drives.

### Package review and extraction order

Paths below are relative to `src/classical_conditioning/` unless stated. Before changing bound code, confirm the producing run has closed, preserve its original source, environment and manifest, and work in a new revision. Compare input identities, output values, missing observations, ordering and recorded provenance against the original before switching callers. No numerical equivalence is inferred from this static review.

| Owner | First isolated change and evidence needed |
|---|---|
| `cli.py`, `intake.py`, `inventory.py` | Parser registration uses ordered command groups. Cover aliases, help, defaults and exit codes with [parser tests](../../tests/test_cli_parser.py). [Inventory](../../src/classical_conditioning/inventory.py) reports duplicate components. Intake rejects them. See the [discovery tests](../../tests/test_inventory.py). [Intake](../../src/classical_conditioning/intake.py) decides whether to retry a recording separately from processing it. Retry permits verified reuse. Overwrite forces processing of complete triplets. Check these rules with `python -B -m unittest tests.test_intake.IntakeResumeTests`. |
| `analysis/inference/learning_onset.py` | `_learning_onset_tables` computes all tables and model metadata. The public builder authenticates the cohort and publishes. Check eligibility, coverage and leave-one-fish-out influence in `test_learning_onset.py`. |
| `analysis/inference/panel_g_*.py` | Import `simulate`, `SCENARIOS` and `credible_envelope` from `panel_g_simulation` in calculation code. Preserve their original review imports. Keep calibration independent of reporting. Check `PanelGCalibrationTests`, `ReportDependencyTests` and `test_command_dependencies.py`. Never reuse calibration progress across changed source snapshots. |
| `analysis/movement_state.py`, `analysis/benchmarks/`, `analysis/review/` | `_sensitivity_comparison` compares smoothing windows with the selected detector. The report owns input and clock verification and publication. Check alignment, support and missing frames in `test_movement_state.py`. Keep benchmarks separate from saved-statistics readers and metric workspace authentication. |
| `analysis/candidate_verification.py`, `analysis/candidate_runner.py`, `analysis/metric_comparison.py` | Runner and comparison share artifact and temporal verification. Preserve the runner import names and the grid-only clock and lineage checks. Run `tests.test_candidate_runner.CandidateVerificationTests`. |
| `config/`, `ingestion/`, `operations/` | Stream A owns experiment definitions and protocol validation. Import trial and temporal lookups directly from `config.experiments`. Keep export lazy and load the intake figure theme only when plotting. Check fresh imports with `tests.test_command_dependencies`. Keep timing and authentication at ingestion and batch recovery independent of scientific dispatch. |
| `preprocessing/` and its benchmarks | The fingerprinted `candidate_metric_kernel.py` owns `_tracking_columns` and `_extract_arrays`. Corrected preprocessing and the adapter import those functions. Keep route-specific frame validation separate. Use `test_metric_contracts.py` for identity, ordering, missing values and dtype. Moving code outside the kernel would require reviewing both pipeline and heatmap fingerprints. |
| `figures/cohort_response.py`, `figures/figure_01/`, `figures/browser/` | `_cohort_trajectory` aligns the axis, quartiles, median and counts for trial, event and scaled plots. `_draw_ratio_series` shares trial and event drawing. Check ordering, support and equal-fish weighting in `test_cohort_response_figures.py`. Preserve legacy layout readers and browser command options. |
| `figure_display.py`, `figures/presentation_edit.py`, `reviews/` and review assets | The package owns scope selection and resolution. The editor imports the resolver directly. The working-copy command re-exports the existing helpers and default state. Preserve the distinction between display and edit scope, scientific references, live artwork, frozen exports and stale-read checks. Changes to bound sources can invalidate older edit tickets. Verify the intended state before capturing a fresh one. Compare command source closure and run `test_figure_presentation_edit.py`, `test_figure_efficiency.py`, `test_assembly_integrity.py` and `test_command_dependencies.py`. Keep review code independent of CLI imports. |

### Bound study sources

Use `python -B -m tests.test_command_dependencies scripts/paper/figure_03/delay_dynamics/verification.py` in the project environment to inspect wildcard imports and local modules missing from the direct snapshot. The verification stage also binds the audit manifest. Check the recorded generation before interpreting differences.

The Figure 4 full-window verifier checks numerical geometry in `_verify_panel`. Run `tests.test_figure4_full_window.FullWindowMappingTests` for synthetic checks. Calling `verify` writes a report and requires a fresh destination.

In `scripts/paper/figure_03/delay_dynamics/`, `common.py` sets OpenBLAS, MKL, OMP and NumExpr thread counts at import and resolves the root from the working directory. Use an isolated process. In a new revision configure the child before numerical imports. Replace wildcard imports from the base outward, retaining transitive exports until all readers switch. Common feeds calibration, extraction, support and models. Models feed comparison, trajectory, simulation and forecast. Comparison feeds robustness. Forecast feeds audit, then atlas and verification.

`common.py:stage` copies declared sources and the lock and rechecks input hashes. `verification.py` reads previous stage sources and binds `tests/test_delay_dynamics.py` and `verify.cjs`. Its own source list names only verification beyond the common files. Include the transitive audit, forecast and models sources in a successor. Preserve the original unittest discovery command and the separate Node check against the published study HTML and digest. Ordinary Python discovery does not perform that browser exercise or the Figure 4 draft and shared layout browser checks.

In Figure 4, `delay_model_draft/build_figure4_delay_model_draft.py` and `trace3_model_draft/build_figure4_3strace_model_draft.py` hard-code J: inputs and outputs. No supported replacement input identity was established here. Preserve the original builders and paired CJS checks. A successor needs verified retained atlas and data identities, explicit input and fresh output arguments, and comparison of the rendered draft and browser evidence. Drive-letter substitution alone cannot authenticate them.

Keep supported tools in `scripts/`, their shared implementation in `src/` and
tests in `tests/`. Keep exact frozen reproduction snapshots under their scoped
frozen records. Superseded candidate code belongs on verified external storage
after disposition; retention in `scripts/` does not authorize new scientific use.

The [tool catalogue](../../scripts/README.md) links every retained script. The
[17 October inventory](../../records/repository-history/2026-10-17-organization-reconciliation/script-inventory.json)
is the initial dated inventory. The
[23 October assessment](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-23-script-lifecycle/assessment.json>)
completes its 14 pending classifications and records decisions for the five
historical candidates plus the later download-repair helper. Both are dated
evidence, not progress boards. The initial status names below describe the
17 October inventory; they do not leave those 14 files unclassified today.

| Recorded status | Meaning |
|---|---|
| `supported-or-dependency` | Current docs, tests, implementation or another retained tool references the file; preserve its dependency closure. |
| `catalogued-reproduction-or-audit` | Documented reproduction/audit entry with no additional active text consumer found. |
| `historical-candidate-retained` | Inspected dated recipe with temporary-ticket assumptions and/or retired styling; retain for provenance pending author disposition. |
| `retained-pending-classification` | No active reference was found; absence of a text match is not proof that removal is safe. |

`align_figure1_fgh_fonts.py`, `layout_figure2_compact_rows.py`,
`move_figure2_block_notes.py`, `readjust_figure2_g.py` and
`style_figure2_placeholders.py` were classified as historical presentation recipes. The
[disposition recommendations](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-23-script-lifecycle/disposition-proposals.json>)
initially recommended keeping exact local sources because they explain retained
version-bound evidence and compatibility behavior. The later authorized
implementation preserved those exact bytes on verified external storage and
retired these completed drivers from the active tree. They are not entry points
for new Nature styling. Other
versioned names can still supply live helpers; do not classify by name or age.

Before moving any candidate, resolve imports, current state/evidence bindings,
frozen dependencies and exact recovery needs. Prepare a concrete scoped
disposition inventory. Execute archival or deletion only under the applicable
author authorization, using [verified storage procedures](storage.md). Preserve
pending originals and dependency closure until then. The organization
reconciliation itself archives and deletes no scripts.

## Completed classification and proposed disposition

`build_figure3_explanation.py` is a source-bound guide builder;
`verify_figure2_g_analysis_guide.cjs` and `verify_figure3_reference_style.py`
provide scoped verification contracts. Their parameterized interfaces and
selected evidence roles warrant retention even without Python importers.

The remaining assessed files are identified as historical comparison, freeze
preparation/publication, scientific reproduction, presentation or guide-repair
recipes. The assessment records each file's reason, hash, source dependencies
and reference candidates. No scientific recipe was executed for classification.

One completed transaction driver, `archive_figure1_singlefish_versions.py`, has
a concrete [archival proposal](<../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-23-script-lifecycle/proposed-archive.json>).
It is specific to the completed 13 October transfer, has no discovered Python
importers or non-inventory record references, and reusable transfer operations
remain in `repository_archive.py`. That proposal alone supplied no authorization. The subsequent author instruction
and verified implementation completed this archival disposition.

## Whole-folder reassessment

The [24 October audit](../../records/repository-history/README.md#retired-maintenance-prose)
extends the earlier 20-file follow-up to every current tracked script and ignored
cache. It distinguishes maintained actions, shared implementation, historical
reproduction and completed recipes with live helpers. It also identifies storage
and misleading command-name issues. The earlier retention assessments preserve
source/provenance needs; they do not establish that every completed recipe must
remain a permanent top-level command.

[The completed Plan 13 account](../../records/repository-history/2026-10-24-scripts-audit/completed-script-command-organization-plan.md) records the implemented
repairs, extractions and per-figure/panel command organization. Preserve exact
scientific definitions and historical bindings;
extract shared code and verify consumers before renaming or retiring a recipe.

When reviewing a command folder, record the immediate contents and the owning
reader or workflow. Mark generated caches and protected boundaries without
opening them. Use the catalogue to check discoverability, then trace imports,
path-built loaders and saved manifests for each proposed retirement. Before and
after a command move, run the local structure check and `python -m unittest
tests.test_command_organization`, along with the command's focused checks. For
an isolated trial, keep repository markers and package data that the command
uses to find its root. Record existing reader failures before applying changes.

## Implemented audit dispositions

Author direction to implement needed audit findings supersedes the earlier
proposal-only retention status for audited completed recipes. The
[implementation record](../../records/repository-archive/script-organization-20261024/README.md)
records exact source recovery, verified retirements, helper extraction and the
current scoped command paths. Earlier inventories/assessments remain immutable
historical evidence. They do not override the current catalogue or silently
approve replaying an archived freeze/publication driver.

Commands are now grouped by role and figure/panel scope, using importable Python
namespace names with underscores. Seven standing compatibility facades preserve
normal entry points and the immutable element-specification link. The catalogue
checker walks the full command tree. Guarded command snapshots include their
local implementation dependency closure so extracted helpers remain hash-bound.

## Figure 2 review dependencies

Use the [G–I guide](../paper/figures/figure-02/README.md#figure-2-gi-presentation) for the frozen presentation.

| Historical command | Current limit |
|---|---|
| [Median pooling](../../scripts/paper/figure_02/assembly/figure2_median_pooling.py) | The `i-pooling` review is unavailable. The script targets the former J drive and its publish operation writes the Figure 2 state. Do not run it to replace a missing reader. |
| [G study guide](../../scripts/paper/figure_02/panel_g/build_study_guide.py) | The selected independent report lacks five required SVGs. Preserve the remaining guide sources and all G versions. |
| [Figure 3 atlas preparation](../../scripts/paper/figure_03/supplement/build_atlas.py) | The [input verifier](../../src/classical_conditioning/analysis/review/individual_atlas.py) reads the same G report. Its `recording-inventory.json` is missing at that stage. This limits replay and leaves existing Figure 3 results and versions untouched. |

The [Plan 20 dependency review](../../Plans/20_ANALYSIS_CODEBASE_CLEANUP.md#d5-strengthen-checks) records the exact inputs checked.

## New commands and safe successors

Check whether an existing command or shared function can serve the request. Keep reusable entry points, their source templates and tests together with their readers in Git. For a single version or one-off comparison, keep the exact recipe with the external run or study. Consult [folder roles](folder-roles.md#keep-the-repository-focused-on-current-work) before moving existing code. A missing import is only a lead. Check filename-based helpers, launchers, manifests, tests and documented human use. Keep the catalogue and reader links current in the same change.

Place new commands under their maintained operation/figure/panel scope. Keep
root facades only for explicit compatibility contracts. Document the command's
lifecycle role, inputs, outputs and modifying/publication modes in its catalogue
entry or operating guide. Reusable helpers belong in src; do not reuse a driver
by overriding its globals. Accept explicit candidate/evidence locations rather
than a personal temporary workspace. Trace callers, source bindings and recovery
before a move or retirement; preserve scientific definitions and guards.

A catalogue entry establishes discoverability, not scientific approval or safe
replay. Distinguish maintained operations, reproduction/audit tools and dated
transaction drivers. Keep historical source versions and their dependency
closure recoverable even when the supported successor has a clearer location.
Compatibility facades and exact source-bound originals are explicit exceptions
to normal scoped placement, not new templates for root commands.

The later trace commands are routed to scoped successors under Figure 1,
Figure 2 and trace workflows. Retained old paths remain compatibility entry
points or explicitly marked historical sources. Other root commands require
individual assessment before relocation; no root-file count certifies cleanup.

New candidate tools capture inputs before consuming them and retain those
identities through publication. Extend a `Snapshot` with `bind_hashes` or
`include`: conflicting earlier bindings must fail rather than be overwritten
by a later hash capture. Bind the exact browser-evidence file as well as the
candidate artifact; a fresh measurement cannot be inferred from a filename.
