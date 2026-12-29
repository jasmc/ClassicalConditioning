# Folder roles and naming

Use paths relative to `Analysis + Paper`. Find the most specific matching row. Each child inherits the purpose, writer, naming and retention of that row until a more specific row applies. A file belongs with the reader that maintains it. Link to it from other places.

- **Index** lists its immediate subfolders explicitly below. Add the role and update the owning index before creating another one.
- **Tree** covers repeated scopes. Use the existing publisher or neighboring examples for spelling, case, extensions and fixed filenames. A new child must share the purpose and lifecycle. Document any different purpose here first.
- **Hold** preserves existing names, bytes and dependencies. No new work here. Verify readers and obtain separate authorization for any retirement.
- **Local** is owned by a tool or workstation. Keep out of publication and Git. Python caches at any level are local. Never store unique work in a cache.

Use lower-case hyphenated topic names in new prose and study paths, lower-case underscores in Python imports and a stable, meaningful noun or action. Dates identify events, not scientific status. Preserve existing reader contracts, fixed names, acquisition IDs and publisher-issued revisions. Avoid personal names, chat numbers, `copy`, `final2` and ad hoc scratch folders. Never silently rename existing work to fit a convention.

## Keep the repository focused on current work

Do not create repository history folders, output folders or new entries in `records/` or `outputs/`. Use Git for code history. Keep current methods, decisions, configurations, tests, reusable commands and links in Analysis. Store a run's evidence and failed checks with the run, study material and version reviews with the owning workspace package, and maintenance receipts in Recovery. Use the [routing table](structure.md#routing-generated-outputs) for exact locations. A historical path in a reader or a record describes an existing dependency, never a new destination.

When something is misplaced, identify its intended reader and one canonical home. Check dynamic lookups, manifests, hashes, links, tests, pending edits and retention constraints before relocation. Use the owning writer, verify the destination and update readers together. Check with the old path unavailable before requesting separate removal of the source. When a writer still requires an old location, report that dependency before running it. Do not copy obsolete work elsewhere just to keep it.

## Project home

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `.` | Index | Only the seven [reading guide](analysis-and-paper.md#maintain-the-reading-guide) pages, project instructions, storage binding and generated launch page belong directly here. Keep their exact names and links. |
| `.codex-attachments` | Local | Client-managed incoming files. Confirm the canonical source before use. |
| `Analysis` | Index | Git root for implementation and current guidance. Root files are repository instructions, README, existing task pointers, packaging, lockfile, workspace and Git settings. Flag logs for review. |
| `Manuscript` | Index | Separate Git owner. Follow its [instructions](../../../Manuscript/AGENTS.md) for active TeX, bibliography, build and draft names. |
| `Processed Data` | Index | Numerical projects. Use the approved producer and the [routing table](structure.md#routing-generated-outputs). Never place raw originals here. |
| `Paper Figures` | Index | Published shelf and its generated navigation. Only the publisher updates selected copies and legends. |

## Analysis code and commands

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `Analysis/src` | Index | [Package index](../../src/README.md) and importable source. No launch jobs, run logs, datasets or plots. |
| `Analysis/src/classical_conditioning` | Index | Shared package interfaces, IDs, storage, orchestration, errors and CLI. Import-safe `topic_name.py` modules with tested public functions. |
| `Analysis/src/classical_conditioning/config` | Tree | Typed settings, experiment definitions and validation. Put changeable data selections in configs. |
| `Analysis/src/classical_conditioning/ingestion` | Tree | Input discovery, matching, parsing and schema checks by format. |
| `Analysis/src/classical_conditioning/preprocessing` | Tree | Transformations and quality checks. Keep benchmark implementations under `benchmarks`. |
| `Analysis/src/classical_conditioning/analysis` | Tree | Numerical definitions and aggregation. Use `inference` for estimators, `review` for evaluation and `benchmarks` for comparisons. |
| `Analysis/src/classical_conditioning/figures` | Tree | Reusable plotting and rendering code. Use `browser` for navigation and `figure_NN` for scoped implementations. |
| `Analysis/src/classical_conditioning/operations` | Tree | Shared execution, storage and maintenance services. |
| `Analysis/src/classical_conditioning/reviews` | Tree | Reusable review builders and their static source assets in `assets`. |
| `Analysis/src/classical_conditioning.egg-info` | Local | Installer metadata. |
| `Analysis/scripts` | Index | [Command index](../../scripts/README.md) and existing compatibility entry points. Register each supported command per [script lifecycle](script-lifecycle.md). Put reusable calculations in src. |
| `Analysis/scripts/maintenance` | Tree | Repository, storage and verification utilities. Name by action and object, e.g. `check_structure.py`. |
| `Analysis/scripts/reviews` | Tree | Review, catalogue and viewer commands and maintained source templates. Send generated pages to the owning workspace. |
| `Analysis/scripts/workflows` | Index | Pipeline entry points and shared launchers. Use `verb_topic.py` or the platform's established launcher convention. |
| `Analysis/scripts/workflows/delay`, `Analysis/scripts/workflows/trace` | Tree | Experiment stream orchestration. Keep existing replay-only commands in `reproduction` separate from current entry points. |
| `Analysis/scripts/workflows/metrics` | Tree | Shared metric export and verification commands. |
| `Analysis/scripts/workflows/macos`, `Analysis/scripts/workflows/windows` | Tree | Host launchers and ordered `stages`. Respect the existing platform and stage names. |
| `Analysis/scripts/paper` | Tree | Figure publishers under `figure_NN` or common tools under `shared`. Use `assembly`, `panel_x`, `panels_x_y` and the established helper, study, export or supplement scope. Reserve `reproduction` for prior recipes. Keep generated packages external. |

## Guidance and evidence

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `Analysis/docs` | Index | [Current navigation](../../docs/README.md) and fixed compatibility pointers only at the root. Update the existing topic before adding `topic-name.md`. |
| `Analysis/docs/paper` | Index | Current decisions and unresolved paper review. Keep adoption in the [decision register](../paper/decisions.md). |
| `Analysis/docs/paper/methods` | Tree | Shared definitions, units and selection contracts by method. |
| `Analysis/docs/paper/figures` | Tree | [Figure index](../paper/figures/README.md), shared conventions in `shared`, scoped guidance under `figure-NN` and the existing panel or joint scope. Link to artwork and study sources. |
| `Analysis/docs/project-maintenance` | Tree | Current workflow, ownership, policy and storage instructions. Keep machine policy beside its documented procedure. |
| `Analysis/docs/running-analysis` | Tree | Supported commands, parameters and troubleshooting. Keep proposed skills under `candidates/<skill-name>/SKILL.md`. |
| `Analysis/docs/analysis`, `Analysis/docs/maintenance` | Hold | Compatibility and historical paths listed by [structure policy](structure-policy.json). |
| `Analysis/records` | Hold | [Evidence index](../../records/README.md) for existing dependencies only. Keep bound files intact until their consumers pass relocation checks. |
| `Analysis/records/figure-history`, `Analysis/records/figure-reviews` | Hold | Prior recipes in history and version-specific assessments in reviews. Use the scoped figure or panel, revision and descriptive event name. |
| `Analysis/records/frozen-analyses` | Hold | Accepted snapshots by scope, date and role. Keep exact code, settings, reviews, manifests and superseded `history` together. Never edit a freeze in place. |
| `Analysis/records/repository-archive`, `Analysis/records/repository-history` | Hold | Transfer inventories and recovery mappings in archive, completed maintenance evidence in history. Keep transaction IDs or `YYYY-MM-DD-event`. Large payloads stay external. |
| `Analysis/records/scientific-evidence` | Hold | Dated supporting material using `YYYY-MM-DD-topic.md` or the established scope and manifest names. |
| `Analysis/records/scientific-evidence/analyses`, `Analysis/records/scientific-evidence/audits` | Hold | Analysis support and independent audit results respectively. Link to exact numerical versions. |
| `Analysis/records/scientific-evidence/decisions`, `Analysis/records/scientific-evidence/designs` | Hold | Decision evidence and conditional designs respectively. Link adopted policy back to the current register. |
| `Analysis/records/scientific-evidence/legacy` | Hold | Historical descriptions for interpretation. |
| `Analysis/outputs` | Hold | Only `mk801-2026-11-14-work/roster.json` remains a fixed input to the pilot, cohort and block readers. Preserve that path and hash until successor versions use a verified project input. Never recreate the work area. The [catalogue exporter](../../scripts/reviews/fish_catalogue_memberships.py) now uses [verified workbook inputs](<../../../Processed Data/paper-behavioral-reanalysis/catalogue-inputs-20261202-v01/manifest.json>). |

## Supporting repository folders

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `Analysis/Plans` | Tree | [Implementation index](../../Plans/README.md), numbered `NN_TOPIC.md` plans, deferred work in `backlog` and scoped supporting tasks in `extra`. Link conclusions to decisions. |
| `Analysis/configs` | Tree | Reusable settings and publisher-owned `paper-figures/selections` pointers. Preserve prior selections under `history` and corrections under `lineage`. |
| `Analysis/tests` | Tree | `test_topic.py` with small deterministic fixtures, CLI cases in `commands` and behavior baselines in `characterization`. |
| `Analysis/.agents` | Tree | Project skills under `skills/<skill-name>/SKILL.md`, with skill-owned helpers in `scripts` and references beside the skill. Keep shared rules generic. |
| `Analysis/.codex`, `Analysis/.vscode` | Tree | Reviewed project hooks and shared editor settings in their tool-defined files. Keep personal settings and credentials out. |
| `Analysis/legacy`, `Analysis/Archive` | Hold | Inherited helpers, modules, scripts and retired locations. Trace references before any change. |
| `Analysis/tmp-delay-preview-c68ec860` | Hold | Protected compatibility package. Its name confers no permission to reuse or remove it. |
| `Analysis/.git`, `Analysis/.cache`, `Analysis/.venv`, `Analysis/.venv-trace`, `Analysis/.codex-remote-attachments` | Local | Git internals, caches, managed environments and attachment staging respectively. |

## Results, figures and recovery

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `Processed Data/paper-behavioral-reanalysis` | Tree | Publisher-owned runs such as `topic-YYYYMMDD-vNN`. Preserve manifests, execution records, QC, verification, `cases/<acquisition>` and bound publications. Keep attempts within the writer's run scope. Never overwrite an issued revision. The [catalogue link](../../README.md#fish-and-experiment-catalogue) selects the authoritative inventory. |
| `Processed Data/behavioral-reanalysis-review-20261204` | Hold | Dated baseline reviews, diagnostics and sentinels. Check live dependencies before retirement. |
| `Paper Figures/figure-NN` | Tree | Shelf for a two-digit figure ID. Keep publisher-managed artwork, legend and frozen panel navigation together. |
| `Paper Figures/Workspace` | Index | Working packages and generated review navigation. Follow [output naming and versions](structure.md#output-filenames-and-versions). |
| `Paper Figures/Workspace/Figures` | Tree | Use `figure-NN` or the registered additional figure scope, then `assembly`, `panel-x` or `panels-x-y`. Keep artwork and legend in `versions/<revision>`, discussion in `studies/<topic>` and immutable copies in `frozen`. Only the publisher advances `current-state.json`. Preserve generated draft and panel browsers. |
| `Paper Figures/Workspace/Review Library` | Tree | Generated indexes and navigation assets. Fix the source registry or builder and verify its links. |
| `Paper Figures/Workspace/Shared Studies` | Index | Cross-scope work only. Keep editable sources with their reader and required assets. |
| `Paper Figures/Workspace/Shared Studies/studies`, `Paper Figures/Workspace/Shared Studies/cross-figure-reviews` | Tree | Shared studies by stable topic and layout comparisons by revision respectively. |
| `Paper Figures/Workspace/Shared Studies/assets` | Tree | Common reader assets under the publisher's stable relative names. |
| `Paper Figures/Workspace/Shared Studies/workflow-20261121` | Hold | Earlier workflow package with fixed references. |
| `Paper Figures/Recovery` | Index | Recovery evidence and explicitly approved storage actions only. |
| `Paper Figures/Recovery/Maintenance Records` | Tree | [Receipts](../../.agents/skills/chat-artifact-review/SKILL.md) under `chat-artifact-review`, audits under `repository-history/YYYY-MM-DD-event` with a manifest. Preserve older transaction IDs and rollback records. |
| `Paper Figures/Recovery/Scientific Archive` | Hold | Preserve existing figures, maintenance, repository history, shared packages, transactions and workflow records. Some contain raw data. Never modify raw data anywhere. |

## Manuscript boundaries

| Path | Rule | Contents, names and responsibility |
|---|---|---|
| `Manuscript/.git`, `Manuscript/build` | Local | Git internals and generated build products including checks. |
| `Manuscript/.githooks`, `Manuscript/scripts` | Tree | Repository hooks and manuscript validation or build commands. Follow local tooling names. |
| `Manuscript/docs` | Tree | Manuscript guidance and dated assessments under `reviews`. |
| `Manuscript/sections`, `Manuscript/figures` | Tree | Active `NN-topic.tex` inputs and approved `figure-NN.pdf` copies referenced by TeX. |
| `Manuscript/variants` | Tree | Draft-specific overrides mirroring the owning input paths. Change only under the manuscript procedure. |

## Review before handoff

The [commit preflight](../../.agents/skills/analysis-commit-review/SKILL.md) reads these tables. Keep path cells in backticks and separate multiple paths with commas. Only the shelf pattern uses a numeric wildcard. Preflight checks direct children of Index folders, flags unassigned paths and screens new Analysis files. It does not open raw data or determine whether evidence is obsolete.

Review deeper Tree contents against the named reader, including ignored files and delivered work outside Git. Check the owning index, duplicate names, version links and dependencies. For a mismatch record the exact path, proposed owner, reader and risk. Protect current, frozen and unique work. Report unresolved placements at handoff. Moving, deleting, archiving or publishing requires its own authority.
