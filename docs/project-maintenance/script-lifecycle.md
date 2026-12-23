# Script lifecycle

Keep supported tools in `scripts/`, their shared implementation in `src/` and
tests in `tests/`. Keep exact frozen reproduction snapshots under their scoped
frozen records. Superseded candidate code belongs on verified external storage
after disposition; retention in `scripts/` does not authorize new scientific use.

The [tool catalogue](../../scripts/README.md) links every retained script. The
[17 October inventory](../../records/repository-history/2026-10-17-organization-reconciliation/script-inventory.json)
is the initial dated inventory. The
[23 October assessment](../../records/repository-history/2026-10-23-script-lifecycle/assessment.json)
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
[disposition recommendations](../../records/repository-history/2026-10-23-script-lifecycle/disposition-proposals.json)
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
a concrete [archival proposal](../../records/repository-history/2026-10-23-script-lifecycle/proposed-archive.json).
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

## New commands and safe successors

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
