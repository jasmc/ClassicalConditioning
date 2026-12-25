# Configuration guide

This folder contains supported settings and immutable scoped selection pointers. The [configuration cleanup record](../records/repository-archive/configuration-cleanup-20261011/README.md) records relocations, verified external copies and hash repairs.

| Files | Purpose and authority |
|---|---|
| `example-run.json` | Strict pipeline example; edit placeholder paths in a copy |
| `protocol-timing.example.json` | Illustrative future-protocol definition for `verify-protocol --timing-config`; edit counts, phases, conditions and timing before use. Current assays use the approved built-in adapter. See [timing diagnostics](../docs/running-analysis/run-pipeline.md#stimulus-timing-plots). |
| `allDelay-full-windows.json`, `all3sTrace-full-windows.json` | Historical Windows settings with former J: acquisition paths. Preserve their bytes for reproduction. [Current Windows launchers](../docs/running-analysis/run-pipeline.md#windows-environments-and-inputs) require explicit paths and use run-local settings |
| `paper-figures/figure-elements.json` | Unified current semantic roles, resolved Nature styles, journal constraints and frame policy; schema 2 |
| `paper-figures/figure1-session-protocol.json` | Figure 1C session schematic settings; exploratory status retained |
| `paper-figures/figure1-assembly.json`, `figure2-assembly.json` | Historical base layouts consumed by scoped builders; the embedded `current_assembly_tool` identifies an archived driver. Follow [current build tools](../docs/running-analysis/figure-build-tools.md) and scoped state; `scripts/main_paper_figures.py build` builds the ordered collection |
| `paper-figures/behavior-paper.json` | Current 27-panel proposed registry for Figures 1–4; scoped freeze status is separate from first-release readiness |
| [panel-comparisons.json](paper-figures/panel-comparisons.json) | Hash-bound comparison page links for draft panel navigation, read by [the panel route builder](../scripts/reviews/panel_defaults.py) |
| `paper-figures/selections/` | Byte-preserved current/historical pointers; see the [freeze index](../records/frozen-analyses/selections.md) for scope |

Historical preflight and protocol evidence live in [audits](../records/scientific-evidence/audits); past transfer records live in [transfers](../records/repository-history/transfers). The [historical review catalogue](../records/figure-history/shared/review-variants.json) preserves its original version labels and recipes; its old selected-method tags do not override current scoped freezes.

The superseded V5 candidate and full technical cohort CSV are indexed on JOAQUIM. Read them through `resolve_artifact()` using their historical paths. Eight pre-existing hash discrepancies now resolve through [verified expected-version locations](../records/repository-archive/verified-artifact-locations.json); both versions remain preserved. Missing or corrupt selected bytes fail explicitly. Permanent payloads are external; settings and scientific definitions remain local.

Legacy configuration sets remain byte-exact under [dated compatibility records](../records/figure-history/shared/contracts/2026-10-31/), explicitly selected for reproduction rather than current styling.

## Placement and lifecycle

Describe each maintained configuration's consumer and whether it is an example,
host-specific run setting, presentation policy or protected selection pointer.
Examples require explicit input/output paths before use. Configure host paths
in a copy; preserve acquisition names, recording selections and scientific
settings. Historical metadata is not a current command recommendation.
Before retiring or renaming a configuration, trace its executable consumers,
selection bindings and exact recovery requirements.

See the [folder policy](../docs/project-maintenance/structure.md) for shared preservation and ownership rules.
