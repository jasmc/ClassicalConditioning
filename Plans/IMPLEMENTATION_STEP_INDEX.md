# Implementation status index

The only live workstream-status board. A scoped panel freeze is not whole-figure or paper-release approval.

Plan 01's [clock reconstruction checklist](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#clock-reconstruction-checklist) tracks remaining validation, repairs and Figure 1 checks. The four-recording clock study is available. The strict terminal viability floor is decided. Review training stimulus durations and latencies after clock reconstruction and event-alignment validation.

| Number | Workstream | Status |
|---|---|---|
| 18 | [JOAQUIM project home](18_SSD_PROJECT_HOME.md) | SSD landing page renamed to `Analysis + Paper` and Maintenance moved under it on 2 December 2026. The cutover receipt is in Maintenance under `repository-history/2026-11-21-project-home/`. All five physical roles are under the project home. Windows landing links, a historical Figure 1 input, Figure 2 statistics and a study source verified after resolver repair. See Maintenance repository-history/2026-12-02-project-home-link-repair/ for the preserved landing and final Windows external check (15 transactions, zero unavailable evidence entries). Browser reconciliation on 2 December classified all 514 files and registered five new frame/collection evidence files. The browser retained all 6,330 previous IDs and added 36 views. Author-approved pilot cleanup retired 380 loose dependency files after restoring their exact ZIP and verifying a separate PC backup. All 134 other classified files remain. The shared viewer links the archive once and preserves its member identities. See Maintenance repository-history/2026-12-02-pilot-dependency-cleanup/ for recovery and verification. Four historical hashes remain unrecovered (one HTML wrapper and three prior state files). Reconciliation request, classification and external check: Maintenance repository-history/2026-12-02-browser-source-classification/. The refreshed combined Figure 1-2 page builds and its display checks are in Maintenance repository-history/2026-12-02-browser-smoke-v4/. Independent raw-data recovery, native macOS verification and remaining batch/reader checks stay open under Plan 18. Inventory and saved-claim pilot: `Analysis + Paper/Maintenance/repository-history/2026-12-02-repository-candidate-inventory/` on JOAQUIM. Author disposition pending. |
| 00 | [Remaining work and execution order](00_REMAINING_WORK_AND_EXECUTION_ORDER.md) | Coordination roadmap; detailed tasks and acceptance remain in Plans 01–08/12, with progress recorded in this index. |
| 01 | [Paper input validation and reproducibility](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md) | [Develop review and catalog reconciliation](../records/scientific-evidence/audits/2026-12-04-develop-reanalysis-ledger.md). [Shared routine-swim detector frozen](../records/frozen-analyses/shared/bout-detector-20261204/manifest.json). The [standard recording pipeline](../records/scientific-evidence/audits/2026-12-04-butterworth-bout-production.md) now uses this detector and bout-only SG vigor. Paper-scale verification remains open. [Behavioral decisions and verified within-bout vigor lock](../records/scientific-evidence/audits/2026-12-04-behavioral-method-decisions.md). [Common 700 Hz processing verified on the Figure 1 Delay fish](../records/scientific-evidence/audits/2026-12-04-grid700-delay.md). [Native capture clock and paper recording ledger](../records/scientific-evidence/audits/2026-12-03-native-capture-clock.md) implemented for new behavior analyses. Infrastructure implemented; paper-scale validation and historical source/runtime/producer-binding evidence open. Author-requested configurable [stimulus timing plot step](../docs/running-analysis/run-pipeline.md#stimulus-timing-plots) implemented on 1 November 2026 in verification/pipeline runs, with individual/condition/phase/day/batch views and guarded publication. Broader [QC design](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md#stimulus-timing-and-control-randomization-qc), real fixed-10sTrace coverage, generator evidence and inferential choices remain open. [Tracking support fixes and three-fish replay](../records/scientific-evidence/audits/2026-12-03-bout-tracking-support.md). [Single raw-angle bout detector and six-fish replay](../records/scientific-evidence/audits/2026-12-03-native-raw-bouts.md). [Figures 1–2 native-bout pilot](../records/scientific-evidence/audits/2026-12-04-figures-1-2-native-bout-pilot.md) generated a Figure 1 draft and Figure 2 pilot tables. Boundary review and primary cohort approval precede paper adoption. |
| 02 | [Fish discarding, eligibility and paper cohort](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) | Observation-only assessment and consumer contribution records implemented; source-bound legacy projections, pending decisions and retained CSV/Parquet evidence; no new exclusions activated. Earlier G sensitivities and primary 57 fish preserved; paper-wide evaluation and C0/C1 approval open |
| 03 | [Figure 2 — learning onset](03_FIGURE_2_LEARNING_ONSET.md) | Independent G exploratory workflow completed and reviewed; baseline/threshold selection and timing calibration open; current freeze preserved |
| 3.1 | [Figure 2 — alternative analyses](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md) | Planned; bounded GAMM, categorical-block and unsmoothed comparison; common contract and shared validation sequence defined; no new model selected |
| 04 | [Figure 3 — learner analysis and validation](04_FIGURE_3_LEARNER_ANALYSIS.md) | Descriptive Delay draft and full atlas retained; later Trace drafts remain separate. [Corrected BLUP comparison](../docs/running-analysis/figure3-blup-comparison.md) completed for all 57 Delay/control fish: 999 calibration refits and four independent 499-dataset scenarios, all successful; matched pointwise coverage ≈95%, null family-bound rejection ≈5%. Full per-fish/legacy comparison published on JOAQUIM. No method selected; Gate L, meaningful margin/eligibility, full-assay validation and claims remain open. |
| 4.1 | [Figure 3 — alternative analyses](04.1_FIGURE_3_ALTERNATIVE_ANALYSES.md) | The [Delay/control comparison](../docs/running-analysis/figure3-blup-comparison.md) covers corrected BLUPs and direct mean/median contrasts for all 57 fish. Remaining work includes assessing applicability across assays, deciding whether individual trajectory models add reliable information, and recommending one Figure 3 representation and its permitted claims for Gate L. |
| 05 | [Figure 4 — CR profiles](05_FIGURE_4_CR_PROFILES.md) | In progress |
| 5.1 | [Figure 4 — response models and pooling](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md) | [Delay exploratory pilot](../docs/running-analysis/figure4-delay-model-draft.md) fitted and rendered with saved legacy-WIP groups: joint group-specific spline LMM, conditional fish fits, movement, direct contrasts and descriptive extrema; slope covariance unstable in refits, intercept model passed 399/399. [3sTrace pilot](../docs/running-analysis/figure4-3strace-model-draft.md) uses its authenticated 179-fish inventory, 16/23 saved WIP experimental flags, all 90 matched controls, 50 explicitly unclassified trace fish and protocol-verified 13 s expected US; −5…16 s joint spline model fits 5,287 bins/129 fish, with intercept/time slopes passing 397/399 refits. Eight numerical checks, two publication-guard checks and exact 600-dpi rendered layout passed; separate editable SVG/HTML and guarded state preserve Delay. [Full-window spline comparison](../docs/running-analysis/figure4.md#full-window-spline-comparison-2026-10-29) completed on 29 October: fixed 6/12/20 bases, penalized k=20/30 GAMMs and AR(1), 72 full/CV attempts with one Delay AR(1) failure; predictive differences small, penalized curves stable across basis size, no model adopted. Next: [function research and the selection-to-final-figure sequence](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md#full-window-spline-exploration-and-final-figure-4-implementation). Learner validation, broader individual/pooling comparisons, informative availability and residual-dependence/peak/uncertainty calibration remain open; no model selection or freeze |
| 06 | [Analysis and statistics](06_ANALYSIS_AND_STATISTICS.md) | G expanded shape/availability simulations and unsmoothed comparison completed; smooth curve coverage fails for abrupt/transient truth; scientific approval open ([review](../records/scientific-evidence/analyses/figure-02-g-independent/implementation-and-review-2026-10-15.md)) |
| 07 | [Reliable figure builds and panel replacement](07_FIGURE_BUILD_TOOLS.md) | Efficiency routing, operation-local resolution, scoped display, saved-result previews, presentation-only publication and incremental retention implemented on 29 October; production artwork QA stays scoped to future revisions. Generic assembler safeguards implemented ([audit](../records/scientific-evidence/audits/figure-build-integrity-2026-10-12.json)); current-selection routing, paper reproduction, final-scale QC and review/state integration open. [Nature target](../docs/paper/figures/shared/iteration-workflow.md#requirements-choices-and-precedence): profile/policy checks and single-snapshot shared plotting/axis/stimulus support implemented ([evidence](../records/figure-reviews/shared/plotting-theme-integration-20261016.md)); [N01–N28 and F01–F22](07_FIGURE_BUILD_TOOLS.md#5-nature-main-figure-presentation-profile) track remaining renderer/QC/export/freeze integration; scoped Figure 1/2 measured styling/frames published through guarded state; scientific/role, accessibility and production coverage remain partial. [2026-10-17 handoff H01–H10](07_FIGURE_BUILD_TOOLS.md#6-nature-completion-handoff-2026-10-17) consolidates remaining work and the latest box-only/no-further-resize instruction; learner counts belong to Figure 3 only |
| 08 | [First release — Figures 1–4](08_FIRST_RELEASE_FIGURES_1_TO_4.md) | Not started; R01–R10 acceptance gates and required manifest defined; scientific and production prerequisites remain open |
| 09 | [Supplementary figures](09_SUPPLEMENTARY_FIGURES.md) | Design / validation open |
| 10 | [Tail mechanisms](backlog/10_TAIL_MECHANISTIC_ANALYSES.md) | Design / validation open |
| 11 | [Behavior/imaging integration](backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md) | Design / validation open |
| 12 | [Study/discussion reader verification](12_STUDY_ARTIFACT_STORAGE.md) | Source migration implemented; [current catalogue](../docs/paper/figures/review-library.md) owns discovery. Browser/notebook/responsive/print QA for the G/H/I audit and BLUP study remains open. Full original requirements and source identities are preserved. |

Renumbered consecutively on 2026-10-12. The map is recorded in [plan renumbering](../records/repository-archive/plan-renumbering-20261012/record.json). Old identifiers in the historical tables below refer to their original numbering.

## Completed and retired work packages

| Identifier | Record | Completion |
|---|---|---|
| 01.1 | [Current and legacy behavioral code audit](../records/scientific-evidence/audits/2026-12-03-behavioral-code/README.md) | Source review completed for all nine numbered scripts, including four learner variants. Three Terra reviews and lead handoff checks completed. Paper-scale numerical comparison remains open. [Exact retired plan](../records/scientific-evidence/audits/2026-12-03-behavioral-code/completed-plan-01.1.md) |
| 17 | [Project-scoped Codex workflow](../records/repository-history/README.md#project-scoped-codex-workflow) | Verified project discovery, notebook compatibility, saved-result review and Paper handoff. |
| 16 | [Repository retention and scoped organization](../records/repository-archive/repository-organization-20261029/receipt.json) | Implemented: 26 redundant reports/stubs retained in Git, 51 scoped commands, nine shared evidence moves and three scoped tests; exact recovery and current targeted regressions verified. The receipt separates full-run outcomes and the concurrent collection-verification limit. |
| 13 | [Script command organization](../records/repository-history/2026-10-24-scripts-audit/completed-script-command-organization-plan.md) | Completed account preserved; later folder-audit recommendations belong to Plan 15. |
| 15 | [Repository folder audit follow-up](../records/repository-history/2026-10-28-folder-audit-implementation/completed-plan-15.md) | Implemented on 29 October 2026: maintained rules/folder guides, eight scoped successors with retained compatibility/source originals, tested helper/style/writer repairs, complete plan preservation and source reconstruction. [Verification](../records/repository-history/2026-10-28-folder-audit-implementation/README.md) records limits; scientific/Plan 12 gates remain open. |
| 14 | [Repository cleanup and deferred external archive](../records/repository-archive/plan-policy-review-20261011/completed-repository-cleanup-work-package.md) | Complete; external payloads, historical scripts, configurations and [documentation organization](../records/repository-archive/documentation-cleanup-20261011/README.md) verified; [configuration record](../records/repository-archive/configuration-cleanup-20261011/README.md) |

Completed maintenance on 2026-10-17: [organization reconciliation](../records/repository-history/README.md#retired-maintenance-prose) implements the authority/preservation fixes, navigation, documentation ownership, script classification and routine local checks. All scripts remain retained; any archive/delete dispositions remain separate author choices. This maintenance does not close scientific gates.

Maintenance follow-up on 2026-10-23: [script lifecycle and CI](../records/repository-history/README.md#retired-maintenance-prose) resolves the 14 pending classifications and five historical-candidate recommendations, catalogues the guide repair and initially implemented organization CI. The 25 October author direction removes CI; local checks remain supported. The later authorized script reorganization completed the proposed archive-helper disposition with verified external recovery.

Maintenance on 2026-10-23: [repository and SSD review organization](../records/repository-history/README.md#retired-maintenance-prose) inventories project/output ownership, repairs maintained navigation and publishes a reading library for Figure 2 G/H/I and Figures 3/4. Scientific selections and gates are unchanged.

## Historical implementation record

| Former step | Status | Recorded result or remaining gap |
| --- | --- | --- |
| 00 Governance and baseline | Archived — incomplete | No full paper-scope baseline/configuration/output-fingerprint evidence found |
| 00A Single-fish local intake | Complete | Pilot intake; 14 tests; unchanged source hashes |
| 00B Codebase characterization | Complete | Legacy routes characterized; LogMedian pilot authenticated |
| 01 Package and environment | Archived — incomplete | Foundation implemented; final pinned numerical baseline not found |
| 02A Artifact integrity and publication | Complete for implemented routes | SHA-256 source/output lineage, lossless intake verification, transactional publication |
| 03 Domain and configuration | Complete for `allDelay` fixtures | Resolved config, FishKey, trial map, stage hashes, CLI |
| 04 Ingestion and raw validation | Complete for local fixtures | Readers, raw validation, Gate T0, two tracking audits |
| 05 Legacy preprocessing equivalence | Complete for local fixtures | `legacy-paper`; historical pickle timebase classified |
| 06 Tail representation and candidates | Archived — incomplete | Three-metric fixture chain retained; Gate P and known-answer coverage remain open |
| 07 Metric validation and selection | Archived — incomplete | Shared bout segmentation decided/implemented; Gate T1 remains open |
| 08 Full reprocessing, QC, and cohort | Archived — incomplete | Batch/cohort plumbing exists; paper cohort remains unfrozen |
| 09 Outcomes and temporal profiles | Archived — incomplete | Two-fixture corrected outcomes exist; Gate O remains open |
| 10A Exploratory inference scaffolding | Complete as engineering scaffold | Authenticated input, draft LME, fish permutation/bootstrap; no paper approval |
| 11 Historical learner plan | Superseded, content restored active | All operational requirements now live in the active learner plan |
| 12 Historical figure plan | Superseded, content merged active | CLI/notebooks/figure system plus paper registry now share one active plan |

## Scientific gates

| Gate | Required decision | Blocks |
| --- | --- | --- |
| G0 | Paper experiments, claims, figures, owners, and reference run | Paper-authoritative work |
| T0 | Raw tracking semantics and available coordinates | Tail representation; resolved for current fixtures |
| P | Frame loss, synchronization, interpolation, filtering, time, and gaps | Corrected paper preprocessing |
| T1 | Activity metric, shared detector input, smoothing, thresholds, units, and confirmation design | Corrected paper metric |
| C0 | Technical inclusion, engagement, missingness, primary/sensitivity populations | Cohort construction |
| C1 | Reviewed cohort instance and immutable hash | Cohort-dependent outcomes and inference |
| O | Outcomes, windows, scaling, binning, direction, and aggregation | Canonical outcome build |
| S | Estimand, model, random effects, contrasts, uncertainty, multiplicity, diagnostics, validation mode | Confirmatory population inference |
| L | Learner estimand, representation, method, features, power, threshold if used, and validation | Learner claims and Figure 3 |
| F | Figure semantics, dimensions, labels, sample sizes, and formats | Final figures |

Gate answers live in [DECISIONS.md](../docs/paper/decisions.md). They are revisited only
when new evidence changes a decision.


Maintenance on 2026-10-25: [CI removal and regression follow-up](../records/repository-history/README.md#retired-maintenance-prose) removes the hosted workflow, disables repository Actions and fixes obsolete legend test expectations. All 47 repository tests and 83 targeted figure tests pass. [Read-only reconciliation](../records/figure-reviews/authority-reconciliation-20261025/diagnosis.json) identifies later Figure 1 H and Figure 2 C/F/I scientific drafts behind the four hash mismatches; local state/caption reconciliation was initially open and is completed in the follow-up below. Follow [the completion follow-up](07_FIGURE_BUILD_TOOLS.md#completion-follow-up-25-october-2026) before further styling or release claims.

## Dependencies and first release

Baseline/input validation → reviewed cohort → outcomes and justified inference → validated learner representation → Figure 4 analysis → reviewed Figures 1–4 → first release. Figure infrastructure and Figure 1/2 review can progress alongside upstream work; paper claims wait for their applicable scientific evidence.

Supplementary composition, tail mechanistic analyses and imaging do not block the first release. Cleanup is independent of analysis order. Phase A retains pending payloads; Phase B requires verified JOAQUIM transfer.

## Updating status

Record only scoped accepted changes and their evidence. Keep completed descriptions in documentation, decisions in the decision register, and per-file transfer state in the archive inventory. Do not mark unrelated work complete.

Completion follow-up on 2026-10-25: [guarded saved-draft reconciliation](../records/figure-reviews/authority-reconciliation-20261025/README.md) resolves all four Figure 1/2 artifact conflicts and refreshes the ordered collection. The [BLUP comparison](../docs/paper/figures/figure-03/blup-comparison.md) now contains completed numerical calibration/validation and an SSD-owned decision study. Accepted freezes, Figure 3 selection, primary cohort and Figure 4 alternatives remain unchanged.

Documentation and statistics follow-up on 2026-10-25:
[current Figure 2 methods](../docs/paper/figures/figure-02/current-methods.md)
now separate the selected draft from the preserved 16 October Methods, whose
bytes remain unchanged. The [G/H/I saved-statistics audit](../docs/paper/figures/figure-02/statistical-audit.md)
passes 63 arithmetic checks, reconciles 76 coefficient rows and replays all
30,000 saved condition-specific bootstrap resamples. Named SVG statistical
text/marker counts agree. Eighty-six exact G artifact aliases and one H/I fitter
alias restore direct recovery; missing historical driver/runtime bindings and
I's original bootstrap producer-binding gap remain explicit. All 127 starting
protected hashes are unchanged. This does not close scientific gates or renderer
verification. The review library now contains 63 entries, with one shared audit
linked under G/H/I; the source registry has 20 canonical manuscripts.

The Figure 2 canvas correction was published after fresh Chromium measurement and visual review. The collection was refreshed on 28 October 2026. See the [28 October publication record](../records/figure-reviews/figure-02/canvas-visibility-publication-20261028.json). Final production checks remain open.
