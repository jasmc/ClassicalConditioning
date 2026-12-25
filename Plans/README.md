# ClassicalConditioning implementation plans

This folder contains future work, this navigation page and the [implementation index](IMPLEMENTATION_STEP_INDEX.md). Numbers order work packages; explicit dependencies determine execution.

| Plan | Responsibility |
|---|---|
| [00 Remaining work and execution order](00_REMAINING_WORK_AND_EXECUTION_ORDER.md) | Cross-plan priorities, dependencies and acceptance map; detailed work remains in its owning plan |
| [01 Paper input validation and reproducibility](01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md) | Authenticate paper inputs, processing and reproducibility evidence |
| [02 Fish discarding, eligibility and paper cohort](02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) | Combine legacy rules for later review and establish one approved cohort |
| [03 Figure 2 — learning onset](03_FIGURE_2_LEARNING_ONSET.md) | Implement and validate Figure 2 acquisition/onset analysis |
| [3.1 Figure 2 — alternative analyses](03.1_FIGURE_2_ALTERNATIVE_ANALYSES.md) | Population model comparison, common comparison contract and shared execution checklist |
| [3.2 Figure 2 — A–C and G–I panel methods](03.2_FIGURE_2_PANEL_METHODS.md) | Saved recipes and implementation checks for Figure 2 panel variants |
| [Figure 3 learning notes](../docs/paper/figures/figure-03/learning-notes.md) | Individual expression, method comparisons, validation and Gate L |
| [05 Figure 4 — CR profiles](05_FIGURE_4_CR_PROFILES.md) | Build Figure 4 conditioned-response profiles and the consistent integrated analysis run |
| [5.1 Figure 4 — response models and pooling](05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md) | Individual/population LME and GAMM comparisons, bout availability, and CR shape, magnitude and peak timing |
| [06 Analysis and statistics](06_ANALYSIS_AND_STATISTICS.md) | Approve outcomes, models, uncertainty and inferential claims |
| [07 Reliable figure builds and panel replacement](07_FIGURE_BUILD_TOOLS.md) | Current selections, reproduction, final-scale QC and reviews; [Nature completion handoff](07_FIGURE_BUILD_TOOLS.md#6-nature-completion-handoff-2026-10-17) bundles remaining implementation and latest author constraints |
| [08 First release — Figures 1–4](08_FIRST_RELEASE_FIGURES_1_TO_4.md) | Scientific/presentation acceptance gates and immutable release manifest for the first four figures |
| [09 Supplementary figures](09_SUPPLEMENTARY_FIGURES.md) | Supporting controls, sensitivity analyses and supplementary panels |
| [10 Tail mechanisms](backlog/10_TAIL_MECHANISTIC_ANALYSES.md) | Later tail-mechanism analyses |
| [11 Behavior/imaging integration](backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md) | Optional imaging integration |
| [19 AI-assisted scientific research](19_AI_SCIENTIFIC_WORKFLOW.md) | Exploration, evidence checks, independent critique and later manuscript integration |
| [20 Analysis codebase cleanup](20_ANALYSIS_CODEBASE_CLEANUP.md) | Scientific safeguards, working changes, documentation, readers, environment, code organization and retention |

[Figure 1 F–H analysis versions and reruns](extra/figure-01-fgh-analysis-versions.md) preserves the historical recipes and recovery references.

The first release covers main Figures 1–4 and necessary scientific evidence. Supplementary composition, tail mechanisms and imaging are separate. Required learner validation and main-claim controls remain mandatory.

Plans 3.1, 3.2 and 5.1 sit under their parent workstreams. The Figure 3 learning notes consolidate former Plans 04 and 4.1, including their open questions and future work.

[Author’s conditioning notes, 7 December 2026](extra/2026-12-07-conditioning-notes.md) collects the original notes, their links to the plans, unresolved terminology and later experiment ideas.

[Author’s notes on stimulus timing, behavior and imaging](extra/stimulus-behavior-imaging-notes.md) preserves the new transcription, its open questions and links to the owning plans.

## Completed plan accounts

- [Plans 12, 18 and 18.1](../records/repository-history/2026-12-06-plan-retirement/README.md) were archived on 6 December 2026. Study reader follow-up lives with the [Figure 2 G/H/I audit](../docs/paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../docs/paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up).

- [Folder-audit follow-up, Plan 15](../records/repository-history/2026-10-28-folder-audit-implementation/completed-plan-15.md): full completed plan; [implementation and preservation](../records/repository-history/2026-10-28-folder-audit-implementation/README.md).

- [Script command organization, Plan 13](../records/repository-history/2026-10-24-scripts-audit/completed-script-command-organization-plan.md): exact completed account; later maintenance is recorded in the [folder-audit implementation](../records/repository-history/2026-10-28-folder-audit-implementation/README.md).

## Authorities and lifecycle

- [Governance](../docs/project-maintenance/governance.md) records durable rules.
- [Decisions](../docs/paper/decisions.md) records approved scientific choices.
- [Paper review agenda](../docs/paper/review.md) and [panel concerns](../docs/paper/figures/README.md) keep criticism separate from approval.
- [Freeze index](../records/frozen-analyses/selections.md) identifies exact scoped freezes.
- [Archive instructions](../records/repository-archive/README.md) describe pending external payloads.

Put remaining work in its owning numbered plan or, for Figure 3 learner analysis, in the learning notes. Record workstream progress in the implementation index. Move implemented descriptions to documentation. Historical versions remain in Git. No plan approves a scientific change by itself.

Plans 01–13 were renumbered consecutively on 2026-10-12. The author-requested
00 roadmap was added on 2026-10-25 without renumbering those work packages.
Numbers describe the narrative/work-package order; explicit dependencies determine
execution. Statistics is listed after Figure 4, but approved inferential design
is still required before final figure analyses. Former learner subplans were
consolidated; completed repository cleanup is retained in the historical
implementation index.

## Placement and lifecycle

`Plans/extra/` holds the author’s personal notes for later. Preserve its contents and filenames, including nested notes. Numbered plan naming applies elsewhere.

Add a numbered plan only for remaining implementation work; do not reuse a
retired number. Keep goals, dependencies, tasks and acceptance in their owning
plan, with workstream progress only in the implementation index.

Retire a numbered plan in the same change that verifies its final acceptance
criterion. Apply this to decimal subplans independently of their parents.

1. Check each promised deliverable against implementation and validation evidence,
   including any author decision the plan requires. If work remains, keep the
   plan active and identify the remaining step in its implementation-index row.
2. Preserve the exact final plan, including local edits. Record a recoverable
   Git commit and path, or a verified archival copy when Git lacks those bytes.
   Keep operating rules in their maintained docs and link existing completion
   evidence from the completed section of the [implementation index](IMPLEMENTATION_STEP_INDEX.md).
3. Update active references and remove the verified plan from the active listing
   and folder. Check links and retrieve the preserved plan before closing the
   task. Preserve historical records, dependencies and author holds under the
   [folder policy](../docs/project-maintenance/structure.md).

See the [folder policy](../docs/project-maintenance/structure.md) for shared preservation and ownership rules.

Retired Plan 13/15 paths are recovered through their preserved commit context or
the existing artifact resolver. Completed accounts and verification controls remain
local where current requirements tests need them.

Completed work package 16 is recorded in the implementation index and its compact
repository-organization receipt. Its full requested plan remains at Git commit
`9f20a93fcb1690e49ecc468bc4136caecab30002`, path `Plans/16_REPOSITORY_RETENTION_AND_SCOPED_ORGANIZATION.md`.
