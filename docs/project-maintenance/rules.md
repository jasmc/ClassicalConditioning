# Rules and authority map

Start here when deciding which instructions apply. Detailed rules stay with
their owners; this page is navigation, not a second scientific decision register.

| Concern | Owner |
|---|---|
| Every folder, new paths, names and holds | [Folder roles and naming](folder-roles.md) |
| Assistant instructions and preservation protections | [AGENTS.md](../../AGENTS.md) |
| Repository-specific figure skill | [paper-figures](../../.agents/skills/paper-figures/SKILL.md) |
| File placement and exceptions | [Structure](structure.md) and [executable policy](structure-policy.json) |
| Scientific precedence, identities and release gates | [Governance](governance.md) |
| Accepted scoped scientific versions | [Freeze index](../../records/frozen-analyses/selections.md) and [selection records](../../configs/paper-figures/selections/) |
| Selected working artwork | Scoped `current-state.json` files linked from [paper figures](../paper/figures/README.md) |
| Figure procedures, roles, Nature presentation and frame policy | [Single figure guide](../paper/figures/shared/iteration-workflow.md), [unified contract](../../configs/paper-figures/figure-elements.json) |
| Shared definitions and scientific decisions | [Methods](../paper/methods/README.md), [decisions](../paper/decisions.md) |
| Running code, parameters and outputs | [Running-analysis](../running-analysis/README.md) |
| Future work and progress | [Plans](../../Plans/README.md), [Figure 3 learning notes](../paper/figures/figure-03/learning-notes.md), [sole status index](../../Plans/IMPLEMENTATION_STEP_INDEX.md) |
| Storage, exact recovery and historical disposition | [Storage](storage.md), [archive records](../../records/repository-archive/README.md) |
| Study/discussion Markdown and HTML; reusable guide workflow | [Study-artifact policy](review-artifacts.md), project `analysis-review-guide`; [Figure 2 G/H/I audit](../paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up) |
| Supported versus historical tools | [Script lifecycle](script-lifecycle.md), [tool catalogue](../../scripts/README.md) |

Scientific selection, presentation selection and storage location are separate.
A style edit does not choose a method; a panel freeze does not freeze its whole
assembly; an old filename or cached source does not select current work.

## Apply instructions efficiently

Use `AGENTS.md` for essential protections, the applicable skill for routing and
the owning document above for procedure. Read the requested figure/panel state
and exact bindings; expand into plans, history or dependency payloads only when
needed to resolve a question or perform a required check. Do not reload unchanged
instructions within a task unless edits or conflicting evidence require it.
For figure work, the workflow's task table owns route selection and the checks
proportional to each operation. Local presentation edits check affected properties
and relationships; full semantic/freeze coverage is reserved for explicit freezes.
Managed SVG publication still requires fresh authenticated frame evidence.

For scientific work, establish the claim/estimand and affected input chain before
execution. Use shared definitions once, scoped approvals as recorded, and the
existing supported tools. A storage, HTML or styling task does not reopen method
selection or run an analysis merely to fill a missing explanation.

Keep durable rules with one maintained owner; route from skills/agent instructions
instead of duplicating procedures or copying current status into handoffs. Preserve
dated evidence. Put large inventories and verbose verification output in their
designated stores and inspect summaries/affected entries. Catalogue generation
maintains version links without printing the catalogue into model responses.
This reduces instruction/context overhead; output-token use depends on the
response and tool reporting, not the number of generated links alone.

For a requested claim check, use the [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist). ClassicalConditioning owns the science, including on computers where the checkout is named Analysis. The Paper repository consumes its scoped selections and methods.

## Repository and personal customization

Use [scientific-analysis](../../.agents/skills/scientific-analysis/SKILL.md) for exploratory comparisons and [evidence-review](../../.agents/skills/evidence-review/SKILL.md) for checking results. Both allow implicit invocation. Use [paper-figures](../../.agents/skills/paper-figures/SKILL.md) for artwork and [analysis-review-guide](../../.agents/skills/analysis-review-guide/SKILL.md) for requested substantial study artifacts. Routine explanations stay in the reply. Plans follow the [plan lifecycle](../../Plans/README.md#placement-and-lifecycle).

Use [chat-artifact-review](../../.agents/skills/chat-artifact-review/SKILL.md) to record generated deliverables and review one chat's cleanup groups against the catalogue and current consumers.

The [shared routes](analysis-and-paper.md#start-with-the-requested-work) cover exploration, independent review, research literature and handoff. [Self-improvement](../../.agents/skills/self-improvement/SKILL.md) is explicit only. For each repeat failure use a failing example, a clean control and an independent holdout before broadening a rule. The [evaluation record](../../records/scientific-evidence/audits/2026-12-13-workflow.md) provides the baseline and replay instructions.

## Routine checks

From the repository root, with the [locked project environment](storage.md#host-configuration-and-verification) activated:

```sh
python scripts/check_repository_structure.py
python scripts/check_repository_structure.py --external
python -m unittest discover -s tests -p 'test_repository_*.py'
```

The first command checks local organization and direct current bindings. The
external check authenticates retained archive payloads and exact recovered
versions through verified storage paths. Tests include the actual local repository policy,
synthetic failures and strict transfer/prune protections. Passing these checks
does not approve scientific results or certify rendered figures.

Choose checks by the changed behavior: documentation/skill routing needs local
structure, link and skill validation; executable changes need focused consumer
and failure-path tests; storage/resolver/publication changes also need their
archive, external, working-state and review-library checks. Scientific changes
need the relevant scientific validation as well. These commands are a catalogue,
not a requirement to repeat the entire suite after every prose edit. Preserve
required guards and report unavailable external/render checks explicitly.

Author direction, 25 October 2026: this repository has no CI. Run checks locally
when relevant to a change; do not recreate automated hosted workflows. The
commands above remain supported without a GitHub Actions dependency.

`recorded_repository_roots` in the structure policy maps only known historical
checkout prefixes for local verification in another checkout; it never substitutes
external payloads or rewrites frozen paths. External authentication still
requires `--external` with the retained project storage available.

## Maintenance acceptance

The [folder policy](structure.md#safe-maintenance-and-folder-guidance) requires a
requirements/behavior/dependency disposition before shortening or retiring work.
Keep uncertain originals. Passing structure or unit checks alone does not prove
historical reproducibility or authorize changing selected figures. The
[source guide](../../src/README.md) and [test guide](../../tests/README.md)
record package boundaries and checks outside ordinary unittest discovery.

Completed prose follows the maintenance-retention rule in structure.md. Preserve
verification controls and dependency-bearing originals; prefer one compact event
receipt and external inventories over another family of audit reports.
