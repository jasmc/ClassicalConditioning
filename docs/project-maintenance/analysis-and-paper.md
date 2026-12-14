# Working in Analysis + Paper

Use **Analysis + Paper** in the Codex desktop app on either computer.
`ClassicalConditioning` owns analyses, scientific decisions and scoped figure
selections. That checkout may be named `Analysis` on another computer.
`ClassicalConditioningPaper` owns manuscript text, bibliography and the LaTeX
build. Each repository has its own branches and commits.

## AI workflow

```mermaid
flowchart TD
    A["Author's request"] --> B["Primary agent identifies the scope and reads the owning instructions"]
    B --> C{"What work is needed?"}
    C -->|Analysis or claim| D["Check methods, decisions, saved results and run evidence"]
    C -->|Figure or legend| E["Use paper-figures with the scoped selection and artwork"]
    C -->|Substantial study| F["Use analysis-review-guide with authenticated sources"]
    C -->|Manuscript| G["Follow Paper instructions and active TeX inputs"]
    C -->|Maintenance| H["Follow the rules map and inspect affected consumers"]
    D & E & F & G & H --> I["Primary agent verifies the result against the request"]
    B -. Independent investigations .-> S["Temporary specialists return evidence and gaps"]
    S -.-> I
    I -->|Routine work| J["Deliver result and verification"]
    I -->|Scientific milestone or consequential inference| K["Review statistical design and evidence; use an independent reviewer when available and authorized"]
    K --> L["Primary agent reconciles findings"]
    L -->|Scientific choice needed| M["Author decides"]
    L -->|Evidence resolves question| J
    M --> N["Record the decision for its exact scope"]
    N --> J
```

## Start with the requested work

| Request | Start here |
|---|---|
| Explore or compare alternatives | Apply [scientific-analysis](../../.agents/skills/scientific-analysis/SKILL.md) automatically. Run reversible comparisons within the request independently. No approval round for routine investigation. |
| Execute an analysis | Follow [running analysis](../running-analysis/README.md) with the locked environment. Authenticate inputs, isolate versions and retain the producer record including failed fits. |
| Explain or check a claim | Apply [evidence-review](../../.agents/skills/evidence-review/SKILL.md) automatically. Check [Methods](../paper/methods/README.md), [decisions](../paper/decisions.md) and the specific producer. |
| Challenge a conclusion | Use [scientific critique](../running-analysis/candidates/scientific-review/SKILL.md) and independent review below. |
| Investigate prior work | Use [literature review](../running-analysis/candidates/literature-review/SKILL.md) to check the precise proposition and contrary evidence. |
| Resume work | Recover the question, alternatives tried, decisions, contrary evidence, unresolved discrepancies and uncommitted changes from the [handoff](#fresh-chat-handoff) and owning records. |
| Show or change a figure | Use [paper-figures](../../.agents/skills/paper-figures/SKILL.md) and the [figure task routes](../paper/figures/shared/iteration-workflow.md#task-routes). Resolve scientific approval from the exact scoped selection and current artwork from the scoped presentation state. |
| Save material to study, review or discuss later | Use the [panel's study and discussion folder](review-artifacts.md#panel-study-and-discussion-folders). Group related reading by topic, with a short index that links to the evidence and any active implementation plan. |
| Save a substantial study or analysis comparison | Use [analysis-review-guide](../../.agents/skills/analysis-review-guide/SKILL.md) and the [study policy](review-artifacts.md). A quick explanation can stay in chat. |
| Write or review manuscript text | Read the Paper checkout’s root `AGENTS.md`. Follow `main.tex` to the active section and bibliography. Use the evidence trail below for scientific statements. |
| Maintain the repository | Start with the [rules map](rules.md) and follow the owning procedure. Keep open implementation work in its numbered plan or, for learner analysis, in the [Figure 3 learning notes](../paper/figures/figure-03/learning-notes.md). Record workstream progress in the implementation index. Keep other author notes in to_implement.md and Plans/extra/, dated evidence in records or its designated SSD home. |

Use both active skills when an investigation includes claims. Reuse verified evidence within the task. For a scientific inference or external precedent, name the relevant review and briefly explain why it helps. Apply the review directly when in scope. Suggest an optional follow-up only if it would change a decision. The critique and literature guides remain linked procedures outside skill discovery. A cosmetic edit alone needs neither. Personal communication preferences belong in the local profile. Defer manuscript automation until the author decides the relevant figures.

## Delegation and verification

- Use descriptive roles for bounded investigations and self-contained implementation with tests. For scientific review, choose a reviewer who can reconstruct the inference and challenge its assumptions.
- Assign one writer to each shared change. Others can investigate in parallel. The writer integrates their findings and publishes once the inputs and publishing code are stable.
- Verify through the reader's normal entry point. Follow a figure link and check the selected panel and legend, or open a backup with the intended recovery tool and verify the restored bytes.

Invoke `$self-improvement` for a retrospective on a task or selected chats.

When the author repeats a correction or a check misses a real problem, replay the failure and a known-good case. Change the owning instructions only if they miss the failure or reject the good case, then rerun both. For a broader rule, define success from the evidence and test an independent example that was not used to design the change. Report what we learned, what changed and what remains open.

The four dormant
drafts under Paper’s `Helpers/Agent_Prompts/` cover figure and claim tracing
(`Figure_and_Claim_Auditor.md`), paper consistency (`Paper_Consistency_Rules.md`),
scientific accuracy (`Scientific_Accuracy_Reviewer.md`), and scientific language
(`Scientific_Language_Reviewer.md`). Before considering activation, reconcile
their assumptions against current scoped evidence. Personal preferences live in
the local Codex profile. The notebook file at the former personal skill path
preserves historical study bindings.

## Independent review at scientific milestones

One primary agent handles routine work. Independent statistical review is most valuable before adopting a new or materially changed estimand, cohort, learner definition, inferential method or scientific freeze, and when a consequential claim rests on uncertain assumptions or conflicting evidence. A routine display or transcription check does not by itself reopen an accepted scoped decision. Use a fresh reviewer when available and authorized; otherwise the primary agent performs and reports the review, including the lack of independent review. Independence improves scrutiny; it is not scientific approval.

Give the reviewer the proposal, exact scope, source references and a question that could overturn the conclusion. Withhold the drafting conversation. Ask them to reconstruct the contrast from saved inputs and execution records. For a treatment effect, for example, they should identify the unit assigned to treatment, trace repeated trials and bouts to their fish, and check which level supplies the uncertainty estimate. They should also check eligibility, missingness, model diagnostics, multiple comparisons and sensitivity where those choices affect the claim. The [statistics design](../../Plans/06_ANALYSIS_AND_STATISTICS.md) owns open design questions. The [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) owns saved-claim tracing.

The reviewer returns source locations, findings, limitations and any unresolved choices. The primary agent reconciles disagreements against the evidence and reports whether the proposed interpretation is supported, contradicted or insufficiently supported. The author decides scientific choices and approvals; record any decision in its owning record for its exact scope. Review does not change a standing decision, select a new analysis or authorize a freeze.

Before adding a skill, test repeated cases against a single-agent baseline, including wrong-panel and clean controls. Record false alarms, missed errors, time and available token counts across agents.

## Set up either computer

1. Open a local **Analysis + Paper** project, attach the two existing Git
   checkouts, and make Analysis primary. Verify each GitHub remote, branch and
   commit from its own checkout. Codex discovers repository instructions and
   skills from the primary folder, so read Paper’s instructions explicitly
   before manuscript work.
2. Choose local Codex memory per machine for personal preferences and orientation.
   Verify current scientific choices, artwork and execution against project records.
   A fresh chat can recover the work from those records.
3. For analysis, use the [locked Python setup](storage.md#host-configuration-and-verification).
   For the manuscript, use the computer’s LaTeX toolchain to build `main.tex`
   from the Paper root with its bibliography. When `latexmk` is available,
   `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` is a draft
   build check. Follow Paper’s release checks when building for release.
4. On the working PC, open the [figure and analysis workspace](<F:/Analysis + Paper/START-HERE.html>). Use the [storage procedure](storage.md#host-configuration-and-verification) to verify each required input. Connect JOAQUIM for historical material whose catalogue entry still points there.

## Fresh-chat handoff

The PC landing page links the folder tree, frozen Figure 1 F/G/H source, two historical Figure 2 Delay previews and the editable Delay inventory study. Choose the [output owner](structure.md#routing-generated-outputs) before creating a folder. The Codex project hook configuration calls the advisory [receipt checker](../../scripts/reviews/publication_hook.py). It handles the named inventory study and export, verifies a committed digest for the initiating session, and reports a missing receipt at close. The Delay expression summary records its new manifest directly. Other producers use their publication manifest and the receipt skill. Codex requires review and trust of the installed project hook in its own client.

When the author asks to start fresh or prepare a handoff after a long discussion, give them a short, paste-ready brief: the goal, decisions and their sources, verified work, open questions and the next action. Include any uncommitted work the next chat needs to preserve. Carry forward triggered review findings. When revising a handoff, recheck destinations for the next run against the current host storage record and [output routing table](structure.md#routing-generated-outputs). Date earlier paths and verification results and identify the revision they cover. Before describing a processed output as current, match its inputs and producer to the [applicable scientific decision](../paper/decisions.md). If that evidence is missing, carry the lineage check forward as open work.

## Resume on the other computer

For unfinished work, review the intended changes in each affected repository.
When pushing work in progress, use task branches. Record the branch and pushed
commit for each affected repo, the next concrete action, and any required
JOAQUIM artifact or unresolved decision in the owning plan or review record.
Where a manuscript change depends on an Analysis change, record the supporting
Analysis commit or exact scientific selection. On the receiving computer, check
for local edits before updating branches and resume from that record.

To continue the same chat, use [Codex remote control](https://learn.chatgpt.com/docs/remote-connections#pick-up-work-from-another-device)
when available and the original computer is online. The original host supplies
the files and tools. A fresh local chat can use the Git handoff when the original
host is unavailable.

Keep the old ChatGPT project as a reference. If its instructions, sources or
active discussions contain material the paper still needs, carry forward only
what is missing. Put approved decisions in the decisions record, open work in
its owning plan, and substantial discussion checkpoints with their artifacts in the verified project home. Flag unresolved proposals for author judgment.

## Carry a result into the manuscript

For a request such as “review the Figure 2 Results paragraph”, start with the active TeX input and identify the claim and panel. In Analysis, follow the [figure index](../paper/figures/README.md) to the selection for that exact scope. Check the comparator, units, cohort and estimate against the [Methods](../paper/methods/README.md) and saved result. Carry the matching legend and approval status with any artwork. Distinguish an exploratory estimate from a selected result in the prose.

For a review, return the TeX location, evidence and finding. For a requested edit, change the relevant text in Paper, preserving manual edits. If evidence is missing or the repositories disagree, identify the precise gap. A manuscript request alone does not select a new analysis, freeze a figure or publish to Overleaf.

## What we adopted from Claude Science

When generating a deliverable in a project chat, record its producer or publication manifest with the [chat artifact review skill](../../.agents/skills/chat-artifact-review/SKILL.md). The guarded figure publisher automatically records the committed scoped manifest under its publication lock when a chat ID is present. If receipt storage is unavailable it reports the gap after the figure commit. Record other deliverables through the skill. The receipt binds the chat, output digest, recorded operation, host, Analysis revision and receipt interpreter. The producer's execution record owns analysis code, input digests, environment, parameters and model execution. Link it when recording the artifact.

Before delivering a new or changed scientific claim, trace the stated value, panel, units, cohort and run to the saved result using the output-review checklist. Identify unresolved discrepancies in the handoff. For consequential inferences, use the independent scientific review procedure above. This applies when the author asks for scientific work, even if they do not separately request an audit. For a presentation-only change, verify the displayed source, matched legend and exact scope. The model for these steps is Claude Science's automatic artifact provenance and evidence review. [Anthropic product overview](https://claude.com/resources/guides/claude-science-product-guide/claude-science-product-overview)

| Capability | Local implementation and limits |
|---|---|
| Check a reported claim against what ran | The [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) includes the executable Figure 2 cohort check. It verifies the pinned files and independently counts the units. The SessionStart callback points to this checklist when hooks are enabled. Other claims require an explicit comparison with the saved evidence. |
| Obtain independent scientific review | Codex can open a fresh review with the question and project location. The [Figure 2 record](../../records/figure-reviews/figure-02/2026-12-06-afternoon-cohort-check.md) documents a real trial. The primary agent selects consequential questions for review, integrates discrepancies and leaves author decisions pending. |
| Trace a versioned artifact | Scoped selections, matched artwork and legends, manifests, hashes and the SSD browser support exact-version lookup. Report producer, inputs, execution and environment to the extent recorded. Historical coverage varies. [Project provenance](../running-analysis/outputs-and-provenance.md) · [Claude Science artifacts](https://claude.com/docs/claude-science/artifacts) |
| Check a literature citation | For a named citation, match the bibliography entry to the DOI or PMID, inspect the primary paper and identify the passage or result supporting the wording. Flag inaccessible evidence or a mismatch. Apply this during research whenever a recommendation relies on literature. A dedicated literature connector remains an optional trial on a real question. [Claude Science connectors](https://claude.com/docs/claude-science/connectors-and-skills) |

For example, the active Paper Results section cites `aizenbergCerebellarDependentLearningLarval2011` for prior larval zebrafish conditioning. The entry in `main.bib` resolves to DOI `10.1523/JNEUROSCI.6565-10.2011`. The paper reports enhanced responses to a visual cue after pairing with a tactile stimulus. This supports the prior-learning statement. Validation of the present optovin assay requires its own evidence. [Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6622926/)

Remote compute, persistent external kernels and molecular-database integrations have no demonstrated requirement in this workflow. Revisit them when a specific analysis needs them.
