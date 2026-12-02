# Working in Analysis + Paper

Use **Analysis + Paper** in the Codex desktop app on either computer.
`ClassicalConditioning` owns analyses, scientific decisions and scoped figure
selections. That checkout may be named `Analysis` on another computer.
`ClassicalConditioningPaper` owns manuscript text, bibliography and the LaTeX
build. Each repository has its own branches and commits.

## Start with the requested work

| Request | Start here |
|---|---|
| Run an analysis or check a claim | Use the applicable [Methods](../paper/methods/README.md) and [decisions](../paper/decisions.md). Use the [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) to trace an existing claim through its saved result and execution evidence. |
| Show or change a figure | Use [paper-figures](../../.agents/skills/paper-figures/SKILL.md) and the [figure task routes](../paper/figures/shared/iteration-workflow.md#task-routes). Resolve scientific approval from the exact scoped selection and current artwork from the scoped presentation state. |
| Save a substantial study or analysis comparison | Use [analysis-review-guide](../../.agents/skills/analysis-review-guide/SKILL.md) and the [study policy](review-artifacts.md). A quick explanation can stay in chat. |
| Write or review manuscript text | Read the Paper checkout’s root `AGENTS.md`. Follow `main.tex` to the active section and bibliography. Use the evidence trail below for scientific statements. |
| Maintain the repository | Start with the [rules map](rules.md) and follow the owning procedure. Keep open implementation work in its numbered plan, with progress in the implementation index. |

The main agent follows the chosen procedure and owns the final evidence check.
A requested temporary helper reports findings to the main agent. The four dormant
drafts under Paper’s `Helpers/Agent_Prompts/` cover figure and claim tracing
(`Figure_and_Claim_Auditor.md`), paper consistency (`Paper_Consistency_Rules.md`),
scientific accuracy (`Scientific_Accuracy_Reviewer.md`), and scientific language
(`Scientific_Language_Reviewer.md`). Before considering activation, reconcile
their assumptions against current scoped evidence. Personal preferences live in
the local Codex profile. The notebook file at the former personal skill path
preserves historical study bindings.

## Set up either computer

1. Open a local **Analysis + Paper** project, attach the two existing Git
   checkouts, and make Analysis primary. Verify each GitHub remote, branch and
   commit from its own checkout. Codex discovers repository instructions and
   skills from the primary folder, so read Paper’s instructions explicitly
   before manuscript work.
2. Keep local Codex memory off for this workflow. The checked-in instructions
   and project records support a fresh chat. Configure the app and credentials
   on each computer.
3. For analysis, use the [locked Python setup](storage.md#host-configuration-and-verification).
   For the manuscript, use the computer’s LaTeX toolchain to build `main.tex`
   from the Paper root with its bibliography. When `latexmk` is available,
   `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` is a draft
   build check. Follow Paper’s release checks when building for release.
4. For external evidence, connect JOAQUIM and use the [host-specific root and
   verification procedure](storage.md#host-configuration-and-verification).
   Open the project home’s `START-HERE.html` on JOAQUIM to find the figure
   library. Verify the exact artifact required by the task. If the
   SSD is unavailable, continue work that uses tracked files and identify the
   specific missing artifact or verification.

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
its owning plan, and substantial discussion checkpoints with their artifacts on
JOAQUIM. Flag unresolved proposals for author judgment.

## Carry a result into the manuscript

For a request such as “review the Figure 2 Results paragraph”, start with the active TeX input and identify the claim and panel. In Analysis, follow the [figure index](../paper/figures/README.md) to the selection for that exact scope. Check the comparator, units, cohort and estimate against the [Methods](../paper/methods/README.md) and saved result. Carry the matching legend and approval status with any artwork. Distinguish an exploratory estimate from a selected result in the prose.

For a review, return the TeX location, evidence and finding. For a requested edit, change the relevant text in Paper, preserving manual edits. If evidence is missing or the repositories disagree, identify the precise gap. A manuscript request alone does not select a new analysis, freeze a figure or publish to Overleaf.

## What we adopted from Claude Science

| Capability | Local implementation and limits |
|---|---|
| Check a reported claim against what ran | The [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) compares a statement with saved values, definitions and execution records on request. The [Figure 2 pilot](../../records/repository-history/README.md) detected both a changed count and a false refit claim. Method suitability and scientific approval still require judgment. Claude Science also supports automatic independent review. [Reviewer documentation](https://claude.com/docs/claude-science/the-reviewer) |
| Trace a versioned artifact | Scoped selections, matched artwork and legends, manifests, hashes and the SSD browser support exact-version lookup. Report producer, inputs, execution and environment to the extent recorded. Historical coverage varies. [Project provenance](../running-analysis/outputs-and-provenance.md) · [Claude Science artifacts](https://claude.com/docs/claude-science/artifacts) |
| Check a literature citation | For a named citation, match the bibliography entry to the DOI or PMID, inspect the primary paper and identify the passage or result supporting the wording. Flag inaccessible evidence or a mismatch. This is an on-request procedure. A dedicated literature connector remains an optional trial on a real question. [Claude Science connectors](https://claude.com/docs/claude-science/connectors-and-skills) |

Remote compute, persistent external kernels and molecular-database integrations have no demonstrated requirement in this workflow. Revisit them when a specific analysis needs them.
