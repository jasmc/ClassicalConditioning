# Working in Analysis + Paper

Open **Analysis + Paper** in Codex for analysis work, manuscript work and tasks that span both. It opens two Git repositories. `ClassicalConditioning` owns the analyses, scientific decisions and selected figures. On another computer this checkout may be called `Analysis`. `ClassicalConditioningPaper` owns the manuscript text, bibliography and LaTeX build. The two repositories keep independent changes and commits. On a new machine, add both checkouts to **Analysis + Paper** and verify their identities before using a result.

## How a request travels

```text
Your request → main agent → instructions for the relevant repository
  Show or edit a figure → paper-figures → figure task table → selected artwork and legend
  Save a substantial study → analysis-review-guide → registered sources → Markdown and HTML on JOAQUIM
  Check a result → output-review checklist → result row, measure and execution evidence
  Write or review manuscript text → Paper instructions → active TeX section
                                   ↔ Analysis selection, Methods and saved result
```

| Component | Where it lives and when it applies |
|---|---|
| Personal preferences | `~/.codex/AGENTS.md` governs working notes and plan retirement across projects. When work closes, transfer decisions, evidence and open actions to their maintained homes. |
| Analysis rules and skills | The [repository instructions](../../AGENTS.md) and [rules map](rules.md) route work to its owner. The two scientific skills live in this repository under [.agents/skills](../../.agents/skills/). A quick explanation can stay in chat. One notebook file at the former personal skill path preserves historical study bindings. |
| Main agent and helpers | The main agent follows the chosen procedure. A requested temporary helper returns findings to the main agent. Routine work needs no standing reviewer. |
| Manuscript work | In the Paper checkout, read its root `AGENTS.md`, then follow `main.tex` to the active section and bibliography. Writing or reviewing a named passage is available on request. The four drafts in `Helpers/Agent_Prompts/` remain dormant. |
| SSD | Open `ClassicalConditioning/START-HERE.html` on JOAQUIM for Raw Data, Digested Data, Outputs, Archive and Maintenance. The figure library leads to retained figures, legends and studies. The [storage procedure](storage.md) owns physical locations and recovery. |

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
