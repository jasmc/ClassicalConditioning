---
name: scientific-analysis
description: Investigate a scientific question, compare approaches, examine anomalies or test sensitivity to assumptions. Includes unfamiliar methods and datasets. Excludes simple lookups and presentation edits.
---

# Scientific analysis

Start from the question. Consult [Methods](../../../docs/paper/methods/README.md), [decisions](../../../docs/paper/decisions.md) and the protocol that governs the actual observations. Use [evidence review](../evidence-review/SKILL.md) for claims. If no prior method applies, label the proposed approach exploratory. Do not require a figure or a dedicated checker.

## Investigate

- State the target quantity in plain language, including direction, units, timing and population. Identify assignment, experimental and observation units, repeated measures and shared references. Name the strongest competing explanation.
- Before a substantive comparison, state alternatives, success and failure criteria, and what would change the recommendation. Define the claim family and handle multiple comparisons where relevant. Label post hoc choices.
- Authenticate source versions, identities, eligibility, exclusions, missingness and prior selections. Run reversible alternatives independently within scope. Isolate runs by revision using the [execution guide](../../../docs/running-analysis/README.md). Preserve original inputs, manual work, failed fits and negative findings.
- Include the simplest adequate comparator. When comparable, show common observations and all eligible observations, coverage by group, control losses and individual disagreements. Check actual identities, masks and matching strata even when counts agree. Explain changes in coverage separately from changes in the estimate. Never imply different populations or quantities are interchangeable.
- Preserve scheduled gaps and the order of transformations and averaging. Match uncertainty to the independent units, including dependence from shared references. Check diagnostics and sensitivity. Keep model predictions distinct from observed summaries. Hold out the prediction unit through tuning and reference estimation for independent validation. Never select by significance or agreement with expectations.

## Investigate surprises

Preserve surprising results, including convenient ones. Reproduce the smallest affected case alongside an unaffected comparison. Trace identities and missing values to the first divergence. Predict what one proposed cause would change, vary it alone and check. For unequal repeat counts, compare pooled and equal-unit weighting when relevant. Distinguish a localized discrepancy from its cause and name untested alternatives.

## Report and hand off

Give a recommendation, counterevidence and limits. For consequential work, cite inherited choices, disclose your own choices and their effects, and state what still needs the author. Follow [independent review](../../../docs/project-maintenance/analysis-and-paper.md#independent-review-at-scientific-milestones) when required. The author decides contested exclusions, interpretation, adoption, downstream labels, freeze and publication.

Record substantive comparisons in the existing [comparison log](../../../docs/project-maintenance/analysis-and-paper.md#markdown-comparison-log). For [handoff](../../../docs/project-maintenance/analysis-and-paper.md#fresh-chat-handoff), include the question, source version, calculation, remaining disagreement and next action.
