---
name: self-improvement
description: Review lessons from a specified task or set of chats and identify evidence-backed improvements to project practices.
---

# Self-improvement review

Use the task or chats the author named. If scope is open, start with the current task. Pick the correction, missed problem or successful practice most likely to matter again. Identify the expected outcome, what actually happened and which procedure or tool owned the decision.

Apply the replay procedure in [the shared workflow](../../../docs/project-maintenance/analysis-and-paper.md#delegation-and-verification). An explicit request can start a review even without a repeated correction. Mark anything you could not replay as unverified. For a review request, propose the smallest justified change. When implementation is requested, edit the owning procedure, code or test and check the result through its normal entry point. Scientific choices remain with the author.

For each lesson, check whether the AI workflow helped cause or catch it. If a gap recurs, propose a specific addition, revision or removal in the owning workflow, skill, command or check. When implementation is requested, integrate it there and test normal use plus an independent example before broadening the rule. If existing guidance covers it, say what should be enforced or reused.

For changes spanning routes, replay the [workflow benchmark](../../../records/scientific-evidence/audits/2026-12-13-workflow.md#generic-workflow-evaluation). Published cases are regression checks. Before testing, fix the baseline revision, criteria, critical errors and what would justify adoption. Include a clean control and a plausible near miss. Use fresh reviewers with equal evidence and budgets for each version, reserve unseen cases and score anonymized answers against the same key. If independent review is unavailable, label the replay exploratory.

For historical benchmarks, link each tested passage to its repository, full commit ID, original path and lines. Check the linked text against the test case with `git show`, including after renames. Keep links to current guidance separate. If the tested text was uncommitted, identify the preserved snapshot or record the gap.

Compare misses, false alarms, explanation quality, author interventions, time and available token counts. Separate correct routing from answer quality and live client behavior. A tie supports keeping the simpler route. For automated checks, vary one input at a time and verify that the check catches a deliberately broken case while accepting its valid counterpart.

Report what we learned, the replay evidence, what changed or is proposed, and any open decision. Keeping an existing practice is a valid outcome.
