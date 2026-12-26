---
name: paper-figures
description: Show, review, edit, compare, verify or freeze scientific figures, individual panels and legends. Cover all six levels for comprehensive reviews. Create panels from saved inputs and check linked panels. Excludes unrelated analysis and repository cleanup.
---

# Paper figures

Apply [AGENTS.md](../../../AGENTS.md). Use the
[single figure guide](../../../docs/paper/figures/shared/iteration-workflow.md#task-routes)
for the requested operation. Display uses the selected view and legend. Style edits check affected relationships. For changed measurements follow [evidence checks](../../../docs/running-analysis/outputs-and-provenance.md#local-evidence-checks) before interpreting them.

1. Classify display, comprehensive review, comparison, saved-input preview, legend/presentation edit,
   consistency/layout, scientific work or explicit freeze. Changes to data, masks,
   timing, aggregation, normalization or learner definitions are scientific work.
2. For selected artwork, resolve [Current figures](../../../docs/paper/figures/README.md),
   scoped state, scientific selections, matching legend and source hashes. Check
   real external storage; filenames, caches and open tabs do not select work.
   Disposable saved-input previews need no paper-state bootstrap.
   For any drawing or revision, including study previews and supplements, start with
   [frozen style review](../../../docs/paper/figures/shared/iteration-workflow.md#frozen-style-review).
   Resolve the matching artwork and legend before rendering. Inspect the saved
   output alongside it at final size and record differences before delivery.
3. Follow the guide's route and use supported tools from the repository root with
   the [host-specific project interpreter](../../../docs/project-maintenance/storage.md#host-configuration-and-verification). Query `nature-main` roles from the unified contract for new
   styling; use the scoped mapping-aware tools for data-bearing coordinate edits.
4. Preserve manual work and complete SVG/resource bundles. Inspect the exact saved
   view before claiming an open. For publication capture starting hashes and use
   locks, fresh relevant evidence and state-last commit. Report incomplete coverage.

Display does not restyle, retention/export does not freeze, and a freeze request
is not permission for unrelated cleanup. Full freeze readiness, mappings, reviews
and panel/assembly/letter requirements are in the guide's explicit-freeze section.

## Comprehensive figure and panel reviews

For a general or comprehensive review, cover all six levels for every requested panel. A single panel includes its relevant shared axes, keys and linked panels. Keep display, narrow questions and isolated edits scoped to the affected properties. Review is read-only unless a change is requested. It never grants approval or triggers a freeze.

Identify the exact version, selection, legend and available sources. Inventory data marks, annotations, guides, scales and layout elements. Use [semantic identities and linked-panel checks](../../../docs/paper/figures/shared/iteration-workflow.md#semantic-registry-and-linked-panel-checks) and [rendering checks](../../../docs/paper/figures/shared/iteration-workflow.md#verification-before-accepting-a-candidate). Distinguish the following questions.

| Level | Check |
|---|---|
| Semantic | What does each component represent? Trace stable IDs, roles, labels and relationships to definitions and the legend. Do not infer identity from appearance. |
| Scientific | Does the evidence support the interpretation? Check the population, independent units, exclusions, estimates, comparator, transformations and uncertainty with [evidence review](../evidence-review/SKILL.md). Challenge plausible alternatives. |
| Plot | Do positions, scales, ticks, colors, intervals and gaps encode the intended values? Reconstruct mappings from saved values through transforms to the rendered marks. Check for misleading ranges or interpolation. |
| Graphical | Inspect the actual rendering at final size. Check readability, fonts, strokes, contrast, clipping, overlap and resources. Measure effective properties where possible. |
| Compositional | Check visual hierarchy, alignment, spacing, shared frames, ordering and consistency with linked components at panel and assembly scales. |
| Provenance | Trace the displayed version and legend to source data, producer, run record, hashes and selection status. Identify stale, missing or conflicting evidence. |

Lead with the most consequential findings. Give a compact panel-by-level summary with evidence and affected components. Mark each level verified, issue found, partial, unverified or inapplicable and explain gaps. Group repeated components only when coverage is identical. A screenshot alone cannot verify data mappings or provenance. Distinguish an artwork defect from missing evidence or a scientific decision.
