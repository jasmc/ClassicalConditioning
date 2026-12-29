# Figure 2: Population responses and inference

**Primary manuscript export · 29 December** · [Full figure](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/figure-02.svg>) · [Legend and cell counts](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/figure-02-legend.md>) · [Review and S12](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/main-proof-20261229-v01/main-figure-review.md#figure-2-and-s12>). This derivative adds the gap key to checked v13 artwork. Continue to authenticate the source below with the population reader.

**Working Figure 2 · 29 December** · [Main figure](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/Figure-2.svg>) · [Main legend](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/Figure-2-legend.md>) · [Alternative](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/Figure-2-alternative.svg>) · [Alternative legend](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/Figure-2-alternative-legend.md>) · [Matching Figure 1H and evidence](<../../../../../Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13/README.md>)

The Δ log vigor axis runs from −0.30 to +0.30 in main D–F, alternative D–E and alternative Figure 1H. Triangles count observations outside the display range. The numerical results are unchanged.

For Figure 2 analysis with fully reinforced fixed 3 s Trace, use [the analysis reader](../../../../scripts/paper/figure_02/population.py) and [candidate blocks and trajectories](<../../../../../Processed Data/paper-behavioral-reanalysis/figure-02-full-reinforcement-20261228-v01/manifest.json>). The revised [candidate catalogue](<../../../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261228-v01/manifest.json>) holds 254 acquisitions and 279 assay memberships. The [author’s scope decision](../../decisions.md#figure-2--fixed-3-s-trace-conditioning-28-december-2026) applies to both representations. The [retirement queue](<../../../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-28-figure-02-retirement/queue.json>) tracks pooled presentations awaiting dependency checks. Frozen display selections and version pickers serve historical review.

## Analysis inputs

Use `from scripts.paper.figure_02.population import inputs, table, alternative, artwork` from Analysis. Call `roster, trials, bins = inputs()` before panel selection. Use `table("trace3/fish-blocks.csv")` for the block table. Use `fish, tests = alternative()` to verify every contributing scope before adjusting or reading the companion tests. The [original producer](../../../../scripts/paper/figure_02/assembly/full_reinforcement.py) requires historical evidence for replay. The current reader works directly from the isolated corrected tables.

Use `require_roster` for a proposed complete roster and `require_memberships` for fish-level trial data before fitting, resampling, pooling or drawing. A missing key, altered condition or changed schedule requires review. Run `require_trials` on any directly supplied trial table to check measurements as well as identities at each assay and timing margin. The exclusion audit is provenance only.

For both layouts, load the matching SVG and legend from the same corrected study.

```python
from scripts.paper.figure_02.population import artwork

for layout in ("main", "alternative"):
    svg = artwork(layout)
    legend = artwork(layout, "legend.md").decode()
```

The corrected study is the active analysis source. The draft publisher checks the actual SVG and legend bytes. Each revised scientific release needs its own reviewed roster, numerical manifest, paired artwork digests and tests. A frozen display can be viewed for historical review. Its files fail the new assembly checks. If a paper build resolves the pooled freeze it stops until an approved working selection is available. The historical December 27 numerical source for the block row is recorded by Git revision and SHA-256 in the [verification record](<../../../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-28-figure-02-membership-guards/checks.json>).

## Historical packages

The 16 December Figure 2 presentation revision freezes linked groups A–C, D–F and G–I and the full assembly. It preserves the 7 December observational analysis and caption. The scoped state links the freeze manifests and the historical panel selections.

- [G methods and original artwork](<../../../../../Paper Figures/Workspace/Figures/figure-02/panel-g/studies/december-version-review/study.html>)
- [G–I artwork, legend and shared study](#figure-2-gi-presentation)
- [Review concerns](review.md)

- [Assembly instructions](assembly.md)
- The [assembly state](current-state.json) selects the frozen v02 SVG and matching legend. The December 7 presentation lock remains the evidence reference. [Earlier assembly legend](legend.md)
- [Selected working-draft methods and historical differences](current-methods.md)
- [Fish and source-experiment provenance audit](../../../../records/scientific-evidence/audits/behavioral-fish-source-audit-2026-11-14.md)

### Historical Delay previews

| Scope | Saved reader and matching evidence |
|---|---|
| D, historical 54-fish preview | [Legend](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-02/panel-d/versions/delay-54-c68ec860/legend.txt>) · [File identities](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-02/panel-d/versions/delay-54-c68ec860/storage-manifest.json>) |
| Later D statistics comparison | [Assembly review](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/assembly/versions/figure-02-delay-D-statistics-20261205-81029c7f57a8/figure.html>) · [Panel D Holm18 statistics](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/assembly/versions/figure-02-delay-D-statistics-20261205-81029c7f57a8/D-statistics-Holm18.csv>) |

The [source comparison](../../../../records/repository-history/2026-12-06-delay-preview-comparison.md) explains the cohort differences. The joint D/E version B freeze has its own scientific selection.

The [Trace comparison](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/assembly/versions/figure-02-trace-reanalysis-20261206-93e6432da2ba/figure.html>) binds B/E/H to the fixed-3s column and C/F/I to the fixed-10s column. Its two assay-specific source folders remain together in the saved comparison.

Scientific authority: [scoped selection index](../../../../records/frozen-analyses/selections.md). Shared definitions: [methods](../../methods/README.md).

## Figure 2 D/E

The [panels d e definition](panels-d-e/README.md#frozen-scientific-definition) owns the exact accepted outcome, inference and limitations.

## Figure 2 G

The [panel g definition](panel-g/README.md#frozen-scientific-definition) owns the exact accepted outcome, inference and limitations.

## Figure 2 G–I presentation

[Frozen artwork](<../../../../../Paper Figures/Workspace/Figures/figure-02/frozen/figure-02-panels-g-h-i-event-windows-20261216-v01/figure-02-panels-g-h-i-event-windows-20261216-v01.svg>) ·
[Matching legend](<../../../../../Paper Figures/Workspace/Figures/figure-02/frozen/figure-02-panels-g-h-i-event-windows-20261216-v01/figure-02-panels-g-h-i-event-windows-20261216-v01-legend.md>) ·
[Shared statistical study](statistical-audit.md)

For alternatives, open [G](panel-g/README.md), [H](panel-h/README.md) or
[I](panel-i/README.md). All three panels refer to the same statistical study.
See the [replay limits](../../../project-maintenance/script-lifecycle.md#figure-2-review-dependencies)
before using the old G guide builder or median-pooling publisher.

The [G–I state](panels-g-h-i/current-state.json) selects the 16 December
presentation and matching legend. The [assembly record](current-state.json)
still describes the 7 December observational analysis as provisional.
The [October standalone G selection](panel-g/README.md#frozen-scientific-definition)
retains its own response windows and limitations.

When comparing the [December methods](current-methods.md), distinguish the
Control minus Delay gap at a trial from the change in that gap since Pre.
The latter subtracts the mean gap across the pre-training trials. Neither
identifies when an individual learned. A supported interval of trials cannot
serve as a confidence interval for onset. Keep exploratory [model comparisons](panel-g/README.md#december-delay-versus-control-method-alternatives)
separate from the [statistical audit](statistical-audit.md) and its recorded scope.

## Historical pooled presentation

The [assembly state](current-state.json) identifies the retired 289-fish artwork,
matching legend and input lineage. The [December G–I methods](current-methods.md#december-figure-2-gi-event-window-draft)
describe its event-window correction. The 6 December fixed-window checkpoint
and earlier 298-fish comparison are retained. The scoped selection index tracks
scientific acceptance.

## Historical October robust-normalized draft

The 31 October working assembly applies the [standing robust normalization decision](../../decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps)
to A–C after equal-fish pooling, with shared dimensionless colour limits ±2.
D–I outcomes/statistics are unchanged. Earlier scoped freezes remain immutable;
the new A heatmap is an unfrozen scientific derivative, not a replacement freeze.

## Panel composition

The table describes the October draft. Its roster, panel assignments and
inference choices apply to that version. Use the [December assembly](current-state.json)
for the selected presentation.

| Panel | Purpose |
|---|---|
| A | Control versus Delay, direct 1 s log-frame medians centred within each fish/trial, pooled with equal fish weight, then robust baseline z-scored; managua_r at −2 to +2 |
| B | Control versus 3sTrace population heatmaps; expanded 179-fish draft |
| C | Control versus fixed 10sTrace population heatmaps; common 61-fish draft |
| D | Delay selected-block log-vigor differences; draft uses separate Holm18/min3, retained frozen B remains authoritative |
| E | 3sTrace selected-block log-vigor differences; expanded-cohort min3 draft, retained frozen B remains authoritative |
| F | 10sTrace selected-block log-vigor differences at trials 10–14, 65–69, 90–94; unfrozen |
| G | Delay NativeHistoricalLogMedian response-minus-baseline trajectory with phase-aware LMM (scoped freeze) |
| H | 3sTrace observed log-vigor differences and matched exploratory model families; unfrozen |
| I | 10sTrace observed log-vigor differences and matched exploratory model families; unfrozen |


In the October draft, D/E/F used separate Holm18 families and required at
least three trials. H/I used log differences. Avoid combining them with the
earlier ratios. See the [A definition and scoped state](panel-a/README.md).

## Review discussions and alternatives

The [review library](../review-library.md) links discussions and independent
comparisons. The [H](panel-h/README.md) and [I](panel-i/README.md) records,
the [C/F/I handoff](panels-c-f-i/README.md), and the range and pooling
alternatives document earlier choices. The [October reconciliation](../../../../records/figure-reviews/authority-reconciliation-20261025/README.md)
records the draft and caption reviewed then.
