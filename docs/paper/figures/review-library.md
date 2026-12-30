# Review library

## Start with the figure

[Figure 1](figure-01/README.md) · [Figure 2](figure-02/README.md) ·
[Figure 3 drafts and studies](figure-03/README.md) · [Figure 4 drafts](figure-04/README.md)

Use the guide and its scoped state for the current choice. The
[Figure 2 G–I group](figure-02/README.md#figure-2-gi-presentation) has a separate
selection from [standalone G](figure-02/panel-g/exploratory/current-state.json).
Keep all G/H/I and Figure 3 versions available. A saved viewer selection
alone cannot establish which draft is current.

## Find saved versions and studies

Open [Figure viewers](<../../../../START-HERE.html#workspace-catalogue>) and
choose a figure to go directly to its panels. Search by figure, study, topic
or method to find saved material. Clear the query to hide the results.
The [Markdown index](<../../../../Paper Figures/Workspace/REVIEW-LIBRARY.md>)
also lists study sources. Each panel row in a figure viewer
links the selected artwork and its matching legend, the accepted scientific
record for that scope, and any mapped active comparison. A full assembly link
means the panel is shown in that assembly. The table identifies proposed panels
with missing artwork and scopes awaiting scientific selection. Link directly to
a row with an anchor such as `Figures/figure-02/INDEX.html#current-panel-g`.
Open **Browse saved versions and frozen artwork** for earlier versions, saved
families and their original identifiers. The legacy 59-fish Figure 4 family
expands on demand. Use the [version inventory](<../../../../Paper Figures/Workspace/Review Library/versions.json>)
for source and coverage records. The [plain-text legends](<../../../../Paper Figures/Workspace/Figures/Draft Review/>)
are retained separately. The inventory includes historical material.

Use **Frozen panels** for an accepted panel, and the working families for
the selected drafts. Use the retained-version filter to revisit saved alternatives.
The browser preserves the original label, source and version ID behind the
readable name. The complete view also includes supporting illustrations and
reference artwork. A missing legend association is shown explicitly.

The [catalogue](review-library.json) binds reading identities. The
[study-source registry](../study-sources.json) identifies canonical editable Markdown.
Generated reading snapshots and working-artwork previews are read-only; use
the canonical-source link to edit. Preview hashes keep pixels paired with the
legend observed at publication, even when active working artwork later advances.
Historical originals and notebook identities remain protected. Browsing does not
select science or artwork. The version inventory records hashes, source bindings,
reading derivatives, documented gaps and unresolved coverage.

## Figure 2 panel alternatives

[G–I artwork, legend and shared study](figure-02/README.md#figure-2-gi-presentation) · [Group state](figure-02/panels-g-h-i/current-state.json)

<a id="figure-2-g"></a>
[G guide and alternatives](figure-02/panel-g/README.md) · [Viewer](<../../../../START-HERE.html#workspace-guide-figure-2-g>)

<a id="figure-2-h"></a>
[H sources and alternatives](figure-02/panel-h/README.md) · [Viewer](<../../../../START-HERE.html#workspace-guide-figure-2-h>)

<a id="figure-2-i"></a>
[I sources and alternatives](figure-02/panel-i/README.md) · [Viewer](<../../../../START-HERE.html#workspace-guide-figure-2-i>)

## Other figure studies

<a id="figure-3"></a>
[Individual learning methods](<../../../../Paper Figures/Workspace/Shared Studies/studies/individual-learning-review.md>) · [Figure 3 guide and active drafts](figure-03/README.md)

Open the [Delay learner-candidate comparison and all-fish viewer](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance/delay-comparison-20261207-v2/study.html>) for the early-Test and training-corroborated fractions.

Figure 3: [7 December Delay event-window draft](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.html>),
[5 December Delay draft](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-03/assembly/versions/figure3-delay-expression-20261205/preview.html>)
and [retained explanations and discussions](<../../../../START-HERE.html#workspace-guide-figure-3>).

<a id="figure-4"></a>
Figure 4: [discussion and approaches](<../../../../START-HERE.html#workspace-guide-figure-4>).

## Check the catalogue without publishing

From Analysis, use the [project interpreter](../../project-maintenance/analysis-and-paper.md#set-up-either-computer).

| Question | Read-only command |
|---|---|
| Can readers reach the studies, indexes and viewer files? | `python -B scripts/review_library.py audit-navigation --summary` |
| Which version sources and ledger entries still verify? | `python -B scripts/review_library.py audit-sources --summary` |

Omit `--summary` for every diagnostic. Both formats return a failing exit
status when issues remain. Navigation counts each section separately.
A missing study can appear in both the catalogue and the Markdown index.
The source check compares exact path and SHA-256 pairs from the published package.

| Group | Where the source is registered |
|---|---|
| `version_only` | Saved artwork, legend, state or additional source binding |
| `both` | A saved version and the protection ledger |
| `ledger_only` | The protection ledger alone. Check other readers and alternate paths before considering retirement. |

Reconciled identities are handled separately from live checks. Failed recoveries
still count as issues. A group describes registration, without deciding whether
a file is current or safe to remove. For the wider review, run
`scripts/review_library.py check --external` against the current project layout.
Record unresolved historical sources as unavailable.

The [30 December evidence check](<../../../../Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-30-historical-gap-check/overview.md>) lists the remaining historical gaps. A previously missing file can be verified against a later registered copy using the original path and SHA-256. A changed or missing registered copy fails verification. This does not select old artwork for current analysis.

## Publication procedure

After changing only the viewer layout or navigation, use
`scripts/review_library.py build --pages-only` to refresh it from the
authenticated version catalogue. This preserves the compact topic index and
checks the landing guide and its legend bindings. Use the ordered build for
changes to the studies listed in search. The older PC landing generator
cannot replace a homepage managed by this publisher.
`build` discovers retained artwork and embedded HTML/archive views, authenticates
scoped state, and publishes the figure pages, inventory and reading snapshot under
publication guards. It preserves existing source guides and artwork. Generated
navigation is authenticated through publication records rather than treated as
its own input. Unexpected source changes, manual navigation edits and corrupt
generated payloads stop publication.
After a task retains or publishes versions, refresh this generated library once so each
remains reachable from `START-HERE.html` through the appropriate figure page.
The builder writes links and HTML directly; models need not reproduce them.
Redirect verbose build/check output to a file and inspect only counts, failures
and affected entries. Avoid dumping complete generated pages or catalogues into
model context or replies.
`build --changed <new-bundle-directory> --scope figure-02` registers explicitly
retained new bundles without scanning unrelated trees. Repeat arguments for
multiple bundles/scopes. Existing registered sources cannot be rebound silently;
exact historical recovery is required before accepting changed sources. Incremental coverage retains the
last full snapshot identity and does not claim a new global audit.

When a registered path advances, review the prior and current hashes and locate
the exact historical bytes. Use `scripts/review_library.py reconcile --request <request.json>`
for a reviewed set of transitions. The request names the starting publication hash,
classification file and hash, additional classified rows, prior model, current
sources and extra views. The browser keeps existing version IDs. Where the
original container is unavailable, the saved artwork and caption remain available
and the viewer labels the missing original. The external check reports those
historical gaps separately.

Portability verification checks the existing retained package; it does not request a
navigation refresh or artwork regeneration.

Storage and revision ownership follow [the artifact policy](../../project-maintenance/review-artifacts.md).
