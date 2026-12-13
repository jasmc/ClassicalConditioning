# Review library

The [Delay inventory publication pilot](<F:/Analysis + Paper/ClassicalConditioning Outputs/shared/studies/delay-inventory-publication-20261206-v1/study.html>) opens the offline study. Its editable Markdown and publication manifest are linked at the foot of the page. The [companion numerical export](<F:/Analysis + Paper/Digested Data/paper-behavioral-reanalysis/delay-inventory-export-20261206-v1/status-counts.csv>) reports recording counts by processing status for the pinned inventory.

Open [the SSD review library](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html>)
or its [Markdown index](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/REVIEW-LIBRARY.md>).
The **Current panels** links on the landing page open Figures 1–4. Each panel row
links the selected artwork and its matching legend, the accepted scientific
record for that scope, and any mapped active comparison. A full assembly link
means the panel is shown in that assembly. The table identifies proposed panels
with missing artwork and scopes awaiting scientific selection. Link directly to
a row with an anchor such as `figures/figure-02/INDEX.html#current-panel-g`.
Open **Browse saved versions and frozen artwork** for earlier versions, saved
families and their original identifiers. The legacy 59-fish Figure 4 family
expands on demand. Shared discussions and file accounting follow the figures.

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

With JOAQUIM connected, use the [project interpreter](../../project-maintenance/analysis-and-paper.md#set-up-either-computer)
to run `scripts/review_library.py check --external`.
After changing only the viewer layout or navigation, use
`scripts/review_library.py build --pages-only` to refresh it from the
authenticated version catalogue.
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

Portability verification checks the existing SSD package; it does not request a
navigation refresh or artwork regeneration.

Storage and revision ownership follow [the artifact policy](../../project-maintenance/review-artifacts.md).

<a id="figure-2-g"></a>
Figure 2 G: [guide and alternatives](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html#figure-2-g>).

<a id="figure-2-h"></a>
Figure 2 H: [sources and alternatives](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html#figure-2-h>).

<a id="figure-2-i"></a>
Figure 2 I: [sources and alternatives](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html#figure-2-i>).

<a id="figure-3"></a>
Open the [Delay learner-candidate comparison and all-fish viewer](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/studies/learning-performance/delay-comparison-20261207-v2/study.html>) for the early-Test and training-corroborated fractions.

Figure 3: [7 December Delay event-window draft](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.html>),
[5 December Delay draft](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/preview.html>)
and [retained explanations and discussions](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html#figure-3>).

<a id="figure-4"></a>
Figure 4: [discussion and approaches](</Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/START-HERE.html#figure-4>).
