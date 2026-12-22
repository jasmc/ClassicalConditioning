# Study and discussion artifacts

Author direction, 23 October 2026: Markdown used to study, discuss or compare
analyses belongs with the corresponding HTML in the managed review workspace. File format does not
decide repository ownership. `Plans/` is the default home for numbered implementation plans
and their progress index.

| Material | Canonical home |
|---|---|
| Explanatory study manuscript, model comparisons, questions, discussion checkpoints and provisional preferences | Managed review workspace, alongside its HTML |
| Published study HTML, source snapshots/assets, retained revisions and exported review notes | The same external topic workspace |
| Reading packets for later study, review or discussion | The relevant external `studies/<topic>/` folder |
| Numbered future implementation work and progress index | `Plans/` |
| Repository instructions, skills, storage rules and operational documentation | Their existing repository or personal-skill home |
| Approved scientific definitions, explicit decisions, scoped selection/state, frozen records and supported code/tests | Existing authoritative repository homes |
| Compact discovery, provenance and exact-recovery metadata | Existing repository catalogue and record formats |

Classify the content, not the extension or folder name. An essay comparing
unselected learner methods is study material even if currently filed under
`docs/paper/methods/`. A concise approved outcome definition remains repository
documentation. Split mixed documents without changing accepted definitions;
keep a short pointer to the full external discussion.

## Panel study and discussion folders

When the author wants to revisit material later, group it by topic in the existing
figure or panel's `studies/<topic>/` folder outside both repositories. Use the
shared panel scope for a joint topic. Save the requested reading formats together,
such as a PDF guide, discussion notes and links to saved evidence or plans. Add a
short `README.md` for a multi-file packet with a reading order and pointers to
the evidence and implementation status. A short PDF packet can use its requested
format. Substantial editable studies follow the Markdown and HTML workflow below.

Use the plan index to track implementation. If the author explicitly moves a
numbered plan into a reading packet, keep one editable plan body and a short link
at the old plan path. Check incoming section links and rebase and verify relative
links in the moved plan. Carry the reading index in the handoff so the discussion
can resume from the same material.

The author consolidated the two Figure 3 learner plans into one editable discussion on 7 December 2026 and retired both plan paths. Use the [Figure 3 learning notes](../paper/figures/figure-03/learning-notes.md) for questions, decisions in progress and remaining learner work. The implementation index tracks the status of this workstream.

The [Figure 2G Delay timing packet](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Recovery/Scientific%20Archive/figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g/studies/delay-timing/README.md>)
is the first example. It groups the plain-language PDF with Plans 03 and 03.1 and
links back to the implementation index.

## Substantial study packages

For new work, use a scope-based workspace under:

```text
F:/Analysis + Paper/Paper Figures/Workspace/
  figures/figure-02/panel-g/studies/
  figures/figure-02/panel-h/studies/
  figures/figure-02/panel-i/studies/
  figures/figure-03/assembly/studies/
  figures/figure-04/assembly/studies/
  shared/studies/
```

Within a topic, keep an editable explanatory source (normally `study.md`), its
`study.html`, existing project-native evidence/provenance, required sources and
retained revisions. Add conversation files or exported notes only when needed.
Keep the existing single-file HTML or relative-asset contract; a Markdown source
does not replace the standalone reading artifact. Canonical manuscript edits
belong on the SSD, not in two independent repository/SSD working copies.

The existing [review library](../paper/figures/review-library.md) remains the
entry point. Its compact catalogue locates exact sources and reading artifacts;
it does not choose an analysis or replace scoped presentation state. Its
generated `review-library/<identity>/reading/` files are dated convenience
snapshots, not canonical manuscripts to edit.

The [project study skill](../../.agents/skills/analysis-review-guide/SKILL.md) owns teaching, comparison, notebook and revision behavior. This policy owns storage. Use a notebook when it serves the requested guide and preserve the notebook contract on revisions.

Open questions, recommendations and provisional choices stay in the external
study. After an explicit author decision, record the concise agreed choice,
scope, evidence identity and limitations in the existing repository decision
or selection workflow. Study notes do not approve science or trigger a freeze.

Existing bundles retain their paths until the reader, relative-link, source-hash
and notebook-origin dependencies are reconciled under the
[Figure 2 G/H/I audit](../paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up). Preserve exact frozen
and hash-bound originals. Verify SSD copies and recovery before removing any
redundant working source; do not weaken preservation checks or substitute an
older artifact. If the SSD is unavailable, record pending work and continue
independent code or planning work without creating a new canonical study copy
in Git.

## Current source resolution

The [source registry](../paper/study-sources.json) records canonical source paths
and reviewed SHA-256 identities. Supported readers call
`classical_conditioning.external_artifacts.resolve_artifact`; they do not read
repository navigation pointers as manuscripts. Missing or changed external
sources fail without a historical/local fallback. Ordinary source revisions
require reviewing actual bytes and updating registry/catalogue identities;
never replace a recorded hash merely to silence a mismatch.

An explicit historical hash resolves the preserved exact original through
`verified-artifact-locations.json`. Transfer checkpoints remain immutable.
Protected historical discussions stay byte-identical as compatibility evidence,
not independent editable manuscripts. Their library reading copies remain
read-only. The [migration dispositions](../../records/repository-archive/study-sources-20261023/dispositions.json)
record the exceptions and source consumers.

The G guide builder also accepts `--manuscript PATH --manuscript-sha256 HASH`
for an explicitly authenticated source. Default manuscript resolution stays lazy
and uses the registry. Existing guide HTML was not rebuilt by this migration;
its embedded snapshots and notebook identities remain valid historical bindings.
Original relative Markdown links describe the source's repository context;
use the library's reading/source routes and original-reference metadata when
following those historical links. Source-only relocation does not rewrite prose.

## Requirements retained when shortening a migration plan

Keep the source manuscript, published HTML, required assets and prior revisions
linked by reviewed identities. Preserve guide/section/storage IDs, existing
browser origins and saved notes; read-only generated reading copies do not
become editable manuscripts. Before retiring a reading route, export notes from
the original context and verify compatible import in a fresh isolated context.
Unrecovered notes keep retirement open. Never inspect or clear the author's
actual notebook for a test. Record missing storage or incomplete rendered/print
checks explicitly, without selecting an older source or rerunning science.

Use existing resolver/catalogue/provenance formats, not another latest selector.
Keep source copies, exact historical aliases and source-consumer tests intact
through migration. Preserve manual edits and distinct dated discussion evidence;
resolve mixed content by role without discarding approved definitions. Explicit
author choices enter the decision/selection workflow; provisional study notes
remain distinct from approval. These ongoing requirements survive plan retirement.
