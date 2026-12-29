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

## Saving a shared study

- **Find the owner first.** From either checkout, use the [paper topic guide](../paper/review.md) and search existing study titles and questions, including alternate names. Follow the [routing table](structure.md#routing-generated-outputs). A quick explanation can stay in chat. Record a distinct comparison in its [existing log](analysis-and-paper.md#markdown-comparison-log).
- **Reuse the subject.** Reread the editable source and check for other writers. Add only new points. Keep findings, interpretation, limits and open questions distinct, with precise source links. For thesis material, distinguish a new observation from a writing prompt using [one record per subject](analysis-and-paper.md#one-record-per-subject). Preserve manual notes. Skip unchanged material.
- **Create a topic only for a requested, lasting study spanning scopes with no existing home.** Use `Shared Studies/studies/<topic>/study.md` with a stable descriptive name. Keep required inputs, assets and revisions together. Create HTML only on request or when the reader requires it. Avoid per-chat and per-date copies. The [Workspace guide](<../../../Paper Figures/Workspace/README.md>) links to the topic index. Add page-cited writing questions only to [Manuscript notes](../../../Manuscript/docs/notes.md#discussion-sources). Keep loose reports out of that root.
- **Route other work separately.** Use a figure or panel’s own study folder for a local question. Use `Shared Studies/cross-figure-reviews/<version>/` for layouts spanning figures, Processed Data for numerical outputs and Maintenance Records for cleanup logs. Link to evidence in place. Keep approved decisions with their scope in the existing decision record.
- **Check the result.** Before writing, run the [location check](analysis-and-paper.md#locate-the-workspace) with `shared-study` or `cross-figure` as appropriate. Reopen the saved file, verify links and assets, register the reviewed source hash and reading route, and record the [receipt](../../.agents/skills/chat-artifact-review/SKILL.md). Add a topic link only when missing. Review old copies with the author before retiring them.

## Panel study and discussion folders

When the author wants to revisit material later, group it by topic in the existing
figure or panel's `studies/<topic>/` folder outside both repositories. Use the
shared panel scope for a joint topic. Save the requested reading formats together,
such as a PDF guide, discussion notes and links to saved evidence or plans. Add a
short `README.md` for a multi-file packet with a reading order and pointers to
the evidence and implementation status. A short PDF packet can use its requested
format. Substantial editable studies use the canonical source below; create HTML only when requested or required by the reader.

Use the plan index to track implementation. If the author explicitly moves a
numbered plan into a reading packet, keep one editable plan body and a short link
at the old plan path. Check incoming section links and rebase and verify relative
links in the moved plan. Carry the reading index in the handoff so the discussion
can resume from the same material.

The author consolidated the two Figure 3 learner plans into one editable discussion on 7 December 2026 and retired both plan paths. Use the [Figure 3 learning notes](../paper/figures/figure-03/learning-notes.md) for questions, decisions in progress and remaining learner work. The implementation index tracks the status of this workstream.

The [Figure 2G Delay timing packet](<file:///F:/Analysis%20%2B%20Paper/Paper%20Figures/Workspace/Figures/figure-02/panel-g/studies/delay-timing/README.md>)
is the first example. It groups the plain-language PDF with Plans 03 and 03.1 and
links back to the implementation index.

## Substantial study packages

For new work, use a scope-based workspace under:

```text
F:/Analysis + Paper/Paper Figures/Workspace/
  Figures/figure-02/panel-g/studies/
  Figures/figure-02/panel-h/studies/
  Figures/figure-02/panel-i/studies/
  Figures/figure-03/assembly/studies/
  Figures/figure-04/assembly/studies/
  Shared Studies/studies/<topic>/
  Shared Studies/cross-figure-reviews/<version>/
```

Within a topic, keep an editable explanatory source (normally `study.md`), an HTML reader only when requested or required, existing project-native evidence/provenance, required sources and
retained revisions. Add conversation files or exported notes only when needed.
Preserve existing reader contracts and relative assets when a reading artifact is required. Edit each canonical study manuscript in its owning workspace on F:.

Open [START-HERE](../../../START-HERE.html) to browse. For editing, follow the
[topic guide](../paper/review.md) to the source. The [Review Library](../paper/figures/review-library.md)
supplies version IDs, reading copies, previews and verification records to the
browser. Only the publisher updates its generated files and the secondary
Markdown index. Prefer links to maintained sources for current work. Preserve
exact snapshots and their paths where needed for a reader, notebook, rollback
or author hold. The catalogue cannot select artwork or approve a result.

The [project study skill](../../.agents/skills/analysis-review-guide/SKILL.md) owns teaching, comparison, notebook and revision behavior. This policy owns storage. Use a notebook when it serves the requested guide and preserve the notebook contract on revisions.

Open questions, recommendations and provisional choices stay in the external
study. After an explicit author decision, record the concise agreed choice,
scope, evidence identity and limitations in the existing repository decision
or selection workflow. Study notes do not approve science or trigger a freeze.

Existing bundles retain their paths until the reader, relative-link, source-hash
and notebook-origin dependencies are reconciled under the
[Figure 2 G/H/I audit](../paper/figures/figure-02/statistical-audit.md#reader-verification-follow-up) and [Figure 3 BLUP comparison](../paper/figures/figure-03/blup-comparison.md#reader-verification-follow-up). Preserve exact frozen
and hash-bound originals. Verify retained copies and recovery before removing a
redundant working source. When a required source is unavailable, record the gap
and continue independent work in the existing project structure.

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
