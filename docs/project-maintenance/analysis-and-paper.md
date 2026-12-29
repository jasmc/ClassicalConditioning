# Working in Analysis + Paper

Use **Analysis + Paper** in the Codex desktop app on either computer.
`ClassicalConditioning` owns analyses, scientific decisions and scoped figure
selections. That checkout may be named `Analysis` on another computer.
`Manuscript` owns manuscript text, bibliography and the LaTeX
build. Use `main` as the only branch in both repositories. Work and commit directly on `main`. Keep each repository’s commits separate. Create another branch only if the author explicitly requests it.

## Locate the workspace

At the start of a new or resumed task, including a handoff, establish the working directory and the destination separately. The Windows project home is `F:/Analysis + Paper`. A chat may start at the parent, inside either repository, in the old Documents folder, or alongside an upload. The launch folder and sandbox write boundary do not determine project ownership. Read the active Analysis instructions explicitly and the Manuscript instructions for writing. Do this even if skills, hooks or chat history are absent.

1. For code, tests, plans, records and producers, set the command working directory to the verified Analysis Git root. For writing and LaTeX builds, use the Manuscript Git root. Confirm with `git rev-parse --show-toplevel` and check for work in progress. Give each worker its explicit working directory, input version, output role and path, and the initiating chat ID for receipts.
2. On this PC, before a new or resumed production run or a change of destination, check the [physical routes](structure.md#routing-generated-outputs) with the read-only command below. Reuse the result for unchanged paths in the same task. Computed results go to Processed Data. Paper Figures/Workspace holds figure packages, their matching legends and studies. The publisher manages versions and state. Cross-figure work has its own route.
3. Review the intended targets against the owning producer and current records. Check the real saved path and reopen the output there before reporting it. A worker launched elsewhere must return its actual paths and manifest. For another host use the [host storage procedure](storage.md#host-configuration-and-verification) and verified checkout, without manufacturing Windows paths or another project tree.

From any PowerShell launch folder on the working PC, the first call lists the physical roots. The second illustrates a planned data and study pair. Substitute the actual project, scope and run.

```powershell
$analysis = 'F:/Analysis + Paper/Analysis'
$python = Join-Path $analysis '.venv/Scripts/python.exe'
$check = Join-Path $analysis 'scripts/maintenance/check_work_locations.py'
& $python -B $check
& $python -B $check --expect data 'F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/example-run' --expect shared-study 'F:/Analysis + Paper/Paper Figures/Workspace/Shared Studies/studies/example-run'
```

The check reads the enrolled volume, activation manifest, Git roots and destination families. It creates nothing and does not approve a method, overwrite, publication or cleanup. Use the printed role names with absolute paths. If a location is missing or redirected, stop only the affected write and resolve the storage gap. If the sandbox blocks the correct destination, request the specific access needed there. Do not use the former Documents checkout, an attachment, a temporary preview or a second local clone for durable work. Keep unverified staging files pending the ordinary disposition process.

## AI workflow

Check [author handoff](#author-handoff) before creating files on any route. For example, “show me both figures” calls for an inline comparison. Create or display HTML only on explicit request.

For a figure review that informs the manuscript, follow the [figure index](../paper/figures/README.md#analysis-and-comparison-records) to the applicable version review and [scope decisions](../paper/decisions.md). Check each affected panel against its own producer, then compare the matched legend, active TeX, numerical table and rendered proof. Distinguish shared inputs from draft-specific replacements. Recheck any changed dependency before carrying a finding forward. When a lasting review is requested, keep the six-level summary and its evidence links with the reviewed Workspace package and link it from the index.

```mermaid
flowchart TD
    A["Author's request"] --> P["Locate the active checkout and resolve output paths"]
    P --> B["Primary agent identifies the scope and reads the owning instructions"]
    B --> C{"What work is needed?"}
    C -->|Analysis or claim| D["Check methods, decisions, saved results and run evidence"]
    C -->|Figure or legend| E["Use paper-figures with the scoped selection and artwork"]
    C -->|Substantial study| F["Use analysis-review-guide with authenticated sources"]
    C -->|Manuscript| G["Follow Paper instructions and active TeX inputs"]
    C -->|Maintenance| H["Follow the rules map and inspect affected consumers"]
    D & E & F & G & H --> I["Primary agent verifies the result against the request"]
    B -. Independent investigations .-> S["Temporary specialists return evidence and gaps"]
    S -.-> I
    I -->|Routine work| J["Deliver result and verification"]
    I -->|Scientific milestone or consequential inference| K["Review statistical design and evidence; use an independent reviewer when available and authorized"]
    K --> L["Primary agent reconciles findings"]
    L -->|Scientific choice needed| M["Author decides"]
    L -->|Evidence resolves question| J
    M --> N["Record the decision for its exact scope"]
    N --> J
```

### Maintain the fish catalog

Run catalog work from `F:/Analysis + Paper/Analysis`. On this PC the catalog and its evidence tables live under `F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/`. Open the current dated bundle from the **Fish catalog and paper cohorts** row in the [Analysis README](../../README.md).

When work establishes a new fish, resolves an identity or protocol, changes a source path or exclusion, or updates a paper cohort, apply the supported change to the catalog in the same task. Record the fish key, source evidence and affected experiment, block or analysis. Keep the original experimental condition and each paper membership in their own fields. Use the corrected working stimulus log for timing, retain the original log reference, and leave unknown discard status blank. Record conflicting evidence in **Open concerns** until it can be resolved.

Keep this single catalog current for **every experiment**, including imaging and behavior-only work. Update it in the same task when acquisition settings, matching evidence, timing, plane visits or review status change. Use the experiment folder as the imaging group. Track the full fish key, aliases and source files, rig, reporter and age, protocol and recorded events, TIFF dimensions and pages, scan period, clock evidence, coverage, notebook references and outstanding questions where available. Separate candidate schedules from measured visits, numerical fits from adopted timing, and deferred cases from exclusions. Keep unmatched identities separate and retain alternate copies outside the main counts.

For an imaging refresh, start with the [imaging catalog publisher](../../scripts/reviews/imaging_catalogue.py) and the current manifest’s input versions and invocation. The current publisher extends the verified pre-imaging workbook. Refresh the underlying inventory and membership evidence first if those inputs changed. Regenerate the imaging tables against that base, carrying forward prior unresolved concerns and checking the differences against the latest published version. Avoid appending the same imaging sheets a second time. Reconcile all source locations, original condition totals, full keys and paper columns. Preserve the prior bundle, reopen the new workbook and verify its tables and hashes before updating links.

Update the owning inventory or roster evidence and publish the revised workbook and evidence tables together in a new dated bundle. Reconcile fish keys, condition counts and paper memberships across the saved files, then advance the README and [catalog audit](../../records/scientific-evidence/audits/behavioral-fish-source-audit-2026-11-14.md) links. Keep the raw-data drives read-only throughout.

## Start with the requested work

For a paper question, open the [topic guide](../paper/review.md) directly and follow the relevant source. Before saving shared work, [check for an existing topic](review-artifacts.md#saving-a-shared-study). These routes apply from either checkout, including sessions without hooks.

| Request | Start here |
|---|---|
| Explore or compare alternatives | Apply [scientific-analysis](../../.agents/skills/scientific-analysis/SKILL.md) automatically. Run reversible comparisons within the request independently. No approval round for routine investigation. Record substantive alternatives in the [Markdown comparison log](#markdown-comparison-log). |
| Execute an analysis | Follow [running analysis](../running-analysis/README.md) with the locked environment. Authenticate inputs, isolate versions and retain the producer record including failed fits. |
| Explain or check a claim | Apply [evidence-review](../../.agents/skills/evidence-review/SKILL.md) automatically. Check [Methods](../paper/methods/README.md), [decisions](../paper/decisions.md) and the specific producer. |
| Challenge a conclusion | Use [scientific critique](../running-analysis/candidates/scientific-review/SKILL.md) and independent review below. |
| Investigate prior work | Use [literature review](../running-analysis/candidates/literature-review/SKILL.md) to check the precise proposition and contrary evidence. |
| Resume work | Recover the question, alternatives tried, decisions, contrary evidence, unresolved discrepancies and uncommitted changes from the [handoff](#fresh-chat-handoff) and owning records. |
| Review a figure or panel | Apply the [six review levels](../../.agents/skills/paper-figures/SKILL.md#comprehensive-figure-and-panel-reviews) to comprehensive reviews. For a narrow question check the affected components and relationships. |
| Show or change a figure | Use [paper-figures](../../.agents/skills/paper-figures/SKILL.md) and the [figure task routes](../paper/figures/shared/iteration-workflow.md#task-routes). Resolve scientific approval from the exact scoped selection and current artwork from the scoped presentation state. |
| Save material to study, review or discuss later | Use the [panel's study and discussion folder](review-artifacts.md#panel-study-and-discussion-folders). Group related reading by topic, with a short index that links to the evidence and any active implementation plan. |
| Save a substantial study or analysis comparison | Use [analysis-review-guide](../../.agents/skills/analysis-review-guide/SKILL.md) and the [study policy](review-artifacts.md). A quick explanation can stay in chat. |
| Write or review manuscript text, notes or decisions | Read the Manuscript checkout’s `AGENTS.md`. Find the [record for the subject](#one-record-per-subject) and follow the [claim and editing procedure](#carry-a-result-into-the-manuscript). |
| Maintain the repository | Start with the [rules map](rules.md) and the [current folder roles](structure.md#routing-generated-outputs). For Archive and rollback reviews follow [maintenance retention](structure.md#maintenance-retention). Independent audits can run in parallel. Use one writer for shared route publication and the approved filesystem batch. Keep open implementation work in its owning plan and record progress in the implementation index. |

Use both active skills when an investigation includes claims. Reuse verified evidence within the task. For a scientific inference or external precedent, name the relevant review and briefly explain why it helps. Apply the review directly when in scope. Suggest an optional follow-up only if it would change a decision. The critique and literature guides remain linked procedures outside skill discovery. A cosmetic edit alone needs neither. Personal communication preferences belong in the local profile. Defer manuscript automation until the author decides the relevant figures.

## Before starting or extending an analysis

At the start of each analysis request, including in an existing chat, identify whether this is a first run, continuation, rerun, or new comparison. Find the owning plan, run, manifests, receipts, and current physical storage. Identify the source inputs, any existing processing versions and their consumers, and the latest applicable approved method. Say when no earlier run is found. Verify producer revisions, source identities, settings and output bindings before treating versions as compatible.

Before running a producer or writing a record, resolve the exact physical output location, run or snapshot, producer, and decision-record location through the [output routing table](structure.md#routing-generated-outputs). Use the existing owner and publication layout. If a necessary decision record has no owner, define its canonical path and scope before creating it. Keep data and evidence with their original producer and reference the verified files. Reuse compatible authenticated stages. When reprocessing is needed, use the supported current workflow and verified original inputs. Verify group assignments and analysis-unit identities before reusing data across comparisons.

When an artifact, result, or decision is brought forward for review, record the outcome in its owning record. If the action is authorized, carry it out and verify it. If the review remains open, record the exact scope, evidence, reason, and next check, action, or author decision, and revisit it when work in that scope resumes. Use the existing record and avoid duplicating evidence. For membership decisions, bind the roster and analysis generation and record each unit's status, reason, evidence, and decision authority.

Ask the author before dependent work if continuation, method, source identity, scope, or destination remains materially unclear after checking the project evidence. Continue independent checks meanwhile. Before deleting, present the exact physical files, their verified replacements or unique evidence, and affected readers. Obtain explicit author approval for that exact scope and verify the outcome afterward. A review, a historical label, or a request to rerun an analysis does not authorize removal.

## Choose the folder and name

Keep new historical material and generated outputs outside the repository. Use the [placement and relocation procedure](folder-roles.md#keep-the-repository-focused-on-current-work) for existing dependencies, including ignored files. Before adding a command, check the [script lifecycle](script-lifecycle.md#new-commands-and-safe-successors) and register any retained entry point, helper and source template in the command catalogue.

Before writing, find the most specific [folder role](folder-roles.md), check its reader and naming convention, then follow the [output routing table](structure.md#routing-generated-outputs). Keep one authoritative copy. When a role changes, update the map, the owning index and the affected checks together. Review new and ignored paths against the map at handoff. An unassigned path needs a decision before it becomes a destination.

## Maintain the reading guide

The seven Markdown files immediately under Analysis + Paper explain how to follow a result. Keep the [owning record](#one-record-per-subject) authoritative. When work changes what a reader would do or conclude, update the affected pages **in the same task**, even for work saved outside Git. Follow dependencies across chapters. A read-only request stays read-only. Report the exact outstanding edit instead.

Use the [chapter maintenance table](<../../../Analysis and Figures.md#chapter-maintenance>) to identify every affected page. Reconcile the [review queue](<../../../Analysis and Figures.md#review-queue>) and add or update one dated entry in [Analysis changes.md](<../../../Analysis changes.md>) for each substantive change. Keep detailed decisions, thresholds, named examples and specific readers in their owning records. Shared AI instructions should describe how to find and apply them across scopes.

**At handoff, before committing and before recommending chat archive.** Compare successful actions, the proposed diff and external receipts to the table. Check methods and decisions, the implementation, saved run identities, rosters, missing observations, units, panel and assembly versions, and matched legends where relevant. Follow the [evidence checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist). Correct stale numbers and links. Mark superseded alternatives as historical, distinguish exploratory work from adoption and move settled questions out of the active queue while preserving their decision links. Record progress in the owning plan. If nothing changes for readers, leave the guide alone.

**Monthly and before each major publication milestone.** On the first relevant project task each calendar month, and again before a release, freeze or submission, review all seven pages against their owners. Include chapters untouched by this task, check links and reconcile the review queue. In the dated change entry record scope, evidence, limitations and the next unresolved checks. Only after completing that review include a line `**Full guide review · YYYY-MM-DD**` with the actual date. The initial baseline records when monthly tracking began. Ordinary edits and automated checks do not reset it. If work is read-only or evidence is unavailable, report the gap and leave the review due.

**Check the saved pages.** From Analysis run `.venv/Scripts/python.exe -B -X utf8 .agents/skills/analysis-commit-review/scripts/preflight.py --guide-only`. Add `--milestone` for the pre-publication review, even in a month already checked. The same check appears in commit preflight and chat closeout. It checks files, local inline links, headings, line references and review dates. Check skipped links separately when allowed. Never probe a forbidden drive or alias. A successful link check cannot confirm scientific currency or task ownership.

Reopen edits from their physical home, [record the receipt](../../.agents/skills/chat-artifact-review/SKILL.md#record-as-work-happens) and report changed pages or why none needed changes. Give the owner and next step for any gaps. Correct material task-related omissions before declaring the handoff complete. Preserve unrelated work and keep root pages outside the Analysis Git index.

## Author handoff

Apply the [reading guide check](#maintain-the-reading-guide) to the work being handed off.

Start with the answer or change and its scope. For a saved output, give the version and a direct link to the file the author should open first. Pair artwork with its matching legend. Report what was verified, the strongest limitation and any decision the author still needs to make. Keep proposed work, verified execution, interpretation and approval distinct. Put detailed inventories and logs behind links. Omit empty sections and routine command transcripts.

Use the [output routing table](structure.md#routing-generated-outputs) and [file naming rules](structure.md#output-filenames-and-versions). A question or quick check normally needs only a concise answer and an evidence pointer. Use the existing note for a comparison. Publish files when the author requests them or the owning procedure requires them. Avoid extra report copies and parallel formats without a reader.

Show figures inline and link directly to the artwork and legend. Use existing Markdown for notes and CSV for tables. Create or display HTML only when Joaquim explicitly requests it.

After verifying a new figure or panel revision, include one cleanup recommendation from the [previous draft review](../../.agents/skills/chat-artifact-review/SKILL.md#review-earlier-drafts). If an earlier draft must stay, name the dependency. If the author already decided, report the outcome.

## Markdown comparison log

When asked for alternatives, first group by scientific question, outcome, comparator, cohort and mask, estimator and uncertainty or test. Lead with the selected method and one representative per distinct analysis, with a matching legend and evidence. Nest cosmetic changes, axis limits, palettes and exports under their method. Distinguish a changed analysis window from a cropped display. Use the fitted model's actual name and keep historical, exploratory and accepted results distinct.

When work produces a distinct analysis idea or a meaningful comparison the author may revisit, add a short entry to the owning Markdown before closing the task. This applies to a concrete proposal discussed in chat as well as an approach tested or run. A different question, outcome, window, cohort rule, estimator or interpretation can merit an entry. Routine edits, unchanged reruns, layout changes, exports and file moves stay in their existing records.

Use the [figure index](../paper/figures/README.md#analysis-and-comparison-records) to locate the comparison log for the requested scope. If it has no log, add a section to the existing methods note, plan or study notes at the first qualifying comparison. Use one entry per distinct comparison and link multiple outputs there when they answer the same question.

Use a date and short title, plus the saved version ID if one exists. Record the question and comparator, what changed and why, the finding or open question, and the main limitation. Link the matching method, legend, run record or other saved evidence. Mark ideas as **proposed**, analyses with verified execution as **run**, and missing or unsupported evidence as **unverified**. When the same idea advances, add its dated evidence to the same entry. Preserve earlier findings and disagreements. Author decisions and exact release legends retain their existing homes.

### Comparison entry

Use the following fields in the existing section or table. Keep the existing layout. Update the same entry when the evidence advances.

| Field | What to record |
|---|---|
| Date, short title and stable ID | Identify the comparison and group equivalent renders under it. |
| Question and comparator | Name the reference version and the question the difference addresses. |
| Method change | State what changed and why. Include relevant input generation, population, exclusions, outcome, units, window, estimator and uncertainty method. |
| Evidence status | Mark **proposed**, **run** or **unverified**. Link the method, inputs, execution record and results as available. Mark missing evidence explicitly. |
| Finding and limitation | Give the supported finding or open question, applicable denominators and missing observations, and the strongest limitation. |
| Author decision | Link the scoped decision or mark pending. Record any freeze separately from execution and interpretation. |
| Retained material | Link the legend, required artwork and reproducibility evidence. After cleanup, link the disposition record. Keep the entry readable without disposable previews. |

## Delegation and verification

- Use descriptive roles for bounded investigations and self-contained implementation with tests. For scientific review, choose a reviewer who can reconstruct the inference and challenge its assumptions.
- Assign one writer to each shared change. Others can investigate in parallel. The writer integrates their findings and publishes once the inputs and publishing code are stable.
- Verify through the reader's normal entry point. Follow a figure link and check the selected panel and legend, or open a backup with the intended recovery tool and verify the restored bytes.

When a recurring problem, a missed safeguard or a repeatable success warrants a retrospective, finish the immediate task and suggest `$self-improvement` once. Name the concrete evidence and what a replay could prevent or preserve. Skip isolated preferences, routine successes and repeated reminders without new evidence. If the author already requested a retrospective, perform it directly for the named scope.

A suggestion does not start a separate review or authorize persistent changes. Keep the required replay below. Implement changes only when requested.

When the author repeats a correction or a check misses a real problem, replay the failure and a known-good case. When authorized, change the owning instructions only if they miss the failure or reject the good case, then rerun both. For a broader rule, define success from the evidence and test an independent example that was not used to design the change. Report what we learned, what changed and what remains open.

The four former reviewer prompts live in Manuscript Git history at
`8ceb4d2:Helpers/Agent_Prompts/`. They assumed earlier panel roles. Use the
[review evidence](../../records/scientific-evidence/audits/2026-12-13-workflow.md#manuscript-ai-review-checks)
when considering changes to this procedure. Keep automatic drafting disabled.
Personal preferences live in the local Codex profile. The notebook file at
the former personal skill path preserves historical study bindings.

## Independent review at scientific milestones

One primary agent handles routine work. Independent statistical review is most valuable before adopting a new or materially changed estimand, cohort, learner definition, inferential method or scientific freeze, and when a consequential claim rests on uncertain assumptions or conflicting evidence. A routine display or transcription check does not by itself reopen an accepted scoped decision. Use a fresh reviewer when available and authorized; otherwise the primary agent performs and reports the review, including the lack of independent review. Independence improves scrutiny; it is not scientific approval.

Give the reviewer the proposal, exact scope, source references and a question that could overturn the conclusion. Withhold the drafting conversation. Ask them to reconstruct the contrast from saved inputs and execution records. For a treatment effect, for example, they should identify the unit assigned to treatment, trace repeated trials and bouts to their fish, and check which level supplies the uncertainty estimate. They should also check eligibility, missingness, model diagnostics, multiple comparisons and sensitivity where those choices affect the claim. The [statistics design](../../Plans/06_ANALYSIS_AND_STATISTICS.md) owns open design questions. The [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) owns saved-claim tracing.

The reviewer returns source locations, findings, limitations and any unresolved choices. The primary agent reconciles disagreements against the evidence and reports whether the proposed interpretation is supported, contradicted or insufficiently supported. The author decides scientific choices and approvals; record any decision in its owning record for its exact scope. Review does not change a standing decision, select a new analysis or authorize a freeze.

Before adding a skill, test repeated cases against a single-agent baseline, including wrong-panel and clean controls. Record false alarms, missed errors, time and available token counts across agents.

## Set up either computer

1. On the working PC open the local **Analysis + Paper** project rooted at
   `F:/Analysis + Paper`. Use its existing Analysis and Manuscript checkouts.
   On another computer locate the two verified checkouts and use Analysis as
   primary. In each checkout, run `git status --short --branch`, `git remote -v`
   and `git rev-parse HEAD`. Compare the branch, remote and commit on both
   computers. Transfer any needed uncommitted changes separately and verify
   them before resuming work on the other computer.
   Follow [Locate the workspace](#locate-the-workspace) even when opening a subfolder.
2. Choose local Codex memory per machine for personal preferences and orientation.
   Verify current scientific choices, artwork and execution against project records.
   A fresh chat can recover the work from those records.
3. For analysis, use the [locked Python setup](storage.md#host-configuration-and-verification).
   For LaTeX, follow the Manuscript checkout’s `AGENTS.md` for the active
   inputs, build destination and release checks.
4. On the working PC, open the [figure and analysis workspace](<F:/Analysis + Paper/START-HERE.html>). Use the [storage procedure](storage.md#host-configuration-and-verification) to verify each required input against its retained copy. Report unavailable historical material at its recorded path.

## Fresh-chat handoff

Choose the [output owner](structure.md#routing-generated-outputs) before creating a folder. The advisory [receipt checker](../../scripts/reviews/publication_hook.py) reconciles only supported publications for the initiating session. Codex requires review and trust of the installed project hook in its own client. Follow the [receipt procedure](../../.agents/skills/chat-artifact-review/SKILL.md) even when hooks are unavailable.

When a trusted client next publishes through an eligible pilot, compare its startup and ordinary display events with [direct callback checks](../../tests/test_folder_publication.py). Verify that the exact manifest has one receipt in the initiating chat, including after a retry. Record unavailable client evidence as unknown. Do not publish solely for this check.

When the author asks to start fresh or prepare a handoff after a long discussion, give them a short, paste-ready brief: the goal, decisions and their sources, verified work, open questions and the next action. Include any uncommitted work the next chat needs to preserve. Carry forward triggered review findings and link any relevant [Markdown comparison entries](#markdown-comparison-log). When revising a handoff, recheck destinations for the next run against the current host storage record and [output routing table](structure.md#routing-generated-outputs). Date earlier paths and verification results and identify the revision they cover. Before describing a processed output as current, match its inputs and producer to the [applicable scientific decision](../paper/decisions.md). If that evidence is missing, carry the lineage check forward as open work.

## Resume on the other computer

For unfinished work, review the intended changes in each affected repository.
When a push is authorized, push `main` to `origin/main`. Record the pushed
commit for each affected repo, the next concrete action, and any required
JOAQUIM artifact or unresolved decision in the owning plan or review record.
Where a manuscript change depends on an Analysis change, record the supporting
Analysis commit or exact scientific selection. On the receiving computer, check
for local edits and divergence before updating `main`. Resume from that record.

To continue the same chat, use [Codex remote control](https://learn.chatgpt.com/docs/remote-connections#pick-up-work-from-another-device)
when available and the original computer is online. The original host supplies
the files and tools. A fresh local chat can use the Git handoff when the original
host is unavailable.

Keep the old ChatGPT project as a reference. If its instructions, sources or
active discussions contain material the paper still needs, carry forward only
what is missing. Route it by [subject](#one-record-per-subject) and keep substantial discussion checkpoints with their artifacts in the verified project home. Flag unresolved proposals for author judgment.

## One record per subject

Start from the question, whichever checkout the chat opened in. Read the relevant existing record before writing. A review or an idea can stay in chat. When a lasting update is in scope, update its owner once and link from the other repository only where the decision affects its work.

| Subject | Where to read and maintain it |
|---|---|
| Scientific definitions, evidence and decisions | Start at the [Analysis paper index](../paper/README.md). Check [Methods](../paper/methods/README.md), [scoped decisions](../paper/decisions.md) and the [selected figure or panel](../paper/figures/README.md). Only record an approved decision for the scope the author chose. |
| Open scientific question or analysis idea | Use the existing [figure record](../paper/figures/README.md), [cross-figure review](../paper/review.md) or [owning plan](../../Plans/README.md). Follow the [comparison log](#markdown-comparison-log) for substantive alternatives. |
| Wording, narrative, references or editorial decisions | Follow the active inputs in [main.tex](../../../Manuscript/main.tex) and the [approved document list](../../../Manuscript/AGENTS.md#approved-documents). Keep proposed wording distinct from an author decision. The outline can explain intent but cannot establish a scientific result. |
| Thesis and Discussion | Keep the [thesis source study](<../../../Paper Figures/Workspace/Shared Studies/studies/thesis-discussion/study.md>) for thesis context, observations and PDF provenance. Use [Manuscript discussion notes](../../../Manuscript/docs/notes.md#discussion-sources) for page-cited writing prompts. Maintain one prompt per idea, linked from either narrative. Do not copy the whole list between folders. |
| Panel reviews and evidence | Follow the [figure guide](../paper/figures/README.md) to scoped state, the matching legend and the review in the owning Workspace package. The [historical review index](../../records/figure-reviews/README.md) preserves earlier bindings. Link numerical runs in Processed Data. Maintain shared display rules in the [figure contract](../../configs/paper-figures/figure-elements.json) and [workflow](../paper/figures/shared/iteration-workflow.md#panel-evidence-for-new-freezes). |
| Finding work and reporting progress | [START-HERE](../../../START-HERE.html) opens the browser. [Analysis and Figures](<../../../Analysis and Figures.md>) explains the work. [Analysis changes](<../../../Analysis changes.md>) points to changes. Keep detailed work in the owning [plan](../../Plans/README.md). Follow [study placement](review-artifacts.md#saving-a-shared-study) for new material. |
| Earlier notes and suggestions | Follow relevant source links in [Plans](../../Plans/README.md) and [Manuscript notes](../../../Manuscript/docs/notes.md#earlier-material). Leave HDD originals read-only. Cite a path and heading or passage when a note matters. Flag conflicts or unavailable sources. Historical suggestions carry no approval. |

For a mixed note, split the scientific choice from its editorial consequence. Keep one author decision per scope. Link any related passage to its source. If a Results paragraph raises a new statistical question, take the question to the relevant Analysis record. Once resolved, reference the exact selection or Analysis revision when updating the manuscript. Conversely, an author’s preferred wording agreed during analysis belongs in the manuscript’s editorial record. Keep the measure’s definition in Methods.

Existing paths and manual drafts remain valid inputs for review. New conventions do not authorize a migration, cleanup or change to a selection. If the sibling checkout is unavailable, state what could not be checked and continue independent work without creating substitute records.

## Carry a result into the manuscript

When reviewing a Results paragraph, start with the active TeX input and identify the claim and panel. In Analysis, follow the [figure index](../paper/figures/README.md) to the selection for that exact scope. Check the comparator, units, cohort and estimate against the [Methods](../paper/methods/README.md) and saved result. Carry the matching legend and approval status with any artwork. Distinguish an exploratory estimate from a selected result in the prose.

For a review, return the TeX location, evidence and finding in chat. If the panel is stale or evidence is missing, identify the exact mismatch and leave the disputed claim unresolved. Do not silently substitute the newest draft. For a wording-only request, preserve the claim, caveats, units and citations. Flag any change of meaning for evidence review.

For requested drafting, use one writer. Identify the section’s purpose, verify the relevant evidence and cited passages, edit just the requested text, then check the diff and affected references. Follow [independent review](#independent-review-at-scientific-milestones) for consequential claims. A writing request alone does not select a new analysis, freeze a figure or publish to Overleaf.

## What we adopted from Claude Science

When generating a deliverable in a project chat, record its producer or publication manifest with the [chat artifact review skill](../../.agents/skills/chat-artifact-review/SKILL.md). The guarded figure publisher automatically records the committed scoped manifest under its publication lock when a chat ID is present. If receipt storage is unavailable it reports the gap after the figure commit. Record other deliverables through the skill. The receipt binds the chat, output digest, recorded operation, host, Analysis revision and receipt interpreter. The producer's execution record owns analysis code, input digests, environment, parameters and model execution. Link it when recording the artifact.

Before delivering a new or changed scientific claim, trace the stated value, panel, units, cohort and run to the saved result using the output-review checklist. Identify unresolved discrepancies in the handoff. For consequential inferences, use the independent scientific review procedure above. This applies when the author asks for scientific work, even if they do not separately request an audit. For a presentation-only change, verify the displayed source, matched legend and exact scope. The model for these steps is Claude Science's automatic artifact provenance and evidence review. [Anthropic product overview](https://claude.com/resources/guides/claude-science-product-guide/claude-science-product-overview)

| Capability | Local implementation and limits |
|---|---|
| Check a reported claim against what ran | Use the [output-review checklist](../running-analysis/outputs-and-provenance.md#output-review-checklist) and trace the claim to its source. Verify the computation independently when feasible. Startup reminders are optional. |
| Obtain independent scientific review | Codex can open a fresh review with the question and project location. Consult the [review records](../../records/figure-reviews/README.md) for prior checks. The primary agent selects consequential questions for review, integrates discrepancies and leaves author decisions pending. |
| Trace a versioned artifact | Scoped selections, matched artwork and legends, manifests, hashes and the figure browser support exact-version lookup. Report producer, inputs, execution and environment to the extent recorded. Historical coverage varies. [Project provenance](../running-analysis/outputs-and-provenance.md) · [Claude Science artifacts](https://claude.com/docs/claude-science/artifacts) |
| Check a literature citation | For a named citation, match the bibliography entry to the DOI or PMID, inspect the primary paper and identify the passage or result supporting the wording. Flag inaccessible evidence or a mismatch. Apply this during research whenever a recommendation relies on literature. A dedicated literature connector remains an optional trial on a real question. [Claude Science connectors](https://claude.com/docs/claude-science/connectors-and-skills) |

For example, the active Paper Results section cites `aizenbergCerebellarDependentLearningLarval2011` for prior larval zebrafish conditioning. The entry in `main.bib` resolves to DOI `10.1523/JNEUROSCI.6565-10.2011`. The paper reports enhanced responses to a visual cue after pairing with a tactile stimulus. This supports the prior-learning statement. Validation of the present optovin assay requires its own evidence. [Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6622926/)

Remote compute, persistent external kernels and molecular-database integrations have no demonstrated requirement in this workflow. Revisit them when a specific analysis needs them.
