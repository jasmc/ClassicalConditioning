# Behavior and Imaging Integration Plan
[Start here · acquisition and synchronization with existing behavior](#18-acquisition-and-synchronization-review)

[Current aim, status and next comparison](#current-migration-status-and-next-comparison) · [Visit 1 B](#candidate-b-through-the-anatomical-stack)

**Author instruction for every migration step, 29 December 2026.** Create a fresh independent reviewer agent for each step, including exploratory steps, implementation changes and reruns. Give the reviewer the legacy source and variants, current code and diff, raw examples, prior results and the exact proposed output. Ask them to trace the same example through both paths and report questions, doubts, inconsistencies, regressions and possible mistakes in recent work. Check identities, units, indexing, omissions and assumptions. Distinguish intentional differences from defects and unimplemented behavior. Record the evidence, response to each substantive finding and remaining author question in this plan or the linked owning record before relying on the step. Recheck corrections. Carry open issues forward and ask Joaquim one question at a time. If review is unavailable, mark the step unreviewed.

**Change class:** Behavior-preserving integration first; scientific changes only
after separate approval  
**[Primary scientific aim](../../docs/paper/decisions.md#imaging-during-conditioning)** — Compare neural activity across brain regions and relate it to behavioral responses during conditioning. Tracking individual neurons across visits is optional.

**Integration goal** — Use the existing behavior pipeline for recordings with and without two-photon imaging.

**Implementation dependencies:** I00 may inventory sources independently; I01+
depend on historical migration Steps 02-05, approved behavior recipes, and
canonical behavior identities  
**Does not block:** Completion of the behavior-only migration and its final analysis release

## 1. Authority and relationship to the main migration

This plan defines an active, parallel implementation track for experiments that
contain both behavior and imaging. It extends the rules in
[governance](../../docs/project-maintenance/governance.md), the
[proposed architecture](../../records/scientific-evidence/designs/proposed-multimodal-architecture.md),
and the [current pipeline guide](../../docs/running-analysis/pipeline.md).
Earlier migration plans remain in Git history.

The behavior-only pipeline remains authoritative for behavior. Imaging
availability must never select a different behavior formula, preprocessing
path, movement detector, outcome definition, cohort rule, or learner method.

The source imaging implementation is in the sibling `analysis_learning`
repository. It is evidence for the intended workflow, not a specification to
copy literally. Its risks and migration disposition are recorded in
[the imaging pipeline critique](../../records/scientific-evidence/audits/03_IMAGING_PIPELINE_CRITIQUE.md).

The implementation step index tracks this workstream separately from the
behavior-only paper path.

## 2. Non-negotiable scientific and engineering invariants

### 2.1 Behavior-modality independence

For the same raw behavior sources and the same behavior recipe:

```text
behavior_artifacts(with_imaging = false)
    == behavior_artifacts(with_imaging = true)
```

Equality means the same schema version, logical scientific content, missingness,
units, identities, and canonical logical-content hash. Byte equality is required
only where the existing artifact contract promises deterministic bytes.

The imaging branch may read canonical behavior clocks, stimulus events, trial
identities, and approved behavior outcomes. It may not:

- preprocess tail data independently;
- recalculate vigor with imaging-specific helpers;
- reconstruct a separate trial map;
- alter exclusions in behavior-only analyses;
- convert behavior missingness to zero;
- infer protocol semantics from a fish name or directory name;
- write back into canonical behavior artifacts.

### 2.2 Optional modality

Behavior is required for the analyses covered by this repository. Imaging is an
optional recording capability. A missing imaging modality is a valid recording
state, not an error, when the resolved acquisition specification declares a
behavior-only recording.

The following values are distinct:

```text
imaging not acquired
imaging expected but source missing
imaging acquired but intake invalid
imaging intake valid but synchronization invalid
imaging valid but excluded by imaging QC
imaging valid and analyzed
```

They must not collapse into a single null, false, or zero value.

### 2.3 Additive integration

Imaging is added through new artifact types, schemas, stages, recipe IDs, and
QC fields. Existing frozen behavior recipes are not widened or silently
redefined.

### 2.4 Explicit scientific alternatives

The following are separate methods, not interchangeable software versions:

- legacy-equivalent versus corrected behavior;
- pixel response maps versus ROI response tables;
- Suite2p-detected cells versus correlation-grown ROIs;
- within-trial registration versus between-trial/plane alignment;
- behavior-primary versus imaging-eligible cohorts.

Every alternative requires an explicit method ID and scientific status.

### 2.5 Local, immutable, reproducible execution

All source reading, motion correction, feature extraction, statistics, figure
rendering, and artifact storage run locally. Raw sources remain immutable.
New stages use the common transaction, schema, lineage, and no-silent-overwrite
contracts from the main migration.

## 3. Intended outcomes

When complete, the integration track must provide:

1. the same canonical behavior outputs for all experiments;
2. explicit detection and validation of optional imaging sources;
3. an auditable behavior-to-imaging frame synchronization map;
4. versioned motion-corrected image artifacts and frame-quality masks;
5. regional responses with documented anatomical assignment and coverage from an approved pixel or ROI route;
6. a canonical trial-level multimodal table;
7. distinct behavior-primary, imaging-eligible, and sensitivity cohorts;
8. behavior-only, imaging-only, and cross-modal statistical routes;
9. figures generated from frozen panel-data artifacts;
10. an immutable multimodal release that can be reproduced locally.

## 4. Non-goals

This track does not:

- approve a corrected behavior metric;
- choose a learner classifier;
- declare either inherited ROI method scientifically valid;
- copy pickle object graphs or mutable globals into the package;
- use imaging availability as a biological inclusion criterion for the primary
  behavior result;
- infer missing acquisition metadata from file paths in production;
- make notebooks or numbered scripts canonical orchestration;
- require every historical experiment to contain imaging;
- treat registration success as proof that fluorescence measurements are
  biologically valid.

## 5. Source workflow to be migrated

The `analysis_learning` repository contains the following conceptual stages:

```text
camera + protocol + tail + galvo + functional TIFF + anatomy
    -> behavior/imaging join
    -> Suite2p motion correction
    -> frame rejection and templates
    -> pixel response maps
    -> optional HDF5 export
    -> Suite2p cell detection OR correlation-grown ROI analysis
```

Useful concepts to preserve are:

- fish -> plane -> trial acquisition structure;
- galvo-assisted image timing;
- within-trial and cross-trial registration;
- explicit bad-frame masks;
- stimulus-period response maps;
- optional pixel-level and ROI-level routes.

The following implementation mechanisms must be replaced:

- global path modules and wildcard-imported constants;
- `exec(open(...).read())` script chaining;
- experiment detection from directory names;
- hard-coded plane/trial maps;
- summer-time and event timing inferred from fish names;
- raw behavior rereading inside the imaging join;
- mutable pickled object graphs;
- recursive `item_N` HDF5 serialization;
- broad exception handling that silently skips trials;
- inconsistent file names, field case, and image dimension order.

### Candidate checks from the author’s imaging notes

- Start with raw images and plots of all ROIs. Align every trial on the CS at a common index while retaining timestamps from the original trial images. Specify the requested metadata attributes and image flag. Evaluate storing `DeltaF` as an `xarray` with named dimensions and time coordinates through the existing artifact schema.
- The author is unsure whether the handwritten mark crosses out the whole-plane comparison or links it to the baseline. Keep the whole-plane versus trial-by-trial comparison open. If pursued, compare baseline and response calculations on the same images. Clarify what “motion-correction offset” means and test its possible effect on baseline F₀ before adopting any correction.
- Compare ΔF/F followed by scaling to [0, 1] and Gaussian blur with σ = 2 as proposed visualization choices. Confirm scaling scope, filter axes and units, and the order of the display steps. Keep `(F − F₀)/(F₀ + c)` as a display-only candidate and record `c` when a display uses it. Inspect the maximum projection across planes and examine post-US frames directly for artifacts or missing data.

[Author’s imaging transcription and ambiguity](../extra/stimulus-behavior-imaging-notes.md#imaging)

## 6. Final dependency architecture

The complete architecture is diagrammed in
[the analysis architecture](../../records/scientific-evidence/designs/proposed-multimodal-architecture.md). The governing
dependency direction is:

```text
canonical raw behavior artifacts
    -> canonical behavior analysis --------------------------+
    -> behavior/imaging synchronization                      |
                                                               +-> multimodal join
canonical raw imaging artifacts -> imaging analysis ---------+
```

The synchronization stage depends on raw clocks and canonical stimulus/trial
identity. It does not depend on a particular vigor or movement metric.

The multimodal join depends on completed behavior and imaging outcomes. It
cannot mutate either parent.

## 7. Canonical identity model

### 7.1 Stable biological and acquisition identities

The existing Step 03 identity audit remains authoritative. Imaging adds:

```text
acquisition_id
imaging_run_id
plane_id
imaging_frame_id
roi_id
```

Required relationships:

```text
experiment_id
  -> recording_id
      -> fish_id
      -> acquisition_id
          -> imaging_run_id
              -> plane_id
                  -> imaging_frame_id
```

`trial_id` is the stable technical identity assigned by the canonical trial map,
not a plane position or list index. `trial_number` is the experiment-facing
ordinal and does not replace `trial_id`. `event_id` identifies the canonical
alignment event for that trial. `roi_id` is unique within an ROI-set artifact,
not necessarily across recipes.

### 7.2 Join identity

The authoritative trial-outcome key is:

```text
recording_id
trial_id
alignment
```

`experiment_id`, `fish_id`, `trial_number`, and `event_id` are required
consistency/provenance fields on both modality outcomes and must agree before a
join is accepted. They are not fallback keys. `plane_id` and `roi_id` extend the
authoritative key for normalized plane- and ROI-level child tables. Condition,
phase, and learner label are metadata and must agree with their authoritative
manifests.

### 7.3 Time coordinates

Keep these coordinates distinct:

```text
source_absolute_time
source_elapsed_time
behavior_time
imaging_time
stimulus_relative_time
concatenated_analysis_time
```

Concatenated analysis time is derived and must never replace source time.
All time fields declare units, origin, transformation, and uncertainty.

## 8. Capability and configuration model

### 8.1 Recording capabilities

Add an immutable acquisition capability record:

```text
recording_id
behavior_expected
imaging_expected
functional_imaging_expected
anatomy_expected
galvo_sync_expected
imaging_mode
expected_plane_count
expected_trial_count
source_definition
```

Recommended finite `imaging_mode` values:

```text
none
single_plane
multi_plane
unknown_requires_review
```

Capabilities come from explicit experiment/acquisition metadata. Source
discovery confirms them; it does not define them silently.

### 8.2 New resolved configuration types

```text
ImagingAcquisitionConfig
ImagingReaderConfig
ImagingSynchronizationConfig
MotionCorrectionConfig
ImagingFrameQCConfig
PixelResponseConfig
ROIDetectionConfig
ROIResponseConfig
MultimodalJoinConfig
MultimodalCohortConfig
MultimodalStatisticsConfig
```

Each stage declares only the configuration subset that affects it. For example,
a response-map colormap cannot invalidate registration, and changing the
behavior metric cannot invalidate raw imaging intake.

### 8.3 Acquisition order

Plane and trial acquisition order must be supplied as data:

```text
imaging_run_id
source_sequence_index
plane_id
trial_id
expected_start_event_id
repeat_index
```

Path-string branches and fish-specific Python ranges are prohibited in the
canonical route.

## 9. Artifact and schema plan

### 9.1 New artifact types

If imaging integration is activated, define these schema families for its
artifacts. Introduce a shared registry only if this work needs one:

```text
imaging-source-inventory/1.0
raw-galvo/1.0
raw-imaging-metadata/1.0
raw-imaging-array/1.0
raw-anatomy-array/1.0
acquisition-order/1.0
behavior-imaging-sync/1.0
motion-correction-shifts/1.0
registered-imaging-array/1.0
imaging-frame-qc/1.0
registration-template/1.0
imaging-plane-position/1.0
pixel-response-map/1.0
roi-set/1.0
roi-fluorescence/1.0
roi-response/1.0
imaging-trial-outcomes/1.0
multimodal-trial-outcomes/1.0
multimodal-cohort-manifest/1.0
multimodal-statistical-results/1.0
multimodal-panel-data/1.0
```

### 9.2 Dense-array policy

Dense arrays need an explicit format benchmark within the imaging work. The
accepted format must support:

- lossless exact round-trip;
- chunked plane/time access;
- stable dimension names and order;
- coordinates and units;
- compression metadata;
- source and logical-content hashes;
- read-only loading where practical;
- interoperability with NumPy, xarray, and Suite2p adapters.

Candidate formats may include HDF5 and Zarr, but the decision must be based on a
local benchmark. Recursive serialization of arbitrary Python objects is not an
artifact schema.

Required dimension conventions:

```text
functional imaging: time, y, x
anatomy: plane, y, x
ROI fluorescence: imaging_frame_id, roi_id
response maps: plane, response_window, y, x
```

Adapters must transpose source arrays explicitly and record the source order.

### 9.3 Artifact provenance

Imaging metadata extends the common `ArtifactMetadata` contract with:

```text
source image hashes
source galvo hash
acquisition-order artifact ID
synchronization artifact ID
Suite2p version and ops hash
registration recipe ID
frame-QC recipe ID
ROI method and parameter-set ID
array shape, dtype, dimension order, and chunking
excluded frame/trial/plane counts and reasons
```

Third-party library defaults that affect scientific output are resolved into
the recipe rather than omitted from provenance.

## 10. Stage contracts

### I00 - Governance, source inventory, and frozen reference cases

**Purpose:** Establish what imaging data exists and freeze representative source
and legacy outputs before porting any algorithm.

#### Work

1. Inventory all imaging-enabled experiments and behavior-only experiments.
2. Record source types, rigs, acquisition software versions, frame rates, plane
   counts, repeats, and known exceptions.
3. Select representative frozen cases:
   - behavior-only;
   - single-plane imaging;
   - multi-plane imaging;
   - missing or corrupt galvo;
   - dropped/bad image frames;
   - incomplete anatomy;
   - at least one historical special-case acquisition.
4. Run recoverable legacy imaging stages and hash their inputs and outputs.
5. Save review copies of trial maps, frame counts, templates, response maps, and
   ROI outputs.
6. Record stages that cannot run as committed rather than repairing them inside
   the reference run.

#### Deliverables

- imaging source inventory;
- acquisition capability table;
- frozen fixture manifest;
- legacy execution report;
- known-unrecoverable behavior report.

#### Exit gate I0

Representative source families and known exceptions are explicitly covered.
Every reference artifact is tied to immutable source hashes, or its absence is
recorded without inference.

### I01 - Shared contracts and package boundaries

**Depends on:** Historical migration Steps 02-03 and Gate I0.

**Purpose:** Add imaging concepts without changing behavior contracts.

#### Work

1. Define the necessary schema contracts and artifact storage.
2. Add acquisition capabilities and configuration types.
3. Define imaging and multimodal recipe identity.
4. Define dense-array format and dimension convention.
5. Define package namespaces:

```text
classical_conditioning/
    imaging/
        intake.py
        synchronization.py
        registration.py
        frame_qc.py
        response_maps.py
        rois/
        outcomes.py
    multimodal/
        join.py
        cohort.py
        statistics.py
```

6. Add stage registry entries without adding imaging imports to behavior-only
   stage modules.

#### Exit gate I1

A synthetic behavior-only recording and synthetic multimodal recording resolve
valid configurations and artifact plans. The behavior-only plan has no imaging
stage dependencies.

### I02 - Imaging source intake and validation

**Depends on:** I01.

**Purpose:** Convert imaging sources into immutable, explicit artifacts without
scientific transformation.

#### Inputs

- functional TIFF or equivalent image source;
- galvo signal;
- anatomy stack;
- acquisition metadata;
- declared acquisition-order table.

#### Work

1. Match source files to declared recording and imaging-run identities.
2. Read metadata without loading full arrays where possible.
3. Validate image dtype, shape, page/frame count, and readability.
4. Validate galvo schema, sampling order, finite values, and time coverage.
5. Validate anatomy dimensions and plane count.
6. Reject ambiguous multiple matches.
7. Publish source inventory, raw metadata, and canonical dense-array references
   transactionally.
8. Report expected-but-missing and unexpected-present sources separately.

#### Exit gate I2

Every source is either uniquely assigned and authenticated or has a specific
failure status. No path naming convention silently determines experiment,
plane, trial, or modality.

### I03 - Behavior/imaging synchronization

**Depends on:** Main behavior intake and trial map, I02.

**Purpose:** Produce a reusable mapping between behavior, protocol, galvo, and
image frames before motion or response analysis.

#### Required output columns

```text
recording_id
imaging_run_id
plane_id
trial_id
imaging_frame_id
behavior_frame_id
event_id
source_behavior_time_ms
source_imaging_time_ms
stimulus_relative_time_ms
match_status
timing_residual_ms
timing_uncertainty_ms
timestamp_origin
timestamp_synthesized
```

#### Algorithm requirements

1. Detect galvo/image events under an explicit, versioned configuration.
2. Match clocks in both start-order cases:
   - imaging starts before behavior;
   - behavior starts before imaging.
3. Model offset and drift when supported by synchronization evidence.
4. Preserve missing frames and unmatched observations.
5. Permit synthesized timestamps only under an approved recovery rule.
6. Mark every synthesized value and retain uncertainty.
7. Map trials from canonical event IDs and acquisition-order metadata.
8. Never infer US time from a fish identifier.

#### QC

- monotonicity;
- one-to-one and one-to-many cardinality expectations;
- unmatched fraction;
- residual distribution;
- drift;
- expected versus observed frames per trial and plane;
- event-window coverage;
- cross-check against manually reviewed landmarks.

#### Exit gate I3

All frames have an explicit matched, unmatched, or synthesized status. Residual
and coverage thresholds are approved, tested on both clock-start cases, and
passed by the reference fixtures.

### I04 - Registration and motion correction

**Depends on:** I02-I03.

**Purpose:** Wrap Suite2p or another approved engine behind a deterministic
stage contract.

#### Separate transformations

Keep these products separate:

1. within-trial registration;
2. within-plane cross-trial alignment;
3. optional cross-plane/anatomy positioning;
4. final registered data selected for downstream analysis.

#### Work

1. Resolve and serialize every scientifically relevant Suite2p option.
2. Record Suite2p and dependency versions.
3. publish shifts, templates, correlation diagnostics, and registered arrays;
4. define whether background subtraction occurs before registration;
5. preserve raw fluorescence in separate immutable artifacts;
6. explicitly name the registered artifact consumed downstream;
7. support chunked processing and bounded memory;
8. make reruns idempotent and no-overwrite by recipe identity.

For the 15-plane top recordings, keep a separate reference image and valid
field of view for each visit. Verify which registered pixels reach the ROI
reader. See [the cross-visit identity check](#same-neuron-tracking-across-visits).

#### Exit gate I4

Registration is reproducible from authenticated sources. The final aligned
artifact, rather than an earlier intermediate, is verified as the input to
response and ROI analysis.

### I05 - Imaging frame quality

**Depends on:** I04.

**Purpose:** Separate registration from the scientific decision about usable
frames.

#### Candidate diagnostics

- Suite2p bad-frame flags;
- template correlation;
- displacement magnitude;
- intensity and saturation;
- non-finite pixels;
- edge loss after shifts;
- missing/synthesized synchronization;
- per-trial usable-frame coverage.

The inherited `mean - 2.5 SD` correlation threshold and `th_badframes = 0.7`
remain legacy candidates until validated. They are not adopted as defaults by
copying code.

#### Exit gate I5

A versioned frame-QC mask explains every invalid frame and does not encode
invalid as low activity. Thresholds have positive controls and manual review on
representative recordings.

### I06 - Pixel response maps

**Depends on:** I03-I05 and canonical stimulus windows.

**Purpose:** Produce inspectable trial/plane response maps from valid registered
frames.

#### Work

1. Define pre-CS, CS-US, post-US, and other windows through canonical event
   metadata.
2. Require adequate valid-frame coverage per window.
3. Save raw window means separately from normalized contrasts.
4. Treat the inherited formula

```text
(stimulus_mean - pre_mean) / (pre_mean + soft_threshold)
```

as one named candidate response metric.
5. Validate the soft threshold and Gaussian smoothing independently.
6. Declare whether smoothing is analysis or display-only.
7. Save unsmoothed scientific maps when display smoothing is used.

#### Exit gate I6

Synthetic arrays recover known responses. Reference cases have correct event
windows, valid-frame counts, units, and parity reports against recoverable
legacy outputs.

### I07 - ROI alternatives

**Depends on:** I04-I05; optionally I06.

**Purpose:** Implement ROI methods as distinct, auditable scientific routes.

#### Route A: Suite2p cells

```text
roi_method_id = suite2p-cells
```

Products include ROI geometry, `iscell`, fluorescence, neuropil, optional
deconvolution, and method-specific QC.

#### Route B: Correlation-grown ROIs

```text
roi_method_id = correlation-grown
```

Products include seeds, growth history or sufficient diagnostics, pixel masks,
fluorescence, regressor correlations, and threshold provenance.

#### Shared requirements

- no hard-coded `fs = 30` unless declared and validated for the recording;
- stable `roi_id`;
- separate detection, trace extraction, classification, and response stages;
- no overwriting one route with another;
- no claim that correlation with a task regressor is independent evidence if
  the same data selected the ROI;
- neuropil/background policy declared explicitly;
- manual QC artifacts blinded where practical.

For analyses of change in individual neurons, preserve the original ROI
identities and evaluate [cross-visit correspondence](#same-neuron-tracking-across-visits)
separately. A region can contribute to a visit-specific measurement even
when its correspondence remains unresolved.

#### Exit gate I7

Each retained ROI method passes synthetic and reference tests and has a
scientific interpretation. If neither method passes, pixel maps may remain the
only approved imaging product.

### I08 - Behavior equivalence under imaging integration

**Depends on:** Main behavior legacy-equivalence stage, I01-I03.

**Purpose:** Prove that adding imaging did not fork behavior.

#### Work

1. Run each selected multimodal fixture through behavior-only orchestration.
2. Run the same fixture through multimodal orchestration.
3. Compare every behavior artifact:
   - schema and recipe;
   - row and trial identity;
   - values and missingness;
   - units and categories;
   - logical-content hash;
   - cohort eligibility.
4. Test both legacy-equivalent and any approved corrected behavior recipe.
5. Fail the multimodal run if an imaging stage attempts to publish behavior
   artifact types.

#### Exit gate I8

All canonical behavior logical hashes are identical between behavior-only and
multimodal execution for the same sources and recipe.

### I09 - Imaging outcomes and multimodal integration

**Depends on:** Main behavior outcomes, I03, and at least one approved imaging
outcome route from I06 or I07; Gate I8.

**Purpose:** Join completed modality products without recalculating them.

#### Imaging trial outcomes

Potential outputs, subject to scientific approval:

- regional activity linked to the behavior event, with the supporting field, visit, anatomical assignment and usable coverage;
- mean response by response window and plane;
- active-pixel area;
- ROI response magnitude;
- responsive-ROI count or fraction;
- trial-to-trial response stability;
- anatomy-relative position;
- imaging coverage and QC measures.

For the primary comparison, distinguish an anatomical brain region from a plane, signed Z command or segmented ROI. Record the evidence for assigning the imaged tissue to a region. When that assignment is uncertain, preserve the observation and its uncertainty. A recurring neuron ID is optional.

#### Join rule

Behavior trial outcomes are the left/primary table:

```text
behavior_trial_outcomes
LEFT JOIN imaging_trial_outcomes
USING (recording_id, trial_id, alignment)
```

Behavior-only trials remain present. Imaging fields carry explicit availability
and QC status; unavailable values remain missing, never zero. Before joining,
the stage asserts exact agreement of `experiment_id`, `fish_id`, `trial_number`,
and `event_id` for every matched key.

#### Cardinality

Outcomes for multiple brain regions, visits, planes or ROIs within one trial must either:

- remain in normalized child tables; or
- be aggregated under an explicit, versioned formula before trial-level join.

Accidental one-to-many duplication of behavior outcomes is a hard error.

#### Exit gate I9

Join completeness and cardinality reports pass. Every multimodal value traces
to one behavior outcome artifact, one imaging outcome artifact, one sync
artifact, and one configuration hash.

### I10 - Cohorts, statistics, and sensitivity

**Depends on:** Historical migration Steps 08-10 and I09.

#### Cohort hierarchy

Maintain separate immutable manifests:

1. **Behavior-primary cohort** - determined without imaging availability.
2. **Imaging-acquired cohort** - records declared to include imaging.
3. **Imaging-valid cohort** - imaging-acquired records passing sync,
   registration, frame, and outcome QC.
4. **Multimodal analysis cohort** - imaging-valid records with required
   behavior outcomes.
5. **Sensitivity cohorts** - alternative defensible imaging QC thresholds.

The paper's primary behavior inference uses the behavior-primary cohort unless
an approved estimand explicitly says otherwise.

#### Statistical routes

Keep separate result families:

- behavior-primary inference;
- imaging response inference;
- regional activity and its association with behavioral responses during conditioning;
- trial-level longitudinal or repeated-measures models;
- learner-stratified imaging, only if the learner plan later passes its own
  non-circularity gate;
- optional analyses of matched individual neurons and exploratory mechanistic analyses.

Cross-modal models must account for dependence within fish and across trials, regions, visits, planes and ROIs as
appropriate. Treating frames, pixels, or ROIs as independent animals is
prohibited.

#### Exit gate I10

Estimands, populations, hierarchy, multiplicity, missingness, and sensitivity
rules are predeclared. Model diagnostics and effective sample sizes are saved.

### I11 - Figures, interfaces, and reproducibility

**Depends on:** I06-I10 as applicable.

#### Work

1. Extend the common panel-data contract.
2. Add behavior-imaging synchronization QC figures.
3. Add registration and frame-QC review figures.
4. Add pixel/ROI response figures.
5. Add multimodal trial and fish-level association figures.
6. Reuse the existing publication and PNG modes; interactive HTML is frozen
   (Gate F).
7. Ensure all modes consume identical panel data.
8. Add CLI planning and execution selectors:

```text
--recording
--with-imaging
--imaging-recipe
--roi-method
--dry-run
--explain
```

`--with-imaging` enables declared optional stages; it does not alter the
behavior recipe.

#### Exit gate I11

Figures have semantic IDs, source artifacts, reproduction commands, and the
same numerical panel data across rendering modes.

### I12 - Multimodal release and legacy retirement

**Depends on:** All retained integration stages.

#### Release contents

```text
release.json
source inventories and hashes
resolved behavior and imaging configs
behavior, imaging, and multimodal recipe IDs
schema registry snapshot
synchronization QC
registration and frame-QC summaries
behavior-primary and multimodal cohort manifests
canonical outcome and statistical artifacts
panel data and figures
environment report
known limitations
reproduction command
```

The release must reproduce from immutable sources without executing scripts
from `analysis_learning`.

#### Retirement rule

Legacy imaging scripts become read-only references only after:

- source and output inventories are preserved;
- each retained algorithm has a package replacement;
- parity differences are explained;
- final registered data is demonstrably consumed downstream;
- selected ROI routes have explicit scientific status;
- a clean local reproduction succeeds.

## 11. Migration disposition by inherited component

| Inherited component | Disposition | Reason |
| --- | --- | --- |
| Fish/plane/trial conceptual hierarchy | Adapt | Useful domain structure, but replace mutable object graph |
| Raw source discovery | Rewrite | Global paths and implicit folder conventions are unsafe |
| Camera/tail/protocol readers | Replace with canonical behavior intake | Behavior must have one source of truth |
| Galvo peak extraction | Reimplement and validate | Scientifically useful, but thresholds and recovery need contracts |
| Trial slicing in I13 and I14 at c2e1f2c | Compare against canonical behavior | Both versions derive event edges and slice behavior. Preserve these as historical comparisons. Use logged event identities in the integrated reader. |
| I14 refactor at 7810c9b | Retire the implicit lookup and mutable objects | Treats positional offsets as CS keys. Passes a mixed trial slice and can fall back to all behavior when its time column is missing. |
| Plane/trial path-string maps | Rewrite as data | Silent dataset-specific branching is not reproducible |
| Suite2p motion correction | Wrap and validate | Retain engine; replace orchestration and provenance |
| Correlation frame rejection | Candidate only | Threshold requires validation and sensitivity |
| Pixel response maps | Reimplement as named metrics | Windows, soft threshold, and smoothing need separation |
| Activity map rendering | Rewrite on panel-data contract | Desktop paths and analysis/display coupling |
| Recursive HDF5 serializer | Retire | Not a stable schema |
| Suite2p ROI detection | Reimplement as explicit route | Valid candidate but hard-coded assumptions |
| Correlation-grown ROI method | Reimplement as experimental route | Heuristic and selection-bias risks need explicit status |
| Pickled `Data/Plane/Trial` artifacts | Retire after conversion | Unsafe and schema-implicit |
| Script chaining | Retire | Broken names, hidden state, no stage contracts |

Version check for 20241015_01 · [I14 at c2e1f2c, lines 467–530](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L467-L530) · [I14 at 7810c9b, lines 377–421](https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L377-L421) · [Archived grouping result](#current-migration-status-and-next-comparison). Commit dates do not identify the acquisition code.

## 12. Validation strategy

### 12.1 Unit and property tests

- source readers reject malformed and ambiguous inputs;
- array dimension adapters preserve exact values;
- synchronization handles both clock start orders;
- drift and offset recovery on synthetic clocks;
- missing/synthesized frame states remain explicit;
- registration adapter consumes the intended final product;
- invalid frames never become zero fluorescence or rest;
- response windows are left/right bounded as specified;
- multimodal joins reject duplicate expansion;
- behavior logical hashes are invariant to imaging enablement.

### 12.2 Golden fixtures

Freeze small, legally and scientifically appropriate subsets for:

- behavior-only;
- single-plane;
- multi-plane;
- missing galvo;
- dropped frames;
- registration failure;
- no valid pre-stimulus frames;
- no detected ROIs;
- multiple ROI routes.

Fixtures must be small enough for normal automated tests. Full recordings remain
external and are used for authenticated local validation.

### 12.3 Legacy parity

Parity is descriptive, not automatic approval. Compare:

- frame/trial/plane counts;
- synchronization offsets;
- templates and shifts;
- good/bad frame masks;
- window means;
- response maps;
- ROI masks and traces;
- trial outcomes.

Classify differences as:

```text
exactly equivalent
numerically equivalent within declared tolerance
intentional correction
source legacy defect
unresolved
```

### 12.4 Scientific validation

- manual synchronization landmark review;
- registration overlay review;
- known-motion and known-response synthetic controls;
- response-window negative controls;
- ROI stability and split-half checks;
- sensitivity to frame-QC thresholds;
- sensitivity to response normalization and smoothing;
- fish-level, not pixel-level, biological replication checks.

### 12.5 End-to-end acceptance

One behavior-only and one multimodal recording must run from immutable sources
to figures under one CLI. The behavior portion of the multimodal run must match
the standalone behavior run logically.

## 13. Failure policy

Stages fail with a specific typed error or publish an explicit reviewed failure
artifact where the workflow requires batch continuation. They do not silently
continue.

Examples:

| Condition | Required behavior |
| --- | --- |
| Imaging not declared | Skip imaging as planned; behavior proceeds |
| Imaging declared but source missing | Fail imaging intake; behavior may proceed with recorded modality failure |
| Ambiguous source match | Fail intake |
| Synchronization residual too high | Block imaging descendants |
| One trial lacks coverage | Mark trial-specific imaging failure; do not drop behavior trial |
| Registration fails one plane | Mark plane failure; apply declared batch policy |
| No valid ROI | Publish valid empty ROI artifact if scientifically meaningful |
| Multimodal join duplicates behavior rows | Fail join |
| Imaging stage changes behavior hash | Fail integration acceptance |

## 14. Execution and storage layout

The artifact manifest remains the authority. A human-readable local layout may
include:

```text
Paper data/
    Raw single fish data/
    Processed data/<recording-id>/
        behavior/
        imaging/
            intake/
            synchronization/
            registration/
            frame_qc/
            responses/
            rois/
        multimodal/
    Quality checks/<recording-id>/
        behavior/
        imaging/
        multimodal/
    Tables/
    Models/
    Figures/
    Metadata/
```

Directory names do not define artifact identity, scientific recipe, or current
version.

## 15. Implementation sequencing and prerequisites

### 15.1 Work that may be prepared now

- preserve the source repository and commit ID;
- inventory imaging-enabled experiments;
- identify acquisition documentation;
- select representative recordings;
- capture legacy outputs that are still runnable;
- add open questions to scientific decision records.

### 15.2 Minimum prerequisites before package implementation starts

These prerequisites apply to I01 and later. They do not prevent the I00 source
inventory and reference-preservation work.

1. Required imaging schema, artifact identity, and selection checks are
   defined. Adopt logical hashing or a shared resolver only if the chosen
   imaging route demonstrates a need for them.
2. Step 03 recording identity, trial map, and resolved configuration are
   accepted for a pilot imaging experiment.
3. Canonical behavior intake and the frozen legacy behavior recipe are stable.
4. The [regional aim](../../docs/paper/decisions.md#imaging-during-conditioning) is confirmed. The intended output is regional activity linked to behavior. The specific method remains open. Individual neuron correspondence is optional.
5. Source acquisition order and clock semantics are available or explicitly
   declared unrecoverable.
6. Representative local source data is accessible for validation.

### 15.3 Recommended implementation waves

| Wave | Scope | Can proceed when |
| --- | --- | --- |
| A | I00 inventory and reference preservation | Approved to inspect local sources |
| B | I01 contracts and I02 intake | Historical migration Steps 02-03 pass relevant gates |
| C | I03 synchronization | Canonical trial map and clock evidence exist |
| D | I04-I05 registration and frame QC | Intake and synchronization fixtures pass |
| E | I06-I07 pixel and ROI routes | Final registered artifact and QC are stable |
| F | I08-I09 equivalence and integration | Canonical behavior outcomes are stable |
| G | I10-I11 inference and figures | Scientific outcomes and cohorts are approved |
| H | I12 release and retirement | All retained routes pass acceptance |

Waves B-E can be developed against synthetic and frozen pilot artifacts while
the final corrected behavior recipe is unresolved. They cannot publish a final
multimodal paper release until the relevant behavior and scientific gates pass.

## 16. Scientific decision gates

| Gate | Required decision | Blocks |
| --- | --- | --- |
| I0 | Imaging experiment/source inventory and representative fixtures | All imaging implementation |
| I1 | Capability, identity, schema, array format, and dimension contracts | Imaging intake |
| I2 | Clock semantics, galvo detection, offset/drift, recovery, and residual thresholds | Registered trial mapping and response windows |
| I3 | Registration stages, background policy, Suite2p parameters, and final downstream artifact | Response and ROI routes |
| I4 | Frame-quality diagnostics, thresholds, and missing-frame policy | Imaging outcomes |
| I5 | Response windows, normalization, soft threshold, smoothing, and coverage rules | Pixel response claims |
| I6 | Retained ROI methods, neuropil policy, QC, and interpretation | ROI claims |
| I7 | Imaging and multimodal cohorts, estimands, hierarchy, and missingness | Multimodal inference |
| I8 | Figure semantics and release contents | Final multimodal release |

## 17. Definition of complete

The integration track is complete only when:

- behavior-only and imaging-enabled experiments use the same behavior pipeline;
- imaging capability is explicit per recording;
- raw imaging, galvo, anatomy, and acquisition order are authenticated;
- synchronization is a reusable versioned artifact with uncertainty and QC;
- registration stages and their consumed final output are unambiguous;
- invalid frames and unavailable imaging remain distinct from biological zero;
- regional results identify the sampled tissue, assignment evidence and usable coverage;
- each retained pixel or ROI route has its own recipe identity;
- behavior artifacts are logically identical with and without imaging;
- trial-level integration has validated keys and cardinality;
- cohort manifests distinguish behavior-primary and imaging-valid populations;
- statistical units respect fish/trial/plane/ROI dependence;
- figures derive from frozen panel data;
- one local command reproduces an immutable multimodal release;
- inherited scripts are no longer required for reproduction.


This workstream is outside the first Figures 1–4 release. Validation required by a main-figure claim remains mandatory.

## 18. Acquisition and synchronization review

**Author clarification · 28 December 2026.** The imaging experiments used the behavioral acquisition already supported in Analysis. Preserve the existing [behavior clock, event and grid methods](../../docs/paper/methods/activity-and-bouts.md). Only experiment-specific configuration and evidence linking an imaging run to its behavior recording need reconciliation. The original imaging join is historical evidence. Its camera retiming, interpolation, event reconstruction and trial numbering do not define a second behavior recipe.

Use the [walkthrough and worked examples](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/acquisition.md>) with the [legacy source trace](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/synchronization.md>). For each step explain the intended physical operation, compare code paths, record the author's clarification by rig, assign a migration decision and specify an independent check. Keep unknowns open. Preserve conflicting source evidence. This review supplies part of I00. The prerequisites in §15.2 and the scientific decisions in §16 still apply.

### Current migration status and next comparison

**30 December 2026 · I00, source reconstruction and reference preservation.** The [primary aim](../../docs/paper/decisions.md#imaging-during-conditioning) is to compare activity across brain regions and relate it to behavior during conditioning. Start with the whole logged cue. Regional comparisons need evidence of which tissue was sampled. They can proceed without identifying the same neurons across visits. We need to know which image pages overlap the event, how much signal is usable, and which signed visit the evidence supports. Compare behavior outputs with imaging enabled and disabled. Preserve events with missing or ambiguous imaging.

| Work | Evidence and limit |
| --- | --- |
| Source inventory and pilot reconstructions | The [recording atlas](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/study.md>) covers the four experiment folders. The review scripts test candidate timing, first pages, blanking, visit order and coverage. Exceptions remain deferred. The four-plane JC case is on hold. |
| [Visit 1 A](#candidate-a-through-the-anatomical-stack) and [B](#candidate-b-through-the-anatomical-stack) | These new diagnostics test a possible downstream ROI assumption. Neither licenses merging cells. Cue-to-image alignment can proceed with each visit separate. |
| [20240910_02 first checkpoint](<../extra/20240910_02-acquisition-and-synchronization.md>) | Raw timing and complete TIFF reread. Behavior boundaries reproduced. Compare the [two origins](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_02.md#behavior-clock-and-first-image>) in the reinforced example below. |
| [Whole CS 45 under both assignments](#one-reinforced-cue-for-20240910_02) | The preserved trial matches the old byte offset. The two clocks retain 15 common pages before blanking. The earlier pass is checked below. |
| [CS 5 and 45](#cs-5-and-cs-45-in-20240910_02) | The archive supports the positional join. Only CS 45 has a pulse. A historical brightness rule would remove nine CS 5 starts. The fields overlap near saved indices 25 and 26. The exact depth remains uncertain. |
| [Four trials in slot 1](#four-trials-in-slot-1-of-20240910_02) | The same translation works on both pairs. The old mask keeps a partially blanked scan. The recording-wide comparison keeps the two flags separate. |
| [Full recording](#full-recording-of-20240910_02) | 74 cues, 66 pulses, 60 historical windows and two passes over 15 slots. Both clocks retain the same native peak estimates. Resolve coverage for regional analysis, keeping slots 12 and 13 provisional. |
| [Transfer to 20240910_03](#full-recording-of-20240910_03) | All cues and signed offsets checked under both origins. The planned sequence repeats. A systematic difference in stack position and empty historical images require separate review. |
| [Inter-pass drift](#drift-correction-during-cs-35-to-44) | Requests, legacy Z and XY diagnostics and zero-offset tissue compared in both fish. Hold pooling by nominal plane. Regional support remains open. |
| Production integration | I01 onward remains open. Check the [entry conditions](#152-minimum-prerequisites-before-package-implementation-starts), including the approved behavior recipe and pilot identities. No new behavior clock, imaging acceptance thresholds, registered movie, neural response measure, cell labels or final scientific conclusions have been adopted here. |

**Next comparison for discussion.** After the [drift checks](#drift-correction-during-cs-35-to-44), map stable shared tissue in the two passes and identify comparisons that fail coverage. A recording may be unusable for the intended comparison. Investigate empty historical arrays separately. Check 20241015_01 separately for CA8 trial identity. Preserve unmatched entries. The event, clock and grid checks for both fish do not establish that downstream behavior scores agree. Verify those before production integration. Agree on coverage and timing tolerance before scoring held-out recordings.

**Legacy discrepancy to retain.** On this CA8 pilot, indexing into the selected cue list reproduces all 60 archived (slot, CS) pairs. Treating the same offsets as literal keys retains 45 cues and reproduces zero pairs. For example, the first slot contains CS 5, 6, 45 and 46. The archived exporter's exact revision is unknown. Use explicit keys for new work. Preserve both reconstructions for comparison. [Archived groups](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/archive.csv>) · [Grouping check](../../scripts/reviews/imaging_ca8_planes.py) · [Version-specific code](#11-migration-disposition-by-inherited-component).

### 15-plane top acquisition and synchronization pseudocode

**Author decision · 29 December 2026.** Start with comparisons of neural activity and behavior over the cue as a whole in the 15-plane top recordings. The first synchronization check measures image coverage from each logged CS onset to its logged end. Keep the actual reinforcement intervals and PMT blanking visible. A complete cue can include reinforcement and time with no measurable fluorescence. Preserve the existing [behavioral clock and bout detection](../../docs/paper/methods/activity-and-bouts.md). This choice sets the temporal scale. It leaves the response measure, timing tolerance and minimum usable coverage open.

**Deferred · individual bouts.** Leave neural activity aligned to individual swimming bouts, onset latencies and claims about which changed first for a later study. Keep the native timestamps, image intervals, alternative page assignments and timing uncertainty so this can be revisited. Reopen when the absolute camera-to-image alignment and its uncertainty have been checked against the timing question. This deferral does not disable behavioral bout detection or change the [behavioral CR window](../../docs/paper/decisions.md#crbaseline-timing-margin--4-december-2026).

**Working proposal · 29 December 2026.** The first product is a table answering “Which image was being acquired during this logged event, and how sure are we?” Keep an image even if the answer is unknown. A second table describes where the microscope was looking. A page can have a usable time and an uncertain depth. Start with the top folder. Reuse the readers and clock checks for other folders with their own configuration.

```text
I00   Select a reference recording and exceptions. Preserve the legacy inputs,
      outputs, version differences and any missing execution evidence.
      Review the behavior recording, protocol and expected trials under Step 03.
      Check §15.2 before starting package implementation.

I01   Define identities, time units, source hashes, array axes and missing states.
      Keep behavior read-only. Keep each candidate alignment versioned separately.

For each recording in the top folder
    Resolve the original Tail and Neurons stems, recording and run unambiguously.
    Read the existing behavior capture clock, native support and logged events.
    Keep CS (cue) and US (reinforcement) in separate onset order with source lines.
    Link expected slots to observed events. Keep unpaired, missing and extra events.

    I02   Read each green TIFF in storage order, preserving page IDs and gaps.
          Check 64-bit byte positions, tags, dimensions, complete pixels and anatomy.
          Read LabVIEW signalsfeedback.xls as timestamped text. Retain raw times.
          Read protocol rows, signed moves, waits and available controller logs.
          Report missing or ambiguous inputs without changing behavior.

    I03   Split at clock resets before finding regular runs. Keep short attempts.
          Seek one analysis period per TIFF. Find PMT dark intervals in valid
          scan rows independently of the stimulus list, including extra gates.
          For each candidate scan train and first stored page
              Use the galvo peak as the working page start. Measure its delay
              from the rising zero crossing used by the exploratory reader.
              Check both ends, interior gaps, scan period and unmatched returns.
              Match complete gates to logged US events in order. Keep partial gates.
              Compare both edges and midpoints on common IDs. Keep failed matches.
              Fit constant versus linear offset per continuous segment.
              Predict later landmarks from earlier ones and check residuals.
          Compare surviving origins using independent timing and storage evidence.
          Keep competing maps if unresolved. Never fill gaps by counting backwards.
          Where support ends or candidates disagree beyond the use tolerance,
          leave the accepted link empty and preserve the alternatives.
          For supported pages, express scan intervals on the behavior reference.
          Link to native behavior support and event IDs before cropping windows.
          For each logged cue, measure common image support across candidate clocks.
          Track blanking, reinforcement and time outside the validated span separately.
          Record uncertainty, coverage, alternatives and reasons for missing links.

          Compare planned depth, correction requests and observed image depth.
          Split or flag transitions. Keep unknown visits and repeated visits distinct.
          Save page times, page-to-event links, visit evidence and quality checks.
          Check behavior is identical with imaging off, present, missing or failed.
          Obtain independent review at each step before relying on its output.

Later   I04–I07 registration, frame quality, pixel and region measurements
        I08–I09 behavior equivalence and joins of separately computed outcomes
        I10–I12 approved inference, figures and release
```

#### What must be resolved and when

**Worked example under I00.** The full 20240910_02 comparison includes this source-line check. Preserve the [archived trial windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/trial-windows.csv>) for zero-based plane slot 1 (one-based slot 2 in `visits.csv`). They target CS 7, 8, 47 and 48. The first two windows contain no logged US. The last two have US 39 and 40. US 39 is on line 86, above CS 47 on line 87, yet starts 9.001 s later. See the [example under both assignments](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_02.md#full-recording>). The historical windows check identity, never absolute time.

| Cues in the proposed Delay pilot | Behavior schedule to verify | Planned microscope visits |
|---|---|---|
| 1–4 | Initial cues | Outside the two repeated passes |
| 5–34 | Pre-conditioning with separate US events | First pass, two cues per stop |
| 35–44 | Conditioning begins | Between passes, assess each cue and any movement |
| 45–74 | Conditioning continues | Second pass, two cues per stop |

The table describes the [pilot schedule](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/planned-commands.csv>). Keep every recorded page, including those outside the two passes. Verify depth from the images independently of the plan.

**Before I01–I02.** Complete the §15.2 checks for this pilot. Bind each source and behavior generation to its recording and run, document unavailable facts, agree the first products and required downstream uses, and review the reference cases and schemas. Verify the existing capture fit, coverage and native-to-grid support on the selected fish. Keep the 700 Hz behavior grid and all behavior estimators unchanged. An image spans time and can overlap many behavior samples. Never create an imaging sample at every grid point.

1. **Separate the behavior schedule from microscope visits.** The [protocol generator](<I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/Python/13_Protocol maker_2P 15 planes no test.py>) (lines 83–89, 118–144, 609–612, 689–749, 822–823) suggests CS 1–4, 5–34 and 35–74 for complete conditioned sessions. The two planned imaging passes pair consecutive cues at each stop in CS 5–34 and 45–74. Preserve CS 35–44 individually. Check Delay, Trace, control, truncated and unresolved schedules against actual logs. A Trace comment says “offset”, yet in `20240920_01` US 27 starts 12.990 s after CS 35 onset and 3.003 s after its end. In control `20240919_01` it starts 46.890 s before CS 35. Never pair controls by ordinal. See [CS edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/visits.csv>), [US edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-landmarks.csv>) and [template status](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/protocol-comparison.csv>). These are candidate protocol interpretations.
2. **Carry explicit top configuration through behavior intake and verification.** [Intake](../../src/classical_conditioning/intake.py#L1020) can trigger filename inference before [later checks](../../src/classical_conditioning/preprocessing/corrected_frame_preprocessing.py#L383). Merely changing totals to 74/66 leaves [standard phases, catches and terminal US indexing](../../src/classical_conditioning/ingestion/protocol_verification.py#L99) and [pairing assumptions](../../src/classical_conditioning/analysis/cs_us_windows.py#L25) in place. Crosswalk recording, log hash, physical line, type and both edges to canonical events. Distinguish [expected slots](../../src/classical_conditioning/config/trial_map.py#L42) from [observed trial and event keys](../../src/classical_conditioning/analysis/trial_outcomes.py#L344). Flag duplicates. Keep metrics separate when outcomes are joined later.
3. **Prove the page reader on actual bytes.** For `20240910_03` the TIFF is directly in the recording folder. Its first strip tag 273 gives byte 162. The [legacy I78 calculation](<https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/my_functions_imaging_new.py#L149-L180>) gives 156, three 16-bit samples early. Compare the [saved header and block hash](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/source-observations.json>) with [sampled windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/20240910_03-windows.json>) and [review reader](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/source-stages.json>) (`topen/fetch`). Which reader ran historically remains unknown.
4. **Test large files across offset wraparound.** In [the pilot samples](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/20240910_02-windows.json>) the first pixels on pages 4296, 13995 and 20650 are at the 32-bit strip offset plus 0, 1 and 2 multiples of 2³² bytes respectively. Page 13995 begins its pixels at byte 6,964,170,238 while the tag gives 2,669,202,942. The window hashes matched raw reads in both pilot files at CS 7, 47 and 74. Use validated 64-bit positions and cross-check tags modulo 2³² for this layout. Check first, interior, final and partial pages before relying on counts.

**Before accepting I03.** Keep the clock questions separate.

- **Phase within an image.** Compare the [legacy positive peak](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/synchronization.md#reconstruct-the-join-in-order>) with the [rising sign change](../../scripts/reviews/imaging_feedback.py#L64) on the same samples. Keep marker choice separate from which return belongs to the first saved page. An unknown scan phase remains part of timing uncertainty.
- **Rate.** The [exploratory run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/manifest.json>) supports fitting drift against logged US events per recording. Recheck resets, local time conversion, scan-row timing and PMT latency. Test held-out prediction and gaps for each supported segment. The exploratory search sampled near logged US events and selected brackets. Its held-out error measures prediction conditional on those matches. It cannot certify absolute alignment, camera exposure, physical stimulus timing or absence of other gates.
- **Origin.** The [exploratory calculation](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-stages.json>) (`tmeasure`) favors an early midpoint lag near +250 ms. Moving the first regular return one page later still brackets all 2,196 matched events. If every regular return was stored consecutively, that move would overrun the nominal file in 19 of 34 recordings. Check `candidate_page + returns − 1` against `pages` in the [recording table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-summary.csv>) before and after the shift. Test the assumption against the writer, valid first and last pages and independent start/stop or gate evidence. A free intercept can absorb a whole page. Retain ambiguity where no anchor survives.
- **Windows.** The review sampled CS windows using the provisional origin (`tsample`), which differs from the later candidate by one page in 15 of 34 recordings. Preserve actual sampled page IDs. Recompute membership from each candidate alignment before slicing. A six-page sample cannot certify a whole cue.
- **Acceptance.** For whole-cue comparisons, agree on tolerable uncertainty, residuals and minimum coverage before judging validation cases. Exercise both start orders, no overlap, resets and missing or extra pages and pulses. Include `20240411_01` (prefix), `20240418_02` (unresolved template), `20240911_02` (invalid image windows), `20240919_01` (movement within CS 44) and `20240927_02` (a clipped CS 44 inside the CS 45 window). See the [top review below](#15-plane-top-review-29-december-2026). Record the first disagreement with each legacy variant. Do not select a clock using neural or behavioral response strength.

**Review disposition.** Independent behavior and timing reviewers flagged the context, identifier, byte-offset, reset and origin issues above. They are pilot checks. No top alignment, synthesized time, cohort change or neuron match is approved here. Confirming the same neuron across visits can wait until registration. Whole-cue comparisons are the first use. Timing relative to individual swimming bouts remains deferred. Here I03 refers to the synchronization stage in §10. Its clock policy is decision I2 in §16.

#### Whole-cue coverage in the first top recording

**I00 · 29 December 2026 · exploratory run [imaging-top-cue-coverage-20261229-v1](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/manifest.json>).** How much of each logged cue can we see in `20240910_02` if we change the first regular return from page 4 to page 5? These two assignments test sensitivity. Page 5 would put the last return beyond the movie if every return were stored. Neither has been accepted.

1. Checked the full green TIFF against the fixed layout and all 140 archived sample hashes. Scanned all 20,873 pages for dark intervals without supplying stimulus times. The [scan](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/scan.json>) and [gate comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/gate-check.csv>) recover all 66 previously sampled complete intervals. Another low-signal interval starts within page 20774 after the last cue and continues to the end of the file. Its cause is unknown. Keep it separate from logged US events.
2. Checked each recorded CS and US against its original log line. Used the saved rising crossings and recording-specific relative drift, anchored at the first US with the provisional epoch conversion unchanged. No new intercept or absolute phase calibration. Kept [page intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/pages.csv>) fully inside the logged cue and the span from first US onset to last US end under both mappings. Flagged any page touched by a dark interval. The last 908 ms of CS 74 lie beyond this span.
3. The [cue table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/cue-coverage.csv>) contains every cue. Of 1,331 common pages, 112 intersect dark intervals and 1,219 remain. Times below sum the remaining page intervals. The ranges cover both mappings.

| Logged cues in this recording | Pages remaining per cue | Observed time per cue | Reinforcement |
|---|---:|---:|---|
| CS 1–34 | 18 | 8.977–8.978 s | No US within the cue |
| CS 35–74 | 15–16 | 7.481–7.980 s | All 607 remaining pages end before the logged US under both mappings |

**Why the whole interval matters.** The previous six-page samples for CS 7, 8, 47 and 48 all missed the dark intervals. Full-cue screening leaves 18, 18, 16 and 15 common unmasked pages respectively. The [legacy imaging window](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging.md>) used CS onset to US onset and could substitute a nominal US. The present check uses the logged cue boundaries, preserves missing observations and makes no fluorescence or behavioral response estimate.

**Review and next check.** Independent reviewers reproduced page membership, dark intervals and the shorter observation time during conditioning. See the [reader](../../scripts/reviews/imaging_cue_coverage.py), [synthetic checks](../../tests/test_imaging_cue_coverage.py) and [executed steps](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/stages.json>). Common page IDs do not establish the same time within a cue, valid fluorescence or a stable plane. The [startup](#behavior-clock-and-first-image-for-20240910_02) and [single-cue](#one-reinforced-cue-for-20240910_02) checks below now address behavior support and the two candidate origins. Before comparing responses, check a common observable interval across visits and report lost time separately. Leave movement, depth and missingness flags visible. No threshold, response window, exclusion or production alignment was adopted.

#### Drift correction during CS 35 to 44

**30 December 2026 · I00 drift comparison.** Does the field change gradually, follow correction requests, or transiently change after reinforcement? Compare [03 and its two nonzero requests](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_03.md#interpass-drift>) with [seven zero checks in 02](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_02.md#interpass-drift>). See the [method and legacy line references](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/methods.md#interpass-drift-method>), [execution and hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/manifest.json>), [image details](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/images/drift-detail.png>), [catalog checks](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/top-drift-checks.tsv>) and [zero-offset cues](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/top-zero-offset.tsv>). Exploratory within-recording evidence only.

1. **Find the feedback interval.** In both authenticated candidate schedules the negative trial at line 80 returns to nominal zero, with +70 µm in 03 and +30 µm in 02. Line 81 enables feedback 5 s before CS 35. Line 90 has LR 0 ten seconds after CS 42. The nested C# logic would disable it there. The outer copy only disables at −2, absent from these templates. The [inferred intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/schedule.csv>) last 815.030 and 869.876 s in 03 and 02. The six and seven inter-pass checks and subsequent gap fit the nested logic. No execution record identifies the exact deployed C# or Python revision. The Arduino receives stimulus commands. Python estimates the field and the acquisition software would have to consume the shared step file.
2. **Reproduce the legacy controller.** The [source stage](../../scripts/reviews/imaging_drift_inputs.py) checks raw SHA-256, file identities and the same session clocks. The [replay](../../scripts/reviews/imaging_drift.py) uses the [matching methods](../../src/classical_conditioning/reviews/imaging_drift.py) and [boundary tests](../../tests/test_imaging_drift.py). All 13 Z estimates and the unusual two-row XY diagnostic agree with the 120-setting, byte-156 read. The inferred input for count 11,294 is 11,178–11,217. The controller used the oldest stable set of 40 from 119 earlier pages. A count outside a cue can use images from it. Count 12,267 in 03 uses CS 40 in six or five scans depending on origin. In 02 the count itself intersects CS 41 at 12,503 under both assignments and CS 42 at 12,747 under A only.
3. **Resolve code inconsistencies.** [Candidate results](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/variants.csv>) retain the Boolean derivative issue, symmetric alternative, unrestricted search and physical byte-162 comparator. Byte 162 keeps the Z estimates and changes all XY diagnostics. Both the unrestricted and ±10 searches match all logs. Reviewers disagreed on one earlier variant. At count 12,024 in 03, the 24591ed Python subdirectory uses 79 input pages with a longest stable run of 41 against a requirement of 42. Rechecking the exclusive upper endpoint resolves it. Ten earlier estimates exist and five XY pairs agree. The stricter 5379db8 thresholds give no estimates. The 24591ed root script uses a geometry-based reference of 23. Every admissible [early reference comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/startup.csv>) favors the first logged bin over 23 even ignoring the final 20 s wait. This weighs against the measured-start variant under continuous file writing.
4. **Test timing and direction.** Both −3 µm requests were made from estimated bin 22 toward reference 23. The [image changes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/requests.csv>) follow counts 11,294 and 11,537 by 7 and 9 scans, at pages 11,301 and 11,546. A two-mean split fits better than a straight trend in both, with no unique move timestamp. The 03 counts both fall 31 page numbers after the last blanked page. The [post hoc control](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/calibration.csv>) uses all 26 earlier checks. All 13 nonzero requests, including both directions, give the expected sign and 7–9 page lags despite different distances from blanking. The 13 zero checks have fitted changes below 0.19 bins in magnitude. Do not equate every fitted split with motion. The 02 split at page 12,506 falls in a gate. The logs show requests without motor acknowledgment.
5. **Compare tissue.** The 153 saved fine planes exactly reproduce the 50 binned planes in each fish after legacy processing. In 03 the [before, after and late means](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/windows.csv>) use −20…−5, +12…+27 and +41…+56 from the count. They favor indices 67/69/69 and 68/70/70. The +12…+27 first match has a small margin of 0.00056. The +6…+21 sensitivity instead favors 68. Retain uncertainty between nearby planes. On a direct [stack-independent check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/fields.csv>), 03 switches from the first-pass zero pair to the second-pass pair between CS 37 and 38. All ten in 02 already favor the second pair. Early 02 means all favor 68, immediately after blanking they favor 72 or 74, and at +70…+85 after the last gated page all favor 68 again. Check activity-related contrast and motion separately.

**Review and disposition.** Independent reviewers traced both controller copies, helper variants, gate and page intersections, raw image neighborhoods, fine and binned stacks, all 39 local timing fits and all 80 field correlations. Repeating the 03 changes against held-out images without the anatomical stack supports the same split positions. Changes also occur without correction after reinforcement. The observed sequence supports a feedback effect, with the amount of mechanical travel, tissue direction and contribution to other offsets unresolved. Neither recording is approved for pooling by nominal plane. Neither is excluded. Treat missing regional support as a possible reason to reject a visit, a region or the whole recording for that comparison. Do not substitute neighboring positions or use the outcome to select coverage. Agree on the target regions and minimum common support with Joaquim before scoring activity. Keep failed observations, timing alternatives and independent behavior data visible.

#### Full recording of 20240910_03

**30 December 2026 · I00 comparison complete for this fish.** Transfer the algorithm from [20240910_02](#full-recording-of-20240910_02) while keeping event identity, recording-specific onset candidates, the two passes, and signed requests separate. [Every CS and all 15 slots](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_03.md#full-recording>) · [Protocol, legacy links and methods](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/methods.md#full-transfer-method>) · [Recording execution](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/manifest.json>) · [Archive execution](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-03-20261230-v01/manifest.json>) · [Catalog by signed Z](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/top-signed-z.tsv>).

| Step and historical comparison | Evidence, reviewer findings and disposition |
| --- | --- |
| Behavior and feedback | [Raw replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/inputs.json>) and [joined edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/joined.csv>) preserve all 280 original boundaries and 517,952 cue grid rows. The strict 23,128 peaks give 23,132 time labels on a 23,133-page movie. Floating equality changes the legacy anchor from page 5 to 7, with the same projected first label (+3,431 ms). The weak +3,432 ms marker supports the leading hypothesis conditionally. Test the +3,930 ms return at page 2 and page 3. This carries forward the end-of-movie alternatives of 02. Do not copy its page numbers. |
| PMT and command clocks | [All 66 pulses](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/pulses.csv>) enclosed in both assignments. Drift −43.36 and −43.40 ms/h. Later prediction MAE 2.11 and 2.10 ms compared with constant offsets at 65.13 and 65.21 ms. Independent fits preserve whole-page membership. [Command residuals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/commands.csv>) for 99 transitions average 157.61, 48.01 and 2.07 ms in absolute value with isolated-US waits of 0, 350 and 500 ms. This tests scheduling separately from the interval survey. No firmware or absolute phase selection. |
| Whole scans versus historical starts | [Page ledger](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/scans.csv>) and [both models](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/scenarios.csv>) give 1,293 / 1,253 clear pages and 1,225 / 1,185 early. Common clear / common early are 1,219 / 1,151 in each fish. Only CS 74 is clipped in 03, by 902 ms. The earliest paired latency is 8,995 ms in 03. Rechecking 8,994, 8,996, 9,000 and actual or nominal cutoffs leaves early IDs unchanged. Equal-count cue pairs can still differ by hundreds of ms in [sample time](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/lag.csv>). No bout-level timing claim. |
| Join variants and Sync matrix | The [historical windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-03-20261230-v01/windows.csv>) are from a different, older export than the nine activity-map files. All 60 align by position. Direct lookup as absolute CS IDs misses 15 targets and changes assignments such as CS 5. The dense sampled protocol lacks image timestamps. Keep inferred page numbers and inverse bad flags distinct from the 02 export with stored good flags. Of 1,082 strict starts, 1,003 are unflagged. None of these touches blanking, versus 12 in 02. This does not establish a common acceptance rule. |
| Physical pixels and archived arrays | Exact 02 filtering matches no 03 entry at byte 156 or 162. All 9,404 nonblank arrays prefer the predicted raw page over its four neighbors. The [archive reviewer check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/membership.csv>) found 184 duplicated page IDs with 155 different pixel hashes and ten mask conflicts. Verified that all conflicts occur on pages 10,671–10,680 outside the cues. Use the trial key with the page. The [CS 34 comparison](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/images/03-archive-34.png>) confirms 146 empty arrays out of 160 including all 44 unflagged. Of 16 shared early pages all are flagged and 14 empty in the archive. Every raw page in this window contains signal. Keep the cue and investigate the historical writer separately. |
| I15, I16 and I77 stack comparisons | [Native peaks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/peaks.csv>) agree on all cues under the two clocks, 15 common images and stricter time overlap. A 3 to 46 index restriction misses CS 25, 26, 69 and 70. Binned wide estimates change at CS 32 and 46. Keep competing peaks. The [archived revisit plot](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/depth-comparison.csv>) uses the reverse subtraction and a different stack scale. Its median later minus earlier is +6 in the old units. Current two-cue means change by median +2 in 03 and +1 in 02 in the saved review stack. No calibrated depth conversion. |
| Can we pool the regions? | [Whole-field comparisons](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/images/03-return-fields.png>) favor the next higher request in 13 slots in 03 and two in 02. Only slots 1 and 11 favor the planned return in 03. Slot 11 has no higher candidate. Both repeats, shifts fitted on the first pair and reused on the second, and [all 03 timing variants](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/alternatives.csv>) agree. The earlier [six-page test](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/survey.csv>) used different images and a different comparison. Forcing a permutation sends +40 to −80 µm with r = 0.055 on the first comparison. Do not relabel. |

**Review and next test.** Independent reviewers traced the clocks, the two historical schemas, raw TIFF samples, controller commands, field ranking and saved joins. The [new review code](../../scripts/reviews/imaging_top_transfer.py) and [boundary tests](../../tests/test_imaging_top_transfer.py) preserve original events and avoid assigning a tissue identity. [Paired controller records](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/controller.csv>) show two −0.003 requests at 11,294 and 11,537 between passes, followed by four zeros. Comparable requests in 02 are zero. In 03 no count overlaps a cue. The [inter-pass comparison](#drift-correction-during-cs-35-to-44) distinguishes the earlier image windows from the times represented by the counts. In 02 two counts can intersect cues. Determine regional coverage with Joaquim before scoring neural activity. Trial order and reinforcement coincide across passes in both fish. Keep both origins, all labels and masks, and the I00 plan open. The behavior score comparison remains pending.

#### Full recording of 20240910_02

**30 December 2026 · I00 comparison complete for this fish.** The question was whether the two clock assignments, image selection and plane sequence from the worked examples survive a full recording. Keep both origins for the regional analysis. The [fish report](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/20240910_02.md#full-recording>) gives every cue, the [images](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/top/images/session-fields.png>) and the [method](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/methods.md#full-recording-method>). Follow the [clock and image run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/manifest.json>), [historical replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-02-20261230-v01/manifest.json>) and [catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/top-session-cues.tsv>).

| Step | Evidence | Migration consequence |
| --- | --- | --- |
| Behavior first | Replaying the 7,285,428 camera and tracking rows reproduces the saved native and 700 Hz event table exactly. All [280 edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/joined.csv>) survive, including both edges for the 26 US outside cues. CS 22 lasts 9,938 ms with opposite neighboring interval discrepancies. | Use original event keys and source lines. The isolated-US wait check uses 99 adjacent active-command transitions. The older survey compares within-type intervals. A 500 ms wait fits this record best of the three values tested, without identifying firmware. Keep the logged times. Response scores have yet to be verified. |
| Timing alternatives | First regular return on page 4 or 5. All [66 pulses](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/pulses.csv>) are inside PMT gates. Relative slopes are −43.94 and −43.89 ms/h. Mean absolute prediction error on the second half falls from about 67.5 to 3.3 ms. One terminal gate is incomplete. | Page 4 leads on count and approximate gate margins. Neither origin determines exposure phase. Keep the common slope for the one-page comparison and the independent slope sensitivity. |
| [Physical pages](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/scans.csv>) | 1,405 complete supported scans per model, 1,331 shared and 1,219 outside blanking. At 8.994 s the common early count is 1,151. The earlier 8.996 s comparison changes no such IDs. CS 74 extends 908 ms beyond the last landmark. | Preserve unsupported time and blanking as separate missing reasons. The first 15 shared early pages are a spatial comparison. Their centers can differ by up to 445 ms between passes. Use actual scan intervals for activity. |
| I13 and I14 grouping | Positional indexing matches all [60 stored groups](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-02-20261230-v01/windows.csv>). The later absolute lookup retains 45 and recovers no correct slot. CS 1–4 and 35–44 lack target windows. | Preserve all 74 cues, including 14 outside the passes. CS 47 on line 87 precedes US 39 on line 86 by 9.001 s. The trial label alone cannot establish time. |
| I14–I15 decoding and I20–I22 selection | All 9,628 archived entries match the filtered 156-byte interpretation. None match byte 162 in full. Of 1,024 strict-start entries marked good, 12 touch a gate. Five of 934 common early scans in the 60 trials have a bad flag. The slot 1 proxy misses 13 flags on expansion. | Keep byte 156 for legacy replay and 162 for physical strips. Retain the trial and page key, original masks, PMT and motion separately. [Membership](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/membership.csv>) records these differences. Treat trial timing, filtering and translation as separate choices. |
| I15 and I77 stack matching | Each native [peak](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/peaks.csv>) agrees across models. Both passes preserve the order of signed offsets. The legacy bounds exclude index 47, narrowly favored for CS 60. No controller entry resolves the repeated slots. | Carry signed µm, nominal slot, zero-based indices, score profiles and shift boundaries. Recompute the joint XY maximum. No anatomical direction assigned. |
| [Independent field comparisons](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-02-20261230-v01/ranking.csv>) | The intended return wins both comparisons in 13 slots. Slot 12 favors 14 and slot 13 favors 9. Using the first shifts on the second images preserves both alternatives. CS 27 reverses on the narrower time window. Enforcing a one-to-one pairing gives the planned order under all three tests. | The closest competing fields are 10 µm away in the protocol. Preserve the two local ambiguities without a swap or exclusion. The [study execution](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05/manifest.json>) records the extra checks. |

**Review and next action.** Independent reviewers checked the actual source variants, raw event and pixel samples, every clock membership, the full saved ranking matrix and fixed-shift transfers. The full-session test distinguishes the fixed 8,996 ms pilot rule from the 8,994 ms session minimum. One reviewer identified the CS 27 sensitivity. All first-pass cues lack reinforcement and all second-pass cues are reinforced. Visit order and reinforcement coincide here, so these differences cannot establish learning. The [review producer](../../scripts/reviews/imaging_recording.py) and [boundary tests](../../tests/test_imaging_recording.py) are separate from production. See the [transfer to 20240910_03](#full-recording-of-20240910_03) before generalizing. Reconcile available behavior-only scores and define usable regional time and spatial support with Joaquim before adopting any clock, acceptance rule or exclusion. I00 remains open across recordings. Do not start neuron matching as a prerequisite.

#### Four trials in slot 1 of 20240910_02

**30 December 2026 · I00 comparison.** CS 6 and 46 complete the first nominal slot. Test whether the displacement between CS 5 and 45 applies to separate images and whether the same event, mask and depth assumptions survive. [Images and interpretation](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v02/top/20240910_02.md#four-trials-in-slot-1>) · [Methods](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v02/methods.md#four-trial-method>) · [Four-trial run](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/manifest.json>) · [Timing catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v02/top-slot-1.tsv>) · [Alignment catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v02/top-slot-alignment.tsv>).

| Independent check | Finding and migration consequence |
| --- | --- |
| [Events](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/edges.csv>) | CS 6 has no pulse. CS 46 includes US 38 from 8.999 to 9.101 s. Both clocks put the pulse inside blanking. Its estimated lead and lag are 459 and 1,016 ms on page 4 or 957 and 517 ms on page 5. Retain the former as the leading model with the latter as a sensitivity check. The same slope includes both pulses. |
| [Page identities](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/pages.csv>) | The archived CS 6 edge excludes page 3,908, which starts just after the logged onset on the historical clock. Before the earlier pulse latency of 8.996 s, 16, 16, 15 and 15 complete clear pages survive both origins in cue order 5, 6, 45, 46. For whole scans inside the common 0.843–7.613 s interval this becomes 11, 12, 12 and 12. Count by containment and preserve alternate times. |
| [Archive](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/archive.csv>) and [overlap](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/overlap.csv>) | Trial sizes are 160, 161, 160 and 161. All 642 entries reproduce at historical byte 156, with 619 distinct physical pages. Identical pixels on page 3,832 carry opposite flags across the first two archive windows. Page 13,755 is stored good despite 56 rows inside the detected gate. The drop-only brightness check misses two CS 46 flags. Adding median-centered motion reproduces the flags but several thresholds fit. The writer remains unknown. Preserve independent PMT, archive and motion fields. |
| [Translation](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/translation.csv>) and [motion](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/motion.csv>) | Take the first 15 shared pre-boundary pages per cue for structure only. Offsets are zero within passes, with spatial correlations 0.820 and 0.811. The CS 5 to 45 shift of −4 rows and +11 columns raises CS 6 to 46 correlation from 0.184 to 0.683 without refitting. A separate fit recovers the same shift, including on the strict time subset. One scan favors a one-column shift. |
| [Depth](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/depth.csv>) | The native and wider binned searches favor indices 26, 26, 25 and 25. The narrow binned search favors 26 throughout. The older I15 search carries earlier bounds into odd trials. The independent all-slice comparison supports a similar field with unresolved depth. Pass, elapsed time and reinforcement are confounded. |

Independent reviewers replayed the clocks, original pixels, historical rules, overlap, all six comparisons, and the alternative timing selection. The [producer](../../scripts/reviews/imaging_cue_slot.py), [variable-length reader](../../src/classical_conditioning/reviews/imaging_cue_slot.py) and [boundary tests](../../tests/test_imaging_cue_slot.py) remain exploratory. No additional exclusions or production changes. The [full comparison](#full-recording-of-20240910_02) reconciles the [74 logged cues](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-coverage-20261229-v1/cue-coverage.csv>) with [60 historical target windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/trial-windows.csv>) for this recording. Keep CS 1–4 and 35–44 visible as absent from the archived target list.

#### CS 5 and CS 45 in 20240910_02

**30 December 2026 · I00 comparison.** The author nominated the first cue of each pass in nominal slot 1. The question is whether regional activity and behavior could be compared at similar cue times and locations. [Side-by-side images](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v01/top/20240910_02.md#cs-5-and-cs-45>) · [method and legacy links](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v01/methods.md#paired-cue-method>) · [run, producer and source identities](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/manifest.json>) · [catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v01/top-cue-pair.tsv>).

| Independent check | Finding and migration consequence |
| --- | --- |
| [Behavior and trial identity](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/edges.csv>) | CS 5 on line 21 lasts 9,999 ms. CS 45 on line 83 lasts 9,996 ms with US 37 on line 82 at +8,996 to +9,094 ms. The grid has 6,999 and 6,998 supported rows. The positional join gives plane_0, trials 0 and 2. Literal lookup would split them across slots 2 and 7. Preserve the actual cue keys and the lack of reinforcement during CS 5. |
| [Original images and masks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/archive.csv>) | Across 320 archived frames the filtered byte-156 read reproduces every pixel. The corrected byte-162 read reproduces no frame exactly. Round-trip CSV parsing retains exact HDF times. The old strict start windows yield 18 starts per cue, of which 18 and 16 carry the good flag. A drop-only check reproduces all flags. The absolute 10% brightness check alone retains 9 and 16 starts. Exact writer unknown. Preserve flags, light and motion separately. |
| [Whole scans](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/pages.csv>) | First return on 4 gives 17 and 16 clear pages wholly before 8.996 s, on 5 gives 17 and 15. Both models retain the same 16 and 15 respective page IDs after intersection. Across the whole cue the four clear spans for common pages intersect at 0.843–7.826 s. Scans are staggered. Only 12 and 13 full pages lie inside that interval under both clocks. US 37 is blanked either way. |
| [Translation](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/translation.csv>) and [stack](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/depth.csv>) | For structure only, take the first 15 of each shared pre-latency set. CS 45 centers are about 100 ms later. Translation improves cross-visit spatial correlation from 0.206 to 0.672. Alternate-page checks retain the improvement. The narrow binned search favors 26 twice. Wider binned and native comparisons favor 26 then 25. Search radius also changes the taper. Preserve both visits separately. |
| Reviewer findings | Independent checks reproduced the event clocks, physical row maxima, archive filters, slot mapping, held-out translations and stack matches. The controller logs skip CS 5 and end before CS 45. I15 can pair retained frames with the wrong shifts when computing the final template. Later motion offsets and a prior-constrained depth search complicate retrospective inference. The archive cannot establish that this variant ran. Keep the two origins, uncertain depth and missing fluorescence visible. |

The [comparison code](../../scripts/reviews/imaging_cue_pair.py) reuses the saved behavior boundaries and previous coverage model. The [selection helpers](../../src/classical_conditioning/reviews/imaging_cue_pair.py) and [tests](../../tests/test_imaging_cue_pair.py) remain in review. This run checks event equivalence. A separate comparison of all behavior-only outputs is still due before production integration. No eligibility rule, origin, motion correction, neural metric or cell match was adopted.

#### One reinforced cue for 20240910_02

**29 December 2026 · I00 comparison.** Joaquim approved a whole-cue comparison using page 4 as the leading assignment for the first regular return and page 5 as the sensitivity case. Neither has been adopted for production. The [pilot plan](<../extra/20240910_02-acquisition-and-synchronization.md>) remains open. [Recording and figures](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/20240910_02.md#conditioning-cue-45>) · [method and legacy links](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/methods.md#whole-cue-method>) · [run and exact source copies](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/manifest.json>) · [catalog rows](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/top-cue-45.tsv>).

| Independent check | Finding and migration consequence |
| --- | --- |
| Select before image review | CS 35 is the first paired cue overall. CS 45 is the earliest reinforced target in the archived blocks. Lines 83 and 82 give a 9,996 ms CS and a 98 ms US starting at +8,996 ms. Preserve [source lines, event IDs and both clocks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/edges.csv>). All 6,998 grid samples have support. Behavior timing matches the previous pilot. No outcome comparison has been attempted. |
| Compare the variants | The I13 and earlier I14 positional join gives CS 5, 6, 45, 46 in slot 0. Literal lookup in the other I14 puts 45 in slot 7. The [actual archive](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/archive.csv>) places it in slot 0, local trial 2. Stored times fit the −45 to +35 s trial. I39 ends at +15 s. Preserve the active-camera edge differences and full historical trial separately from the logged CS. |
| Check pixels and flags | All 160 archived frames reproduce exactly from byte 156 with a spatial median, first-percentile subtraction and nonnegative clip. This verifies a three-sample misread. New decoding uses byte 162. I77’s drop-only 10% criterion agrees with 160 flags while the absolute rule differs on three bright post-cue images. The final stored shifts may include a subsequent cross-trial adjustment. The mask alone cannot identify its algorithm. |
| Check the clock models | Repeat the established US1-anchored rate correction with one common slope. Blanking starts 457 or 956 ms before US onset and ends 1,020 or 521 ms after offset. The first is closer to the recalled sequence. The slope includes US 37 and the epoch is provisional. No independent absolute calibration follows. |
| Resolve coverage and movement | [Pages 13,520–13,523](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/pages.csv>) touch the inferred blank interval. Its 1,257 rows include five rows at or above threshold within bridged gaps. Only three of the four pages are fully inside both models. Common pages 13,505–13,519 cover different times. Their two spans intersect for 6.983 s. The plane and drift-correction logs stop at page 12,747. [Planned −10 µm](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/plans.csv>) does not confirm achieved position or stable tissue. |

The [reader](../../scripts/reviews/imaging_cue_trace.py) keeps historical time labels, frame flags, absolute physical page IDs, full containment and observed blanking separate. The [synthetic tests](../../tests/test_imaging_cue_trace.py) cover event selection, missing or duplicated identities, page offsets, spatial filtering and differing clock spans. Preserve uncertainty and absent observations in subsequent comparisons.

#### Behavior clock and first image for 20240910_02

**Implementation review · 29 December 2026.** The [agreed first checkpoint](<../extra/20240910_02-acquisition-and-synchronization.md>) stops here. The [reusable comparison](<../../src/classical_conditioning/reviews/imaging_startup.py>) and [runner](../../scripts/reviews/imaging_startup.py) replay the clock and the shared legacy detector without changing the production preprocessing path. [Results and sources](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/manifest.json>) · [Recording, images and interpretation](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/20240910_02.md#behavior-clock-and-first-image>) · [Experiment](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/study.md>) · [First ten pages in the catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/top-startup.tsv>).

| Independent check | Finding and consequence |
| --- | --- |
| Identity and clock | The complete key matches the five raw inputs. Settings.xml names fish 03 anatomy and is set aside. All [280 event edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/edges.csv>) agree in both timing systems. The raw receipt alternative changes 273 frame IDs. No behavior outcome was recomputed. |
| Legacy variants | Compare [I13, both I14 versions, I45, I77 and I78](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/methods.md#startup-method>). Preserve the ID spelling conflict and inclusive camera interpolation as historical differences. Peak selection skips 1,000 retained values. Exact equality with the median produces nine inferred starts in floating epoch time versus four in integer time. Neither the executable used then nor the camera to LabVIEW epoch is established. |
| Storage and startup | The [new scan](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/movie.json>) checked all physical pages, 140 reference windows and the earlier row maxima. Byte 162 is the first pixel. A legacy start at 156 is three samples early. Check both pointer wraps. Under the candidate convention [page 1](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/pages.csv>) precedes capture support by 12.790 s. Keep pages 2 and 3 untimed. The page 2 step depends on smoothing. Page 4 has repeatable structure. |
| Clock alternatives | Under both assignments the 66 complete PMT intervals each surround their logged pulse. One terminal run is clipped. [All offsets](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/pmt.csv>) and [held-out errors](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/compare.json>) support a relative trend. Do not select absolute phase by drift, infer a hardware cause or apply a correction here. |
| Implementation and display review | The reviewer found that taking the ceiling of a floating quotient could advance an exact boundary. The maintained lookup now searches the native offsets. The [atlas build](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/manifest.json>) compared all 20,873 IDs and missing values against the original executed code with no changes. The [regression tests](../../tests/test_imaging_startup.py) include that boundary. The recording, experiment and catalog retain the alternative and the metadata conflict. |

**Earlier pilot for comparison**

**I00 · 29 December 2026 · exploratory run.** The best-supported assignment is the **+407 ms startup peak for TIFF page 1** and the **+1,903 ms first regular upward crossing for page 4**. Time zero is the first nonempty LabVIEW sample. Page IDs start at 1. This is a proposed correspondence for this recording only. [Timing plot](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-clock-origin-20261229-v1/imaging-top-clock-origin-20261229-v1.png>) · [Legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-clock-origin-20261229-v1/imaging-top-clock-origin-20261229-v1-legend.md>) · [Run record and input identities](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/manifest.json>) · [Executed steps](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/stages.json>).

**1. Behavior clock.** The raw camera and tracking files have 7,285,428 matching, consecutive receipt IDs. Applying the existing [capture fit](../../src/classical_conditioning/preprocessing/frame_clock.py#L49) after its 13,999-row startup skip gives a reference at FrameID 1,061,076 (epoch 1,725,974,898,485 ms), 1.423380287 ms per native frame or 702.553 Hz. All 12 stable checkpoints pass. The largest absolute elapsed residual was 0.464 ms and the largest checkpoint epoch discrepancy 1.235 ms. Peak arrival delay was 122.375 ms. The final 32 rows exceed the allowed trailing support. The [clock record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/behavior.json>) distinguishes receipt, estimated capture and [700 Hz interpolation](../../src/classical_conditioning/preprocessing/uniform_tracking_grid.py).

- All [280 onset and end edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/behavior-edges.csv>) for 74 cues and 66 reinforcements have native tracking and grid support. [Cue intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/cue-grid-support.csv>) contain no missing grid indices or weak geometry rows. The raw clocks were checked using the current readers and preprocessing functions. This does not certify the full top protocol, outcomes or true exposure times.
- Searching raw camera receipt times instead would select a different first frame for 273 of 280 edges, by up to 41 frames at CS 22 onset. The [receipt comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/receipt-comparison.csv>) is a diagnostic. The [legacy join](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/synchronization.md#reconstruct-the-join-in-order>) also reconstructed times, using an inclusive endpoint that stretched the interval. Keep the current frame-ID model. A separate [check of all supported receipts](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/camera-wall-outliers.csv>) found 142 absolute-versus-elapsed excursions above 2 ms. The nearest is 303.6 ms from a logged boundary. These are outside the 12-checkpoint test. No missed exposures can be counted from these logs.
- With the provisional one-hour conversion the startup peak is 9.165 s after the first camera receipt but 12.790 s before the fitted capture reference. Preserve images outside support with no accepted behavior link. Do not extrapolate to the start or end of the movie. [Clock comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/corroboration.json>).

**2. Which marker belongs to page 1?** The [full recording replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/galvo.json>) checked all 10,410,311 feedback timestamps at 1 ms spacing. The [startup samples](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/startup-feedback.csv>) distinguish the candidate peak from taller transients and regular sweeps.

| Time after feedback started | Evidence | Interpretation |
|---|---|---|
| 405 ms | Backwards calculation from 4,896 ms minus 9 × 499 ms | Legacy estimate for page 1 |
| 407 ms | First positive peak passing the initial rule at local 14:28:05.695169 | Best observed marker for page 1, before the large transient |
| 947–948 ms | Sharp signal change after a plateau | Brightness step within page 2 |
| 1,903 ms | First strong regular crossing, followed by a local maximum at 1,913 ms | Page 4, where stable anatomy appears |
| 2,402 ms | First peak after skipping 1,000 retained values | Page 5 candidate in the stricter search |
| 4,896 ms | Peak preceding the first interval exactly equal to the floating-point median | Page 10 anchors the legacy reconstruction |

The [legacy code](<https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L244-L308>) is sensitive to floating-point equality. Integer milliseconds instead anchor at 2,402 ms with four backfilled times beginning at 406 ms. Both yield the same page numbering. Full-trace processing matters because short subsets can resolve tied peaks differently. All 120 [archived trial endpoints](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/trial-windows.csv>) for this recording coincide with strict peaks to the saved precision. This supports a historical timing convention without identifying the executed revision or proving the page assignment.

**3. Independent checks and limitations.**

- [Page hypotheses](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/origin-comparison.csv>) compare the same 20,870 regular crossings with 20,873 stored pages. If the last crossing belongs to the last page, the first belongs to page 4. Projecting back three mean periods of 498.745 ms gives 406.765 ms. Only 98 ms of feedback follow the last crossing. The last exposure duration is unresolved.
- The [page 2 row means](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/page-row-intensity.csv>) change most after 33–34 rows using 3-, 5-, 10- or 20-row averages on either side. An unsmoothed single-row comparison is noisy and peaks after row 56. The [left and right halves](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/verification.json>) support 33–34 rows. With uniform scan timing this gives 946.86–948.12 ms if the first regular return is page 4, versus 448.12–449.37 ms for page 5. This is a post hoc consistency check.
- [Image similarity](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/image-similarity.csv>) to mean pages 10–30 after spatial Gaussian smoothing at σ = 2 pixels is 0.027, 0.083, −0.013, 0.771 and 0.788 for pages 1–5. The transition at page 4 also appears without smoothing. No stable positive start peak was established for pages 2 and 3. Preserve their timing as unresolved.
- [PMT blanking](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-20261229-v1/pmt-comparison.csv>) brackets all 66 US events with either page 4 or 5 before rate correction. After correcting relative rate only, even page 6 brackets them all. The page 4 median margins of about −460 and +1,017 ms are closer to the recalled gate schedule than page 5's −959 and +518 ms. Firmware and absolute latency remain unverified. The local Settings.xml points to the 03 anatomical stack and was not used for timing.

**Review disposition.** Separate reviewers checked the behavior clock, legacy replay, acquisition anchors, combined evidence and plot. The saved checks distinguish estimates from observed samples and keep all early pages. Use page 4 as the pilot working hypothesis, retain page 5 for sensitivity and test the approach on another recording with a different startup. Preserve the deferred bout-timing question. No first-pixel phase, clock tolerance, image exclusion or general recovery rule is approved.

#### Behavior clock and first image for 20240910_03

**I00 · 29 December 2026 · exploratory run.** The first candidate for TIFF page 1 is the small peak at **+3,432 ms** (local 18:05:22.417174). The first regular upward crossing at **+3,930 ms fits page 2**. Page numbers start at 1. Times run from the first nonempty LabVIEW sample. Preserve the 02 comparison above because the two movies start differently. [Plot](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-clock-origin-03-20261229-v1/imaging-top-clock-origin-03-20261229-v1.png>) · [Legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-clock-origin-03-20261229-v1/imaging-top-clock-origin-03-20261229-v1-legend.md>) · [Run record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/manifest.json>) · [Pilot calculations](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/pilot-stages.json>) · [Cross-checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/verification-stages.json>).

**1. Behavior capture and receipt.** Reuse the [existing behavior clock](../../src/classical_conditioning/preprocessing/frame_clock.py) and [700 Hz interpolation](../../src/classical_conditioning/preprocessing/uniform_tracking_grid.py). The [camera and tracking check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/behavior.json>) finds 7,186,553 consecutive matching IDs. The native fit gives 702.55294 Hz with reference ID 45,117 at epoch 1,725,987,938,725 ms. There are 7,171,198 supported native samples and 7,145,139 grid rows. All 280 [edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/behavior-edges.csv>) of 74 cues and 66 reinforcements have support on both clocks. No weak or missing grid rows within cues. The [first receipt at or after the logged event](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/receipt-comparison.csv>) differs from the estimated first capture at 264 edges, by up to eight frames. Receipt grouping can explain this discrepancy. Do not replace capture time with arrival time.

**2. Which galvo marker?** The [full replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/galvo.json>) checks all 11,540,482 timestamps at 1 ms spacing. The [initial signal](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/startup-feedback.csv>) is already positive. Its peak at +3,432 ms has prominence 0.061118 in recorded units and starts a descent like the next sweep. The first regular return crosses at +3,930 ms and peaks at +3,931 ms. Projecting one measured period back gives +3,431.255 ms. The [first page already resembles later anatomy](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/image-similarity.csv>) with r = 0.647 against mean pages 10–30 after spatial smoothing at σ = 2 pixels. The brightness step seen in 02 is unnecessary here.

- The [legacy join](<https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L244-L351>) skips 1,000 retained values after the startup peak. Its first strict peak at +5,427 ms fits page 5. Exact equality with the median interval in the floating-point replay anchors at +6,425 ms, page 7, then backfills six intervals of 499 ms to +3,431 ms. Integer time instead anchors at page 5 with the same backfilled start.
- [Return-by-return comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/returns-and-peaks.csv>) finds 23,128 strict peaks. The last return at +11,540,402 ms has only 79 ms of feedback left and too little subsequent fall for the strict prominence threshold. The replay yields 23,132 time labels for 23,133 stored pages **before** any camera trim. Preserve the terminal mismatch separately. No archived 03 trial windows were found in the [historical check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/corroboration.json>). This calculation cannot establish that the legacy join ran successfully.

**3. Drift, overlap and cue coverage.** The [whole-movie scan](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/scan.json>) verifies every page header and all 140 earlier sample windows. [Detected dark intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/gate-check.csv>) use row maxima below 200, a 50 ms bridge and an 800 ms minimum. There are 66 complete intervals and one further low-signal interval from page 20,499 plus 226 of 398 rows to EOF. Its cause is unknown. The latter is excluded from the drift fit.

- The fitted PMT midpoint offset relative to the logged US changes by −43.365 ms/h (−121.68 ms over 2.806 h), close to −43.938 ms/h for 02. Fitting the first 33 matched pulses predicts the next 33 with 2.11 ms mean absolute midpoint error versus 65.13 ms with a constant offset. [Per-event evidence](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-landmarks.csv>) · [Rates and comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/generalization.json>).
- The [page alternatives](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/origin-comparison.csv>) put all 66 pulses inside blanking with either page 2 or 3 before correction. Page 4 also does so after correcting the rate. For page 2 the corrected median start and end differences are −460 and +1,016 ms. For page 3 they are −959 and +518 ms. These are signed offsets to the corresponding logged pulse edges.
- With the provisional one-hour conversion the initial marker precedes the fitted behavior reference by 16.308 s. With page 2 and rate correction, [20,465 complete intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/verification.json>) on pages 34–20,498 fall within native camera support. The late low-signal transition falls 89 ms before the last supported capture on raw timing or 33 ms after it if the slope is extended about 56 s beyond the last US. This is diagnostic only. Keep the unsupported ends unlinked.
- [Whole-cue sensitivity](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/cue-coverage.csv>) uses the common camera and US timing range, page-2 rate only, and complete pages inside each cue under **both** page 2 and page 3. Of 1,332 such pages, 113 overlap darkness, leaving 1,219 clear. CS1–34 each retain 18, CS35–74 retain 15–16. All 444 earlier sampled pages are clear. A further 148 pages have differing boundary membership. CS74 extends 902 ms beyond the last US. Also requiring agreement with page 4 leaves 1,145 clear. Account for unequal observation time before comparing cue responses.

#### Startup detection across 15-plane top recordings

**I00 · 29 December 2026 · exploratory run.** Can galvo startup alone propose the first regular return's TIFF page across settings? The [review helper](../../scripts/reviews/imaging_origin.py) and [tests](../../tests/test_imaging_origin.py) separate the integer page proposal from absolute timing. The [executed stages](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/top-stages.json>) compare all 34 main Top recordings from the [settings inventory](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/recordings.csv>). The other 32 exclude both 20240910 pilots. This extends the startup check only. Full behavior and whole-movie checks remain recording-specific.

1. Use all strong [rising returns](../../scripts/reviews/imaging_feedback.py) in acquisition order. Estimate cadence per recording. Select a unique longest regular train and use the contiguous feedback segment containing its start. Reject a return-clock reset, ambiguous train, discontinuity inside the train or evidence of two or more earlier strong crossings in that same prefix. A prior attempt with fewer crossings could escape detection. In 20240909_01 use the segment starting at sample 137,052 (zero-based), preserving evidence of earlier attempts.
2. Keep the first of consecutive equal readings and find the first local maximum with height ≥0.5 and prominence ≥0.05. Propose **1 + round((first regular crossing − startup peak) / measured mean period)**. Check adjacent page numbers, peak residual, threshold sensitivity and image content. Use measured returns for intervals. Treat projections outside them as diagnostics. Keep pages with missing times.
3. Compare against page count and pre-existing PMT candidates **after** the proposal. Estimate relative rate on the first half of each recording's matched US events. For later pulses compare median absolute deviations across both edges from the assumed −500/+1,000 ms margins. Keep the epoch fixed and use the same rate for each page alternative. Descriptive comparison only. Later pulses are held out of rate fitting only. The earlier PMT analysis already used these recordings.

| Comparison | Both pilots plus other recordings | Other recordings only |
|---|---:|---:|
| Startup agrees with earlier PMT candidate | 34/34 | 32/32 |
| Last-return-to-last-page rule agrees | 19/34 | 17/32 |
| Largest early increase in image similarity agrees | 16/34 | 15/32 |
| Matched / logged US | 2,196/2,219 | 2,064/2,087 |
| Later matched US | 1,099 | 1,033 |
| Proposed page closer to assumed margins than either neighbor | 34/34 | 32/32 |

[Per-recording estimates](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/top-origins.csv>) · [Later edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/top-late-gates.csv>) · [Input checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/top-source-checks.json>) · [Guarded replay and summary](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/generalization.json>).

- The first regular return maps to pages 2, 4, 5 and 6 in 6, 16, 10 and 2 recordings respectively. Fifteen movies have a nominal extra page beyond the last return. Their feedback continues for 265–481 samples after it compared with 5–251 for the other 19. This post hoc separation does not explain the final exposure. The period is about 498.745 ms except for 20240416_01 (625 × 438, 548.744 ms).
- In the other 32, median absolute deviations range from 12.77 to 32.37 ms for the proposal, 511.53 to 577.33 ms one page earlier and 468.99 to 520.30 ms one page later. Both proposed and later assignments bracket every matched pulse before correction. US44–66 in 20240911_02 have invalid TIFF headers in their windows. Preserve all 23 as unmatched. These data support a page hypothesis conditional on the recalled blanking margins. They do not measure absolute timing accuracy.
- Prominence values 0.03 through 0.06 tested in 0.01 increments preserve the proposals. At 0.07 and 0.10 the results change for 20240910_03 and 20240919_03. In 20240411_01, 20240920_01 and 20240920_03 the first peak lags projection by about 56 ms. An earlier abrupt signal change is close to projection there, but using the first abrupt change fails by about 1.87 s in 20240911_02. Do not use any one peak as a universal exposure timestamp.

**Review and next step.** Separate reviews checked the legacy and current methods, 03 clock and page evidence, cue support, generalization, the multiple-attempt safeguard and plot. The guarded replay preserves all proposals. Keep the existing behavior pipeline and use the candidate plus alternatives for exploratory whole-cue support. Absolute phase, visit identity and acceptance criteria remain open.

**Author decision · 29 December 2026 · top exceptions deferred.** Close the exploratory acquisition and startup comparison for the 15-plane top folder here. Skip the following investigations in this pass and move to the 15-plane bottom folder. Preserve the [34 recording results](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-clock-origin-03-20261229-v1/top-origins.csv>), unresolved flags, raw evidence and current cohort membership. This decision sets work order only.

- Leave the different cadence of 20240416_01, the earlier attempts in 20240909_01 and the damaged TIFF windows in 20240911_02 for later. US44–66 in the last recording remain unmatched.
- Defer exact phase checks for 20240411_01, 20240920_01 and 20240920_03 (roughly 56 ms between peak and projection). Preserve the prominence sensitivity of 20240910_03 and 20240919_03. No detector tuning or additional exception runs in this pass.
- Retain measured cadence, restart checks and missing intervals in the shared method. No new exclusions, accepted absolute timestamps or production release. Full behavior and movie checks remain specific to the two top pilots. Visit identity, individual bout timing and four-plane JC remain deferred.

#### 15-plane bottom acquisition and synchronization

**I00 · 29 December 2026 · exploratory run.** Continued with the main `2024 10_Delay 2-P 15 planes bottom part` folder. All ten recordings in the [survey](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/recordings.csv>) were retained, four labeled Delay and six control. The [run manifest](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/manifest.json>) binds raw file identities, executed stages, tests and retries. The [existing startup detector](../../scripts/reviews/imaging_origin.py) ran unchanged before sampling the TIFFs. The [PMT method](../../scripts/reviews/imaging_blanking.py) used each recording’s measured cadence. Estimates are descriptive, with no change to behavior acquisition or inclusion.

**First image and behavior in 20241016_02.** The first recording in chronological order was the full pilot. The [observed peak](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/galvo.json>) is at +384 ms after feedback starts. The first regular crossing at +1,880 ms fits page 4, giving a projected start of +383.765 ms. Replaying the legacy join backfills to about +383 ms and leaves 21,201 labels for 21,202 pages before any camera trim. Keep the final page unresolved. The peak precedes the fitted camera reference by 18.324 s under the provisional one-hour conversion.

- The [behavior fit](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/behavior.json>) and [repeat check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/behavior-recheck.json>) agree. All 280 [event edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/behavior-edges.csv>) have native and 700 Hz grid support. Tracking lacks only the final camera ID, outside fitted support. The [full movie](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/pilot-scan.json>) confirms all 140 sampled windows, 66 complete dark intervals and one censored low-signal interval at the end.
- [Camera and image support](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/pilot-verification.json>) covers 20,785 complete page intervals (38–20,822) at the page-4 rate. Under both page 4 and 5, after clipping to the camera and US timing range, 1,332 complete pages fall inside the 74 cues. Removing 114 pages overlapping darkness leaves 1,218 clear. CS74 extends 871 ms beyond US66. No accepted absolute timestamps.

**Bottom comparison.** The [clock table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/clock-summary.csv>) compares startup and count-based assignments with the PMT candidate estimated from four early midpoint offsets. The [event audit](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/clock-landmarks.csv>) uses raw feedback and TIFF windows with ten pages of padding. Only the pilot received a full behavior and movie check.

- The startup rule agrees in 8/10 recordings and the last-return-to-last-page rule in 4/10. In 20241017_03 and 20241021_01 the first qualifying peak belongs to the first regular return itself. The unmodified algorithm suggests page 1 in both, while the PMT candidates are 2 and 5 respectively. Keep both origins unresolved. In 20241020_01 page 2 leaves a nominal extra return beyond storage. Flag these discrepancies and skip exception-specific investigation this pass.
- All 660 logged reinforcement pulses have a unique complete interval in their windows. The [PMT candidate and the following page](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/origin-comparison.csv>) both bracket 660/660. The startup proposal alone brackets 582. The assumed −500/+1,000 ms margins favor the PMT candidate, with no independent absolute reference.
- [Independent verification](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/verification.json>) gives median drift −54.73 ms/h across recordings (range −57.59 to −41.18). Fitting each recording’s first 33 midpoint offsets predicts the later 33 with lower mean absolute error in all ten. The median of those errors is 5.49 ms versus 83.47 ms with a constant offset. The largest absolute full-fit residual is 67.31 ms. These are relative clock checks.
- [Cue coverage](<../../../Processed Data/paper-behavioral-reanalysis/imaging-bottom-clock-origin-20261229-v1/cue-coverage.csv>) uses the common full pages for the PMT candidate and one page later within US timing support. Of 13,341 common pages in 740 cues, 476 overlap threshold-defined darkness and 12,865 remain. These counts are conditional on that pair and do not resolve competing startup estimates. Only 20241016_02 also has verified camera support. Preserve the observed coverage per cue, including control cues with dark overlap.

**Review and scope.** Separate reviewers checked the top deferral, bottom sources and startup estimates, behavior fit, PMT drift and cue coverage. Keep the current exceptions flagged without tuning the method. Actual plane visits and absolute phase remain open. See the [CA8 comparison](#15-plane-ca8-acquisition-and-synchronization). Four-plane JC and individual bout timing remain deferred.

### 15-plane CA8 acquisition and synchronization

**I00 · 29 December 2026 · exploratory.** The [execution record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/manifest.json>) covers the main CA8 folder. The [clock table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/clock-summary.csv>) keeps all 16 recordings, including the two without a fit. The [catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/imaging-records.tsv>) retains the 13 Delay and three control labels. We used the existing behavior pipeline and measured each recording’s scan period. We made no change to the cohort or production clock.

**First image in 20241015_01.** I chose the first straightforward case in date order with a balanced count of regular returns and stored pages. This makes a useful implementation check and limits generalization to harder cases. The [startup evidence](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/startup-feedback.csv>) places the peak at +3,577 ms from feedback start. With a 430.496 ms period, the first regular return at +5,299 ms fits page 5 and projects page 1 to +3,577.018 ms. This assumes the peak begins an image. The [legacy replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/galvo.json>) backfills from a later reference to +3,581.998 ms and assigns 25,788 labels to 25,789 pages. Preserve the difference. Equal page counts alone cannot identify the first image.

- Under the provisional one-hour conversion the peak precedes the fitted camera reference by 6.221 s. The [pilot verification](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/pilot-verification.json>) covers 280 [behavior edges](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/behavior-edges.csv>) and supports complete page intervals 16–24,099 under the candidate fit. The [full movie check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/pilot-scan.json>) verified all 140 sampled windows. The [dark intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/pilot-gates.csv>) include an unexplained 9.200 s interval before US 1 and a censored terminal interval. Do not assign the extra interval to a reinforcement.
- Across 74 cues, pages common to the PMT candidate and the next page total 1,575 after limiting support to the behavior clock and matched US span. Of these, 140 overlap darkness and 1,435 remain clear. Adding a third candidate reduces this to 1,361. Only this pilot has a whole-movie and native behavior check.

**Does a relative rate improve on a fixed offset?** In 15 linked logs the [landmark audit](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/clock-landmarks.csv>) retains all 980 US events. Windows centered on the galvo proposal with ten pages of padding covered 849. The first four unique complete PMT midpoints supply a page candidate using the assumed +250 ms midpoint offset. We required at least six bracketing events for a rate. Seven recordings have complete US coverage and seven partial. The [independent check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/verification.json>) finds 788 events in 14 fits, with median drift −50.23 ms/h (range −102.70 to −40.40). The PMT midpoint shifts earlier relative to logged pulses. For all 14, fitting the first half of each series and predicting the second half reduced mean absolute error. Median recording errors were 12.06 ms with a linear rate and 73.96 ms with a constant offset. These are conditional comparisons within recordings.

**What remains uncertain.** Galvo and PMT page proposals agree for the 14 fitted recordings. The [adjacent-page comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/origin-comparison.csv>) brackets all 788 fitted events at either the PMT candidate or one page later. The same events informed selection and the galvo estimate centered sampling. Absolute page phase remains open. Signed excess returns alone cannot locate or establish missing images. The [cue table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/cue-coverage.csv>) supports 898 of 1,100 logged cues under those two origins. It records 122 windows beyond the TIFF, 10 outside the return train, 68 without a fit and two outside matched US support. Of 18,156 complete common pages, 1,069 overlap threshold-defined darkness and 17,087 remain clear.

**Deferred without exclusions.** Only three events pass the bracket check for `20241002_02`. For `20241022_02`, imaging `2p-11` and behavior `2p-1` remain [separate identities](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/imaging-sources.tsv>). Retain the short prefix in `20241003_02` and the partial windows without tuning to exceptions. Independent reviews covered source identities, clocks, pilot support and the catalog. Leave JC, absolute phase and bout-level timing deferred.

**Visit review.** The [pilot reconstruction](#plane-reconstruction-for-20241015_01) compares logged plane changes with the [planned relative depths](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/imaging-protocols.tsv>) for the balanced pilot, preserving their source rows and the uncertainty in both clocks. Fifteen linked CA8 logs have candidate 15-position schedules at 5 µm intervals. Six of these recordings have no plane rows in the survey. Keep planned positions, observed movements and image-supported visits separate. Start with whole cues and flag missing support before any anatomical assignment.

**Standing catalog rule.** Update the [fish and experiment catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/Historical experiment and fish inventory - paper memberships.xlsx>) with every acquisition, timing, protocol, identity or disposition change. Maintain one entry per main acquisition linked by full key and retain other source locations and notebook evidence separately. Follow the [shared procedure](../../docs/project-maintenance/analysis-and-paper.md#maintain-the-fish-catalog).

### Plane reconstruction for 20241015_01

**I00 · exploratory comparison · 29 December 2026.** The movie supports the order of the two scheduled sweeps. Returning to a commanded position did not guarantee the same optical section. Use a visit identifier and retain the evidence for each cue. A nominal slot alone cannot identify neurons across passes.

[Visit pairs](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/visits.csv>) · [All 74 cues](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/cue-depths.csv>) · [Image changes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/scheduled-steps.csv>) · [Drift checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/drift-changes.csv>) · [Run record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/manifest.json>) · [Reader and tests](../../scripts/reviews/imaging_ca8_planes.py)

#### 1. Identify the source and reconstruct the schedule

The source is `20241015_01_delay_2p-7_mitfaMinusMinus,ca8E1BGCaMP6s_6dpf`. The [source inventory](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/imaging-sources.tsv>) matches the imaging and stimulus paths. The controller Python file explicitly names the same fish. The XML in **Imaging** points to fish 02 anatomy, so it cannot establish this fish’s functional settings. The local **Anatomical stack 1** has its own XML and rasters. The [notebook](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/imaging-notebooks.tsv>) names protocol 7. The number 101 is the survey identifier for the [matching text template](<I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Protocols/1.2. Protocols multiplane imaging 5 μm_no post-train/Delay 2P multiple planes_-1.0 s_2p_7.txt>).

- In the [acquisition repository](<I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon>), revision `4cefa24`, `0.0.13_Protocol maker_2P multiple planes.py` lines 31–35, 154–169 and 612 generate a permutation of zero-based IDs 0–14 and reuse it. The reference is ID 8. Recover this fish’s order from its text file rather than drawing a new permutation. For a given ID, planned Z in µm is 5 × (ID − 8).
- `C#/twoPhoton/twoPhoton/StimControl.xaml.cs` lines 235–269 and 337–394 timestamp serial events and handle negative trial numbers separately. A negative trial either enables or disables drift correction (L/R −1 or −2) or sends a relative Z step in mm through `Steps in Z.txt`. Its wait still counts. Positive rows produce cue-only, paired, or reinforcement-only stimulation. The stimulus log contains 74 Cycle and 66 Reinforcer rows. It has no continuous Z readback.
- The [135 protocol rows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/protocol.csv>) contain 100 stimulus rows, four switches and 31 nonzero scheduled steps. For example, line 24 sends −25 µm. Line 27 adds +30 µm, reaching +5 µm. Line 31 adds −45 µm, reaching −40 µm. Each group in the two sweeps spans two cues. CS 1–4 are at nominal reference, CS 5–34 form pass 1, CS 35–44 are at nominal reference and CS 45–74 form pass 2. Line 80 returns to reference. Correction is enabled for CS 1–4 and 35–42. CS 43–44 follow deactivation.
- For step timing we compared 99 successive stimulus intervals. Anchor paired trials on the cue. For US-only rows subtracting 0, 175 or 500 ms from the logged US onset gave mean absolute interval discrepancies of 158.71, 103.91 and 2.79 ms respectively. The 500 ms choice is an exploratory reconstruction of command timing. It does not change the recorded behavior events or identify the loaded firmware. Interpolate the command estimate from adjacent active rows and their scheduled waits. The [clock](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-clock-origin-20261229-v1/pilot-verification.json>) still has adjacent page candidates.

#### 2. Read this fish’s sequence

Slot is the one-based order of the visit pair within each pass. Each slice column gives the two independent cue estimates in time order. Indices start at zero in the **88-slice saved stack**. Positive nominal steps generally lead to smaller indices. Keep the signed convention regardless of anatomical orientation.

| Slot | Planned Z (µm) | Pass 1 CS | Matched slices | Pass 2 CS | Matched slices |
|---:|---:|---|---|---|---|
| 1 | -25 | 5, 6 | 60, 61 | 45, 46 | 63, 63 |
| 2 | 5 | 7, 8 | 34, 34 | 47, 48 | 36, 36 |
| 3 | -40 | 9, 10 | 74, 74 | 49, 50 | 80, 78 |
| 4 | 0 | 11, 12 | 38, 38 | 51, 52 | 43, 43 |
| 5 | -30 | 13, 14 | 64, 66 | 53, 54 | 69, 69 |
| 6 | -15 | 15, 16 | 53, 54 | 55, 56 | 57, 58 |
| 7 | 25 | 17, 18 | 16, 14 | 57, 58 | 19, 18 |
| 8 | 30 | 19, 20 | 10, 10 | 59, 60 | 14, 14 |
| 9 | -5 | 21, 22 | 45, 45 | 61, 62 | 45, 45 |
| 10 | -20 | 23, 24 | 58, 58 | 63, 64 | 63, 63 |
| 11 | 10 | 25, 26 | 34, 34 | 65, 66 | 36, 36 |
| 12 | -35 | 27, 28 | 76, 76 | 67, 68 | 77, 77 |
| 13 | 15 | 29, 30 | 32, 32 | 69, 70 | 34, 33 |
| 14 | 20 | 31, 32 | 27, 27 | 71, 72 | 27, 27 |
| 15 | -10 | 33, 34 | 53, 53 | 73, 74 | 54, 54 |

The [six-page movie ledger](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/movie-blocks.csv>) covers all 25,789 pages and preserves missing evidence. The first regular return is provisionally page 5. We retain only whole unmasked six-page blocks for tracking, including 3,899 such blocks. A change score compares the six preceding pages with the six starting at a candidate page after spatial filtering and normalization. We used the strongest local change around each projected command, then compared the median matched slice on either side outside the immediate boundary. The 31 candidates fall 2–5 pages after projection under page 5. Every sign agrees with the command, including the return. Each peak exceeds the maximum in an earlier 72-page comparison window. These earlier windows sometimes have fewer usable samples because of PMT blanking. The windows are exploratory and local. They cannot establish exact motor latency, exclude uncommanded movements or resolve page phase.

#### 3. Reproduce online drift correction

The [raw stack audit](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/anatomy.csv>) verifies all 95 raw files and their five repeats per level. In `4cefa24:Image several planes.py` lines 49–79 the controller drops the last file and trims three at each end. Every saved slice equals the five-frame mean of raw file **index + 3**, covering files 3–90. File order was implicit in the old glob. Numerical comparison verifies it here. The first 84 saved slices form 28 consecutive triples. Their means cast to float32 and spatially median-filtered at 3 × 3 exactly reproduce the binned reference. Online bin b is centered on saved slice 3b + 1 and raw file 3b + 4. A nominal 1 µm reference increment does not establish micrometre accuracy.

1. `Image several planes.py` lines 105–122, 188–213 and 247–312 set a geometric reference bin of 13, enable polling and append the drift log while recreating the plane file. Four header/zero pairs in the drift log do not establish four recorded imaging sessions. The 39 numeric rows in the two files agree on TIFF counts and bins.
2. `my_parameters.py` and `my_functions.py` lines 81–153 and 191–256 read 79 recent pages in reverse order, screen intensity within 6% of the mean, reject three at each end, find a run of 42 and use its inner 40. They median-filter the average and correlate a cropped template against the 28 bins. The first search is broad. Subsequent searches use the previous winner ±5 bins. The recorded XY pair takes horizontal maxima in the first two correlation rows. It is unsuitable as a 2D translation.
3. The bin **before** correction implies a request of 3 × (bin − 13) µm clipped to ±5 µm. The Python controller writes nonzero requests to a shared text file. It logs the request without measuring achieved Z. The [SciPy replay](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/drift-replay.csv>) reproduces all 39 bin and XY entries and all command values. The recorded bin of 13 is a drift reference, unrelated to permutation ID 13 or slot 13.
4. The legacy reader starts the first raster at byte 156, six bytes before the TIFF strip at 162. Correcting only the offset in the sequential replay gives 34/39 matching bins. At TIFF count 13,180, a prior bin of 18 constrains the search to 13–23. Bin 14 wins locally (0.499, +3 µm), whereas a full search favors bin 11 (0.525, −5 µm). Retain the original commands when reconstructing history. Use the true strip address for new measurements.
5. The first 27 drift observations precede pass 1. The next 12 fall between the sweeps. There are 16 nonzero requests and 23 zero rows. Searching the following 96 pages finds a local change in the expected direction for each nonzero request. The median absolute before/after separation is four slices, versus zero after zero requests. Changes of at least two slices also occur after 3/23 zeros (15/16 nonzeros). All zero rows came from the first period. A local maximum alone is insufficient to identify a move. These post hoc search widths are specific to this review.
6. The page count is a poor proxy for dispatch. Within the two stretches 34/37 count intervals map to less than the controller’s 60 s waiting time (median 58.978 s). In the second stretch the candidate change lags grow from 13 to 78 pages. Buffering or delayed image availability is plausible. Exact delays remain unknown. CS 37 and CS 39 contain candidate changes at pages 13,339 and 13,904. CS 39 has a clear early/late difference (47 to 42). CS 37 is weaker (41 to 42). Preserve both flags.

#### 4. Distinguish the legacy versions

See the [source inventory with revisions and blob IDs](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/source/inventory.tsv>), [historical walkthrough](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/synchronization.md>) and [controller source hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/extraction.json>). Chronology identifies variants. Actual use needs evidence from the recording.

| Source family | What it did | Consequence for this recording |
|---|---|---|
| 2Photon `4186d8e`, `f944b57` | Python generated plane permutations. The latter repeated a sequence. | Do not regenerate the pilot order from an unseeded random draw. |
| 2Photon `04062ea`, `4cefa24`, `86978fa`, `8d28e87` | Geometric reference, revised geometry allowing extra slices, different 10 µm settings, then a first-image reference with 120-frame and 120 s settings. | `4cefa24` names this stem and fits the evidence. It uses 5 µm, 80 nominal frames and 60 s. These matches identify a reproducible algorithm, without proving the exact running build. |
| Analysis `b0dfcb3` lines 3624–3651 and [retained settings](../../legacy/modules/my_experiment_specific_variables.py#L3618) | CA8 points to the top folder and repeats the Delay key for Trace. The imaging copy I72 has the same conflict. I73 lines 1321–1362 lists a different path. | The 70 CS / 71 US assumptions conflict with 74 / 66. Never discard from these defaults. The separate imaging history contains no distinct February snapshot between the January and March versions in the [reviewed history](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/history.md>). |
| Notebook I39 cells 7 and 20, Sync matrix I45 lines 567–591, original I13 lines 278–284 and 826–842, January I14 lines 106–112 and 467–475 | The precursor notebook used a shorter post-cue window. The joins use positions in a list containing CS 5–34 followed by 45–74. For zero-based slot p, look up positions 2p, 2p+1, 2p+30, 2p+31. Failure could fall back to one sequence. | Slot 1 contains CS 5, 6, 45, 46. All 60 [archived trials](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/archive.csv>) have the expected CS start ID and group, and the trial counter runs by slot. Grouping by cue gives the intended visits. It cannot verify depth. |
| March I14 `dfae51bf` lines 178–182 and 377–421 | Builds a dictionary keyed by actual cue ID and looks up the same offsets as keys. | With the pilot IDs it would retain 45 of 60, omit 60–74 and put every retained cue in a different slot. Slot 1 would contain only 30 and 31. This code cannot explain the archive as written. |
| Motion I15 lines 643–669 and I16 lines 676–702 with I77 lines 1587–1630 | Match trial templates against stack slices using sliding correlation. Search broadly for the first pair and constrain later visits around the first pair’s median. | A biased first match can affect later estimates. This is a separate calculation from online drift correction. |
| Motion I17 lines 455–501, I78 lines 199–214, I81 lines 23–27 | Switch to flattened Pearson correlation. The settings crop 10 pixels from the reference border and 7 from the template. Allocate all slots using the first slot’s trial count. | For equal-sized 614 × 350 inputs the cropped vectors differ in length. Unequal slot lengths from March would also break this allocation. No evidence that this exact combination produced the file. |

The historical HDF5 contains 15 groups of four trials each. It assigns index 61 to 20 of the 60 templates. Its depth labels recover 13/14 and 12/14 successive directions. Rematching the saved templates to the verified stack independently recovers 14/14 in each pass. The [archive record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/analysis.json>) binds the path, size, sampled file hashes and runtime. The trial table binds the actual fields read. There is no execution record for this historical export, so the responsible revision remains unknown. No historical pickle was executed.

#### 5. Separate support for order from support for anatomical identity

We used the existing [translation-tolerant registration](../../scripts/reviews/imaging_visits.py) without protocol labels. The primary check uses the first six and last six clear pages per cue under both candidate origins, divided into four triplets. Use 3 × 3 spatial means, a 99.5th percentile cap, Gaussian scales 1.1 and 5, and ±30 pooled pixels in XY. Average the four slice score curves, retain the best index and flag weak separation from nonadjacent slices (<0.02), peak below 0.15, boundary hits, or differences greater than one slice between halves or methods. These exploratory flags do not authorize exclusion.

The [comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/summary.json>) tests ±12 pooled pixels, uncapped images with the original filters, full clear-window averages against all 95 raw planes with 4 × 4 pooling, and the archived templates. All four fresh methods recover 14/14 adjacent directions within each pass. The primary estimate places 27/30 consecutive pairs within one slice. The full-clear alternative gives 25/30. The two passes’ pair means differ by 0 to +5 saved indices. Slots 2 and 11, commanded to +5 and +10 µm, both match slice 34 in pass 1 and 36 in pass 2. Agreement in direction is compatible with overlapping sampled tissue.

Direct image comparison gives the same slot as best match for 15/15 second cues in each pass, dropping to 14/15 in pass 2 with the alternative. Between passes the first pass’s best match in the second pass has the intended slot for only 8/15 (9/15 alternative). The scans share a reference and are repeated measurements of one animal. These counts describe this pilot. They do not measure registration accuracy in other fish.

**Author clarification · 29 December 2026.** Keep signed Z offsets and stack indices. Dorsal versus deeper orientation is unknown. Preserve cue IDs, visible changes, alternative estimates and uncertainty. No automatic merging across passes, no new exclusion and no production acceptance. Independent reviewers checked the source variants, controller replay, image matching, archived groups and published catalog.

**Next comparison.** Test the same method on a second CA8 recording with a balanced count and a matching protocol. Validate its settings and movement logs separately. Leave the existing exceptions deferred. Compare visits before deciding whether a given optical section can be treated as a repeat.

### Four visits compared with anatomy in 20241015_01

**I00 · run · 29 December 2026 · imaging-ca8-visit-comparison-20241015-01-20261229-v1.** How closely does each field repeat when the protocol returns to the same nominal position? The selected visits are a strong repeat, two neighboring commands that matched the same slices and a sparse field. They are a deliberate comparison in one CA8 recording. They cannot estimate the success rate of plane revisits.

[Images and legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/ca8/20241015_01.md#four-visits-compared-with-anatomy>) · [Full cue fields](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/ca8/images/fields.png>) · [Between passes](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/ca8/images/between.png>) · [Visits 2 and 11](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/ca8/images/overlap.png>) · [Raw windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/windows.csv>) · [Execution and input hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/manifest.json>)

The [earlier comparison](#5-separate-support-for-order-from-support-for-anatomical-identity) sampled early and late triplets and pooled pixels. This [native sampling check](../../scripts/reviews/imaging_visit_comparison.py) averages all clear pages common to the two candidate origins for each of 16 cues. The same saved reference has 88 planes. Each cue has its own translation search within ±60 original pixels. We take the slice with the highest mean of the two cue scores, giving the cues equal weight. [All scores](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/scores.csv>) retain nearby alternatives. The [pair comparisons](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/pairs.csv>) use the two original functional means before alignment to anatomy, and separately the independently aligned means shown in the plate. The optimized correlations describe similarity in these fields. They provide no independent confidence interval or cell assignments.

| Visit | Planned Z (µm) | CS, first → second | Best saved slice, first → second | No translation r | Best XY r | Registered to stack r |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 1 | −25 | 5, 6 → 45, 46 | 60 → 63 | −0.099 | 0.849 | 0.794 |
| 2 | +5 | 7, 8 → 47, 48 | 34 → 36 | 0.114 | 0.632 | 0.608 |
| 11 | +10 | 25, 26 → 65, 66 | 34 → 36 | 0.111 | 0.611 | 0.592 |
| 3 | −40 | 9, 10 → 49, 50 | 74 → 77 | 0.054 | 0.426 | 0.386 |

1. **Visit 1** has the strongest repeat. Lateral translation changes the result substantially. The three-index difference in the [stack comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/visits.csv>) remains and CS 45 varies by method.
2. **Visits 2 and 11** give higher direct correlations with each other within each pass (0.916 and 0.891) than either gives with its own later visit. The earlier pooled comparison across all 15 positions preferred second-pass slot 13 for both. Preserve their event IDs. The image evidence alone cannot separate achieved depth, tissue motion and the controller’s adjustments.
3. **Visit 3** has little shared signal. For CS 49 and 50 the [earlier triplets](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/cue-depths.csv>) gave saved 80 and 78. The earlier full-window analysis gave raw 83 and 82, or saved 80 and 79. Both [native cue matches](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit-comparison-20241015-01-20261229-v1/cues.csv>) give saved 77. The raw series has three additional leading planes. Subtract three once, only from raw indices.

**Review and scope.** Independent checks covered the source windows, alternate registration, all eight joint maxima, catalog links and identity holds. The [recording atlas v02](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/study.md>) corrects the draft explanation of the raw offset and adds the separate archived depth comparison for 20240910_03. The image files are byte-identical across atlas drafts. The four raster views use the verified 1:DE typography as a reference, with enlarged headings and scores for microscopy. Visual review checked label separation, crop boundaries, consistent contrast and overlay order. The [render record](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v02/manifest.json>) holds the reference identities. Retain the reviewed draft for provenance.

**Proposed next check.** Test spatially separated landmarks on held-out clear frames before assigning an optical section across passes. Carry the validation to a second balanced CA8 recording after checking its own protocol and logs. Keep signed offsets, zero-based indices, ambiguous matches and the JC hold. No changes to behavior, eligibility or exclusions.

### Visit 1 landmark check in 20241015_01

**I00 · run · 29 December 2026 · imaging-ca8-visit1-landmarks-20241015-01-20261229-v1.** Does the high whole-field correlation at −25 µm also recover the same individual neurons? The [new image comparison and legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v03/ca8/20241015_01.md#visit-1-across-both-passes>) uses the 77 disjoint clear pages of the [four earlier cue windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/windows.csv>). This is a deliberately selected visit in one fish. The unit of the screen is a local fluorescence maximum. Multiple peaks can belong to one structure. No neuron count or population inference follows.

**Grouping and legacy evidence.** The first [four archived trial groups](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/archive.csv>) follow positional selection of CS 5, 6, 45, 46. Their historical index is 61 throughout. Template rematches give 59, 61, 61, 61. The March literal-key variant would give only CS 30 and 31 for this slot. No existing cell table establishes cross-pass identity. For comparison use the earlier translation search and the [legacy ROI alternatives](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/rois.md>).

**Method and result.** Detect local maxima in each cue separately. Estimate translation across the entire field before testing each pair. Require reciprocal nearest neighbors within four pixels, a four-pixel lead over alternatives and centered patch correlation ≥0.60, using a 31 × 31 pixel patch. Of 40 peaks in CS 5, 20 connect to CS 45. Twelve also recur through CS 6 and 46, with both paths ending at the same peak. None of the [sixteen displaced controls](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/shifted.csv>) closes that loop. The check is descriptive. All cues had already contributed to the earlier field comparison and the shifted controls do not estimate the error rate.

**Anatomical sensitivity.** Project the four locations into each saved slice 60–63. Require one common peak within 5 px and ≤5 px between adjacent slice peaks. [A, ID 1](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/candidates.csv>) is isolated, with r = 0.962 and 0.977 in the two across-pass comparisons. B, ID 2, lies in a cluster. With all pixels in the registration score only A passes. Omitting a box around A during registration selects B instead. Omitting the strip through A selects IDs 2, 11 and 14. These [alternative fits](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/alternatives.csv>) change every feature’s transform. They mask the score after filtering. All three retain the same 12 functional matches. With the box omitted, A falls just outside the rule at slice 61 (5.10 px). Equal early windows retain A, as do alternate page splits. Changing the detector threshold affects the candidate set. Treat A as a strong candidate, B as ambiguous and every identity as unresolved.

[Run and source identities](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/manifest.json>) · [Implementation](../../scripts/reviews/imaging_visit_one.py) · [Sensitivity](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/sensitivity.csv>) · [Image transforms](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/motion.csv>) · [Atlas publication](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v03/manifest.json>)

Independent review checked the source windows, feature coordinates, four-cue matches, exclusion controls, historical group selection and source revisions. Visual inspection checked the common crop, fixed markers and rotated coordinates against the individual cue averages. The figure follows the approved 1:DE typography as the closest reference, with enlarged headings for microscopy, no coordinate axes and a wider intensity range than the previous plate. The earlier atlas v02 remains a verified input. Preserve both versions.

**Follow-up.** The [A](#candidate-a-through-the-anatomical-stack) and [B](#candidate-b-through-the-anatomical-stack) tests are complete. Keep the 15 positions, events and both passes distinct. A second balanced CA8 case and the JC hold remain unchanged.

### Candidate A through the anatomical stack

**I00 · run · 29 December 2026 · imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1.** Does tissue outside A predict its position across passes? Could a second structure in the same XY column explain a match? We used the [originally selected peak](#visit-1-landmark-check-in-20241015_01), the original four cues, all 77 disjoint clear pages and all 88 saved sections from the fish’s own stack. This is post-selection evidence in one recording. No new exclusions or confirmed cell IDs.

[Images and interpretation](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v04/ca8/20241015_01.md#candidate-a-through-the-anatomical-stack>) · [All 88 sections](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v04/ca8/images/a-all.png>) · [Methods](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v04/methods.md#candidate-a-method>) · [Producer](../../scripts/reviews/imaging_candidate_a.py) · [Run record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/manifest.json>)

1. **Verify the source.** Each saved section equals the mean of five raw images at file index z + 3. The legacy helper at 4cefa24 (`Image several planes.py` lines 55–77, `my_parameters.py` lines 26 and 44) labels a summed projection as a maximum and saves the full stack before binning and filtering. Use the individual unbinned sections to inspect A. The 0.001 mm setting describes a nominal step only. Preserve zero-based indices, signed commands and unknown anatomical direction. [Original file mapping](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/anatomy.csv>) · [Source hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-planes-20241015-01-20261229-v1/extraction.json>).
2. **Follow one position.** Fix the center at native row 180, column 169. The six-pixel-radius mean peaks at 51, whereas its difference from the 15–23 px annulus median peaks at 61. The latter remains at 61 with radii 4 and 9 and the alternate annulus. In slices 44–68 the local 3D maxima occur around 51, 56 and 61 with the primary smoothing, and 50, 56 and 60 with stronger smoothing. The detector finds a single local peak within 25 px on each of slices 58–65. At other depths this column contains several bright structures. [Per-slice values and repeats](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/profile.csv>) · [3D peaks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/axial_lobes.csv>).
3. **Exclude A before fitting.** In both inputs remove rows 136–207 before filtering, then use two disjoint neighboring strips and a ±40 px translation search. Compare with the prior masks applied after filtering. Spatial support and Gaussian scales also changed. The two across-pass errors are 1.41 and 1.00 px with all pages. Using both neighboring strips, splitting both the functional images and anatomical repeats in alternating positions, then reversing, gives a maximum fixed-center error of 2.83 px over slices 60–63. Relative to re-detected peaks in the test anatomy, the maximum is 3.61 px. Using only the lower strip increases the maximum fixed-center error to 5.66 px. [Across passes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/across.csv>) · [Per-cue predictions](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/predictions.csv>).
4. **Compare depths without using A.** The best individual sections are 59, 62, 61 and 61 in CS order 5, 6, 45, 46. The [two-cue averages](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1/slice_scores.csv>) favor 60 and 61. The earlier full-field estimates were 60 and 63. Closely competing scores, split sensitivity and search boundaries in the earlier region preclude exact depth assignment. The new comparison supports a recurring lateral feature near 61. It cannot settle individual cell identity or Z displacement.

Independent reviewers checked the source and 440 contributing anatomical images, the profile, alternative fits and raw cue predictions. The [study revision](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v04/manifest.json>) uses the 1:DE type reference and the prior microscopy intensity scale. Visual review checked fixed ticks, field orientation, side views, numeric axes and masked prediction centers. Earlier atlas v03 remains a direct dependency.

**Follow-up.** The [independent exclusion for B](#candidate-b-through-the-anatomical-stack) demonstrates a competing peak. Keep identities open.

### Candidate B through the anatomical stack

**I00 · exploratory review · 29 December 2026.** Can repeated fluorescent peaks be assigned to the same neuron across Visit 1 in CA8 recording 20241015_01? We held out the tissue around the preselected [second peak](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/candidates.csv>) and asked how well the surroundings predicted its position. Both the detector and this validation test are new. This is a within-recording comparison after candidate selection. It cannot establish a population error rate.

[Five images and legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/20241015_01.md#candidate-b-through-the-anatomical-stack>) · [All 88 sections](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/images/b-all.png>) · [Method and code](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/methods.md#candidate-b-method>) · [Numerical run v2](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2/manifest.json>) · [Catalog evidence](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/candidate-b-depth.tsv>)

- **Source and working choices.** The original four-cue test yielded one section, saved 63 (raw index 66), at row 491, column 193. Use that point for the primary test. Preserve the [alternative point](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/alternatives.csv>) at slice 60. Use the same 77 clear pages and 440 contributing anatomical images as for A. The 6 px radius, 15–23 px ring, ±40 px translation limit and 5 px comparison rule are exploratory settings. The historical controller used binned planes. The stack data here use individual unbinned sections.
- **Observed.** The original central mean and local contrast peak at 61. Enlarging the radius moves the contrast maximum to 60. Five peaks are detected within 25 px on 61. The full functional comparisons miss by 0.00 and 1.41 px. With the original point on 63, alternating training and test pages yield errors of 5, 4, 5 and 5 px for CS 5, 6, 45, 46. [Profile](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2/profile.csv>) · [Direct comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2/across.csv>) · [Positions](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2/predictions.csv>).
- **Counterevidence.** One side contributes 106 reference rows and the other only 7 after the shift margins. The latter alone misses by 12.08 and 7.21 px. The best two-cue depths are 60 and 61 using all pages. Reversing the alternating split gives 57 for both. In that split two local peaks at 60 and 63 prevent a unique comparison for eight of sixteen cue-by-section entries. At CS 45 the closer peak changes when the reference point changes. Neither the original field alignment nor the new fit satisfies the four-section continuity check. [Competing peaks](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/images/b-choice.png>) · [Depth scores](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2/slice_scores.csv>).
- **Decision for this review.** Retain A and B as examples of easier and harder matches. Do not assign common cell IDs or infer physical drift from the preferred slices. Close this diagnostic and return to event and image identity. A second CA8 case and the four-plane JC hold remain separate.
- **Review and provenance.** Independent reviewers checked the raw indexing, original selection, rival peaks, split omissions, archived assignments and the distinction from the controller. A first attempt failed its final metadata readback because JSON converted the band tuple to a list. Its prewritten status cannot attest completion. The corrected v2 run completed with all eight numerical and image payloads identical. Use only v2. The [v05 atlas](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/manifest.json>) preserves the earlier images and uses the same 1:DE typography and microscopy scale. The [v07 catalog](<../../../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v10/manifest.json>) extends the reviewed inventory with B. No exclusions, membership changes or behavior changes.

### Controller and firmware evidence for 20241015_01

**I00 · run · 29 December 2026.** The [source walkthrough and timing comparison](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v03/methods.md#controller-and-firmware-comparison>) extend the earlier PMT audit. The [source hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/revisions.csv>) distinguish C# projects and seven gated sketch revisions. C# 4cefa24 and 4f0744e have the same nested StimControl source. At 8d28e87 the nested project replaces the explicit LR = −2 drift-disable check with a general else. Keep that distinction in the simulator. The pilot has explicit disables before these moves.

- **Command.** C# schedules active rows and sends six STIM fields with one repetition. The named imaging sketch consumes all six. Gated 82ff83d consumes five. Negative rows write Z and drift commands to files. They have no stimulus acknowledgment. See [reconstructed commands](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/commands.csv>).
- **Receipt.** The PC timestamps B/E and b/e, writing intervals on completion. All 40 paired trials log reinforcement before the overlapping cue. Associate by timestamps and identity. CS 5 and 6 are unreinforced. CS 45 and 46 include US 37 and 38 after 8,996 and 9,002 ms. Use comparable early windows when checking spatial similarity.
- **Protection.** No inspected C# per-pulse gate timer was found. The named imaging sketch controls pin 4 during acquisition and cleanup. Gated sketches can switch pin 4 around each UV pulse. Across [99 active intervals](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/waits.csv>) a 500 ms isolated-pulse delay gives 2.79 ms mean absolute error. Only [31 transitions](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/transitions.csv>) discriminate the delay, median 500 ms. Across [66 bracketed events](<../../../Processed Data/paper-behavioral-reanalysis/imaging-ca8-visit1-landmarks-20241015-01-20261229-v1/dark.csv>) the median dark span exceeds logged pulse duration by 1,488 ms. Both 0e49ef3 and 82ff83d use the long margins. Neither the binary nor the wiring is identified. No inference depends on commit dates.

### Remaining migration work after the Visit 1 comparison

**29 December 2026 · proposed, subject to the existing [stage contracts](#10-stage-contracts).** The working readers under [scripts/reviews](../../scripts/README.md) are exploratory. Keep the existing behavior pipeline and whole-cue scope. The four-plane hold is unchanged.

| Stage | Remaining work | Specific legacy check |
| --- | --- | --- |
| I00–I02 | Select reference cases and exceptions, implement optional imaging intake, immutable event and page identities, settings and file validation. | Remove hard-coded paths, geometry, duplicate keys and fixed counts. Keep source and corrected logs. |
| I03 | Generalize the galvo and PMT checks. Record competing first pages, missing coverage, relative drift, stimulus IDs and signed visits. | Resolve the positional versus literal joins, preserve the original behavior clock and distinguish logged receipt from detector timing. |
| I04–I05 | Establish the registered movie consumed downstream, alignment quality and usable-frame criteria. | [I17 and I21](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging.md>) write a second result to registeredBinFinal but the inspected QC and response route reads registeredBin. Test shifts, invalid frames and mask polarity on the same pages. |
| I06 | Specify baselines, US boundaries, response denominators and separate display smoothing. | Check I20/I22 against I21 on identical trials before choosing a response metric. |
| I07 | Validate Suite2p and correlation-grown regions separately, with geometry, source frame offsets, neuropil, trace and identity evidence. | [I26/I28 and I31/I32](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/rois.md>) do not supply a validated longitudinal cell join. Reusing masks can impose the correspondence being tested. |
| I08–I10 | Demonstrate unchanged behavior outputs, join multimodal trials by explicit keys, account for missing observations and use fish as the independent unit. | Keep individual swimming-bout timing deferred until finer synchronization is supported. |
| I11–I12 | Complete tests, provenance, reviewed figures, reproducible execution and release decisions. | Preserve source snapshots and obsolete artifacts pending verified conversion and author disposition. |

### Source map and migration order, 29 December 2026

**Author decision, 29 December 2026.** Defer the entire four-plane JC experiment, including controls, until Joaquim reopens it. Retain all prior evidence and open questions. JC work does not block the single-plane or fifteen-plane streams. This changes work order only and leaves cohort decisions untouched.

**When JC resumes.** Test whether the actual sequence of plane visits can be reconstructed from each recording’s `stim control.txt`, `Where is the plane.txt` and `Drift correction log.txt`. Align event times with TIFF pages using the galvo and timing evidence. Compare logged plane estimates with corrections and image content, distinguishing planned depth changes from motion correction. Keep ambiguous or missing visits unresolved. Compare any recovered protocol with this reconstruction. Request independent review before accepting a sequence.

**Scope review.** The independent reviewer found no JC prerequisite in §15.2. All JC examples and follow-up checks below remain on hold.

**Source inventory.** The [recording inventory](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/recordings.csv>) and [protocol comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/protocol-comparison.csv>) are exploratory I00 evidence. All 80 main D: folders have a green TIFF and feedback. The earlier discovery missed 20240910_03 because its files are directly under the recording folder. Under each experiment, look for `Neurons/<recording>/Imaging` and `Tail`. There are 79 case-insensitive full-stem matches to camera, tracking and stimulus files, including six with case differences. Keep 20241022_02 separate because the CA8 image stem says 2p-11 and the Tail stem says 2p-1. A filename match alone cannot certify identity or adequate coverage.

| Main D: experiment folder | Folders | Usual logged CS / US | Raster width × height | Close timing candidates with matching stems |
|---|---:|---|---|---|
| 2024 10_Delay 2-P single plane | 2 | 84 / 69 | 350 × 614 | 2, one planned position |
| 2024 09_Delay 2-P 4 planes JC neurons | 18 | 84 / 69 | 350 × 614 or 400 × 600 | 3 controls, four positions 10 µm apart |
| 2024 03_Delay 2-P 15 planes top part | 34 | 74 / 66 | 625 × 398 or 625 × 438 | 33, nominal 10 µm |
| 2024 10_Delay 2-P 15 planes bottom part | 10 | 74 / 66 | 625 × 398 | 10, nominal 10 µm |
| 2024 10_Delay 2-P 15 planes ca8 neurons | 16 | 74 / 66 | 350 × 614, 350 × 700, 370 × 648 or 390 × 624 | 15, nominal 5 µm |

Compare consecutive CS and US onset intervals separately against 227 text paths, including duplicated and historical templates. Retain the waits on negative command rows. For 63 matching stems, the closest template gives mean absolute differences of at most 10.63 ms. Two use only a prefix, 20240411_01 (49/41) and 20241003_02 (64/56). The other 16, all 15 JC Delay/Trace recordings and top 20240418_02, differ by over five seconds on average. The 20 ms screen was chosen after inspection. The unmatched CA8 stem has a separately scored timing candidate. Neither a timing match nor a protocol number proves the controller version or executed depth. [Template commands](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/protocol-observations.json>), [scores and intended positions](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/protocol-checks.json>) and [execution, source hashes and limitations](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/manifest.json>).

**Other locations.** The [nine September overlaps](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/overlaps.csv>) under `D:/2P Data` have identical stimulus files and matching samples of the large files. Three have conflicting reporter names. The other folders are 20241024_03 with empty Imaging and Behavior directories and a 2025 test without behavior. The [secondary survey](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/secondary.json>) found 81 overlapping folders on L: with Behavior beside the recording folders, including two of four JC folders under Bad data. The samples do not certify every byte. D:/Imaging and the screened H: and E: locations contain derived products. Preserve the 24 additional dated imaging folders under `D:/Old_ignore/2023 11_2-P` and `D:/Old_ignore/2024 02_Delay 2p` as a separate historical question. Their logs show 94/79 or 70/41. Keep SCAPE separate. No inclusion or exclusion changed.

**Independent review findings and next work**

1. **Check protocol variants by active family.** Keep the search for the 15 unresolved JC Delay and Trace schedules deferred. On this host the acquisition folder supplied on G: is mounted under I:/My Drive. The [original protocols](<I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Protocols>) and D: top Protocols folder contain multiple variants. I73 declares 70/71 for the 15-plane groups. The observed dominant 74/66 and matching templates supersede that assumption for discovery. Check exceptions separately.
2. **Resolve identities before joining.** [Original note rows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/notes.json>) label 20241014_02 and 03 as controls. Each log has 37 US starts within 200 ms of three seconds after CS offset, consistent with Trace. Fish 02 has 83 CS. Both books label the nine 19, 20 and 25 September recordings GCaMP6f where main folders say 6s. Both repeat 20241020_01–03 and omit 20240411_01 and the single-plane pair. Preserve all sources and refer actual labels to Joaquim. No silent relabeling. For JC 20241008_02 the [inventory](../../src/classical_conditioning/inventory.py) finds one underscored stimulus file while the [timing reader](../../src/classical_conditioning/ingestion/stimulus_timing.py) discovers two variants and would flag ambiguity. Test explicit source selection before intake.
3. **Map planned commands and observed visits separately.** I14 lines 178–205 and 374–387 mix position indices with CS IDs. The JC ranges overlap and one is empty. Follow the [current event reader](../../src/classical_conditioning/ingestion/protocol_verification.py) for separate CS and US ordinals. Keep template row, TrialNo, channel, command, CS, US, visit and raster distinct. Negative TrialNo rows send signed depth increments and can toggle correction. The two C# copies disagree about L/R 0. Check the actual state using the logs. The 15-plane candidate templates repeat pairs of CS trials per position at CS 5–34 and 45–74. Even the JC control template matching 20241013_01 splits CS 17/18 across positions. Validate motion independently against anatomy, drift and image evidence.
4. **Calibrate by raster and then test by family.** Of 80 main XML paths, 47 refer to anatomy, 26 match the functional stem, two name a different imaging stem and five are missing. Use [TIFF and feedback measurements](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/source-observations.json>) and cross-check session screenshots. Three short samples per file show why 700 rows spans roughly 0.88 s for top/bottom but 0.49–0.55 s for CA8, assuming linear within-page time. Verify PMT detection in time units. Keep the existing behavior pipeline and native camera model. Correct the earlier overlap description for I14 lines 319–325, where trimming runs only in the scanner-first branch. Prior PMT slopes reproduce, but shifting the page assignment by one still brackets every matched event in all 17 usable JC recordings. Treat prior candidate times as relative only. The camera receipt checks do not validate exposure alignment. Preserve missing events, restarts and adverse fits when generalizing the exploratory scripts.

### 15-plane top review, 29 December 2026

**Author clarification.** Define experiment type by the experiment folder alone. The four active folders are single plane, 15 planes top part, 15 planes bottom part and 15 planes ca8 neurons. Keep JC deferred. Condition, date, indicator, protocol, spacing and raster geometry remain metadata within a folder. The batch field in the exploratory timing table is descriptive metadata only.

**I00 · imaging-top-visits-20261229-v1 · run, exploratory.** [Run record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/manifest.json>) · [Plot](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-visits-20261229-v1/imaging-top-visits-20261229-v1.png>) · [Legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-top-visits-20261229-v1/imaging-top-visits-20261229-v1-legend.md>). The comparisons below are descriptive. No clock rule, depth threshold, exclusion or production change has been adopted.

1. **Relative timing.** [Landmarks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-landmarks.csv>) and [recording fits](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/clock-summary.csv>) cover 2,196 of 2,219 logged reinforcements across all 34 recordings. Separate CS and US by recorded onset, keeping one-based event IDs and source lines. Use actual timestamps from each longest regular galvo train. Interpolate within a raster, taking a return as the candidate page start. Detect dark rows around each US by row maximum below 200 with up to 50 ms bridged and at least 800 ms total. Fit PMT midpoint minus logged US midpoint against elapsed hours. Median slope −49.34 ms/h, range −55.67 to −41.92. Both edges give negative slopes throughout. Fit only the first half of each recording to predict the rest. The median of recording-level mean absolute errors was 74.67 ms for a constant offset, 4.51 ms using the mean single-plane slope and 3.20 ms with a recording-specific slope. The last approach beat a constant in 34/34 and the transferred slope in 25/34. The extra page origin also brackets every matched US. Absolute page phase, camera exposure and which clock drifts remain unresolved. Checkpoint jumps in 20240909_01 precede the long train. Retain the 17 matched pulses outside 25–125 ms. [Duration sensitivity](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/duration-check.csv>) changed slopes by less than 1 ms/h. These are timing landmarks only.
2. **Commands versus observations.** [Planned commands](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/planned-commands.csv>) retain candidate paths, source lines, signed increments and timing. For 33 recordings with candidate schedules, the intended visit blocks use pairs of consecutive CS trials per depth at CS 5–34 and again in the same order at 45–74. 20240411_01 ends at CS 49. In the [controller rows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/controller-rows.csv>) the 633 page/index estimates match the suffixes of 635 correction entries, with two older or unmatched entries retained. None of those estimates lies within either visiting block under the candidate timing. Both logs derive from one image matcher. Legacy Image several planes.py lines 211–214, 317–348 and 375–432 and the two StimControl.xaml.cs copies show why this is incomplete. Correction logs can append, the plane log resets, and a depth request can be overwritten. The controller copies disagree on flag 0. No motor completion receipt was established.
3. **Image evidence.** [Per-CS observations](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/visits.csv>) cover 2,491 logged cues. [Recording summaries](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/visit-summary.csv>) compare anatomy with the protocol only after matching. Match two three-page samples per cue to each fish’s anatomical stack. Estimate zero-based slice index by translated image correlation. Compare the rank of the pair means with negative scheduled relative Z. Compare the two observed block orders separately. On the exploratory Spearman ≥0.95 screen in both blocks, 17/31 complete recordings with templates agreed using the initial filter, 27/31 after capping each image at its 99.5th percentile and changing filter scales, 28/31 with a wider XY search and taper, 26/31 under both capped variants. These estimates include uncertain peaks. Inspect 20240910_01, 20240925_01, 20240925_03, 20240926_03 and 20240927_03 for low contrast, lateral displacements or stack limits. Of 2,015 visit cues, 1,992 had usable headers and 1,520 met the exploratory consistency checks. Preserve all rows and flags. No cutoff has been approved.
4. **Order versus recurrence.** The two estimated pair orders correlate at ≥0.95 in 30/32 recordings with both blocks available, including 20240418_02 with no close timing template. That recording gives identical relative ranks in both blocks, with 1 denoting the smallest anatomical index. The order is 9, 11, 7, 12, 13, 4, 10, 2, 8, 3, 6, 14, 15, 1, 5. Retain the missing template as unresolved. In a separate [direct image comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/bounded-repeats.csv>), 990/995 second cues matched their first cue within a block, but only 636/972 later cues picked either image from the intended earlier pair. Repeated ordering alone cannot establish identical tissue, cell identity or physical depth.
5. **Exceptions to preserve.** [Individual pages at CS 44](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/cs44-by-page.csv>) show why the sample needs its own interval. In 20240919_01 a +30 µm request occurs 2.242 s after CS onset. Estimated indices on pages 13316–13321 are 24, 19, 15, 13, 14, 13. The sampled window spans movement even though the planned depth is constant during the sample. In 20240927_02 a −10 µm request precedes CS 44 by 11.681 s. Keep CS 35–44 individually mapped. Flag 20240919_01 CS 37 for PMT overlap. In 20240911_02 [both D: and L:](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/tiff-gap-check.json>) have a partial page 15137 and identical all-zero sampled windows for CS 52–74 and US 44–66. Never interpret these as blanking or extrapolate a visit. Coverage between sampled windows remains unverified.

**Review and next step, proposed.** Reviewers cross-checked legacy source, protocol rows, clocks, TIFF gaps, image registration and the saved estimates. The isolated [feedback](../../scripts/reviews/imaging_feedback.py), [blanking](../../scripts/reviews/imaging_blanking.py) and [registration](../../scripts/reviews/imaging_visits.py) helpers have [synthetic tests](../../tests/test_imaging_acquisition_review.py). Preserve the current behavior clock. Avoid I14’s confusion of selected array positions with absolute CS IDs. The [current verifier](../../src/classical_conditioning/ingestion/protocol_verification.py) still indexes the terminal US using the 94/79 schedule. Define explicit folder configuration and per-recording protocol, including command times, incomplete support and identity checks, before intake. Separate logged stimulus, planned move, correction request, page interval, observed depth and uncertainty. Compare a clean pilot with partial and mixed-depth cases, verify behavior output identity and seek independent review at each step. Validate native camera alignment and resolve §15.2 before I01. The absolute page convention and the criteria for pooling repeated measurements of the same tissue need author review.

#### Same-neuron tracking across visits

**Optional extension · 29 December 2026.** Joaquim attempted to follow individual neurons on returning to each plane in the 15-plane top experiment. This historical attempt is separate from the [primary regional comparison](../../docs/paper/decisions.md#imaging-during-conditioning). Whether a particular neuron was captured in both visits remains an empirical question.

**Source of the attempt.** Joaquim confirmed that this was a coding effort. Use the programs and archived outputs as evidence. There is no dependency on hand-labelled pairs. The distinction that matters is between revisiting a nominal depth, recovering a similar field, measuring the same coordinates and identifying the same neuron.

##### What the original four-trial comparison did

**Historical evidence reviewed 29 December 2026 · imaging-top-neuron-history-20261229-v1.** Start with [the four original trace panels](<../../../../Results (paper)/2024 03_Delay 2-P 15 planes top part/Neurons/20240910_02_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf/ROI traces/20240910_02_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf_traces deltaF over F_plane 1.png>) for 20240910_02, plane index 1. The [four anatomy overlays](<../../../../Results (paper)/2024 03_Delay 2-P 15 planes top part/Neurons/20240910_02_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf/Anatomy with ROIs>) and the [montage](<../../../../Results (paper)/2024 03_Delay 2-P 15 planes top part/Neurons/20240910_02_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf/Summary of imaged planes.png>) give the spatial context. Read the [15-plane prototype](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.%20Analysis%20of%20imaging%20data%20OLD.py#L319-L416>) together with [its coordinate selection and plotting loop](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.%20Analysis%20of%20imaging%20data%20OLD.py#L469-L569>). This block is commented in the pinned file. The archive matches distinctive behavior in that code. No execution log binds these PNGs to a particular checkout.

**Likely question.** At the locations that respond to the cue during later training, what was the fluorescence doing on the first visit? Running the loop backwards makes the later coordinates available to query the earlier images. These are local trials within a plane, numbered from zero. The plane number is a slot in the visit order, independent of anatomical depth.

| Processing order | Acquisition cue | What is in the saved trace panel | What the overlay shows |
|---|---|---|---|
| Trial 3 | CS 48 | (29,83), (33,20), (33,21) | Three red bins |
| Trial 2 | CS 47 | (30,86), (33,21), (50,20) | Five distinct red bins after accumulating both lists |
| Trial 1 | CS 8 | All six entries in the order above, including the repeated (33,21) | No green bin |
| Trial 0 | CS 7 | The same six entries | No green bin |

The [plot check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/plane-1-plot.json>) transcribes the trace legends and checks colour at the bin centres. Trial 2 shows only its own traces while its overlay includes trial 3. The earlier traces exist even where green is absent. In this prototype green required a second threshold crossing. Adjacent bins can describe one nucleus and one bin can mix signals. Six entries do not imply six neurons.

1. **Stabilize the signal.** Apply the stored XY shifts, keep frames passing the quality mask and suppress borders, low local coherence and low median brightness. The prototype uses a coherence cutoff of 0.3, a median floor of 5 and [5 × 5 spatial bins](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/my_parameters.py#L107-L116>). This reduces noise at the cost of spatial precision.
2. **Ask where a response appears.** Let B be the mean of retained pre-cue samples at each location. The inspected expression is (F − B) / (B + 50). The added term limits amplification at dark locations. The later-trial rule is a peak above 3 from the first retained sample at or after cue onset up to, but excluding, the reinforcement boundary. That threshold applies to this particular score. Do not interpret it as a percentage or a z-score.
3. **Look backwards.** Append coordinates from each later trial, then extract those locations in both earlier trials. This explains the duplicate in the plot. A change in the tissue occupying a bin can imitate a change in response. Also, selecting on the late peak favors large late values even when nothing changes. Keep this as a historical visualization. An estimate of learning needs selection independent of the response being tested.
4. **Separate displayed guides from delivery.** The [raw log](<D:/2024 03_Delay 2-P 15 planes top part/Tail/20240910_02_delay_2p-1_mitfaminusminus,elavl3h2bgcamp6f_6dpf_stim control.txt>) lines 24–25 and 86–89 and [saved windows](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/trial-windows.csv>) lines 186–189 identify CS 7, 8, 47 and 48. Only the later two have logged US onsets in these windows, at +9,001 and +9,000 ms. The red guides on both early panels are consistent with the [nominal Delay interval](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.%20Analysis%20of%20imaging%20data%20OLD.py#L212-L225>) and [missing-US fallback](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.%20Analysis%20of%20imaging%20data%20OLD.py#L335-L345>). A common endpoint makes traces comparable, but a synthetic endpoint must not become an observed reinforcement.

##### How the code tried to keep the tissue in view

**Acquisition.** The protocol repeats a shuffled depth order. C# passes signed relative movements to LabVIEW through `Steps in Z.txt`. A separate Python controller compares a stable summary of recent TIFF pages with anatomy and writes small corrections. In the archived 2Photon repository, compare `Image several planes.py` at f9e256d lines 152 and 239–272 with 04062ea lines 150 and 237–270 and each revision’s `my_parameters.py`. The [first controller](https://github.com/orger-lab/2Photon/blob/f9e256df4c3898b57c68ed728bdd5fbbc65ed4a2/Image%20several%20planes.py#L152) and [second controller](https://github.com/orger-lab/2Photon/blob/04062ea48615bb2ba5e995e6ebd15591f026e2a2/Image%20several%20planes.py#L150) set reference positions 7 and 8. Those settings give target indices 27 and 23 on a 50-slice binned stack. A later example can instead measure the initial position. Do not impose that choice on every recording.

For each recording we searched all candidate reference indices. All 633 [paired log entries](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-visits-20261229-v1/controller-rows.csv>) fit a correction of 3 µm × (observed index − reference index), limited to ±5 µm per request. The [reference check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/controller-check.csv>) gives 27 for 20240411_01 and 20240415_01, and 23 for the remaining 32. For 20240910_03, the first four indices 27, 26, 24 and 23 correspond to requests of +5, +5, +3 and 0 µm. This validates the command arithmetic. It does not identify a software build, confirm the attained depth or track individual cells. The Python XY entry is a diagnostic. In the inspected helper it uses maxima from two rows of the matching surface and can miss the global peak. The two C# copies disagree about when to turn feedback off. See the [archived source hashes](<../../../Processed Data/paper-behavioral-reanalysis/imaging-raw-settings-20261229-v1/manifest.json>), both versions of `StimControl.xaml.cs` lines 337–385 and the local acquisition helper `Python/my_functions.py` lines 190–201 and 248–251. The motor interface may check state internally. The saved logs do not document completion per move.

**Registration.** The [notebook](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/Imaging%20analysis.ipynb>) cell 23 and [Sync matrix](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/Sync%20matrix.py#L668-L746>) estimate motion within each trial, compare later trial templates with the first and find a matching anatomical slice. The rationale is to remove XY displacement before asking whether the same Z was sampled. The notebook stops at a plane-loop break. The script contains unfinished code, including a bare `!!!` at line 1474. These are experimental sections. The saved script cannot run unchanged from start to finish.

**Explicit revisit test.** [Sync matrix lines 763–818](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/Sync%20matrix.py#L763-L818>) compare trials 0 with 2 and 1 with 3. The code plots the earlier and later stack indices and subtracts later from earlier. It collects the templates but does not calculate nucleus correspondences. For 20240910_03, [the archived plot](<../../../../Results (paper)/2024 03_Delay 2-P 15 planes top part/Neurons/20240910_03_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf/Difference when revisiting planes.png>) agrees with the [HDF5 readback](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/depth-comparison.csv>). All 30 later estimates are 3–9 stack indices higher, median 6. The plot uses the opposite subtraction sign. The calculation itself has no conversion to µm. The earlier HDF5 schema includes `mask_bad_frames`, which also appears in [an older export](https://github.com/jasmc/analysis_learning/blob/a97a79e8dc93ff69cd584cea2825bd9afa8ab304/Sync%20matrix.py#L878-L890). The indexed tip writes `mask_good_frames`. Check the definition before using either mask.

The current [independent image check](../../scripts/reviews/imaging_visits.py) agrees on the ordering of all 15 pair means in both blocks of 20240910_03. The later means shift by 1–3 bins on its coarser stack. Preserve the two scales. Neither the agreement nor the magnitude establishes that an individual neuron stayed visible.

##### Alternative routes and where each can fail

| Route and motivation | What is actually passed forward | Consequence for migration |
|---|---|---|
| [Custom registration](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/2.%20Motion_correction%20BEFORE%20Suite2p.py#L507-L669>) preserves original images and stores translations. | The final template at line 584 selects good frames but passes the full shift vector to [a positional loop](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/my_functions_imaging.py#L2130-L2144>). After a rejected middle frame the next retained image can receive its predecessor’s shift. | Bind each shift to a frame ID and mask both together. Verify the downstream consumer applies a shift exactly once. |
| [Suite2p registration](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/2.%20Motion_correction_Suite2p_new.py#L283-L408>) tries to keep successive fields aligned. | The template list resets inside each plane. Each later trial uses the preceding aligned template. The second pass writes `registeredBinFinal`, while quality checks and the [pixel reader](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.%20Analysis_of_imaging_data_pixels_Suite2p_new.py#L89-L117>) reopen `registeredBin`. The [depth search](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/2.%20Motion_correction_Suite2p_new.py#L477-L501>) also narrows around the first pair for later trials. | Demonstrate which images reach segmentation. Check an unrestricted depth search since a restricted search can make visits appear to agree. |
| [Pixel and voxel response maps](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging.md>) compare the spatial distribution of responses. | I22 and I23 apply stored shifts. I24 and I27 preserve commented revisit plots. I27 also explores high-scoring locations within individual trials. Sorting a map or selecting peaks supplies no cross-visit identity. | Retain separate anatomy, response and exposure masks. Preserve spatial results where cell identity is uncertain. |
| [Packaged Suite2p detection](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/5.%20Cell%20detection%20NEW.py#L4-L33>) aims for one common set of regions per plane. | I26 and I28 read the stage-3 object. They [stream trials consecutively](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/5.%20Cell%20detection%20NEW.py#L61-L120>), disable registration, request 30 Hz and obtain shared masks, classification and traces. I26 explicitly leaves slicing the traces back into trials for later. | Verify timebase, frame offsets, final alignment and valid support before applying shared masks. A shared mask implicitly assumes identity. |
| [Correlation-grown regions](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/rois.md>) offer a separate detection method. | I29/I30 export HDF5. I31/I32 pool trials, seed spatially coherent locations and grow regions using neighboring time courses. I31’s [ROI tracking array](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/6.%20ROI_analysis.py#L840-L865>) records pixel ownership. I32’s [correlation rule](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/6.%20ROI_analysis_new.py#L438-L518>) admits neighboring pixels, while its [learning regressor](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/6.%20ROI_analysis_new.py#L330-L355>) marks a pre-US cue period on reinforced trials. | Neither operation tests persistence across visits. Keep segmentation, identity, cue response and behavioral learning as separate questions. |

##### Trial identity must be checked before interpreting a region

- **Two grouping versions.** [I13](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/1.%20Join_all_data.py#L826-L884>) and [I14 at c2e1f2c](<https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L466-L507>) index into the vector of selected CS trials. For the first slot, positions 0, 1, 30 and 31 give CS 5, 6, 45 and 46. [I14 at 7810c9b](<https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L372-L420>) uses the same positions as absolute CS identifiers. With complete coverage the first group becomes 30 and 31, and only 45 of 60 entries remain. See the [side-by-side reconstruction](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/join-comparison.csv>). That regression belongs to the later implementation. It cannot be assigned to all historical outputs.
- **What the exports contain.** All 540 saved windows in the nine top `*_4. Activity_maps_data.h5` files checked on H: contain the expected CS from the original grouping. A first-onset lookup picks it in 539. In [row 484](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/trial-windows.csv>), 20240927_02, plane 0 trial 2, the −45 s window opens during CS 44. Rebuilding edges after cropping labels its visible tail as a new onset. CS 45 is the target. [The first-cue rule](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/3.1.%20Analysis_of_imaging_data_pixels.py#L248-L276>) would select the clipped CS 44 and leave no pre-cue frames. This is a timing failure mode even when the depth slot is correct.
- **HDF5 reader assumptions.** The saved tables have five named columns. [I32](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/6.%20ROI_analysis_new.py#L239-L256>) infers orientation by comparing dimensions. A two-row table does not transpose and the third-row access can fail before reaching later trials. Its example also asks for [16 trials](<https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/6.%20ROI_analysis_new.py#L594-L630>). Read labels and actual group membership. The presence of an export does not establish a successful ROI run.

**Evidence limits.** [Readback record, inputs and checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/manifest.json>) · [Inspection code](<../../../Processed Data/paper-behavioral-reanalysis/imaging-top-neuron-history-20261229-v1/readback.py.txt>) · [Pinned source inventory](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/source/inventory.tsv>). This is a historical audit of existing material. We verified the selected fields, file metadata and sampled byte fingerprints. Whole-file identity of the large HDF5 inputs remains unverified. Three reviewers independently checked the controller, registration and ROI routes. No exact production revision, validated neuron pairs, success rate or learning effect was established. No historical program was rerun on movies.

##### Proposed pilot, pending review

Use 20240910_02 to test the recovered coordinate lists and the four correct cue windows. Use 20240910_03 to test apparent changes in depth, and 20240927_02 to guard against clipped cue onsets. Preserve original event IDs and an explicit flag for nominal boundaries, with no change to behavior processing.

For the optional same-neuron analysis, compare the pooled approach against independent detections on stable images from each visit. Register both to a shared anatomical reference. Limit comparisons to common support. Use shape, position and the arrangement of neighboring nuclei, with cue responses and behavior hidden. Test known synthetic displacements and missing cells, repeatability within visits and deliberately mismatched fields. Preserve both ROI identifiers, alternatives, ambiguous cases and unmatched candidates. Assess coverage and false matches separately. For a claim about a change in the same neuron, establish correspondence independently of that response. No matching method, threshold or exclusion has been adopted.

### A. Reconstruct the apparatus and acquisition order

**Rig and false starts · 29 December 2026.** Joaquim confirmed one PC, LabVIEW acquisition and a DAQ reading the galvo. Each functional TIFF has one intended analysis period. Short accidental starts could precede it. The precise overwrite mechanism, DAQ timestamp origin and scan phase remain unconfirmed.

**Exploratory start-order check.** Among 80 dated recording folders in the five 2024 two-photon families on D:, 78 had exact camera and feedback matches. The [first saved timestamps](<../../../Processed Data/paper-behavioral-reanalysis/imaging-start-order-20261229-v1/start-order.csv>) place camera receipt first in 76 using the legacy one-hour correction. Only the two apparent exceptions received full timestamp scans. In both, short periods ended before camera logging and the long feedback run started later, by 22.977 s for 20240909_01 and 15.424 s for 20241024_02. See [period boundaries](<../../../Processed Data/paper-behavioral-reanalysis/imaging-start-order-20261229-v1/feedback-periods.csv>) and [inputs, exclusions and assumptions](<../../../Processed Data/paper-behavioral-reanalysis/imaging-start-order-20261229-v1/manifest.json>). This supports camera-first logging relative to the intended run. It does not establish application launch order or the first TIFF exposure.

**Working assumption · 29 December 2026.** Joaquim agreed to treat a positive peak as the start of an image sweep. First-pixel timing and the first stored page still need separate checks. He clarified that SettingsVI.jpeg is an example and acquisition settings varied by session. Derive timing from each recording. Verify settings against that movie and its log before using them.

**Single-plane page one · exploratory.** For 20241024_01, the [legacy join](https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/1.%20Join_all_data_new.py#L252-L308) flags a startup transient at +3.582 s. Replaying its timestamp arithmetic in pandas 2.3.3 gives an anchor at +8.318 s and 11 reconstructed starts, the first near +3.588 s. Exact equality to the median is sensitive to floating-point conversion. With integer millisecond intervals the anchor moves to +6.596 s and the reconstruction changes to seven starts. These are replay checks before overlap trimming. The original run is unverified.

An independent count gives 26,533 regular upward returns starting at +5.304 s and 26,537 TIFF pages without timestamps. Assuming continuous one-to-one storage through the end, the first regular return would be page 5. Extrapolating four measured periods gives +3.582 s. Early image structure also settles around page 5. Keep the four early pages and flag their timing as inferred. For 20241024_02 the long period alone gives 26,419 candidate starts before the cap versus 25,533 pages. The follow-up below tests where the surplus lies. Check restarts and page continuity per recording before any trimming or recovery. See the [first twelve candidate pages](<../../../Processed Data/paper-behavioral-reanalysis/imaging-first-page-20261229-v1/first-pages.csv>), [timing and image checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-first-page-20261229-v1/checks.json>) and [source and computation record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-first-page-20261229-v1/manifest.json>).

**Fish 02 · Where do the 886 unmatched cycles fall?** The 29 December 2026 follow-up favors the end of the long 20241024_02 run. All 26,418 intervals between consecutive regular returns are 430 or 431 ms. The candidate mapping starts page 1 at the first positive jump (+3.534 s), counts 26,419 complete sweeps and leaves the last partial sweep separate. The scanner signal alone cannot identify saved pages.

Independently detected dark intervals in the green TIFF contain the first 68 of 69 logged reinforcements in order. All 67 successive gaps agree within 15 ms using the main row threshold and approximate timing within pages. Shifting the start by 886 sweeps aligns none with the same numbered reinforcement. The last dark interval reaches page 25,491 of 25,533. Assuming continuous storage through the last page, the movie ends near 18:39:53 and the remaining 886 full sweeps span 381.4 s. The last reinforcement and three cue starts fall outside that candidate coverage. Treat the dark intervals as timing evidence only. Keep the final 42 pages after the last landmark flagged for review. The file modification time near 18:46:16 gives no page-level time. The exact final sequence, physical gate timing and cause of the mismatch remain open. See the [event and page comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-fish02-page-timing-20261229-v1/reinforcement-timing.csv>), [checks and alternatives](<../../../Processed Data/paper-behavioral-reanalysis/imaging-fish02-page-timing-20261229-v1/timing-checks.json>) and [reproduction record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-fish02-page-timing-20261229-v1/manifest.json>).

**PMT protection · 29 December 2026.** Joaquim confirmed that the detector was deliberately gated around UV reinforcement, about 500 ms before onset until 1,000 ms after offset. The [sketch under 2 P imaging experiments](https://github.com/jasmc/arduino_learning/blob/79f83f93f6f24e2584e6912994c0948eec5f255e/2%20P%20imaging%20experiments/learn_BP_SR_fPWMUV_StaticLateralDoubleBrigDotIlum/learn_BP_SR_fPWMUV_StaticLateralDoubleBrigDotIlum.ino#L189-L197) controls pin 4 through acquisition commands and resets it on cleanup. Its UV loop at lines 310–331 contains no such per-pulse schedule. It matches the copy in the experiment guide. Both Arduino sketches were placed in their current folders in March 2026.

The [21 February 2024 gatPMT sketch](https://github.com/jasmc/arduino_learning/blob/82ff83dd6f31760ecadc3338451db3b6af1e5dec/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum.ino#L33-L45) implements the recalled delays. For paired trials it subtracts 500 ms from US latency. For a US alone it gates off and waits 500 ms. The [pulse control](https://github.com/jasmc/arduino_learning/blob/82ff83dd6f31760ecadc3338451db3b6af1e5dec/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum.ino#L214-L275) waits until more than 1,000 ms after the [timer reset at US offset](https://github.com/jasmc/arduino_learning/blob/82ff83dd6f31760ecadc3338451db3b6af1e5dec/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum.ino#L389-L417) before re-enabling pin 4. The PMT serial messages are commented out. In the 15 October 2024 twoPhoton revision `4f0744e`, `C#/twoPhoton/twoPhoton/StimControl.xaml.cs` lines 259–287 timestamp the US messages on receipt and leave PMT logging disabled. The [2 April revision](https://github.com/jasmc/arduino_learning/blob/19c4e9aea231243bd58eb33787dce4ef2b71b755/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum.ino#L33-L34) reduces those margins to 175 and 325 ms. No upload record establishes the firmware on the rig.

**Which program switched the PMT?** Joaquim recalls C# blanking the PMT. In the supplied twoPhoton folder, C# schedules stimuli. `C#/twoPhoton/StimControl.xaml.cs` lines 186–188 and 389 pass US duration, power and latency to the Arduino in a `STIM` command. The nested project does the same at line 391. The C# PMT code is a serial receiver. At `fce0e7c`, lines 177–230 of `C#/twoPhoton/twoPhoton/StimControl.xaml.cs` timestamp incoming `p` and `P` and emit a `PMT_OFF` record. On 29 December 2023, twoPhoton `5ee9ab9` disabled this logging. The [Arduino change that day](https://github.com/jasmc/arduino_learning/blob/89ae463639efa53b98616443c1c1b38aa6cc97ef/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum/learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum.ino#L404-L417) disabled those notifications while keeping the pin writes. Neither inspected C# controller sends separate gate commands or implements the two gate delays. The bundled Arduino copy handles acquisition commands but lacks timed blanking around the pulse. The historical gated sketch is a candidate explanation. The software pairing actually deployed remains unverified.

For fish 02 the observed dark durations are consistent with about 1.5 s plus the US. The [timing check](<../../../Processed Data/paper-behavioral-reanalysis/imaging-fish02-page-timing-20261229-v1/timing-checks.json>) gives median darkness of 1,532 ms for 31 shorter logged pulses (median 48 ms) and 1,581 ms for 37 longer ones (median 99 ms). Event 69 has no matched image. Use observed dark intervals to check alignment. Preserve pages acquired during gating and mark affected samples as unavailable for neural measurements. The intended margins and image thresholds do not calibrate physical UV timing or establish the flashed revision.

**PMT timing across both single-plane fish · imaging-pmt-drift-20261229-v1.** Joaquim clarified that source commit dates do not identify which version ran. Use recorded signals for calibration. The [plot](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-pmt-drift-20261229-v1/imaging-pmt-drift-20261229-v1.png>) and [legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-pmt-drift-20261229-v1/imaging-pmt-drift-20261229-v1-legend.md>) compare both blanking edges with the logged start and end of each reinforcement. Keep the behavioral timeline unchanged. The slope of the mean of the two differences estimates relative timing change independently of any fixed protection delays. Negative means that elapsed imaging time falls behind the behavioral log.

| Recording | Matches | Matched span | Drift rate | Fitted change | Later mean absolute error, constant → linear |
|---|---:|---:|---:|---:|---:|
| 20241024_01 | 69/69 | 3.093 h | −49.4 ms/h | −153 ms | 71.1 → 4.5 ms |
| 20241024_02 | 68/69 | 3.033 h | −49.2 ms/h | −149 ms | 68.2 → 2.5 ms |

For prediction, fit only the first 34 matches in each recording and test on the rest. The reported rates use all matched events. Both edges, multiple thresholds and a robust slope check support gradual drift. Even the best single change in offset left larger residuals. Retain the unmatched terminal dark interval in fish 01 and reinforcement 69 in fish 02 outside the fits. [Event table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-pmt-drift-20261229-v1/clock-landmarks.csv>) · [Model checks](<../../../Processed Data/paper-behavioral-reanalysis/imaging-pmt-drift-20261229-v1/drift.json>) · [Run record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-pmt-drift-20261229-v1/manifest.json>).

**Proposed migration.** Estimate a per-recording linear conversion to the behavioral log with both edges. Keep the unaltered feedback times, support interval and residuals. Check other runs independently before adopting any correction. The two recordings cannot identify the device responsible or calibrate physical UV onset. No pipeline timestamps have been adjusted.

**Four-plane JC timing · deferred · imaging-four-plane-pmt-drift-20261229-v1 · exploratory.** Both PMT edges drift in the same direction in all 17 measurable recordings. The median joint slope is −48.1 ms/h (range −53.3 to −42.5), compared with −49.4 and −49.2 ms/h in the two single-plane fish. The median fitted change is −147 ms across matched spans of 2.27–3.12 h. Substituting camera elapsed time near each logged event changes the estimated rate by less than 0.1 ms/h. This supports correcting the relative rate. The hardware source of drift and the absolute timing of physical UV onset remain unresolved. [Plot](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-four-plane-pmt-drift-20261229-v1/imaging-four-plane-pmt-drift-20261229-v1.png>) · [Legend](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/imaging-four-plane-pmt-drift-20261229-v1/imaging-four-plane-pmt-drift-20261229-v1-legend.md>) · [Session table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/session-summary.csv>).

- **Coverage.** Check all 18 immediate recording folders, retaining the existing separation of four folders under “Bad data”. In 20241013_02 the imaging TIFF has five pages despite a long feedback train. Leave all 69 reinforcements unresolved. In the other 17 recordings, 1,157 of 1,173 logged reinforcements have complete PMT brackets. Twelve have all 69. The proposed TIFF spans end before the remaining events in 20241001_02 (11), 20241008_03 (1), 20241009_02 (1), 20241009_03 (1) and 20241013_03 (2). In 20241008_01 use the matching acquisition name and the long train, keeping the 96-page file and earlier returns separate. The [event table](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/clock-landmarks.csv>) retains every logged reinforcement. This search sampled image windows around expected events. Extra blanking elsewhere was not surveyed.
- **Prediction.** Train on the first half of each recording’s matches, then score the remaining events. Median per-recording mean absolute error is 67.6 ms for a constant offset, 4.9 ms with the single-plane mean rate and 3.6 ms with an individually fitted rate. Individual fits improve on the constant in all 17 and on the transferred rate in 9. The largest individual prediction error is 41.7 ms. [Fit diagnostics](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/drift.json>) · [Reproduction and input record](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/manifest.json>).
- **Limits and next check.** The row-mean detector recovers the same events. A stringent 150-count threshold with 20-row gap bridging loses four events in 20241007_02 and distorts its slope. Retain the [detector comparison](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/detector-comparison.json>). The working integer page origin uses the approximate protection margins and early events. Varying that origin by up to two pages changes the slope by less than 0.11 ms/h on the same events. Preserve the [candidate relative page times](<../../../Processed Data/paper-behavioral-reanalysis/imaging-four-plane-pmt-drift-20261229-v1/candidate-times.npz>) between matched landmarks only. Keep behavioral time unchanged. Verify page identities and depth order independently before adoption. Test each fifteen-plane family separately, starting with galvo continuity and PMT coverage.

1. **A1 · Verify the connection.** Preserve both start orders. Identify separate feedback periods before applying a page count or a behavior cutoff. Check candidate periods against original page identities, cadence and independent landmarks. Retain rejected candidates and flag ambiguous matches. Establish trigger wiring, signal phase and the connection between DAQ sampling and host time. Verify any separate SCAPE reader or photodiode evidence per rig.
2. **A2–A3 · Follow an image.** Match a run to its feedback, TIFF files, channels and depth reference. Establish the relationship between line, raster, peak and page. Record averaging, flyback, physical timing, pauses, clock resets and any missing sources.
3. **A4 · Recover the visit pattern.** Begin with one single-plane example. Reconstruct the fifteen-plane top, bottom and CA8 orders separately. Revisit four-plane JC only when reopened. Distinguish channel, page, plane, repeat, trial and event. Compare candidate schedules with acquisition records, including unobserved visits. No folder-based fallback.

### B. Trace and decide each operation

| Step | Disposition | Acceptance evidence |
|---|---|---|
| B1 · Behavior | **Already implemented.** Consume the authenticated capture clock, native and grid support, logged events, approved outcomes and trial identities read-only. | Validate the recording and processing generation. Reconcile expected slots, protocol source rows and outcome keys. Record ambiguous associations without creating new behavior IDs. |
| B2–B4 · Feedback | **Replace** filename-based clock adjustments. **Adapt** peak detection as a comparator. **Pending clarification** for timestamp recovery. | Preserve source samples and time precision. Check signal meaning and interval distribution. Show which missing markers have independent page evidence. |
| B5–B7 · Correspondence | **Preserve** original page order and times. **Replace** trimming and time equality as a pairing rule. **Retire** the mixed table as the authority. | Test both start orders. Preserve unmatched pages, markers and behavior. Validate offset and any drift on held-out landmarks. No unsupported correction or extrapolation. |
| B8–B9 · Visits and windows | **Replace** positional and name-based mapping. **Adapt** CS-centered trial extraction as a derived view. | Check every visit against external order. Retain original image times, window support and image-present flags. Keep catches, unknown events and coverage gaps distinct. |

### C. Additions to the I03 interface

- Keep per-run metadata and separate source-page and marker identities before clipping or merging. Retain file, page, channel, sequence, plane and repeat. Keep original signal rows and a reason for each unmatched, ambiguous or absent observation.
- Express supported image times relative to the existing capture reference. Preserve raw timestamp and units, phase, transform, provenance, uncertainty and signed residual in ms (predicted minus independently observed behavior time). Unmeasured residuals stay missing. Keep logged stimulus edges separate from physical delivery times.
- A grid FrameID indexes the 700 Hz analysis grid. Use the existing source brackets and weights for its native support. The I03 behavior_frame_id must specify its frame domain and can be null without a unique correspondence. Preserve interval or bracketing support separately. Never force imaging onto that grid.
- Represent repeated page-to-event associations separately from image identity. Validate the recording, alignment, canonical trial and event before joining. Preserve behavioral row counts per metric. Keep the image time relative to the original edge, even if a common CS index is rendered.

### D. Acceptance sequence

Use the [constructed challenges and outstanding pilot checks](<../../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/acquisition.md>) before judging any alignment. Exercise both start orders, drift, restarts, absent or repeated pulses, missing pages, wrong visit order, catches, unmatched events and behavioral gaps. Include a no-overlap case. Compare behavior content hashes with imaging off, valid, absent and failed.

Select representative pilot and exception cases under I00 after establishing rig provenance. Confirm the recording-specific order and independent time landmarks. Agree on timing uncertainty, residual and coverage limits before evaluating held-out evidence. Report failure reasons and the first divergence from the historical mapping. Mark unsupported associations unavailable. No empirical synchronization, timestamp synthesis policy or imaging release is approved by this review.

Registration, frame QC, depth alignment, fluorescence, pixel and ROI analysis, learning, inference and presentation remain downstream under sections 10–16. Close each stage only against its own evidence.
