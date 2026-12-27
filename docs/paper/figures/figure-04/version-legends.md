# Figure 4 version legends

Figure 4 is draft work. The November full-window export has a provisional presentation lock. Figure 4 has no whole-figure or panel freeze in the [scientific selection index](../../../../records/frozen-analyses/selections.md). The [export state](export-current-state.json) and the [Delay](delay-model-draft-state.json) and [3sTrace](3strace-model-draft-state.json) states retain the exact approved display scope. Cohort and individual-learning method decisions remain open.

Use this file for Figure 4â€™s distinct analysis ideas and comparisons. Follow the [Markdown comparison log](../../../../docs/project-maintenance/analysis-and-paper.md#markdown-comparison-log) when adding dated entries.

## December condition-only drafts

These drafts compare experimental assignment groups. The probe versions omit windows with overlapping logged shocks. A covered quiet bin can contribute zero movement while its conditional intensity is undefined. Follow the saved manifest for exact lineage, coverage and pooling settings.

| Draft | What was tried |
|---|---|
| Two-assay cue probes · 7 Dec | Five matched unreinforced probes for Delay and fixed 3sTrace. Take the within-fish median across probes in each one-second bin, then weight contributing fish equally. Track time moving and positive within-bout log vigor separately. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/condition-only-catches-20261207-b5a572a8/legend.md>) · [Producer manifest](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/condition-only-catches-20261207-b5a572a8/manifest.json>) |
| Three-assay cue probes · 7 Dec | Adds fixed 10sTrace, retaining its assay-specific controls and marking the expected US at the right boundary. Shared Trace control identities remain shared across assays. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/three-assay-catches-20261207-b5a572a8/legend.md>) · [Producer manifest](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/three-assay-catches-20261207-b5a572a8/manifest.json>) |
| Nine ten-trial blocks · 7 Dec | Group scheduled trials into nine ten-trial blocks, including catches in their scheduled blocks. During training, censor at the nominal assay US time, or earlier at a logged shock. Pool trials within fish first and retain contributor counts. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/ten-trial-blocks-20261207-b5a572a8/legend.md>) · [Producer manifest](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/ten-trial-blocks-20261207-b5a572a8/manifest.json>) |

### 27 December 2026 · Full-alignment sensitivity · main-pipeline-20261227-v01

**Run for review.** [Five probes](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/main-pipeline-20261227-v01/response-dynamics.png>) · [Nine blocks](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/main-pipeline-20261227-v01/block-dynamics.png>) · [Matching legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/main-pipeline-20261227-v01/legend.md>) · [Figure manifest](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/main-pipeline-20261227-v01/manifest.json>) · [Numerical run and input hashes](<../../../../../Processed Data/paper-behavioral-reanalysis/figure4-main-pipeline-20261227-v01/manifest.json>) · [Membership audit](<../../../../../Processed Data/paper-behavioral-reanalysis/figure4-main-pipeline-20261227-v01/membership-audit.csv>)

The [review producer](../../../../scripts/paper/figure_04/exports/review_profiles.py)
checks the three December packages above against snapshot `b5a572a8`, their
original manifests, current policy assessment, logs and recording receipts.
The original descriptive roster has 273 acquisitions. It contains 271 ordinary
runs with available alignment, including 18 retained 4 December cases with
verified 5 December checks. The two remaining cases have partial alignment.
The [mapped Delay receipt](<../../../../../Processed Data/paper-behavioral-reanalysis/nonstandard-observation-20261205-v1/cases/20221118_01/qc-receipt.json>)
covers 20221118_01. The [routine runner](<../../../../../Processed Data/paper-behavioral-reanalysis/clock-partial-validation-20261205-20221122-03-v1/processed/Metadata/clock-partial-validation-20221122-03_candidate-grid700-runner_manifest.json>)
for 20221122_03 holds cohort comparison and publication. Its movement and
metric hashes match the [diagnostic projection](<../../../../../Processed Data/paper-behavioral-reanalysis/clock-review-20261205-20221122-03-v1/diagnostic-summary.json>).
An independent check of the routine grid at the logged CS onsets reproduced
all 3,760 valid, moving and positive counts and log medians, including missing
values. This establishes agreement for these observations only.

The sensitivity applies one recording-wide rule to all three assays. It sets
aside both partial alignments without adjudicating either fish. Control and
conditioned counts become 37 and 42 in Delay (previously 37 and 44), 82 and
86 in fixed 3 s Trace, and 26 and 24 in fixed 10 s Trace. All 26 fixed 10 s
controls recur in fixed 3 s. The 33 historical Excluded-folder flags have
folder scope only. Partial reinforcement remains outside this comparison.
This roster differs from Figure 2 by design. Whole-fish decisions remain open.

| Scope | Numerical and graphical checks |
|---|---|
| Original two-assay probes | Reproduced 320 plotted rows. Checked all 12 SVG line paths against axis ticks and values. The third row is the percentage with defined intensity. The two-assay artwork uses its own earlier palette. |
| A–C probes | Reproduced 480 original rows. Logged shocks remove 30, 77 and 28 control probes by assay, respectively, including repeated use of shared controls. No conditioned probe was removed. The largest absolute change in conditioned Delay mean intensity was 0.01352 log units at +7.5 s, from −0.17554 to −0.16202 (36 of 42 contributors). See [probes.csv](<../../../../../Processed Data/paper-behavioral-reanalysis/figure4-main-pipeline-20261227-v01/probes.csv>). |
| A–C blocks | Reproduced all 4,320 original rows, including missing bins, contributor counts and logged US cutoffs. The largest absolute change in conditioned Delay mean intensity was 0.02258 log units in Pre at +15.5 s, from −0.02160 to +0.00098 (38 of 42). See [blocks.csv](<../../../../../Processed Data/paper-behavioral-reanalysis/figure4-main-pipeline-20261227-v01/blocks.csv>). |

For both three-assay views the Trace rows reproduce the earlier estimates and
bands. The new intervals also agree with an independent check using bootstrap
multiplicities as fish weights in each draw. These pointwise intervals describe
available observations. Overlap removes probes selectively in controls and
intensity requires movement. Neither peak nor onset is established.

Visual review covered both complete candidates and their predecessors. Replaying
the saved values reproduced the original and revised PNGs pixel for pixel.
All 9 probe axes and 81 block axes matched their lines, coverage, interval
bounds and nominal guides. The [Figure 2 G–I reference](<../../../../../Paper Figures/Workspace/Figures/figure-02/frozen/figure-02-panels-g-h-i-event-windows-20261216-v01/freeze.json>)
supplies the closest frozen colour roles. The shared profile retains one-second
bins and stimulus guides for Figure 4. The 15-inch block sheet needs enlargement
for reading. No clipping was apparent. Raster checks cannot certify embedded
fonts or final print scale. Retain all three earlier packages as input evidence.

**Older models remain historical.** For both six-panel pilots, scoped SVG and
legend hashes matched. The trial medians reproduce fish movement and intensity.
Saved fits and resamples reproduce the three pairwise contrasts and their
pre-US maxima and times. The example fish occur in the individual prediction
tables. Accepted refits were 399/399 for [Delay](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/figure4-delay-model-draft-20261022/analysis-summary.json>)
and 397/399 for [fixed 3 s Trace](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/figure4-3strace-model-draft-20261022/analysis-summary.json>).
The November [full-window state](export-current-state.json) binds separate
October refits with 399/399 and 398/399 accepted, respectively. Their observed
means and counts agree with the saved fish bins. Visual inspection confirmed
distinct group keys and expected US timing. These checks cover saved products,
without a new fit or verification of every historical vector mark.
The older half-second bout summaries and retrospective learner flags do not
establish current lineage. A learner-stratified A–C requires a reviewed cohort,
an approved Figure 3 representation and compatible half-second inputs. The
condition-only candidates leave that decision open.

## Model pilots and saved presentation locks

| Version | What was tried |
|---|---|
| Provisional full-window export | Two-panel Delay and 3sTrace export of the full-window fixed-spline fit. Medians of eligible catches are pooled within fish in half-second bins, with the trial baseline [−20,0) s. Observed fish means and conditional fitted curves remain distinct. The retrospective groups and pointwise bootstrap do not establish peak or onset. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/full-window-with-legend-20261101/legend.md>) · [State and source bindings](<export-current-state.json>) |
| Delay model pilot | Uses retrospective WIP groups, half-second signed conditional intensity and a separate movement outcome. The fixed-basis Gaussian model uses fish random intercepts. Preserve the pre-US contrast family and exploratory extrema as recorded. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/figure4-delay-model-draft-20261022/legend.md>) · [State and source bindings](<delay-model-draft-state.json>) |
| 3sTrace model pilot | Uses the fixed-3sTrace matched roster and saves the legacy-WIP overlap separately. The fixed-basis Gaussian model uses fish random intercepts and time slopes. The expected US is at 13 s. [Legend](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/figure4-3strace-model-draft-20261022/legend.md>) · [State and source bindings](<3strace-model-draft-state.json>) |
| Panel-a export | October Delay and 3sTrace panel-a presentation with shared signed-vigor range and a PNG-based PDF. [Presentation lock](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/locked-current-20261029/version-lock.json>) |
| Panel-a export with extended x-axis | October display revision extending the x-axis to −20 to +20 s. Keep the display extension distinct from a refit on the full analysis window. [Presentation lock](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/locked-current-20261029-x20/version-lock.json>) |
| Full-window refit | Refit the two assays using the actual full observation window. The later November version packages this analysis with a matching legend. [Presentation lock](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/full-window-20261029/version-lock.json>) |
| Two catch panels | Side-by-side presentation of the October pooled-catch comparison. Read the caption with the saved graphic. [Saved review](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/figure-04-two-catch-panels-20261029/index.html>) |
| October spline comparison | Compare fixed cubic spline bases with penalized GAMMs and an AR(1) candidate using matched whole-fish holdouts. Use the saved attempt records and failure diagnostics before interpreting a candidate. [Specification](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/spline-comparison-20261029/comparison-specification.json>) · [Technical methods](<../../../running-analysis/figure4.md>) |
| Legacy 59-fish export family | Historical 3sTrace exports. Select the exact family member and its source sidecars when reviewing an original result. [Grouped archive reader](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/CONTENTS.html>) |

[Figure 4 planning and method comparisons](<../../../../Plans/05_FIGURE_4_CR_PROFILES.md>) · [Response models and pooling plan](<../../../../Plans/05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md>) · [Planning study manuscript](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/studies/planning/study.md>)

### Reading the probe and block comparison · 22 December 2026

These entries identify comparisons in the saved material. Execution status for this comparison index is **unverified**. The linked records retain their own execution evidence. The review does not change any selection.

- **7 December, b5a572a8.** The three-assay probe summary and the scheduled-block analysis use different trial support even for the same catch. Training blocks censor both groups at nominal shock time, with an earlier actual shock ending support sooner. Probe summaries omit overlapping shocks. Compare only bins with compatible support. A quiet covered bin can contribute to time moving while its intensity remains undefined. Shared Trace controls also prevent treating the assay rows as independent replications. [Probe rules](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/three-assay-catches-20261207-b5a572a8/legend.md>) [Block rules](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/ten-trial-blocks-20261207-b5a572a8/legend.md>)

### Legacy Trace outcome families · 22 December 2026

These entries identify comparisons in the saved material. Execution status for this comparison index is **unverified**. The linked records retain their own execution evidence. The review does not change any selection.

- **6 October, acquisition 20230227_06.** The legacy CS and US examples separate bout outcomes from raw conditional intensity. Changing the event anchor changes the observation window. Conditional intensity addresses movement when present and cannot replace a movement measure. [CS bouts](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_cs_bout-outcomes.figure.json>) [US bouts](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_us_bout-outcomes.figure.json>) [CS intensity](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_cs_conditional-intensity-raw.figure.json>) [US intensity](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_us_conditional-intensity-raw.figure.json>)
- **6 October, activity scaling.** Raw and scaled total activity and the CS signed log-vigor example use different scales. Compare their underlying definitions before interpreting amplitudes. Repeated fish panels are examples of a recipe, not independent analysis methods. [Raw activity](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_cs_total-activity-raw.figure.json>) [Scaled activity](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_cs_total-activity-scaled.figure.json>) [Signed log vigor](<../../../../../Paper Figures/Workspace/Figures/figure-04/assembly/versions/20261006-legacy-59fish-exports/PNG/20230227_06/candidate_cs_signed-log-vigor.figure.json>)
- **6 October, Trace support.** The partial and full window13 families differ in roster support. The 59-fish plotting comparison reuses the legacy classification across layouts. Grouping by classifier and changing layout answer different questions. The historical classifier has no automatic standing in the current cohort. [Trace comparison](<../../../../records/figure-history/shared/trace3-plot-versions-2026-10-06.md>)
