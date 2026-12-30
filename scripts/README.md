# Supported commands

Commands are grouped by figure/panel scope and role. Shared reusable implementation lives in `src/classical_conditioning/`; historical recipes retain their scientific definitions and are labelled reproduction. Folder membership does not approve an analysis.

The seven root paths in [Compatibility](#compatibility) preserve standing instructions, local checks and the immutable element specification. See [Scoped trace successors and retained entry points](#scoped-trace-successors-and-retained-entry-points) for the separate trace facades and source-bound root files. Use the scoped paths below for current work. Historical source identities resolve through the archive and relocation records.

- [Current implementation record](../records/repository-archive/script-organization-20261024/README.md).
- [Script lifecycle policy](../docs/project-maintenance/script-lifecycle.md).
- [Completed Plan 13 account](../records/repository-history/2026-10-24-scripts-audit/completed-script-command-organization-plan.md).

## Normal routes

Start at the Analysis root with `.venv/Scripts/python.exe -B`. For a tool's current or historical role and its callers see the [role index and dependency lookup](../docs/project-maintenance/script-lifecycle.md#command-roles-and-readers). Keep the scoped name when adding a caller.

| Task | Start here |
|---|---|
| Verify the checkout and planned destinations | [Location check](maintenance/check_work_locations.py), then [repository checks](check_repository_structure.py) |
| Find an intake, metric or platform command | [Workflows](#workflows) and [trace successors](#scoped-trace-successors-and-retained-entry-points) |
| Inspect evidence or a saved review | [Review commands](#reviews) and [library facade](review_library.py) |
| Check the catalogue without publishing | [Navigation and source checks](../docs/paper/figures/review-library.md#check-the-catalogue-without-publishing) |
| Change a panel or assembly | [Paper commands](#paper), [Figure 3 guide](#figure-3-command-map) and [lightweight operations](#lightweight-figure-operations) |
| Locate an old entry point | [Compatibility](#compatibility), [scoped successors](#scoped-trace-successors-and-retained-entry-points) and [archived sources](#recovered-and-retired-sources) |

- [Delay evidence checks](reviews/delay_cases.py) support `python -B -m scripts.reviews.evidence review` with `stillness`, `vigor` or `trajectory`. These read the pinned December studies without publishing or selecting them.

For the frozen reader and individual artwork, open the [figure guide](../docs/paper/figures/README.md).
Use `python scripts/figure_working_copy.py display-target` for a selected figure
and `python scripts/main_paper_figures.py display-target` to authenticate the saved
collection. A [collection refresh](../docs/paper/figures/shared/iteration-workflow.md#main-paper-collection)
is a publication operation. New freezes use `python scripts/freeze_figure.py --check-only`
before explicit publication. Permanent artifacts stay external.

Browser presentation tools verify SVGs by default and write evidence. `--apply` explicitly edits candidate artwork; `--center-labels` explicitly edits centering. Neither may be combined with `--verify`. Browser collectors are not scientific selection authorities.

The metric workflow uses an external shared workspace and a hash-bound producer receipt. Supply `--processed-dir` / `--output-dir` for a new comparison; its consumer verifies that receipt or an explicit `--input-sha256`. Existing outputs are preserved.


## Compatibility

| Command | Scope |
|---|---|
| [check_repository_structure.py](check_repository_structure.py) | Stable compatibility facade |
| [figure_working_copy.py](figure_working_copy.py) | Stable compatibility facade |
| [freeze_figure.py](freeze_figure.py) | Stable compatibility facade |
| [main_paper_figures.py](main_paper_figures.py) | Stable compatibility facade |
| [populate_figure2_available.py](populate_figure2_available.py) | Stable compatibility facade |
| [repository_archive.py](repository_archive.py) | Stable compatibility facade |
| [review_library.py](review_library.py) | Stable compatibility facade |
| [reviews/archive_supporting.py](reviews/archive_supporting.py) | Guarded, recoverable publication of a classified supporting-file ZIP into the existing browser; preserves artwork views and per-member identities. |

## Maintenance

| Command | Scope |
|---|---|
| [maintenance/archive.py](maintenance/archive.py) | Audit repository content and transfer payloads only after JOAQUIM verification. |
| [maintenance/audit_preprocessing.py](maintenance/audit_preprocessing.py) | Read-only preprocessing evidence; writes only a new audit directory. |
| [maintenance/check_structure.py](maintenance/check_structure.py) | Read-only ownership, active-link, relocation and evidence checks. |
| [maintenance/check_work_locations.py](maintenance/check_work_locations.py) | Inspect the active PC checkouts and storage roots or check planned absolute destinations without writing files. |
| [maintenance/check_puromycin_resume.py](maintenance/check_puromycin_resume.py) | Compare the December puromycin B processing and intake identities before changing package sources or reviewing a resume. A match alone cannot authorize execution. |
| [maintenance/stage_figure_library_cutover.py](maintenance/stage_figure_library_cutover.py) | Historical cutover. Verify the copied technical tree and stage its enrollment. |
| [maintenance/rehearse_figure_library_cutover.py](maintenance/rehearse_figure_library_cutover.py) | Historical cutover. Rehearse activation with the staged enrollment. |
| [maintenance/publish_figure_library_cutover.py](maintenance/publish_figure_library_cutover.py) | Historical cutover. Publish the verified library activation. |

## Paper

| Command | Scope |
|---|---|
| [paper/figure_02/check_provisional_freshness.py](paper/figure_02/check_provisional_freshness.py) | Read-only check of a provisional Figure 2 assembly against saved input hashes, gate receipts, runtime and the current cohort pointer; reports selected-fish changes separately from snapshot drift. Requires `--package` and `--cohort-root`. It does not approve a cohort or model. |
| [paper/figure_01/panel_a/build.py](paper/figure_01/panel_a/build.py) | Normalize the supplied vector preparation scheme to the plot font. |
| [paper/figure_01/panel_b/build_protocol.py](paper/figure_01/panel_b/build_protocol.py) | Draw an exploratory, fully vector Figure 1B from active experiment timing. |
| [paper/figure_01/panel_c/build_session.py](paper/figure_01/panel_c/build_session.py) | Build an editable SVG schematic of the Figure 1 session protocol. |
| [paper/figure_01/panel_e/edit_display.py](paper/figure_01/panel_e/edit_display.py) | Guarded E-only display edits using the current trace and selected frozen F rows. |
| [paper/figure_01/panels_d_e/reproduction/render_saved_traces.py](paper/figure_01/panels_d_e/reproduction/render_saved_traces.py) | Render Figure 1 example traces from the versioned allDelay-full-v1 export. |
| [paper/figure_01/panels_d_e/reproduction/render_scaled_log_traces.py](paper/figure_01/panels_d_e/reproduction/render_scaled_log_traces.py) | Compare Figure 1 C/D traces with trial-scaled log vigor baselines. |
| [paper/figure_01/panels_e_f_g_h/reproduction/audit_camera_gaps.py](paper/figure_01/panels_e_f_g_h/reproduction/audit_camera_gaps.py) | Audit >10 ms intervals back to immutable camera/tracking text logs. |
| [paper/figure_01/panels_e_f_g_h/reproduction/audit_legacy_cadence.py](paper/figure_01/panels_e_f_g_h/reproduction/audit_legacy_cadence.py) | Compare arrival-clock and legacy presumed-cadence processing for Figure 1. |
| [paper/figure_01/panels_e_f_g_h/reproduction/audit_vigor_alignment.py](paper/figure_01/panels_e_f_g_h/reproduction/audit_vigor_alignment.py) | Reproduce Figure 1E/F frame, detector and bin alignment without changing panels. |
| [paper/figure_01/panels_f_g_h/build_version_comparison.py](paper/figure_01/panels_f_g_h/build_version_comparison.py) | Assemble a self-contained, unselected F–H history comparison without re-analysis. |
| [paper/figure_01/panels_f_g_h/build_us_companion.py](paper/figure_01/panels_f_g_h/build_us_companion.py) | Build the supplementary US-aligned review for the three recordings bound to the 4 December Figure 1 draft. |
| [paper/figure_01/panels_f_g_h/apply_robust_normalization.py](paper/figure_01/panels_f_g_h/apply_robust_normalization.py) | Prepare and guard publication of robust-normalized Figure 1 heatmaps and linked E bands. Scientific draft work, not a presentation-only edit or freeze. |
| [paper/figure_01/panels_f_g_h/recolor_trace10_comparison.py](paper/figure_01/panels_f_g_h/recolor_trace10_comparison.py) | Change the standalone 10sTrace shortlist comparison's shared heatmap scale from authenticated numerical caches; exact raster reconstruction, staged review and guarded publication. |
| [paper/figure_01/panels_f_g_h/reproduction/build_legacy_heatmaps.py](paper/figure_01/panels_f_g_h/reproduction/build_legacy_heatmaps.py) | Build matching, fully vector Figure 1 single-fish legacy-vigor heatmaps. |
| [paper/figure_01/panels_f_g_h/reproduction/render_saved_heatmaps.py](paper/figure_01/panels_f_g_h/reproduction/render_saved_heatmaps.py) | Render paired single-fish Figure 1 heatmaps from versioned processing artifacts. |
| [paper/figure_01/panels_f_g_h/reproduction/render_trace_example.py](paper/figure_01/panels_f_g_h/reproduction/render_trace_example.py) | Render the historical 3sTrace example fish as a signed Figure 1G review heatmap. |
| [paper/figure_01/reproduction/verify_abcd_freeze.py](paper/figure_01/reproduction/verify_abcd_freeze.py) | Verify the historical Figure 1 A-D freeze without changing its artifacts. |
| [paper/figure_02/population.py](paper/figure_02/population.py) | Verify the approved roster, trials and artwork for both Figure 2 layouts. |
| [paper/figure_02/assembly/full_reinforcement.py](paper/figure_02/assembly/full_reinforcement.py) | Prepare and check the Figure 2 candidate using the fully reinforced 3 s Trace schedule. |
| [paper/figure_02/assembly/preview_full_reinforcement.cjs](paper/figure_02/assembly/preview_full_reinforcement.cjs) | Render previews of both candidate layouts and the contrast sheet. |
| [paper/figure_03/population.py](paper/figure_03/population.py) | Start new Figure 3 Delay work here. Verify exploratory eligibility, trial identity and reference membership before use. Primary membership remains unresolved. |
| [paper/figure_03/compare_retained.py](paper/figure_03/compare_retained.py) | Compare four representations of Delay vigor with shared evidence rules on the checked exploratory roster. |
| [paper/figure_03/walk_evidence.py](paper/figure_03/walk_evidence.py) | Verify v02, then compare Pre uncertainty, control predictions and episode rules on retained walks. Default read-only. `--publish` writes a new numerical revision only to its vacant destination. |
| [paper/figure_03/show_walk_evidence.py](paper/figure_03/show_walk_evidence.py) | Test the [offline reader](paper/figure_03/walk_evidence.html) from saved walk decisions. `--publish` creates the matched study once. `--verify-saved` checks the pinned package, exact HTML rebuild and offline rendering. |
| [paper/figure_03/walk_selection.py](paper/figure_03/walk_selection.py) | Compare candidate yield and unpaired flags on the same walks. Repeat selection excluding whole days. `--publish` writes to the vacant numerical revision only. |
| [paper/figure_03/show_walk_selection.py](paper/figure_03/show_walk_selection.py) | Add the [candidate search](paper/figure_03/walk_selection.html) to the verified offline walk reader. Test in memory by default. Use `--publish` once and `--verify-saved` to replay the checks. |
| [paper/figure_03/walk_cohort.py](paper/figure_03/walk_cohort.py) | Authenticate the full Delay inventory, reconcile delivery, clocks, signal, identity and historical evidence, and enforce the exploratory scope. |
| [paper/figure_03/nine_study.py](paper/figure_03/nine_study.py) | Joint suppression comparison. Run as a module in stage order `delay-input`, `development`, `trace-input`, `transfer` for a new version. [Inputs](paper/figure_03/nine_inputs.py) · [Medians and walks](paper/figure_03/nine_simple.py) · [Control-based fits](paper/figure_03/nine_mixed.py) · [Evidence rule](paper/figure_03/nine_rules.py). Preserve the Delay lock before Trace. |
| [paper/figure_03/show_nine_methods.py](paper/figure_03/show_nine_methods.py) | Rebuild and check the [offline reader](paper/figure_03/nine_methods.html) against saved results with `--verify`. Without that flag a vacant study revision is required. |
| [paper/figure_03/trace10_walk_inputs.py](paper/figure_03/trace10_walk_inputs.py) | Use `--measure` once for a vacant revision to verify fixed 10 s assignments and resample 20 s windows from the saved movement grids. |
| [paper/figure_03/trace10_walk.py](paper/figure_03/trace10_walk.py) | Replay full Delay and score 10 s Trace with `--measurements SHA256`. Add `--publish` to seal decisions once. |
| [paper/figure_03/show_trace10_walk.py](paper/figure_03/show_trace10_walk.py) | Verify the [10 s Trace reader](paper/figure_03/trace10_walk.html) with `--manifest SHA256`. Add `--publish` for a new study only. |
| [paper/figure_03/trace_walk_inputs.py](paper/figure_03/trace_walk_inputs.py) | Figure 3 exploratory fixed Trace screen. Use `--measure` once for a vacant revision to verify the December inputs and resample whole bouts from saved grids. |
| [paper/figure_03/trace_walk.py](paper/figure_03/trace_walk.py) | Reproduce full Delay Strict late by default. Give `--measurements SHA256` for the verified Trace stage and `--publish` to seal its decisions once. |
| [paper/figure_03/show_trace_walk.py](paper/figure_03/show_trace_walk.py) | Check the [offline Trace viewer](paper/figure_03/trace_walk.html) against `--manifest SHA256`. Add `--publish` only for an unused study revision. |
| [paper/figure_03/walk_population.py](paper/figure_03/walk_population.py) | Rebuild three populations with eight fixed walk screens. Run the tests and compare to the saved retained results. Use `--publish` only with a vacant numerical revision. |
| [paper/figure_03/show_walk_population.py](paper/figure_03/show_walk_population.py) | Verify the inventory and render the [offline eligibility review](paper/figure_03/walk_population.html) in memory. Use `--publish` once for a vacant study or `--verify-saved` for the published page, numbers and browser checks. |
| [paper/figure_03/show_retained_fish.py](paper/figure_03/show_retained_fish.py) | Inspect D09 or compare the five original disagreements (`--five`) across all cues and in the scoring windows from the saved viewers. |
| [paper/figure_03/show_retained_methods.py](paper/figure_03/show_retained_methods.py) | Render and test the [offline fish and method comparison](paper/figure_03/retained_methods.html) from saved decisions. |
| [paper/figure_03/retained_walk.py](paper/figure_03/retained_walk.py) | Recorded study of individual phase walks after setting aside fish on either historical list. |
| [paper/figure_03/show_retained_walk.py](paper/figure_03/show_retained_walk.py) | Display the retained descriptive walks with observations and uncertainty. |
| [paper/figure_03/retained_overlay.py](paper/figure_03/retained_overlay.py) | Build the local interactive review of retained walks and pooled controls from the [adjacent source template](paper/figure_03/retained_overlay.html). Keep the generated review with its study. |
| [paper/figure_03/three_vigor_pipelines.py](paper/figure_03/three_vigor_pipelines.py) | Reproduce the three exploratory screens on the provisional roster and three historical-list sensitivities. |
| [paper/figure_03/show_three_vigor_pipelines.py](paper/figure_03/show_three_vigor_pipelines.py) | Inspect four fish and the sources of disagreement among the three screens. |
| [paper/figure_03/delay_vigor_pipelines.py](paper/figure_03/delay_vigor_pipelines.py) | Reproduce the earlier exploratory fixed-period comparison across representations. |
| [paper/figure_03/show_delay_vigor_pipelines.py](paper/figure_03/show_delay_vigor_pipelines.py) | Show every history in the earlier fixed-period comparison. |
| [paper/figure_03/delay_walk_screen.py](paper/figure_03/delay_walk_screen.py) | Reproduce the exploratory fitted-curve rule on the earlier roster. |
| [paper/figure_03/flagged_control_curves.py](paper/figure_03/flagged_control_curves.py) | Inspect two held-out controls and compare fitted period responses. |
| [paper/figure_03/vigor_reconstruction.py](paper/figure_03/vigor_reconstruction.py) | Reconstruct the earlier exploratory Delay trajectories without masked keys. |
| [paper/figure_03/vigor_reconstruction_checks.py](paper/figure_03/vigor_reconstruction_checks.py) | Check observation opportunities and reproduce the earlier fixed Test contrast. |
| [paper/figure_03/show_vigor_reconstruction.py](paper/figure_03/show_vigor_reconstruction.py) | Display the saved exploratory reconstruction comparison. |
| [paper/figure_03/test_vigor_pooled.py](paper/figure_03/test_vigor_pooled.py) | Reproduce the early Test comparison with a pooled control prediction. |
| [paper/figure_03/test_vigor_sparse.py](paper/figure_03/test_vigor_sparse.py) | Distinguish unavailable measurements from silence in the pooled Test screen. |
| [paper/figure_03/d12_vigor_swimming.py](paper/figure_03/d12_vigor_swimming.py) | Inspect D12 vigor and movement across phases. |
| [paper/figure_03/d12_bout_medians.py](paper/figure_03/d12_bout_medians.py) | Compare sample and bout weighting for the same D12 measurements. |
| [paper/figure_03/p01_vigor_dynamics.py](paper/figure_03/p01_vigor_dynamics.py) | Display the pooled review’s P01 history without changing classification. |
| [paper/figure_03/test_vigor_methods.py](paper/figure_03/test_vigor_methods.py) | Compare exploratory Test vigor methods on a fixed Delay roster. |
| [paper/figure_02/assembly/build.py](paper/figure_02/assembly/build.py) | Build the Figure 2 review layout, preserving saved versions and source provenance. |
| [paper/figure_02/assembly/replay_event_windows.py](paper/figure_02/assembly/replay_event_windows.py) | Reproduce nominal log medians from the locked December Figure 2 cohort, then evaluate the approved timing margins with the shared trial-window stage. Takes the starting figure package and a staging directory. |
| [paper/figure_02/assembly/complete_event_window_ratios.py](paper/figure_02/assembly/complete_event_window_ratios.py) | Verify finite Trace vigor and combine it with the authenticated Delay shard into the canonical Figure 2 and Figure 3 trial ledger. `calculate` and `finalize` write staged data and provenance. |
| [paper/figure_02/assembly/build_event_window_candidate.py](paper/figure_02/assembly/build_event_window_candidate.py) | Stage and refit the three G–I log-vigor panels with the December event windows, render the assembly, and bind its evidence to the canonical trial ledger. |
| [paper/figure_02/assembly/publish_event_window_candidate.py](paper/figure_02/assembly/publish_event_window_candidate.py) | Install the versioned ledger or verified Figure 2 package on project storage. The figure mode advances the provisional presentation pointer last. |
| [paper/figure_02/assembly/apply_robust_normalization.py](paper/figure_02/assembly/apply_robust_normalization.py) | Prepare and guard publication of the Figure 2 robust-normalization update. Scientific draft work; publication does not freeze a figure. |
| [paper/figure_02/assembly/repair_canvas.py](paper/figure_02/assembly/repair_canvas.py) | Prepare a guarded, unselected canvas-overdraw repair; preserve all geometry/data and require fresh browser evidence before selection. |
| [paper/figure_02/assembly/publish_canvas_repair.py](paper/figure_02/assembly/publish_canvas_repair.py) | Publish only the exact two-canvas repair after fresh browser measurements and visual review, preserving originals and scientific selections under scoped guards. |
| [paper/figure_02/assembly/three_columns.py](paper/figure_02/assembly/three_columns.py) | Retained baseline three-column recipe; publication rejects statistical trial misregistration. Use `align_statistics.py` for the selected compact-label correction. |
| [paper/figure_02/assembly/align_statistics.py](paper/figure_02/assembly/align_statistics.py) | Restore statistical marks to the trajectory trial coordinates; abbreviate only row labels and bind their full explanations to the matching legend, preserving all results. |
| [paper/figure_02/assembly/stats_phase_guides.py](paper/figure_02/assembly/stats_phase_guides.py) | Authenticate every G/H/I statistical mark against saved trial/block positions and restore phase separators, preserving all other artwork through guarded publication. |
| [paper/figure_04/exports/shared_y.py](paper/figure_04/exports/shared_y.py) | Export-only shared signed-vigor y scale for the requested Delay/3sTrace catch panels; remap saved artwork without refitting or changing scientific draft selection. |
| [paper/figure_04/exports/full_window.py](paper/figure_04/exports/full_window.py) | Authenticate saved full-window trial tables, recompute fish summaries and refit six-df spline models with whole-fish bootstrap over [-20,20); separate render and guarded provisional publication stages. |
| [paper/figure_04/exports/finish_full_window.py](paper/figure_04/exports/finish_full_window.py) | Attach scoped invisible frames and create the lossless PNG-based PDF at 600 effective dpi using bundled PDF dependencies. |
| [paper/figure_04/exports/verify_full_window.py](paper/figure_04/exports/verify_full_window.py) | Check all saved plotted point centers, curve vertices and band polygons against full-window numerical outputs and common axes. |
| [paper/figure_04/exports/with_legend.py](paper/figure_04/exports/with_legend.py) | Retained ticket-bound Figure 4 caption/export recipe: prepare a new version from saved artwork; `--visual-review` publishes the inspected PDF and presentation state. Requires its recorded inputs and Mac font paths; no scientific recomputation or freeze. |
| [paper/figure_04/exports/compare_splines.R](paper/figure_04/exports/compare_splines.R) and [runner](paper/figure_04/exports/run_spline_comparison.mjs) | Bounded full-window `nlme`/`mgcv` comparison of fixed splines, REML penalized GAMMs and AR(1); identical saved inputs and whole-fish folds. The runner uses a supplied local WebR extraction and writes exclusive numerical outputs; no paper-state publication. |
| [paper/figure_04/exports/summarize_spline_comparison.py](paper/figure_04/exports/summarize_spline_comparison.py) and [preview](paper/figure_04/exports/render_spline_comparison.py) | Equal-fish CV errors, residual/basis diagnostics, independent reference reproduction, failed-fit accounting and source-bound SVG/PNG comparison. Incomplete candidates are not ranked; no model is automatically adopted. |
| [paper/figure_02/panel_a/reproduction/build_pooled_heatmaps.py](paper/figure_02/panel_a/reproduction/build_pooled_heatmaps.py) | Build scoped Figure 2 A with the selected Figure 1 F–H pipeline and styles. |
| [paper/figure_02/panel_b/reproduction/render_trace_signed.py](paper/figure_02/panel_b/reproduction/render_trace_signed.py) | Render the 3sTrace/control Figure 2B signed heatmap and fish coverage review. |
| [paper/figure_02/panel_g/build_delay_gamm_band.py](paper/figure_02/panel_g/build_delay_gamm_band.py) | Render the exploratory G17 band and matched three-estimator comparison from saved draws. |
| [paper/figure_02/panel_g/build_exploratory_presentation.py](paper/figure_02/panel_g/build_exploratory_presentation.py) | Separate, authenticated Figure 2 G presentation of saved exploratory results. |
| [paper/figure_02/panel_g/build_study_guide.py](paper/figure_02/panel_g/build_study_guide.py) | Build an evidence-bound teaching guide; never fit models or publish figure state. |
| [paper/figure_02/panel_g/reproduction/audit_delay_lmm.py](paper/figure_02/panel_g/reproduction/audit_delay_lmm.py) | Reproduce all saved Delay LMMs and independently check contrast algebra. |
| [paper/figure_02/panel_g/reproduction/render_historical_logmedian.py](paper/figure_02/panel_g/reproduction/render_historical_logmedian.py) | Matched historical LogMedian outcome; unchanged corrected frames and cohort. |
| [paper/figure_02/panel_g/reproduction/render_legacy_metric_lme.py](paper/figure_02/panel_g/reproduction/render_legacy_metric_lme.py) | Prepare a versioned Delay G mixed-effects review using the fixed legacy metric and the designated assembly folder. |
| [paper/figure_02/panel_g/reproduction/render_phase_lmm.py](paper/figure_02/panel_g/reproduction/render_phase_lmm.py) | Observed bout-only medians and separate global/phase-aware LMM contrasts. |
| [paper/figure_02/panel_g/run_delay_gamm_band.py](paper/figure_02/panel_g/run_delay_gamm_band.py) | Bootstrap the December Delay GAMM over whole fish with a joint gap and change band. |
| [paper/figure_02/panel_g/run_independent_review.py](paper/figure_02/panel_g/run_independent_review.py) | Run the isolated Figure 2 G analysis without changing any selected figure. |
| [paper/figure_02/panel_g/run_technical_sensitivity.py](paper/figure_02/panel_g/run_technical_sensitivity.py) | Run the independent, source-only technical protocol sensitivity. |
| [paper/figure_02/panel_g/verify_study_guide.cjs](paper/figure_02/panel_g/verify_study_guide.cjs) | Exercise the Figure 2 G guide, its artworks and notebook import/export in a fresh browser context. Write test exports, screenshots and a verification report to the supplied QA directory. |
| [paper/figure_02/panels_g_h_i/audit_saved_statistics.py](paper/figure_02/panels_g_h_i/audit_saved_statistics.py) | Reconcile hash-bound saved outcomes, bootstrap draws, models and selected SVG statistical labels; produce an external audit without refitting or selecting science. |
| [paper/figure_02/panels_a_d_g/reproduction/render_saved_delay.py](paper/figure_02/panels_a_d_g/reproduction/render_saved_delay.py) | Render descriptive Figure 2 A/D/G Delay-control panels from the saved cohort. |
| [paper/figure_02/panels_d_e/reproduction/audit_bout_statistics.py](paper/figure_02/panels_d_e/reproduction/audit_bout_statistics.py) | Recheck B rank tests and separately audit its zero-baseline reference. |
| [paper/figure_02/panels_d_e/reproduction/review_block_log_median.py](paper/figure_02/panels_d_e/reproduction/review_block_log_median.py) | Compare selected D/E ratios with the legacy log-median outcome on corrected frames. |
| [paper/figure_02/panels_d_e/reproduction/review_bout_only.py](paper/figure_02/panels_d_e/reproduction/review_bout_only.py) | Rebuild both active D/E outcomes under the standing bout-only vigor policy. |
| [paper/figure_02/panels_d_e/reproduction/verify_bout_review.py](paper/figure_02/panels_d_e/reproduction/verify_bout_review.py) | Validate active scientific review without changing frozen/historical files. |
| [paper/figure_02/panels_d_g/reproduction/render_legacy_statistics.py](paper/figure_02/panels_d_g/reproduction/render_legacy_statistics.py) | Figure 2D legacy-style stars and Figure 2G authenticated LME review. |
| [paper/figure_02/panels_e_h/reproduction/render_trace_legacy.py](paper/figure_02/panels_e_h/reproduction/render_trace_legacy.py) | Render exploratory Figure 2E/H using the archived normalized-vigor layout. |
| [paper/figure_02/reproduction/recover_saved_panels.py](paper/figure_02/reproduction/recover_saved_panels.py) | Recover Figure 2 review panels from authenticated, existing processed data. |
| [paper/figure_02/assembly/review_main_windows.py](paper/figure_02/assembly/review_main_windows.py) | Refresh the Figure 2 block row from the shared event ledger in a separate review package. |
| [paper/figure_04/exports/review_profiles.py](paper/figure_04/exports/review_profiles.py) | Check Figure 4 profiles and optionally save a full-alignment comparison. |
| [paper/figure_03/build_blup_study.py](paper/figure_03/build_blup_study.py) | Build a Markdown and HTML study from completed, authenticated BLUP results. |
| [paper/figure_03/build_main_draft.py](paper/figure_03/build_main_draft.py) | Build and guard the Figure 3 main-paper draft; no classifier fit or freeze. |
| [paper/figure_03/build_study_guide.py](paper/figure_03/build_study_guide.py) | Build a source-bound, offline educational guide; never select analysis/figure state. |
| [paper/figure_03/reproduction/render_trace_legacy_classifier.py](paper/figure_03/reproduction/render_trace_legacy_classifier.py) | Render an exploratory 3sTrace learner review from the archived WIP rule. |
| [paper/figure_03/run_blup_comparison.py](paper/figure_03/run_blup_comparison.py) | Authenticated, isolated Delay/control BLUP calibration and independent stress checks; no method selection or figure-state update. |
| [paper/figure_03/supplement/build_atlas.py](paper/figure_03/supplement/build_atlas.py) | Build/verify/publish a guarded exploratory Figure 3 atlas on external storage. |
| [paper/figure_03/supplement/verify_atlas.cjs](paper/figure_03/supplement/verify_atlas.cjs) | Check the atlas inventory, search, filters and embedded SVGs in a browser. Write frame measurements and UI reports to the candidate directory and screenshots to a supplied directory. |
| [paper/figure_03/verify_main_draft.cjs](paper/figure_03/verify_main_draft.cjs) | Measure the saved Figure 3 draft SVG in a browser. Write a preview to the supplied path and the layout report beside the draft. |
| [paper/figure_03/verify_reference_roles.py](paper/figure_03/verify_reference_roles.py) | Verify exact Figure 3 heatmap/color roles and G observed-outcome transfer. |
| [paper/shared/apply_annotation_alignment.cjs](paper/shared/apply_annotation_alignment.cjs) | Explicit candidate annotation alignment; counterpart verify_annotations.cjs verifies saved artwork |
| [paper/shared/apply_axis_geometry.cjs](paper/shared/apply_axis_geometry.cjs) | Explicit candidate-axis edits; counterpart verify_axis_geometry.cjs verifies saved artwork |
| [paper/shared/assemble_svg.py](paper/shared/assemble_svg.py) | Compose replaceable SVG panels from a declarative paper-figure layout. |
| [paper/shared/build_legend_review.py](paper/shared/build_legend_review.py) | Scoped candidate SVG/legend publication without recomputation; the separate no-candidate branch reconstructs Figure 1 numerical artwork. No freeze. |
| [paper/shared/calibrate_layout_frames.py](paper/shared/calibrate_layout_frames.py) | Separate preset comparison; never rewrites selected figure artifacts or state. |
| [paper/shared/collect_layout_evidence.cjs](paper/shared/collect_layout_evidence.cjs) | Open the prepared Figure 1 and 2 browser check pages and trigger saved-SVG measurement. Write browser reports to the candidate directory and screenshots to the supplied directory or the system temp directory. |
| [paper/shared/collection.py](paper/shared/collection.py) | Apply explicit main-paper layout ownership to authenticated selected drafts. |
| [paper/shared/correct_relationships.py](paper/shared/correct_relationships.py) | Correct typed panel relationships and named axis-title formatting in drafts. |
| [paper/shared/frozen_style.py](paper/shared/frozen_style.py) | Check saved SVG styles at final size against authenticated frozen artwork and its legend. |
| [paper/shared/freeze.py](paper/shared/freeze.py) | Standalone freeze gate, usable without importing the scientific libraries. |
| [paper/shared/lock_versions.py](paper/shared/lock_versions.py) | Guarded byte-for-byte provisional presentation locks for explicitly selected artwork/PDFs; preserves all exploratory versions and scientific status. |
| [paper/shared/layout.py](paper/shared/layout.py) | Apply explicit main-paper layout ownership to authenticated selected drafts. |
| [paper/shared/measure_layout.cjs](paper/shared/measure_layout.cjs) | Read the supplied SVG inventory and measure panel bounds in a browser. Write the geometry to the supplied JSON path for layout preparation. |
| [paper/shared/measure_packing.cjs](paper/shared/measure_packing.cjs) | Measure allocation bounds from the saved Figure 1 and 2 candidate SVGs. Write preliminary packing JSON beside the candidates. Final publication requires a separate painted-frame check. |
| [paper/shared/publish_axis_geometry.py](paper/shared/publish_axis_geometry.py) | Guarded publication of measured axis presentation corrections; no science edits. |
| [paper/shared/refine_composition.cjs](paper/shared/refine_composition.cjs) | Adjust Figure 1 headings and Figure 2 G scale in the prepared candidate SVGs. Save each starting SVG and rewrite the candidate artwork and presentation maps. |
| [paper/shared/refresh_frame_evidence.py](paper/shared/refresh_frame_evidence.py) | Bind passing fresh browser measurements to an unchanged selected draft under state and source guards; preserves earlier evidence and scientific selection. |
| [paper/shared/reconcile_saved_draft.py](paper/shared/reconcile_saved_draft.py) | Reconcile authenticated saved artwork, caption and scoped state through existing guards; preserve SVG/HTML and frozen selections. |
| [paper/shared/register_axes.py](paper/shared/register_axes.py) | Extend existing draft registries with explicit axis identities; never edit SVGs. |
| [paper/shared/stage_annotations.py](paper/shared/stage_annotations.py) | Stage author-requested legend/heading semantics on measured axis candidates. |
| [paper/shared/build_frozen_explorer.py](paper/shared/build_frozen_explorer.py) | Stage the Explorer library and offline packet from exact freeze releases. |
| [paper/shared/stage_nature.py](paper/shared/stage_nature.py) | Stage and guard the selected main-paper SVG presentation migration. |
| [paper/shared/style_nature_presentation.cjs](paper/shared/style_nature_presentation.cjs) | Explicit profile-bound candidate styling; counterpart verify_nature_presentation.cjs verifies saved artwork |
| [paper/shared/verify_annotations.cjs](paper/shared/verify_annotations.cjs) | Measure saved color-key and condition-heading alignment and write a JSON report. Use `--apply` to update the candidate artwork. |
| [paper/shared/verify_axis_geometry.cjs](paper/shared/verify_axis_geometry.cjs) | Verify registered axis leaves in the saved candidate SVGs and write a geometry report. Use `--apply` for geometry edits or `--center-labels` for label centering. |
| [paper/shared/verify_collection.cjs](paper/shared/verify_collection.cjs) | Check the Figure 1 and 2 collection at desktop, narrow and print sizes. Write screenshots, a print PDF and a JSON report to the supplied directory or the system temp directory. |
| [paper/shared/verify_layout_frames.py](paper/shared/verify_layout_frames.py) | Read-only frame checks, browser review generation and bound evidence collection. |
| [paper/shared/verify_nature_presentation.cjs](paper/shared/verify_nature_presentation.cjs) | Measure registered typography and stroke widths in the saved candidate SVGs and write a style report. Use `--apply` to update stroke widths in the candidate artwork. |
| [paper/shared/working_copy.py](paper/shared/working_copy.py) | Prepare/reuse hash-verified editable frozen/draft SVGs, measure effective SVG properties and verify the scoped current state. |

## Figure 3 command map

Direct files under `paper/figure_03/` are grouped here by responsibility. Use the linked catalogue entries above and below for the full paths. Prefixes include all their variants.

| Responsibility | File stems |
|---|---|
| Score inputs, classification and plots | `delay_score_inputs`, `classify_delay_vigor`, `build_delay_scores`, `render_delay_scores`, `delay_event_windows`, `delay_before_pairing_points` |
| Training, testing and model comparisons | `delay_training_*`, `delay_test_comparison`, `early_test`, `learner_pilot`, `delay_pilot_comparison`, `delay_joint_replay`, `run_blup_comparison`, `build_blup_study` |
| Measurement and evidence checks | `delay_continuous_*`, `delay_interpolated_*`, `delay_stillness*`, `delay_vigor_gap_check`, `delay_brief_bout_precision`, `delay_direct_methods` |
| Trajectories and expression | `delay_trajectory_*`, `delay_temporal_details`, `delay_expression_*` |
| Presentation, guides and validation | `build_main_draft`, `verify_main_draft`, `verify_reference_roles`, `build_study_guide`, `delay_study_*` |

Separate scopes cover `trace3/`, `supplement/` and `reproduction/`. For individual dynamics read the [stage order](paper/figure_03/delay_dynamics/study.md) and [atlas template](paper/figure_03/delay_dynamics/atlas.html) before considering a new revision. Importing the package's common module changes process thread settings.

## Reviews

| Command | Scope |
|---|---|
| [reviews/browser_links.py](reviews/browser_links.py) | Read-only checks of published viewer links and version references. |
| [reviews/main_event_panels.py](reviews/main_event_panels.py) | Check saved Figure 2 and Figure 3 panels against the event ledger, source bins and resamples. |
| [reviews/replay_historical_studies.py](reviews/replay_historical_studies.py) | Run the isolated Figure 1 fixed-bout and Step 3 replays against verified archived inputs. |
| [reviews/library.py](reviews/library.py) | Check review links and publish a portable reading library from existing reviews and scientific state. |
| [reviews/retired_inventory.py](reviews/retired_inventory.py) | Explain historical archive aliases in `python -B -m scripts.reviews.library audit-navigation`. Original publication checks and source discrepancies remain visible. |

## Workflows

| Command | Scope |
|---|---|
| [workflows/macos/run_legacy_with_paths.py](workflows/macos/run_legacy_with_paths.py) | Run an existing script on macOS with opt-in Windows path relocation. |
| [workflows/metrics/compare_response_magnitude.py](workflows/metrics/compare_response_magnitude.py) | Descriptive fish-level suppression comparison with paired-metric bootstrap. |
| [workflows/metrics/cohort_observation_review.py](workflows/metrics/cohort_observation_review.py) | Reconcile the December behavioral inventory, selected stimulus logs and verified per-fish observations on F:. |
| [workflows/metrics/pool_delay_observations.py](workflows/metrics/pool_delay_observations.py) | Pool QC-passing Delay and control observations with equal-fish weighting and publish the descriptive review on F:. |
| [workflows/metrics/verify_butterworth_bout_freeze.py](workflows/metrics/verify_butterworth_bout_freeze.py) | Replay the frozen 40 Hz bout detector and compare all reviewed excerpts against the saved evidence. |
| [workflows/metrics/replay_guided_detector_review.py](workflows/metrics/replay_guided_detector_review.py) | Replay the guided detector study from its frozen inputs. Exploratory builders run in temporary storage. |
| [workflows/metrics/compare_train_test_windows.py](workflows/metrics/compare_train_test_windows.py) | Compare Pre-Train with pooled late-Train/early-Test CS trials for every fish. |
| [workflows/replay_mk801_historical.py](workflows/replay_mk801_historical.py) | Historical MK-801 replay against authenticated Parquets. |
| [workflows/check_mk801_replay_inputs.py](workflows/check_mk801_replay_inputs.py) | Before historical replay, run `.venv/Scripts/python.exe -B -m scripts.workflows.check_mk801_replay_inputs` to check the helper, reader, verifiers, exporters and saved receipt identities. No observations are replayed. |
| [workflows/verify_historical_trials.py](workflows/verify_historical_trials.py) | Authenticate three sentinel and terminal trial pairs under the earlier event policy. Add `--geometry` to replay the saved grid checks. Run `--bins` separately for the two historical activity tables and heatmap checks. Use `with historical_project(project, rid) as stage` for historical numerical readers such as `compact_export.export`. Reconstructed tables must match both source and historical receipts. |
| [workflows/trace/audit_increasing_trace_protocol.py](workflows/trace/audit_increasing_trace_protocol.py) | Classify every incTrace protocol using only Cycle and Reinforcer event times. |
| [workflows/trace/prepare_runs.py](workflows/trace/prepare_runs.py) | Prepare an all-fish fixed-trace pipeline config from the raw folder. |
| [workflows/trace/reproduction/cohort_and_legacy_labels.py](workflows/trace/reproduction/cohort_and_legacy_labels.py) | Freeze the complete 3sTrace cohort and package provisional WIP labels. |
| [workflows/trace/reproduction/run_legacy_full59.py](workflows/trace/reproduction/run_legacy_full59.py) | Finish exploratory 3sTrace Figures 2–4 for all 59 complete fish. |
| [workflows/windows/common.ps1](workflows/windows/common.ps1) | Shared manifest-completion helper; sourced by stages, not a standalone workflow |
| [workflows/windows/delay.ps1](workflows/windows/delay.ps1) | Maintained Delay launcher: -Stage pipeline-analysis, resume or complete-analysis; forwards original stage parameters |
| [workflows/windows/stages/delay_complete_analysis.ps1](workflows/windows/stages/delay_complete_analysis.ps1) | Complete the technical allDelay pipeline and LME stages |
| [workflows/windows/stages/delay_pipeline_analysis.ps1](workflows/windows/stages/delay_pipeline_analysis.ps1) | Run the resumable allDelay technical workflow |
| [workflows/windows/stages/delay_resume.ps1](workflows/windows/stages/delay_resume.ps1) | Resume authenticated allDelay technical stages |
| [workflows/windows/stages/trace_pipeline.ps1](workflows/windows/stages/trace_pipeline.ps1) | Prepare and run the fixed-trace technical pipeline |
| [workflows/windows/stages/trace_process_ingested.ps1](workflows/windows/stages/trace_process_ingested.ps1) | Process complete ingested fixed-trace/control triplets |
| [workflows/windows/trace.ps1](workflows/windows/trace.ps1) | Maintained Trace launcher: -Stage pipeline or process-ingested; preserves separate protocol/cohort checks |

## Cross-figure proof

The [proof builder](paper/shared/main_proof.py) checks saved analysis displays and calls its [adjacent renderer](paper/shared/main_proof.cjs). The default check is read-only. The save option writes a separate cross-figure review and leaves gallery selections unchanged.

## Study commands under review

These paths identify active work for the [Plan 20 handoff](../Plans/20_ANALYSIS_CODEBASE_CLEANUP.md#archive-handoff--29-december-2026). Check each study's inputs and revision before use. Catalogue inclusion does not approve an analysis or authorize a rerun.

- The US-aligned example study pairs a [companion refresh](paper/figure_01/panels_f_g_h/refresh_us_companion.py) with an [independent clock and artwork check](paper/figure_01/panels_f_g_h/verify_us_companion.py). Review and retain the pair with the scoped study.
- The [block-range renderer](paper/figure_02/assembly/block_range.py) rescales an existing layout for a particular comparison. Treat it as a version-specific recipe.
- [Acquisition feedback](reviews/imaging_feedback.py) supports the [page origin check](reviews/imaging_origin.py). [Blanking](reviews/imaging_blanking.py), [cue coverage](reviews/imaging_cue_coverage.py) and [visit checks](reviews/imaging_visits.py) support the [imaging plan](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md).
- The [imaging startup checkpoint](reviews/imaging_startup.py) checks the saved movie, clock and behavior alignment in stages. Keep the stage records together under Processed Data. Its [study publisher](reviews/imaging_startup_study.py) adds the clock and first-image comparison to the recording atlas.
- The provisional Experiment E workflow separates [measurement](workflows/delay/experiment_e.py), [binning](workflows/delay/experiment_e_bins.py), [summaries](workflows/delay/experiment_e_summary.py) and [plots](workflows/delay/experiment_e_plots.py).
- The untreated comparison has separate [intake](workflows/delay/untreated_intake.py), [measurement](workflows/delay/untreated_measure.py), [summaries](workflows/delay/untreated_summary.py) and [plots](workflows/delay/untreated_plots.py). Check dependencies on the Experiment E helpers before consolidating either workflow.

## Recovered and retired sources

Twenty-six completed recipes were retired after native transfer/hash verification. After extracting their reusable helpers, three further completed drivers and one redundant helper facade were retired. This is 29 completed drivers plus one helper facade; exact pre-refactor originals for all 111 former files remain recoverable. No numerical dataset or scientific definition was deleted.

- [Initial retirement inventory](../records/repository-archive/script-organization-20261024/transfer-inventory.json).
- [Post-extraction retirement inventory](../records/repository-archive/script-extracted-drivers-20261024/transfer-inventory.json).
- [Source identity and relocation record](../records/repository-archive/script-organization-20261024/README.md).

The dated audit is assessment evidence; this catalogue describes the current physical command tree.

- Read-only checks include the [evidence dependency checker](reviews/evidence.py), [Figure 2 event-window audit](reviews/figure2_evidence.py), [Figure 2 cohort check](reviews/check_figure2_cohort_claim.py) and [Figure 3 exploratory early-Test replay](paper/figure_03/learner_pilot.py).
- The [figure guide verifier](reviews/figure_shelf.py) checks guide members before including the guide in regenerated review pages.
- The [CA8 plane reconstruction](reviews/imaging_ca8_planes.py) replays the pilot controller and compares the movie with archived visit groups. See [Plan 11](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#plane-reconstruction-for-20241015_01) for input versions, limits and interpretation.
- The [four-visit comparison](reviews/imaging_visit_comparison.py) scores the two passes independently against the stack. The [recording atlas producer](reviews/imaging_recording_atlas.py) links the [experiment and recording pages](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/study.md>) to the verified evidence. Run its module with `--check` to validate navigation without writing. The catalog publisher checks the atlas before linking each record.
- The [Visit 1 analysis](reviews/imaging_visit_one.py) compares cue peaks, rechecks log timing and pins the historical Arduino and C# sources. The [study producer](reviews/imaging_landmark_study.py) carries the preceding snapshot forward with [new images and legends](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/20241015_01.md#visit-1-across-both-passes>). Refresh catalog links from the reviewed study manifest.
- The [candidate A analysis](reviews/imaging_candidate_a.py) scores all 88 saved sections and tests position predictions from tissue outside the target. Its [study producer](reviews/imaging_candidate_study.py) adds the [images and interpretation](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/20241015_01.md#candidate-a-through-the-anatomical-stack>) to the Visit 1 atlas. The catalog reads the profile and cue scores from the verified run.
- The [candidate B analysis](reviews/imaging_candidate_b.py) checks the original slice-63 point and competing peaks. Its [study producer](reviews/imaging_candidate_b_study.py) adds the [B images, comparison and interpretation](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/ca8/20241015_01.md#candidate-b-through-the-anatomical-stack>). See [Plan 11](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#current-migration-status-and-next-comparison) for the limit of these exploratory tests and the return to cue alignment.
- [20240910_02 startup](reviews/imaging_startup.py) checks one continuous 15-plane top recording using the [review methods](<../src/classical_conditioning/reviews/imaging_startup.py>). From Analysis run `.venv/Scripts/python.exe -B -X utf8 -m scripts.reviews.imaging_startup STAGE --destination PATH` in order with `movie`, `clock` and `compare`. Use a fresh `imaging-top-startup-20240910-02-YYYYMMDD-vN` folder under Processed Data/paper-behavioral-reanalysis for the first stage and reuse it for the next two. The [run manifest](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-startup-20240910-02-20261229-v1/manifest.json>) pins the executed code. The [atlas producer](reviews/imaging_startup_study.py) verifies the maintained lookup against every stored ID. Review and version the pinned study and catalog destinations before a new publication. See [the agreed checkpoint](<../Plans/extra/20240910_02-acquisition-and-synchronization.md>).
- [20240910_02 whole cue](reviews/imaging_cue_trace.py) uses the [review methods](<../src/classical_conditioning/reviews/imaging_cue_trace.py>) to compare the original log, the archived trial and the raw movie. Run `.venv/Scripts/python.exe -B -X utf8 -m scripts.reviews.imaging_cue_trace --destination PATH` from Analysis with a fresh `imaging-top-cue-20240910-02-YYYYMMDD-vNN` folder under Processed Data/paper-behavioral-reanalysis. See the [run and fixed inputs](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-cue-20240910-02-20261229-v01/manifest.json>) for the HDF5 reader, movie, templates and clocks. The [study producer](reviews/imaging_cue_trace_study.py) carries the preceding atlas forward and adds the [cue comparison](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261229-v07/top/20240910_02.md#conditioning-cue-45>). Version the destinations and source hashes for future runs.
- [20240910_02 paired visits](reviews/imaging_cue_pair.py) compares both clock assignments, original trial pixels and native field correspondence. Run `.venv/Scripts/python.exe -B -X utf8 -m scripts.reviews.imaging_cue_pair --destination PATH` from Analysis with a new `imaging-top-pair-20240910-02-YYYYMMDD-vNN` folder under Processed Data/paper-behavioral-reanalysis. The [verified run](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-pair-20240910-02-20261230-v01/manifest.json>) pins both windows, input checks and tests. The [study producer](reviews/imaging_cue_pair_study.py) carries the previous atlas forward with [CS 5 and 45](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v01/top/20240910_02.md#cs-5-and-cs-45>). Version inputs and destinations together.
- [Full top recording](reviews/imaging_recording.py) compares both origins for all cues and pulses against the verified archive and anatomical stack. From Analysis use the project Python with `-B -X utf8 -m scripts.reviews.NAME --destination PATH`. Run [imaging_trial_replay](reviews/imaging_trial_replay.py) in its own new Processed Data run, then [imaging_recording_inputs](reviews/imaging_recording_inputs.py) and [imaging_recording](reviews/imaging_recording.py) in a second new run. These are version-specific producers. For a fresh run, update the destinations first, then bind the newly verified archive manifest and timestamped inputs.json digests before comparison. Keep all old runs immutable. Refresh the [shared atlas](reviews/imaging_recording_study.py) with new version pins before publishing the [catalog](reviews/imaging_catalogue.py). See [scope and uncertainties](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#full-recording-of-20240910_02).
- [Transfer to 20240910_03](reviews/imaging_top_transfer.py) tests the two hypotheses relative to the end of the movie. Run [imaging_top_inputs](reviews/imaging_top_inputs.py), [imaging_dense_trials](reviews/imaging_dense_trials.py) in a separate archive run, then imaging_top_transfer on the first run with the verified `--clock-pin` and `--archive-pin`. These versioned scripts require fresh destinations and updated pins before a rerun. Use the same module command as above. The [manifest](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-recording-20240910-03-20261230-v01/manifest.json>) gives both clock and comparison commands and the [archive record](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-archive-20240910-03-20261230-v01/manifest.json>) gives the dense read. Run [imaging_top_transfer_study](reviews/imaging_top_transfer_study.py) before updating the catalog. See [Plan 11](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#full-recording-of-20240910_03).
- [Inter-pass drift](reviews/imaging_drift.py) checks CS 35–44 in 20240910_02 and 03 with the [review methods](../src/classical_conditioning/reviews/imaging_drift.py). Use the existing module convention with [imaging_drift_inputs](reviews/imaging_drift_inputs.py) and then imaging_drift with the same `--destination` and the verified `--inputs-pin` from inputs.json. Both stages are specific to the saved recordings and require a fresh version and new pins for a rerun. See the [run and command record](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-drift-20240910-20261230-v01/manifest.json>) and [comparison](../Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md#drift-correction-during-cs-35-to-44). The [drift atlas](reviews/imaging_drift_study.py) feeds the two new imaging catalog tables.
- [First top slot in 20240910_02](reviews/imaging_cue_slot.py) replays all four variable-length archived trials under both origins. Run `.venv/Scripts/python.exe -B -X utf8 -m scripts.reviews.imaging_cue_slot --destination PATH` from Analysis with a new `imaging-top-slot-20240910-02-YYYYMMDD-vNN` folder under Processed Data/paper-behavioral-reanalysis. The [verified run](<../../Processed Data/paper-behavioral-reanalysis/imaging-top-slot-20240910-02-20261230-v01/manifest.json>) records the physical inputs and code. Version the [atlas producer](reviews/imaging_cue_slot_study.py) destinations and pins for future [four-trial comparisons](<../../Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v02/top/20240910_02.md#four-trials-in-slot-1>).
- The [fish membership export](reviews/fish_catalogue_memberships.py) and [workbook publisher](reviews/fish_catalogue_workbook.py) use roster evidence for catalogue membership. [Open the current fish catalog](<F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261230-v05/Historical experiment and fish inventory - paper memberships.xlsx>). The [current figure membership publisher](reviews/fish_catalogue_current_figures.py) reconciles the December 6 baseline with the selected figure rosters. The [imaging catalog publisher](reviews/imaging_catalogue.py) and [workbook builder](reviews/imaging_catalogue.mjs) extend the verified inventory with acquisition, protocol, timing, source and notebook evidence. Follow the [catalog maintenance procedure](../docs/project-maintenance/analysis-and-paper.md#maintain-the-fish-catalog).
- MK-801 workflows cover the [raw restart](workflows/run_mk801_raw_restart.py), [checkpoint resume](workflows/resume_mk801_raw_checkpoint.py), [direct rebuild from originals](workflows/run_mk801_direct_originals.py) and [queue reconciliation](workflows/reconcile_mk801_direct_originals.py).
- [Ordered figure browser](reviews/ordered_library.py): guarded figure-page,
  catalogue, reading-snapshot and recovery publication through review_library.py.
- [Version discovery](reviews/versions.py): source-bound saved-artwork inventory,
  embedded payload adapters, declared panel views and single-version controls.
- [Current panel views](reviews/panel_defaults.py) resolves current artwork, legends, accepted selections and comparison routes for the project browser.
- [Figure 4 legacy exports](reviews/legacy_exports.py) groups the 59-fish family
  for browsing and keeps each historical view searchable by its original identity.
- [Frozen panel navigation](reviews/frozen_navigation.py) matches the artwork hashes
  in scoped scientific selection records to saved browser views.
- [PC figure workspace](reviews/pc_landing.py) publishes the current presentation links, panel selections and searchable catalogue on F:.
- [Historical preview routes](reviews/folder_routes.py) verifies the two early Delay packages and adds their navigation to the PC reader. Run `python -m scripts.reviews.folder_routes` on the enrolled PC. A repeat verifies the same committed files.
- The [publication hook](reviews/publication_hook.py) provides project startup guidance and checks committed manifests for missing receipts in the initiating session. Keep its [receipt recovery helper](reviews/delay_inventory_publication.py) available until the migration in [Plan 20](../Plans/20_ANALYSIS_CODEBASE_CLEANUP.md#item-10--delay-inventory-pilot) is complete.
- Figure 3's [Delay builder](paper/figure_03/build_delay_scores.py) uses the [individual score inputs](paper/figure_03/delay_score_inputs.py) and [renderer](paper/figure_03/render_delay_scores.py) for its pinned observational draft.
- For the Delay learner study, the [original pilot comparison](paper/figure_03/delay_pilot_comparison.py) reconciles the [vigor pilot](paper/figure_03/classify_delay_vigor.py), [movement pilot](paper/figure_03/early_test.py) and saved typical-speed/P90 results. The [Test comparison](paper/figure_03/delay_test_comparison.py) and [within-window bout deletion](paper/figure_03/delay_brief_bout_precision.py) evaluate the early-Test evidence.
- The [direct-method comparison](paper/figure_03/delay_direct_methods.py) reconstructs acquisition contrasts, eligibility sensitivities and movement endpoints. The [temporal detail analysis](paper/figure_03/delay_temporal_details.py) compares scheduled Test blocks and state-conditioned, censored bout-transition times.
- The [training comparison](paper/figure_03/delay_training_comparison.py) and [late-only and timing validation](paper/figure_03/delay_training_timing.py) supply the acquisition evidence. The [joint replay](paper/figure_03/delay_joint_replay.py) independently reconstructs the primary decisions and exercises whole-rule simulations. The [fish and fraction summary](paper/figure_03/delay_expression_summary.py) joins both phases, binds the components and checks all decisions against the replay.
- The [study publisher](paper/figure_03/delay_expression_study.py) combines the [precision and timing sections](paper/figure_03/delay_study_evidence.py) and [interactive fish profiles](paper/figure_03/delay_study_profiles.py). Use its `--render-source` option to render an edited study manuscript to a fresh HTML destination.
- The [training control contrasts](paper/figure_03/delay_training_control_contrasts.py) recover the held-out control reference and each fish’s signed departure in log units alongside the original search ranks.
- For Delay trajectories, see the [population description](paper/figure_03/delay_continuous_population.py), [individual control bands](paper/figure_03/delay_trajectory_bands.py), [control-day sensitivity](paper/figure_03/delay_trajectory_center_days.py), [pre-pairing screen](paper/figure_03/delay_before_pairing_points.py), [independent validation](paper/figure_03/delay_trajectory_validation.py), [method comparison](paper/figure_03/delay_trajectory_crosswalk.py) and [atlas publisher](paper/figure_03/delay_trajectory_atlas.py).
- The Delay [movement analysis](paper/figure_03/delay_continuous_movement.py), [replay](paper/figure_03/delay_continuous_movement_audit.py) and [reader](paper/figure_03/delay_continuous_reader.py) cover vigor and immobility across cues. The [stillness analysis](paper/figure_03/delay_stillness.py) and [report](paper/figure_03/delay_stillness_reader.py) focus on tracked and moving frames.
- Individual Delay dynamics uses [the package](paper/figure_03/delay_dynamics/__init__.py) and [stage receipts](paper/figure_03/delay_dynamics/common.py). Run the [extractor](paper/figure_03/delay_dynamics/extract.py), [bout diagnostics](paper/figure_03/delay_dynamics/support.py) and [disjoint calibration](paper/figure_03/delay_dynamics/calibration.py) before comparing [temporal models](paper/figure_03/delay_dynamics/models.py) with the [trajectory analysis](paper/figure_03/delay_dynamics/trajectory.py), [simulations](paper/figure_03/delay_dynamics/simulation.py) and [forecast tests](paper/figure_03/delay_dynamics/forecast.py).
- The [matched comparison](paper/figure_03/delay_dynamics/comparison.py), [robustness checks](paper/figure_03/delay_dynamics/robustness.py) and [independent recalculation](paper/figure_03/delay_dynamics/audit.py) feed the [study publisher](paper/figure_03/delay_dynamics/atlas.py) and [reader](paper/figure_03/delay_dynamics/viewer.js). See the [study record](paper/figure_03/delay_dynamics/study.md) for run order. Use the [verification stage](paper/figure_03/delay_dynamics/verification.py) to exercise [browser checks](paper/figure_03/delay_dynamics/verify.cjs) and focused unit tests.
- The [vigor curve fit](paper/figure_03/delay_interpolated_vigor.py), [gap check](paper/figure_03/delay_vigor_gap_check.py) and [individual curve reader](paper/figure_03/delay_interpolated_vigor_reader.py) cover interpolation within phases.
- Figure 4 includes a [CS profile lineage check](paper/figure_04/exports/catch_lineage.py) and [CS block reconstruction](paper/figure_04/exports/reprocessed_blocks.py).
- Figure 4's [reprocessed catch draft](paper/figure_04/exports/reprocessed_catches.py) uses the [December catch inputs](paper/figure_04/exports/catch_inputs.py) and [shock-overlap check](paper/figure_04/exports/catch_shock_overlap.py).
- Shared numerical verification includes the [stimulus review](workflows/metrics/delay_stimulus_review.py), [stimulus-gate replay](workflows/metrics/replay_stimulus_gates.py) and [pooled Delay replay](workflows/metrics/verify_pooled_delay.py).
- The [three-assay timing regression](workflows/metrics/verify_cs_us_policy.py) checks the routine CS–US trial calculation against direct timestamp masks on authenticated saved grids.
- The December Figure 2 assembly uses the [saved-grid reader](paper/figure_02/assembly/replay_event_windows.py), [finite-sample ratio check](paper/figure_02/assembly/complete_event_window_ratios.py), [model and artwork builder](paper/figure_02/assembly/build_event_window_candidate.py) and [version publisher](paper/figure_02/assembly/publish_event_window_candidate.py). The [Delay sample adapter](paper/figure_03/delay_event_windows.py) supplies coverage and the Figure 3 membership. Both figures use the routine CS–US estimator.
- [Historical browser repair](reviews/pc_browser_repair.py) updates navigation for files moved to F: while preserving the original browser records.
- [PC review reconstruction](reviews/reconstruct_pc_review.py) builds an isolated,
  verified temporary union of a historical JOAQUIM review and its enrolled F:
  members. On the Windows PC, supply the project-home-relative page and package:

  ```powershell
  .\.venv\Scripts\python.exe -m scripts.reviews.reconstruct_pc_review 'ClassicalConditioning Outputs/figures/figure-02/panels-b-e-h/versions/figure-02-3strace/CONTENTS.html' --complete-package 'ClassicalConditioning Outputs/figures/figure-02/panels-b-e-h/versions/figure-02-3strace'
  ```

  Open the printed page. The receipt records copied identities and unresolved
  navigation. It does not interpret dynamic JavaScript, CSS URLs or absolute
  filesystem links. Without `--complete-package`, `--include` adds individual
  project-home-relative targets. Temporary directories are not automatically
  deleted; handle them under the artifact review procedure.
- [PC union reader](reviews/pc_union_reader.py) is an alternative read-only,
  foreground localhost server for relative browser links; it does not duplicate
  the two stores. It does not fix absolute filesystem links or native readers.
- [PC union link audit](reviews/check_pc_union_links.py) is the historical
  check of projected cross-drive HTML and SVG links. It binds its report to
  the transfer manifest and requires the original archive. The current PC
  browser uses [the published link checker](reviews/browser_links.py).

## Figure 4 local exploratory model pilots

- [build_figure4_delay_model_draft.py](paper/figure_04/delay_model_draft/build_figure4_delay_model_draft.py): exploratory pilot or exact-render check; no scientific freeze.
- [check_figure4_delay_model_draft.cjs](paper/figure_04/delay_model_draft/check_figure4_delay_model_draft.cjs): exploratory pilot or exact-render check; no scientific freeze.
- [build_figure4_3strace_model_draft.py](paper/figure_04/trace3_model_draft/build_figure4_3strace_model_draft.py): exploratory pilot or exact-render check; no scientific freeze.
- [check_figure4_3strace_model_draft.cjs](paper/figure_04/trace3_model_draft/check_figure4_3strace_model_draft.cjs): exploratory pilot or exact-render check; no scientific freeze.

## Additional scoped assay and presentation commands

These workflows are grouped by operation and scope. Their availability does not establish scientific approval.

For the retained Figure 2 Trace bundles, use the project Python from the Analysis checkout.
These checks use the project resolver to authenticate retained files by their
recorded identities. They read historical outputs under the October methods.

```powershell
.venv/Scripts/python.exe scripts/paper/figure_02/trace3/build_figure2_trace3_panels.py --verify-saved
.venv/Scripts/python.exe scripts/paper/figure_02/trace10/assemble_figure2_trace10.py verify-saved
```

The 10sTrace command reports the historical starting SVG separately from saved
numerical and render inputs. Verification requires the original
`DE-corrections/render/render-evidence.json` and fails when that file is missing.
On this Windows PC, write operations in these commands and the 10sTrace
calculation command require `--output-dir` under
`F:/Analysis + Paper/Paper Figures/Workspace/Figures`. Start an independent
candidate directory for a render or assembly. Current analyses follow the
[December processed-data decision](../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026).

- [align_figure2_columns.py](paper/figure_02/assembly/align_figure2_columns.py)
- [analyze_figure1_trace3_learner_candidates.py](paper/figure_01/panels_f_g_h/analyze_figure1_trace3_learner_candidates.py)
- [analyze_figure2_trace10.py](paper/figure_02/trace10/analyze_figure2_trace10.py)
- [analyze_figure2_trace3_matched.py](paper/figure_02/trace3/analyze_figure2_trace3_matched.py)
- [analyze_figures34_3strace.py](paper/shared/trace3/analyze_figures34_3strace.py)
- [analyze_figures34_trace10.py](paper/shared/trace10/analyze_figures34_trace10.py)
- [analyze_trace10_learners.py](analyze_trace10_learners.py)
- [assemble_figure2_trace10.py](paper/figure_02/trace10/assemble_figure2_trace10.py)
- [assemble_figure2_trace3_matched.py](paper/figure_02/trace3/assemble_figure2_trace3_matched.py)
- [audit_figure2_heatmap_ab.py](paper/figure_02/assembly/audit_figure2_heatmap_ab.py)
- [audit_figure2_heatmap_ab_followup.py](paper/figure_02/assembly/audit_figure2_heatmap_ab_followup.py)
- [audit_trace10_learner_shortlist.py](audit_trace10_learner_shortlist.py)
- [build_figure2_trace3_panels.py](paper/figure_02/trace3/build_figure2_trace3_panels.py)
- [build_figure3_3strace_ae.py](paper/figure_03/trace3/build_figure3_3strace_ae.py)
- [build_figure4_3strace_preliminary.py](paper/figure_04/trace3_preliminary/build_figure4_3strace_preliminary.py)
- [build_figure4_3strace_score_draft.py](paper/figure_04/trace3_score_draft/build_figure4_3strace_score_draft.py)
- [check_figure3_3strace_ae.cjs](paper/figure_03/trace3/check_figure3_3strace_ae.cjs)
- [check_figure4_3strace_preliminary.cjs](paper/figure_04/trace3_preliminary/check_figure4_3strace_preliminary.cjs)
- [check_figure4_3strace_score_draft.cjs](paper/figure_04/trace3_score_draft/check_figure4_3strace_score_draft.cjs)
- [check_figures34_3strace.cjs](paper/shared/trace3/check_figures34_3strace.cjs)
- [check_figures34_trace10.cjs](paper/shared/trace10/check_figures34_trace10.cjs)
- [complete_figures34_trace10.py](paper/shared/trace10/complete_figures34_trace10.py)
- [explore_figure2_columns.py](paper/figure_02/assembly/explore_figure2_columns.py)
- [figure2_median_pooling.py](paper/figure_02/assembly/figure2_median_pooling.py)
- [finalize_figures34_3strace.py](paper/shared/trace3/finalize_figures34_3strace.py)
- [finalize_trace3_additions.py](workflows/trace/finalize_trace3_additions.py)
- [finish_figure2_trace10.py](finish_figure2_trace10.py)
- [finish_trace10_example.py](finish_trace10_example.py)
- [finish_trace10_learner_selection.py](finish_trace10_learner_selection.py)
- [maintenance/storage_migration.py](maintenance/storage_migration.py)
- [measure_figure1_trace3_replacement.cjs](paper/figure_01/panels_f_g_h/measure_figure1_trace3_replacement.cjs)
- [measure_figure2_exploration.cjs](paper/figure_02/assembly/measure_figure2_exploration.cjs)
- [measure_saved_figure.cjs](paper/shared/measure_saved_figure.cjs)
- [measure_trace10_example.cjs](paper/figure_01/trace10_example/measure_trace10_example.cjs)
- [polish_trace10_report.py](paper/figure_01/trace10_learner_selection/polish_trace10_report.py)
- [process_delay_additions.py](workflows/delay/process_delay_additions.py)
- [process_trace10_additions.py](process_trace10_additions.py)
- [process_trace3_additions.py](workflows/trace/process_trace3_additions.py)
- [publish_figure2_trace10.py](publish_figure2_trace10.py)
- [publish_figure3_3strace_ae.py](paper/figure_03/trace3/publish_figure3_3strace_ae.py)
- [publish_figure4_3strace_preliminary.py](paper/figure_04/trace3_preliminary/publish_figure4_3strace_preliminary.py)
- [publish_figure4_3strace_score_draft.py](paper/figure_04/trace3_score_draft/publish_figure4_3strace_score_draft.py)
- [refine_figure2_axes.py](paper/figure_02/assembly/refine_figure2_axes.py)
- [render_figures34_3strace.py](paper/shared/trace3/render_figures34_3strace.py)
- [render_figures34_trace10.py](paper/shared/trace10/render_figures34_trace10.py)
- [render_trace10_de_correction.py](paper/figure_02/trace10/render_trace10_de_correction.py)
- [render_trace10_example.py](render_trace10_example.py)
- [render_trace10_learner_comparison.py](paper/figure_01/trace10_learner_selection/render_trace10_learner_comparison.py)
- [repair_figures34_3strace_layout.py](paper/shared/trace3/repair_figures34_3strace_layout.py)
- [replace_figure1_trace3_example.py](paper/figure_01/panels_f_g_h/replace_figure1_trace3_example.py)
- [resume_trace10_additions.py](resume_trace10_additions.py)
- [review_figure1_trace3_runner_up.py](paper/figure_01/panels_f_g_h/review_figure1_trace3_runner_up.py)
- [review_figure2_exploration.py](paper/figure_02/assembly/review_figure2_exploration.py)
- [run_trace3_additions.py](workflows/trace/run_trace3_additions.py)
- [show_figure1_panel_h_five_options.py](paper/figure_01/panels_f_g_h/show_figure1_panel_h_five_options.py)
- [trace10_panel_statistics.py](paper/figure_02/trace10/trace10_panel_statistics.py)
- [verify_figures34_3strace.py](paper/shared/trace3/verify_figures34_3strace.py)


## Scoped trace successors and retained entry points

These successors organize the existing trace operations. They preserve scientific
formulas and input contracts; their availability does not authorize executing an
analysis or publishing a figure. Browser evidence and candidate locations are
explicit; existing selected/frozen artifacts are not regenerated by maintenance.

| Maintained command | Contract |
|---|---|
| [paper/figure_01/trace10_learner_selection/analyze.py](paper/figure_01/trace10_learner_selection/analyze.py) | Existing fixed-trace ranking calculation; refuses an existing populated run. |
| [paper/figure_01/trace10_learner_selection/audit_shortlist.py](paper/figure_01/trace10_learner_selection/audit_shortlist.py) | Existing strict-pre-US/actual-US audit; no ranking-rule replacement. |
| [paper/figure_01/trace10_learner_selection/publish_comparison.py](paper/figure_01/trace10_learner_selection/publish_comparison.py) | `prepare` or guarded `publish`; publication needs an actual visual note and `--browser-evidence-dir` with comparison/preferred reports. |
| [paper/figure_01/trace10_example/publish.py](paper/figure_01/trace10_example/publish.py) | Separate successor: `--prepare` or `--publish-note`, explicit `--staging-dir`, optional exact `--browser-evidence` file. |
| [paper/figure_02/trace10/finalize.py](paper/figure_02/trace10/finalize.py) | `prepare`, `verify` or guarded `publish`; `--candidate-dir`, explicit `--browser-evidence` for verification, actual visual note for publication. |
| [paper/figure_02/trace10/publish_spacing.py](paper/figure_02/trace10/publish_spacing.py) | Spacing candidate with `--candidate-dir`; explicit previous/new browser evidence for prepare/verify; guarded publish delegates with parameters. |
| [workflows/trace/ingest_fixed10_additions.py](workflows/trace/ingest_fixed10_additions.py) | Existing fixed-trace intake/audit interface and protected source rules. |
| [workflows/trace/resume_fixed10_additions.py](workflows/trace/resume_fixed10_additions.py) | Exact sealed-plan recovery contract; changed code or partial stages fail closed. |

The [command-successor record](../records/repository-archive/folder-audit-follow-up-20261028/command-successors.json) identifies seven root trace facades. The exact
[finish_trace10_example.py](finish_trace10_example.py) original is a
source-bound reproduction dependency. The scoped example publisher imports
[render_trace10_example.py](render_trace10_example.py) for its renderer and helpers.
New entry points follow the [script lifecycle](../docs/project-maintenance/script-lifecycle.md).

Historical sealed runs bind their original source tree. Do not reseal an old plan
or weaken hash checks to run it through changed code. Exact pre-maintenance source,
configuration, test and environment declarations are recoverable through the
[implementation record](../records/repository-history/2026-10-28-folder-audit-implementation/README.md).
Compatibility entry points preserve command names, not permission to replay an
old publication/intake transaction against current selected state.

The trace comparison `prepare` operation performs its recorded coverage audit
and illustrative rendering; Figure 2 `verify` also recomputes the recorded saved
test statistics. These are scientific/audit operations with their original input
contracts, not generic display or harmless browser-only checks. This maintenance
used `--help`, synthetic tests and source checks; it did not execute those modes.

### Lightweight figure operations

Working-copy `display-target` and `begin` accept `--state`; full `verify` remains
separate. The assembler supports `--preview --legend` into a fresh task directory.
The review builder supports candidate SVG/legend publication without numerical
reconstruction. See the figure workflow's Lightweight work section for guards.
Pass `--state`, `--baseline`, `--candidate-svg` and/or `--candidate-legend`, and
`--update-current` for presentation publication. SVG changes also need declared
changes, fresh layout evidence and actual visual review. Coordinate edits to data
graphics/ancestors require mapping-aware layout tools. Without candidate inputs,
the builder enters Figure 1 reconstruction (`--output`); it rejects other scoped
states before importing numerical dependencies. It is not an ordinary edit route.
[Incremental browser registration](reviews/incremental.py) is reached through
`review_library.py build --changed <new-bundle> --scope figure-02`; full builds
remain explicit. It appends fresh bundles and requires authenticated recovery before registering changed historical sources.
