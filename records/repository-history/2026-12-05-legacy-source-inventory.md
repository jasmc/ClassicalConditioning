# February–March 2026 legacy source inventory

Dated 2026-12-05. Source evidence is from Git objects in the Analysis checkout. The modern comparison uses committed develop `9a0c8ac6ebc36b63dcba893be1a6cdc7908e606d`. This is a source inventory. Historical environments, external artifacts and numerical execution were outside this check.

## Starting tree and branch sequence

The pre-February tree `27d97a211da06ecd8d2fd0bfdf9502e5c871eb65` (Jan 29, 23:08 UTC) contains 21 files. Its parent `6ac250b5f65b4a392a8287df27fc48f5c850f54a` (Jan 29, 11:52 UTC) has the same path inventory. The five content changes between them are steps 2, 4 and 5, `6_LearnersQuantification_new.py`, and `experiment_configuration.py`. The starting tree has numbered steps 1–6, the distinct learner `_new` branch, seven shared helpers, three original `my_*` modules, and four editor/ignore/image artifacts. The first February commit adds two paths.

| Date UTC | Commit | Verified change against its parent |
| --- | --- | --- |
| Feb 4 | `55ce3b2` | Adds learner `_improved` and editor settings. Changes steps 4/5 and learner `_new`. |
| Feb 5 | `0c93685` | Adds learner `_WIP`. Changes steps 1/4/5, the base, improved and new learners, experiment configuration, the detailed original experiment settings, plotting style and workspace. |
| Feb 6 | `b0dfcb3` | Changes steps 3/4/5 and learner WIP around discard handling/saving, plus editor settings/workspace. Current local and remote-tracking main tip and common ancestor with develop. |
| Feb 6 | `e4fe3f4` | Introduces parallel LogMedian steps 3/4/5 and a WIP LogMedian learner, alongside updates to original numbered scripts and WIP. Adds discarded-fish heatmap diagnostic and changes path helper/workspace. Removes the temporary spine-anchor image. |
| Feb 6 | `ff023ee` | Removes original steps 3/4/5 and the base, new, improved and WIP learner files from this branch. Renames the WIP LogMedian learner to `6_LearnersQuantification_LogMedian.py` with identical blob content. |
| Feb 6 | `9923f70` | Migrates all numbered entry points to named `PipelinePaths`. Adds `pipeline_utils.py` and `heatmap_utils.py`. Updates analysis/I/O helpers and the discarded grid. |
| Feb 10 | `4cce480` | Changes only LogMedian steps 3 and 4. Step 3 switches to All 3s Trace and completes a named-path migration. Step 4 narrows selected-fish lookup when discarding and adds the inferno palette. |
| Feb 11 | `8e4596b` | Adds the data-flow text and `open_scaled_vigor_df.py`. Changes steps 3–6, experiment configuration, pipeline utilities and the discarded grid. |
| Feb 14 | `2f63ef4` | Changes only step 2 among surviving programs. Removes the three detailed `my_*` modules from this branch. Latest February baseline. |
| Mar 24 | `bf46bf7` | Changes only step 2, nine lines each way. Changes the example trial display from 40 to 20 s, PNG to SVG, CS to CS/US, and alters panel width, palette and lower color limit. March baseline and local/remote-tracking LogMedian tip. |

The February and March trees each have 22 files. Stages 1 and 3–6, their helpers, the discarded grid, and the standalone viewer are byte-identical across those two snapshots. The configuration and cohort comparison therefore uses one shared source set. Step 2 needs both snapshots. The 10 commit IDs and the start tree preserve intermediate variants even where retained `legacy/` sources have the same basenames.

## Utilities, dependencies and current routes

| Historical source and dependency | Current route and comparison boundary |
| --- | --- |
| `experiment_configuration.py::get_experiment_config` embeds experiment selectors, block/window settings and machine-local Windows paths. `general_configuration.py::GeneralConfig` carries validation, filtering, bout and plot defaults. A numbered script can override the active experiment independently of another script. | `classical-conditioning resolve-config --experiment <id> --project-dir <save-dir>` exports the resolved settings and trial map. Compare biological protocol identity, trial and block assignment, time boundaries and units with [experiment definitions](../../src/classical_conditioning/config/experiments.py) and [trial-map construction](../../src/classical_conditioning/config/trial_map.py). The strict [run config](../../src/classical_conditioning/run_config.py) and supported [JSON configurations](../../configs/README.md) bind technical settings; scoped scientific selection is separate. |
| `file_utils.py::create_folders` creates a named path bundle from the configured save root. `fish_id` parses identity from filenames. `pipeline_utils.py` filters from discard/exclusion lists and applies filename suffixes such as `_selectedFish`. Check the discard flag, list bytes and resolved source names together. | [Path guards](../../src/classical_conditioning/paths.py), [identity types](../../src/classical_conditioning/config/identity.py), and the [production run guide](../../docs/running-analysis/run-pipeline.md) bind outputs and recording identity through verified raw triplets, resolved configuration and manifests. Filename suffix agreement alone cannot verify cohort identity. |
| Step 1, `data_io.py` and `analysis_utils.py` take a matched tracking, camera and stimulus text triplet and emit per-fish data. Stages 3–6, step 2 and the utilities depend on those output conventions. Many `.pkl` payloads explicitly use gzip. | Use `validate-raw`, `audit-tracking`, `verify-protocol` and the supported `candidate-grid700-runner` route documented in the run guide. [Output provenance](../../docs/running-analysis/outputs-and-provenance.md) documents lossless Parquet intake and subsequent artifacts. Compare clocks, join eligibility and trace support before comparing values. |
| `pipeline_utils.py` computes/reconstructs scale and trial summaries in addition to loading data. `open_scaled_vigor_df.py` inspects saved tables. `heatmap_utils.py`, `plotting_style.py` and `figure_saving.py` handle matrix assembly, rendering and output names. `test_discarded_heatmap_grid.py` produces an exploratory display from historical data and reason lists. | Use a validated saved outcome or a named historical reproduction adapter, with verified artifact identity, as the source for modern plotting. [Current figure routes](../../docs/running-analysis/figure-build-tools.md) select inputs and presentation by scope. For learners, [legacy policy](../../legacy/README.md) identifies the isolated `compare-legacy-learners` adapter. Treat the discarded grid as a diagnostic program rather than automated parity coverage. |

The March tree has no dependency lock or package manifest. Its Python sources directly import NumPy, pandas, SciPy, Numba, Matplotlib, seaborn, cycler, Pillow, tqdm, scikit-learn, statsmodels and statannotations. Those imports identify runtime dependencies without fixing versions. Earlier `my_*` modules are separate reference source. Use the exact Git tree to pair older scripts with their imported helpers, including experiment settings, source files, processed intermediates and discard lists. The current [package metadata](../../pyproject.toml) gives supported modern requirements and does not establish a legacy environment. The Feb 11 flow text documents intent; source and saved provenance decide actual behavior when they disagree.

## Verification

The history table uses `git rev-list --reverse --ancestry-path 27d97a2..bf46bf7` and per-parent name/status diffs. `git ls-tree -r` fixes membership and blob identity. The March delta comes from `git diff 2f63ef4 bf46bf7`. The appendix lists each Python path and every distinct blob observed from the earlier Jan 29 parent through the March baseline. A renamed file can share a blob across rows; an absent path has no blob for that revision.

### Python source variants

Each entry gives a blob prefix and the first tree in this interval that contains it at that path. An entry can persist unchanged across several trees.

| Path | Blob @ first tree |
| --- | --- |
| `1_Preprocessing_IndividualFishPlotting_ProtocolPlotting_Discarding.py` | `5aaa1daaeec6 @ 6ac250b`, `030ca02850a5 @ 0c93685`, `d6a6692417cb @ e4fe3f4`, `1b0cc24a4be0 @ 9923f70` |
| `2_ExampleFishPlotting.py` | `f18929b255e9 @ 6ac250b`, `0d646f3de699 @ 27d97a2`, `8ec41e4cd6ad @ e4fe3f4`, `87f5c6d32e14 @ 9923f70`, `abe9a4b1d8b2 @ 2f63ef4`, `2cdf88d746c7 @ bf46bf7` |
| `3_FishGrouping_LogMedian.py` | `8637212f1b12 @ e4fe3f4`, `f28ad2f1bf2e @ 9923f70`, `9eabd02852a1 @ 4cce480`, `832a36913f48 @ 8e4596b` |
| `3_FishGrouping.py` | `3b05eccc0d5b @ 6ac250b`, `bc528071b07d @ b0dfcb3`, `de544f5fb3ee @ e4fe3f4` |
| `4_ScaledVigorPlotting_LogMedian.py` | `4e899a71ccdf @ e4fe3f4`, `710ec7c18493 @ 9923f70`, `4da36d7b9f2b @ 4cce480`, `c2b6b55c9347 @ 8e4596b` |
| `4_ScaledVigorPlotting.py` | `3e348e89a16d @ 6ac250b`, `d4e82d9b6e0a @ 27d97a2`, `f2652bcec77e @ 55ce3b2`, `f38b6f388166 @ 0c93685`, `7b9c62b8228d @ b0dfcb3`, `4b2c0eeff20e @ e4fe3f4` |
| `5_NormalizedVigorPlotting_LogMedian.py` | `077dfffec3fb @ e4fe3f4`, `4ae88576a924 @ 9923f70`, `a7511b017dbb @ 8e4596b` |
| `5_NormalizedVigorPlotting.py` | `a251f16d461d @ 6ac250b`, `d2ddcaa434af @ 27d97a2`, `c269d2cea1c8 @ 55ce3b2`, `115603021a2a @ 0c93685`, `f14095d53dec @ b0dfcb3`, `ce1815cfa7cb @ e4fe3f4` |
| `6_LearnersQuantification_improved.py` | `3ad22be1d480 @ 55ce3b2`, `a35ed22e6dc0 @ 0c93685` |
| `6_LearnersQuantification_LogMedian.py` | `45778b217462 @ ff023ee`, `5fd325c54044 @ 9923f70`, `1b8b2c849229 @ 8e4596b` |
| `6_LearnersQuantification_new.py` | `41b61606dbee @ 6ac250b`, `c7cd067759e8 @ 27d97a2`, `97176153ddb3 @ 55ce3b2`, `6a1ab1809814 @ 0c93685` |
| `6_LearnersQuantification_WIP_LogMedian.py` | `45778b217462 @ e4fe3f4` |
| `6_LearnersQuantification_WIP.py` | `431b409309d6 @ 0c93685`, `eaae19127585 @ b0dfcb3`, `6428bd189221 @ e4fe3f4` |
| `6_LearnersQuantification.py` | `002dadf4f2f3 @ 6ac250b`, `5e6a879faa4e @ 0c93685`, `0ca38059b056 @ e4fe3f4` |
| `analysis_utils.py` | `d3d4d0247bbd @ 6ac250b`, `f42799c77084 @ 9923f70` |
| `data_io.py` | `ede12a369888 @ 6ac250b`, `239125d3d994 @ 9923f70` |
| `experiment_configuration.py` | `9b04971c8e50 @ 6ac250b`, `7d27aeb936b3 @ 27d97a2`, `631571d413f1 @ 0c93685`, `812d190bd591 @ 8e4596b` |
| `figure_saving.py` | `ba7b1fee112b @ 6ac250b` |
| `file_utils.py` | `980d84c70772 @ 6ac250b`, `9bf1ddc8de36 @ e4fe3f4`, `800aea452a40 @ 9923f70` |
| `general_configuration.py` | `953266829e38 @ 6ac250b` |
| `heatmap_utils.py` | `3357f5272718 @ 9923f70` |
| `my_experiment_specific_variables.py` | `87e7ad2ae4d0 @ 6ac250b`, `e927d6d25cf6 @ 0c93685` |
| `my_functions.py` | `a204e2d0a8d6 @ 6ac250b` |
| `my_general_variables.py` | `f7eae6d95ec8 @ 6ac250b` |
| `open_scaled_vigor_df.py` | `dbcb06a1c40c @ 8e4596b` |
| `pipeline_utils.py` | `354f3aca0f39 @ 9923f70`, `a32c3c2b5e40 @ 8e4596b` |
| `plotting_style.py` | `f00d62f0b1b1 @ 6ac250b`, `acf0c813dc4f @ 0c93685` |
| `test_discarded_heatmap_grid.py` | `96072d18cf50 @ e4fe3f4`, `c29387d84eeb @ 9923f70`, `223f0ef419d7 @ 8e4596b` |

### Retained source at develop HEAD

The crosswalk uses Git blob identity at `9a0c8ac`. Revision labels give the first tree where each matching blob occurs in this inventory. For each path with an exact match, any other blobs listed above require its historical Git tree.

| Retained directory | Exact historical matches |
| --- | --- |
| `legacy/scripts/` | `2_ExampleFishPlotting.py` from `27d97a2`; `3_FishGrouping.py`, `4_ScaledVigorPlotting.py`, and `6_LearnersQuantification_WIP.py` from `b0dfcb3`; `6_LearnersQuantification.py`, `6_LearnersQuantification_improved.py`, and `6_LearnersQuantification_new.py` from `0c93685`. Each retains the same basename. |
| `legacy/helpers/` | `figure_saving.py`, `file_utils.py`, and `general_configuration.py` from `6ac250b`; `plotting_style.py` from `0c93685`. The retained `create_folders` uses the older tuple API. The named `PipelinePaths` versions are later historical blobs. |
| `legacy/modules/` | `my_functions.py` and `my_general_variables.py` from `6ac250b`. |

| Historical paths with no exact retained blob | Closest retained source or disposition |
| --- | --- |
| `1_Preprocessing_IndividualFishPlotting_ProtocolPlotting_Discarding.py`, `5_NormalizedVigorPlotting.py` | Same basenames under `legacy/scripts/` are separate versions. Step 1 shares `run_preprocess` and `run_discard`; step 5 shares the normalized-vigor pipeline entry point `main`. |
| `3_FishGrouping_LogMedian.py`, `4_ScaledVigorPlotting_LogMedian.py`, `5_NormalizedVigorPlotting_LogMedian.py` | The corresponding unsuffixed scripts in `legacy/scripts/` contain the earlier grouping, scaling and normalization stages. Recover the exact LogMedian scripts from Git. |
| `6_LearnersQuantification_WIP_LogMedian.py`, `6_LearnersQuantification_LogMedian.py` | The retained WIP learner is a separate non-LogMedian script. The Git-only WIP LogMedian path was renamed byte-for-byte before later edits under the shorter LogMedian basename. The comparison adapter for retained learners does not select either Git-only path by filename. |
| `analysis_utils.py`, `data_io.py`, `experiment_configuration.py` | Distinct same-name blobs under `legacy/helpers/`. Shared symbols include `find_beg_and_end_of_bouts`, `read_camera`, and `get_experiment_config`, respectively. Compare implementations and configuration values before reuse. |
| `my_experiment_specific_variables.py` | Distinct same-name source in `legacy/modules/`, with its experiment and plotting settings and `my_functions` dependency. Recover exact January/February settings from Git. |
| `pipeline_utils.py` | Git-only utility. Older retained roles are distributed across `legacy/helpers/file_utils.py::load_discarded_fish_ids` and `legacy/scripts/4_ScaledVigorPlotting.py::filter_discarded_fish_ids`. Those symbols cover the discard-list role. Scaling and trial-summary arithmetic require separate comparison. |
| `heatmap_utils.py`, `open_scaled_vigor_df.py` | Git-only utility and viewer. The retained step 4 contains heatmap creation, while the modern pooled heatmap reproduction consumes attributed fish-bin and pooled-bin tables after verifying the cohort. There is no retained standalone viewer. |
| `test_discarded_heatmap_grid.py` | Git-only diagnostic with no retained equivalent script. Modern discard decisions flow through [`assess_discarding`](../../src/classical_conditioning/analysis/discarding.py) and the [production pipeline](../../src/classical_conditioning/pipeline.py). The [saved Delay consumer](../../scripts/paper/figure_02/panels_a_d_g/reproduction/render_saved_delay.py) verifies the saved cohort, and [Figure 2A pooled heatmap reproduction](../../scripts/paper/figure_02/panel_a/reproduction/build_pooled_heatmaps.py) uses that verified cohort. The historical grid shows discarded fish and their reasons. The Figure 2A consumer pools retained fish. These answer different questions. |

[CLI parser and dispatch](../../src/classical_conditioning/cli.py) confirm `resolve-config`, `audit-tracking`, `validate-raw`, `verify-protocol`, `assess-discarding`, and `compare-legacy-learners` as subcommands. `candidate-grid700-runner` is the production runner identifier, not a standalone CLI subcommand.
