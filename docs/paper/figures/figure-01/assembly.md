# Figure 1 vector assembly preview

**Scope:** Technical reference for supported commands and implementation/comparison routes. Some recipes below are historical or exploratory. Accepted paper methods are defined by [Current figures](../README.md) and the exact frozen selections; this manual does not supersede them.

This is a **layout preview**, not an approved manuscript figure or a change to
the scientific panel registry. The working map has A preparation, B
condition-timing inset, C session sequence, D/E matched tail-angle/vigor
traces, and F/G/H Delay/3sTrace/control single-fish heatmaps.
The panel map can be changed in the JSON without changing the composer.

[Historical panel comparisons](#historical-panel-comparisons--22-december-2026)

## Rebuild

These commands document the original build sequence. The [27 December preflight](../../../../Plans/20_ANALYSIS_CODEBASE_CLEANUP.md#d5-strengthen-checks) found the A–D inputs but could not resolve the four E–H sources. Treat both examples using `figure1-assembly.json` as historical. Do not rebuild missing files from this recipe. Use the [Figure 1 guide](README.md) for the frozen selection.

```powershell
& '.venv-trace\Scripts\python.exe' scripts/paper/figure_01/panel_a/build.py
& '.venv-trace\Scripts\python.exe' scripts/paper/figure_01/panel_b/build_protocol.py --variant v4
& '.venv-trace\Scripts\python.exe' scripts/paper/figure_01/panel_c/build_session.py --variant v2
& '.venv-trace\Scripts\python.exe' scripts/build_figure1_trace_panels.py
& '.venv-trace\Scripts\python.exe' scripts/paper/figure_01/panels_f_g_h/reproduction/build_legacy_heatmaps.py
& '.venv-trace\Scripts\python.exe' scripts/paper/shared/assemble_svg.py configs/paper-figures/figure1-assembly.json --export png
```

Use `--watch` to rebuild when a source SVG or the layout JSON changes. Use
`--strict` only after every slot has a selected source; it rejects placeholders.
For one-panel review, add `--panel A` (or another panel ID); this writes
`panels/Fig1_PanelA.svg` and the requested PNG/PDF under the resolved figure
output folder. Other figure manifests can set their own `figure_id` for the same
naming convention.
For example, refine the A scheme at `schemes/Fig1_PanelA_Setup_DejaVuSans_v1.svg`, run
`--panel A --export png`, inspect `panels/Fig1_PanelA.png`, then run the full command
above. The layout can also carry text repairs, crop, source choice, or position
changes for one panel. B can be removed from a later layout without touching
C's scheme. `--watch --panel A --export png` refreshes its preview as its
source SVG changes.
The same script can assemble other figures from another JSON with `canvas` and
`panels`. Each panel has an `id`, `box` `[x,y,width,height]`, and optional
`source` path relative to the layout's `storage_root`. Sources may be SVG, PNG, or JPEG; SVG
remains vector, while a generated raster plot is embedded at its original
resolution. `view_box` crops a compound SVG without editing its source.
Changing a panel's `source` or replacing that file changes
only that panel's content on the next build. The output SVG embeds its sources
as vector elements and prefixes their IDs and CSS classes. The `.svg.json`
sidecar records input hashes and missing slots. The repository holds only the
layout recipe and composer; scheme assets, fonts, assembled figures, and
individual panel previews originally lived under
`J:\ClassicalConditioning Outputs\ORGER-JOAQUIM\outputs\figure1-assembly\`.

The 26 October disposition below records byte-for-byte retention of the five
supplied J: drive SVGs in the original `schemes/` folder. Names ending
`_source.svg` identify archival artwork. Versioned SVGs are editable proposals. The current layout selects A's font-normalized SVG,
B exploratory v4, and C exploratory v2. Earlier B and C proposals remain in
`schemes/`, with their earlier combined review at `figure1-exploratory-BC.svg`.
The supplied files are named:

| Original | Recorded scheme name |
| --- | --- |
| Asset 6 | `Fig1_PanelA_Setup_source.svg` |
| Asset 10 | `Fig1_PanelB_ConditionTiming_source.svg` |
| Asset 7 | `Fig1_PanelsB-C_ProtocolAlternative_source.svg` |
| Asset 11 | `Fig1_PanelsB-C_SessionTimeline_source.svg` |
| Asset 5 | `Fig1_PanelsB-C_SessionTimelineAlternative_source.svg` |

On 26 October 2026, the five redundant top-level SVG copies in the old layout were removed after
direct byte comparison with these retained named sources. Old root/J: references
resolve through the recovery index and relocation map; the PNG previews remain.
The [disposition](<../../../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-26-storage-disposition-review/root-svg-disposition.json>)
records exact paths and hashes. No selected artwork was changed.

The author clarified that these five pairs are distinct historical alternatives
for Figure 1's opening panels. Their PNGs now live beside the retained SVGs in
`schemes/`, with the same figure/panel/descriptive base names and `.png` instead
of `.svg`. The [naming record](<../../../../../Paper Figures/Recovery/Maintenance Records/repository-history/maintenance-evidence/2026-10-26-storage-disposition-review/historical-figure1-png-renaming.json>)
preserves original identities and old root/J: aliases. Every variant's artwork
bytes remain unchanged; current selected artwork still resolves from scoped state.

For an exploratory replacement without changing the selected panel in the
layout, use `--replace-panel-source B=schemes/Fig1_PanelB_ConditionTiming_exploratory.svg`
with `--output` set to a separate SVG path in the scoped figure workspace. Use
`--panel B` for a standalone review and without it for the whole figure. The override and
its source hash are recorded in the output's `.svg.json` sidecar.
The override drops crop and font-repair instructions tied to the selected
source, so a clean replacement C SVG is not cropped using the old compound
Illustrator file's coordinates.

## Typography

The repository's scientific plot theme uses bundled **DejaVu Sans**. The
selected A, B, and C source SVGs now declare DejaVu Sans themselves, as do
the F/G/H vector heatmaps. A's outlined "Basal illumination" glyphs were
replaced with live DejaVu Sans text; its original vector artwork is retained
in the untouched source asset. B/C exploratory versions use live text and
consistent regular/bold roles. New figure layouts can set
`font_family`; the default is DejaVu Sans. The regular and bold font files and
their license were supplied in the assembly package’s `fonts/` folder. For Inkscape export,
`font_directory` supplies a local Fontconfig file so PNG/PDF use those same
glyphs rather than substituting another system font.

## Artwork changes in this preview

| Change | Reason |
| --- | --- |
| A retains Asset 6's apparatus; its embedded letter and outlined basal-illumination text are replaced by live DejaVu Sans. | Aligns typography and panel lettering with the scientific plots. |
| B v4 gives Control three separate example-trial lanes. Each has one US dot, a question-mark time tick, and a full-size CS bar matching the paired rows. | Makes the one-US-per-trial relationship explicit while showing that Control onset varies. |
| C v2 omits the final viability-check card and legend item; its four phase cards expand to use the width. | Focuses C on the session phases while retaining the protocol counts and short/long US distinction. |
| F/G/H are individual fish heatmaps from the legacy distal angular speed metric; all use the same signed bout-log recipe, 0.5 s bins, DejaVu Sans, `managua_r`, and fixed −0.25…+0.25 colour limits. | Makes the three examples directly comparable and keeps all heatmap cells as SVG rectangles. |
| D/E show the same authenticated Delay fish (`20221115_07`) and global CS trials 9, 17, 63, 66, and 93. D is pre-CS-median-centred tail angle in degrees; E is unscaled frame-level legacy vigor in rad/ms. | Keeps the paired traces measured, matched by frame/trial, and independently replaceable as SVG panels. |
| The selected A SVG converts Illustrator `rgba()` to RGB plus opacity. | Prevents Inkscape from rendering the translucent apparatus circle as black. |

The active C protocol retains the 500 ms final event in its data specification;
it is deliberately absent from the visible v2 panel. Historical C v1 remains
available. All F/G/H fish IDs and source hashes are recorded in the SVG JSON
sidecars next to their panel data.

## Remaining slots

The current D/E traces and F/G/H heatmaps are review examples rather than a
final choice of manuscript fish or activity metric. Each source can be changed
in the layout manifest and rebuilt without regenerating unrelated panels.

## Current review v3 (5 October 2026)

Selected B v5 restores one shared Control bar with pale alternative US dots
and unknown latency ticks. E retains its five full-range overview traces;
`E-detail` is an auxiliary SVG belonging to E, with only Early and Late Train
y zooms. F/G/H use heatmap v2 with trial-specific [−15, 0) s baselines.
Use the recovery records for earlier sources and review assemblies.

Rebuild the changed assets and composition:

```powershell
.venv-trace\Scripts\python.exe scripts/paper/figure_01/panel_b/build_protocol.py --variant v5
.venv-trace\Scripts\python.exe scripts/paper/figure_01/panels_f_g_h/reproduction/build_legacy_heatmaps.py
.venv-trace\Scripts\python.exe scripts/build_figure1_vigor_zoom.py
.venv-trace\Scripts\python.exe scripts/paper/shared/assemble_svg.py configs/paper-figures/figure1-assembly.json --strict --export png
```

The E zoom builder verifies its cached measured-trace data against existing
SHA-256 sidecars and checks the movement artifact against its completion marker.
The heatmap builder independently validates its source artifacts. See
`FIGURE1_HEATMAPS.md` for signal definitions and validation results.

## 6 October 2026: E all-trial overlay review

A–D use the hashed frozen SVG snapshots in `frozen/2026-10-05-ABCD`; the frozen baseline is [−15, 0) s. D was recentered to this interval before freezing (largest reference shift 0.49 degrees). E v4 now overlays untransformed raw vigor on the exact stored 0.5 s heatmap values for all five trials. All rows retain −20 to +20 s, with shared raw y limits 0–0.6 rad/ms and shared heatmap-value limits −1.25 to +0.75. The y display clips large raw peaks; earlier full-range SVGs remain available. Bars are behind the black trace and retain missing-bin gaps. There is no separate inset or x zoom. `scripts/build_figure1_vigor_overlay.py` is the historical E overlay builder. It checks source hashes, baseline bounds, bin centers, and exact saved-value equality. F–H remain pending review. The review assembly uses this chat’s A–H lettering; older C/D review adapters retain historical names.

## Standing layout and scientific relationships

Author directions, 15 and 30 October 2026; source panel IDs remain distinct from
displayed letters. Resolve actual current artwork and bindings from scoped state.
F/G/H share displayed-trial Y coordinates and equal gaps between their heatmap
data-axis rectangles. D/E/F’s example relationship requires authenticated common
stored frame/trial inputs, measured times, E’s documented raw-frame normalization,
and exact selected source-F rows in E’s color bands; it does not imply a common
layout row or normalization. Preserve source-to-display mappings.
D/E require equal physical widths of actual data areas, excluding titles/ticks/
trial descriptions, and matching horizontal/vertical letter-to-plot offsets.
Example block/trial labels have matching profile typography in a separate column
outside the Y title, never inside the title-to-tick-label strip. Condition headings
center over their own data rectangles with a shared baseline. Keep E’s local
shared-scale Y spine/ticks even when numerical labels and quantity titles are
shared. Register authenticated scale mappings and recheck after affected edits.

### Historical panel comparisons · 22 December 2026

[A–C schematics](#ac-schematics) · [D–E measured traces](#de-measured-traces) · [D–H example selection and scaling](#dh-example-selection-and-scaling) · [F–H heatmaps](#fh-heatmaps)

The 22 December 2026 comparison index and project home review draw on saved methods, legends and linked evidence. Execution remains **unverified** in those reviews. Release and panel decisions remain with the frozen packages.

The following distinctions come from the saved SVG labels and freeze records. They describe earlier displays. Execution and scientific validity were not reassessed. Identifiers in parentheses are SHA-256 prefixes of the inspected artwork.

#### A–C schematics

Setup, cue timing and session timeline alternatives in A–C are schematic choices.

See [Artwork changes in this preview](#artwork-changes-in-this-preview) for the apparatus, timing inset and session timeline revisions.

#### D–E measured traces

- **D and E, Delay example.** The distal tail-angle trace uses the pre-cue median as its centre (52fdc46). Frame vigor in rad/ms (952cc96) was also displayed with train zooms and an inset. The overlay (a7d8f56) places half-second heatmap values on a separate axis, leaves missing bins blank and clips the displayed raw peaks above 0.6 rad/ms. The display limit is not an exclusion rule.

See the [6 October overlay review](#6-october-2026-e-all-trial-overlay-review) for the build and saved-value checks.

#### D–H example selection and scaling

- **Example choice and scaling · 20 October and 13 November.** The fixed 10 s Trace candidates used direct one-second medians from supported positive bout frames, centred on each trial’s baseline bins. The November assembly illustrates fixed 3 s Trace. Changing the example and assay changes what the panel illustrates. This comparison cannot establish a population effect. [10 s candidate legend](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-d-h/versions/figure-01-trace10-learner-selection-20261020/history/colour-range-30694e910c45/comparison-legend.md>) · [November assembly legend](<../../../../../Paper Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-arial-panel-a-20261113/legend.md>)

- **D–H, example selection.** The 3 s Trace runner-up comparison (63d47c6) juxtaposed ranks 2 and 3 using unsmoothed response-minus-baseline log vigor. Replacing an example changes the illustrated fish, without providing a group comparison.

- **Angle sampling and heatmap scale · figure-01-december-reanalysis-20261206-v01.** The draft compares native samples with local angles interpolated on the reconstructed capture clock before summation at 700 Hz. Each view uses its own sampled baseline. For the heatmap the baseline median and scaled median absolute deviation set the centre and scale within each trial. The example fish were chosen visually, which limits generalization. [Draft legend](<../../../../../Paper Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/legend.md>) · [Verification record](<../../../../../Paper Figures/Workspace/Figures/figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/verification.json>)

#### F–H heatmaps

- **October F–H scoring and bin width.** The October 9 series compares full bouts with direct time bins, means with medians and alternative bin widths. These choices change the statistic or temporal support. A palette change alone supplies no independent comparison. [Binning history](<../../../../records/figure-history/figure-01/fgh-colour-and-binning-history-2026-10-09.md>) [Original assessment](<../../../../records/figure-history/figure-01/fgh-analysis-assessment-2026-10-08.md>)

- **F–H, sample weighting.** The [October processing freeze](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/versions/fgh_v1_layout_freeze_20261009/frozen-version1/freeze.json>) assigns each visible bout’s median log vigor to its eligible samples. Baseline percentiles use eligible samples in [−15, 0) s. Subtract P50, divide by half the P90–P10 range and clip to [−1, 1]. A zero range leaves the scale undefined. The [one-second Trace illustration](#dh-example-selection-and-scaling) uses a separate scoring recipe.

- **Baseline reference.** The baseline-window review compares 15 and 20 seconds of pre-cue support on the same example. A within-example change in display scaling cannot establish a preferred population baseline. [Window review](<../../../../records/figure-history/shared/baseline-window-review.md>)

- **3 December timing and reconstruction.** The Delay replay contrasts clocks used to estimate tail speed and checks how native reconstruction changes the earlier heatmaps. Clock choice and the filtering of unsupported frames can both change the comparison. [Frame clock](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-03-delay-frame-clock/study.md>) [Native reconstruction](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-03-figures-1-2-native-bout-rebuild/study.md>)

- **3 December movement boundaries.** The raw-boundary and dual-threshold examples examine which events count as movement when the onset and continuation rules differ. These case checks cannot establish sensitivity across all recordings. [Boundary examples](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-03-six-fish-raw-boundary-test/study.md>) [Dual thresholds](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-03-three-fish-dual-threshold/study.md>)

- **4 December fixed-bout vigor.** Holding bout membership fixed isolates the effect of the angle signal on reported vigor. The follow-up compares smoothing of signed distal angle. Neither comparison tests how many bouts a new detector would admit. [Fixed bouts](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/study.md>) [Filter follow-up](<../../../../../Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies/2026-12-04-fixed-bout-vigor/angle-filter-followup/study.md>)
