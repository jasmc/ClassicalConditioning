# Figure and panel inventory, 6 December 2026

This index maps panel letters to working artwork, accepted science, code and manuscript use. The dated filesystem census supplies individual paths and sizes. Use the [freeze index](../frozen-analyses/selections.md) for precise historical authority and the [review library](../../docs/paper/figures/review-library.md) for retained artwork versions. The following tables use the Analysis panel letters as of this inventory.

## Selected artwork at the time of the inventory

The [live PC panel browser](<F:/Analysis + Paper/START-HERE.html>) follows the current scoped states. For current numerical use, apply the [December processing boundary](../../docs/paper/decisions.md#valid-processed-data-for-current-analyses--6-december-2026). The data-bearing artwork hash for Figure 1 D–H, Figure 3 A–E and Figure 4 A–B in the original census already appeared in Analysis commit `296f6adef1d208b8a4c5876f661e3789460ab0cf` on 3 December. Those exact views are historical. The [4 December Figure 1 example review](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/index.html>) has separate new-generation example inputs. The [Figure 2 input audit](2026-12-06-fixed-3s-staging-assessment.md) distinguishes December Delay observations from historical Trace models in a single 6 December presentation.

**Checkpoint added during this audit.** A concurrent publication added a twelfth scope after the initial state check. The [Figure 2 G–I presentation state](../../docs/paper/figures/figure-02/panels-g-h-i/current-state.json) selects `figure-02-ghi-phase-trials-20261206-v1`. Its SVG, HTML, legend, supplement, verification record, version lock and referenced scientific selection all matched their recorded SHA-256 on inspection. The author locked this presentation, requested retention of other versions and left the formal freeze pending. Follow the state directly for this addition to the dated catalogue.

From the Analysis checkout, the project resolver checked the recorded SHA-256 for the default SVG, review HTML and matching legend in each of the 11 scopes below, plus the single collection HTML. All 34 references resolved. This checks these file identities only. Scientific and visual acceptance remain scoped to their records. Version names below refer to directories under `J:\Analysis + Paper\ClassicalConditioning Outputs\figures`.

| Figure and scope | Physical version or family | Decision relevant to cleanup |
|---|---|---|
| [1 assembly](../../docs/paper/figures/figure-01/current-state.json) | `figure-01/assembly/versions/figure-01-arial-panel-a-20261113` | Selected working assembly. State also binds the historical author-approved assembly and scoped locks. |
| [1 fixed-10s example](../../docs/paper/figures/figure-01/10strace-example/current-state.json) | `figure-01/panels-d-h/versions/figure-01-10strace-example-20261019` | Separate illustrative recording. |
| [1 candidate comparison](../../docs/paper/figures/figure-01/trace10-learner-selection/current-state.json) | `figure-01/panels-d-h/versions/figure-01-trace10-learner-selection-20261020/history/colour-range-30694e910c45` | Selected standalone comparison lives inside a history folder. |
| [2 assembly](../../docs/paper/figures/figure-02/current-state.json) | `figure-02/assembly/versions/figure-02-cs-guides-20261031` | Working A–I composition. |
| [2A standalone](../../docs/paper/figures/figure-02/panel-a/current-state.json) | `figure-02/panel-a/versions/figure-02-a-pooled` | Frozen display. Its exact legend resolves to `figure-02/assembly/versions/offline-layout-20261015/legend.md`. Protect both paths. |
| [2G exploratory](../../docs/paper/figures/figure-02/panel-g/exploratory/current-state.json) | `figure-02/panel-g/current/exploratory` | Separate from the accepted Historical LogMedian G. |
| [3 assembly](../../docs/paper/figures/figure-03/current-state.json) | `figure-03/assembly/current/figure3-main-paper-single-path-20261016` | Unfrozen single-path Delay draft. |
| [3 exploratory](../../docs/paper/figures/figure-03/exploratory-state.json) | `figure-03/assembly/versions/figure3-learner-exploration-g-style-20261015` | All-fish audit and classifier comparison. |
| [4 Delay pilot](../../docs/paper/figures/figure-04/delay-model-draft-state.json) | `figure-04/assembly/versions/figure4-delay-model-draft-20261022` | Six-panel exploratory model. |
| [4 3sTrace pilot](../../docs/paper/figures/figure-04/3strace-model-draft-state.json) | `figure-04/assembly/versions/figure4-3strace-model-draft-20261022` | Separate six-panel model and cohort. |
| [4 two-panel export](../../docs/paper/figures/figure-04/export-current-state.json) | `figure-04/assembly/versions/full-window-with-legend-20261101` | Provisional presentation lock, full-window Delay and 3sTrace curves, associated exports and predecessors. |
| [Main collection](../../docs/paper/figures/main-paper-current-state.json) | Output root, `shared/cross-figure-reviews/main-paper-figures/main-paper-figures.html` | Selected Figures 1 and 2. A matching HTML hash establishes its stored identity only. |

## Panel-level crosswalk

### Reading the artwork by fish-processing generation

| Processing evidence | Artwork to review together | Why the distinction matters for disposition |
|---|---|---|
| Protocol drawings | Figure 1 A–C | These illustrate the apparatus and schedule. A fish-processing cutoff does not date a drawing. |
| Earlier processed inputs | Earlier Figure 1 D–H, Figure 2 assay families, Figure 3 learner drafts, Figure 4 historical exports and model pilots | Keep selected examples, frozen evidence, manual edits and dependencies identifiable. The October 59-fish Figure 4 export family and the separate 179-fish fixed-3s pilot have different scopes. An old artwork date proves an upper bound on when its inputs existed, but cannot identify its exact producer. |
| December example processing | Figure 1 D–H example comparison | F–H identify three specific recordings. The 4 December review documents the detector and capture grid. Check the applicable 5 December refinements before reusing a measurement. [Example run](<F:/Digested Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204/review-selection.json>) |
| Mixed-generation artwork | Earlier Figure 2 presentation with December Delay and historical Trace results | Keep the binding for each panel. Rebuilding the assembly on 6 December did not reprocess every fish. |
| December per-fish reruns, distinct Figure 2 versions | Seven-fish provisional assembly, Trace comparison and 289-fish v2 presentation | These have separate rosters and purposes. The 289-fish roster has 314 assay entries because 25 controls contribute twice. A/D/G have 75/68/75 fish contributing observations, B/E/H have 192/190/192, and C/F/I have 47/46/47. Block eligibility accounts for the smaller middle-row groups. Each entry identifies its producing run time, processing route, assay and panel contributions. [Exact v2 contributions](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-02/assembly/versions/figure-02-presentation-289-20261206-v2/provenance/fish-panel-contributions.csv>) |
| December pooled Delay snapshot | Figure 3 exploratory expression draft | Its source inventory held 94 acquisitions, with 81 passing observational QC at the pinned snapshot. Use the per-fish output and per-panel eligibility before counting contributors. The older learner drafts use separate inputs. [Saved fish scores](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/fish.csv>) · [Bound input paths and hashes](<F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-03/assembly/versions/figure3-delay-expression-20261205/input-provenance.json>) |

The [source selection files](../../configs/paper-figures/selections/) and [frozen records](../frozen-analyses/README.md) identify accepted inputs and historical definitions. The [Figure 1](../../scripts/paper/figure_01/), [Figure 2](../../scripts/paper/figure_02/), [Figure 3](../../scripts/paper/figure_03/) and [Figure 4](../../scripts/paper/figure_04/) code directories below refer to Analysis. Shared assembly utilities, numerical implementations and historical drivers are also catalogued in [scripts](../../scripts/README.md), [src](../../src/README.md) and [figure history](../figure-history/README.md).

| Panel | What exists and what to preserve | Code or shared source family |
|---|---|---|
| 1A | Accepted preparation/illumination schematic. Separate later Arial freeze. | `panel_a`, A–D source verification |
| 1B | Accepted four within-trial contingencies. | `panel_b`, A–D source |
| 1C | Accepted across-session protocol and stimulus schedule. | `panel_c`, A–D source |
| 1D | Accepted measured tail-angle source and later working traces linked to E. | `panels_d_e/reproduction` |
| 1E | Accepted unbinned raw-baseline-scaled traces with exact Delay source-F bands. Current displayed G supplies the matching bands. Earlier V12-row freeze is retained. | `panel_e`, `panels_d_e`, `panels_e_f_g_h` |
| 1F | Displayed unpaired control, frozen source H. Joint one-second freeze, historical V1/V12 and subsequent robust-normalized draft. | `panels_f_g_h` |
| 1G | Displayed Delay, frozen source F. Also supplies E. | Same joint row |
| 1H | Displayed 3sTrace, frozen source G. Working example 20230419_10 and its replacement evidence have separate scope. | Same row and candidate comparison code |
| 2A | Accepted pooled one-second Delay/control row and a later robust-normalized draft. Standalone and assembly point to different presentations. | `panel_a`, `panels_a_d_g`, `assembly` |
| 2B | Expanded 3sTrace/control pooled heatmaps, unfrozen. | `panel_b`, `trace3`, `assembly` |
| 2C | Fixed 10sTrace/control pooled heatmaps, unfrozen. | `trace10`, `assembly` |
| 2D | Delay block contrasts. Joint D/E version B freezes Holm36. Working D uses separate Holm18. | `panels_d_e`, `panels_a_d_g` |
| 2E | 3sTrace block contrasts. Joint freeze and expanded-cohort working analysis both matter. | `panels_d_e`, `trace3` |
| 2F | Fixed 10sTrace block contrasts, unfrozen. | `trace10` |
| 2G | Accepted Delay phase-aware LMM and historical log-median outcome. Separate exploratory family, source guides and sensitivity runs. | `panel_g`, `panels_g_h_i` |
| 2H | 3sTrace log-difference trajectories, matched models and earlier ratio variants. | `panels_e_h`, `trace3`, `panels_g_h_i` |
| 2I | Fixed 10sTrace log-difference trajectories, matched models and earlier variants. | `trace10`, `panels_g_h_i` |
| 3A | Descriptive trial outcome and acquisition contrast. Tail bend angular speed is the specified metric. | `build_main_draft.py`, saved G outcomes |
| 3B | One contrast per fish, 57-fish Delay/control table. Legacy classifications, BLUP and trace-assay comparisons remain exploratory. | `build_delay_scores.py`, `run_blup_comparison.py` |
| 3C | Larger contrast example, 20240618_08. | Shared A–E assembly and individual atlas |
| 3D | Intermediate example, 20240618_02. | Same |
| 3E | Near-zero example, 20240612_08. Validation and learner-method decisions remain open. | Same |
| 4A | Proposed Delay signed block/catch profiles. Existing six-panel Delay pilot and two-panel export use related data. | `delay_model_draft`, `exports` |
| 4B | Proposed 3sTrace signed block/catch profiles. Existing six-panel 3sTrace pilot and two-panel export have separate state. | `trace3_preliminary`, `trace3_score_draft`, `trace3_model_draft`, `exports` |
| 4C | Proposed fixed-10sTrace signed block/catch profiles. Assay-specific exploratory alternatives exist. | [Shared 10sTrace analysis](../../scripts/paper/shared/trace10/) |

Each Figure 4 six-panel pilot contains group curves, direct contrasts, contrast maxima, observed movement, illustrative conditional fish fits and maxima timing. The two-panel export retains one full-window view per assay. The [review catalogue](../../docs/paper/figures/review-library.json) lists saved alternatives and discussions across figures. The [Figure 3 angular-L1 disposition](../repository-archive/figure3-legacy-only-20261015/disposition.json) documents an earlier author-directed deletion.

Recent shared inputs and candidate results on F include `Digested Data/figure1-2-native-bout-review-20261203/{allDelay,all3sTrace,all10sTrace}`, the corresponding separate pilot directories, `behavioral-reanalysis-review-20261204` and `paper-behavioral-reanalysis`. Their release status belongs to scientific records. Dataset and assay names alone cannot establish that a run generated the currently selected pixels.

## Manuscript and supplements

In the sibling Paper checkout, `main.tex` calls optional `Sections/Figures/FigN/FigN_test1.png` for N = 1–4. All four files were absent on this host. The macro omits missing images, so a built draft PDF can still exist. The caption plans differ materially from Analysis (for example 1C tail angle versus session timeline, 2D–I ratios versus log differences, and 3/4 A–G versus the scoped drafts). The commented Figure 5 and Results 3–5 inputs are historical/planned manuscript material. The active Results inputs are `sections/3_Results_1.tex` and `sections/4_Results_2.tex`. Preserve drafts and protect any later manuscript exports by following the actual TeX references.

The September Paper helper `Helpers/Supplementary_Figure_Review_2026-09-24.md` records the following provisional slots. The [current supplement plan](../../Plans/09_SUPPLEMENTARY_FIGURES.md) owns scope by parent figure and defers final numbering. These slots identify searches and potential consumers. A finished export or scientific selection requires evidence at its own scope.

| Proposed slot | Panel-level search map |
|---|---|
| S1, Optovin | A US-aligned trace, B response probability/vigor, C post-US movement, D pulse/dose control if measured |
| S2, protocol/baseline | A global timeline, B baseline movement, C bout count/time moving, D availability |
| S3, violet only | A condition key, B US response, C paired/control fish contrasts, D baseline coverage |
| S4, US alignment | A–C Delay/3sTrace/control profiles, D pulse length, E anticipatory interval |
| S5, coverage | A–C fish coverage matched to 2A–C, D phase validity, E optional movement probability |
| S6, individual variation | A all-fish trajectories, B paired changes, C score distribution, D illustrative fish. Existing [atlas](../../docs/paper/figures/figure-03/individual-fish-display.md) also supports this family. |
| S7, catch/timing | A catch-trial map, B block/catch profiles, C trace interval, D timing sensitivity and held-out trials |
| S8, visual-CS robustness | A red-only cohort, B matched heatmaps, C block outcomes, D comparison with pooled red/white |
