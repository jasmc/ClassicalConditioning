# Legacy grouping, normalization and learner comparison — 2026-12-05

Analysis HEAD `9a0c8ac6ebc36b63dcba893be1a6cdc7908e606d`. Executed matched synthetic frames and trial outcomes, inspected historical Git blobs, and reused prior scoped execution evidence. The fixtures isolate numerical and eligibility differences. They produce no empirical estimates, population labels or scientific selections. See [Methods](../../../docs/paper/methods/README.md), [author decisions](../../../docs/paper/decisions.md) and the [freeze index](../../frozen-analyses/selections.md).

## Grouping and normalization

| Producer and comparison | Direct evidence and disposition |
|---|---|
| Numbered stage 3 `process_data` → stage 4 `run_build_pooled_outputs` | Stage 3 masks non-bout vigor, scales finite bout frames against fish/trial P10 and P90 before −15 s, applies a trailing rolling mean and downsamples. Stage 4 applies its own bout mask and optional fish-list filter, takes exact-time pooled medians and counts, then averages those medians and divides binned sample counts by the number of fish. Its separate heatmap output rescales pooled trial pre-0 bins to P10/P90 and clips. Fixture uses window and downsample 1 to isolate the aggregation. |
| Corrected candidate `figures/per_trial_scaled_vigor.py` | Profiles scale per-fish conditional bin means using coverage and finite-baseline rules. The equal-fish summary takes the mean of one value per fish and reports contributing fish. The second-scale helper applies pooled P10/P90 after fish averaging. At +0.5 s, the stage-4 line was **2.583333** and its Count was **2 samples per fish**. Equal-fish output was **3.625**, two fish and coverage 1. At +1.5 s, rest-only values were missing with zero contributors. At +2.5 s, the bout-associated zero scaled to **−0.75**, with stage-4 Count 0.5 and current coverage 0.5 from one fish. The corrected second-scale result was 1, missing, 0 at those three bins. The stage-4 count can exceed one and its displayed scale shares only the general order with the current helper. |
| Numbered stage 5 `run_data_aggregation` | Stage 5 starts from grouped fish pickles, independently of stage-4 heatmaps. Its configured ±21 s crop precedes window selection and its inclusive CS windows share the sample at 0. Fixture times −15, −1, 0, 9, 10 s and vigor 1, 1, 7, 9, 99 gave baseline **3**, response **8**, ratio **8/3**. The current Delay half-open [−15,0) and [0,9) definition with the same samples gives 1 and 7 before any eligibility gate. The optional old 0.90 missing-fraction gate defaults off, invalidates for a fraction strictly greater than 0.90, and measures missing grouped samples rather than expected acquisition exposure. Shifted US windows are also subject to the earlier crop. |
| Selected panel routes | Figure 1 E uses unbinned example-trace scaling, F–H uses selected 1-s direct log-frame medians, and the Figure 2 draft A–C robust heatmap path uses equal-fish aggregation followed by pre-CS row median/MAD. The [October 31 decision](../../../docs/paper/decisions.md#2026-10-31--robust-baseline-normalization-for-all-heatmaps) governs new heatmaps. The [prior bout-to-group audit](<../../../../Paper Figures/Workspace/Shared Studies/studies/analysis-evidence/audits/2026-12-03-behavioral-code/bout-to-group.md>) distinguishes those producers from candidate display helpers and historical scoped freezes. |
| Historical LogMedian branch | The preserved grouping sequence is bout mask → right-aligned rolling median → downsample → log positive vigor → subtract the baseline log median. The [prior pilot](../legacy/02_CODEBASE_BEHAVIOR_MAP.md#historical-logmedian-grouping-route) authenticated 1,083,772 rows from fish 20221115_04 across 94 CS and 78 US trials, with exact matches on the first CS and final US trial. The two retained pooled CS pickles lack authenticated lineage. Figure 2 G's scoped [historical selection](../../../configs/paper-figures/selections/figure2-G-logmedian-freeze-20261009.json) and [row-three decisions](../decisions/figure-02-row-3-decisions-2026-10-08.md) constrain what that evidence establishes. |

Raw Git blob SHA-256 values agree between `2f63ef48361d6e80d1b8e1393894d7e5a3dedf55` and `bf46bf7b02baaf6d8138d9772f255881f86c3c78` for all four LogMedian scripts. Stage 5 also matches the [registered source digest](../analyses/figure-02-g-independent/review-evidence-2026-10-14.json).

| Script stem ending in `_LogMedian.py` | SHA-256 |
|---|---|
| `3_FishGrouping` | `fd4f5e866155ba3c9c7459d28c93192906e2847f1fab7a1bfaeb016514e04e53` |
| `4_ScaledVigorPlotting` | `cd75755447c76ac16110cf230d6ba9c02cc1750f63df484348095a4d49fc10a9` |
| `5_NormalizedVigorPlotting` | `ba957a2d96442e646eb30c2cdc7e20e0a450d7d1c7f947f6979b22510a5f6dac` |
| `6_LearnersQuantification` | `0f824688b16677e4748d974dcef123c63542043e1f4f4ede6bb77a71970eb90f` |

## Learner rules and matched eligibility

The supported historical comparison imports four source files in isolated workers. Its input adapter filters primary allDelay or all3sTrace fish to one metric and CS, passes bout-only baseline and response into archived column names, computes response/baseline, and restores the conditioned ID after using the legacy `delay` slot. It uses corrected units rather than original stage-5 trial values. The separately recovered LogMedian learner consumes median log vigor columns and a response-minus-baseline difference. Its fifth source identity is outside the four-rule CLI and was inspected without executing historical fits. See the [executable behavior matrix](../legacy/04_LEARNER_VARIANT_BEHAVIOR_MATRIX.md) and [adapter notes](../legacy/05_LEGACY_LEARNER_COMPARISON.md).

| Rule | Live preparation on the same 180 translated rows | Historical rule from source |
|---|---|---|
| Nominal | 179 rows, both fish. Ratio infinity and zero remain, with finite log-plus-one baseline and response. | Late Train + Early Test, Mahalanobis and 75th-percentile bootstrap with 1,000 resamples plus directional votes. |
| New | 179 rows, both fish, same log-plus-one transformation. | Adds Train 6–9, Mahalanobis and 75th-percentile bootstrap with 50 resamples by default, probability votes and optional theoretical threshold. |
| Improved | 179 rows, both fish. Two modeled fields become negative infinity from baseline or response zero after coverage filtering. | Broader epoch, one-sided whitened statistic, leave-one-out control reference and 90th control percentile. |
| WIP | 90 rows, control only. Removes infinity and zero ratios before coverage. Together with one missing ratio, this leaves the paired fish two Early Pre-Train trials and fails the three-per-block condition. | Broader epoch, log ratio, one-sided statistic with leave-one-out control reference and 95th percentile. |

Fixture uses two fish and intentionally stops at `prepare_data`. It demonstrates realized preparation coverage, before complete-feature and ≥10-fish classification gates. Fitted-result failure or classification status cannot be inferred from retained preparation rows. Control flag rates from a fitted legacy comparison are in-sample descriptive rates. The [October 25 BLUP comparison](<../../../../Paper Figures/Workspace/Figures/figure-03/assembly/studies/figure-reviews/blup-comparison-20261025.json>) independently documents 57 Delay/control fish, 999 successful calibration draws and 1,996 validation refits under specified simulations. Its distinct Figure 2 G trial outcome and unselected status keep it separate from the historical variants and Gate L.

## Prioritized follow-up and acceptance

1. **Plans 01 and 02, source identity and cohort.** Authenticate exact original pooled files before comparing observed legacy membership, block-level eligibility or panel values. Require producer/config/input hashes, original fish × alignment × event identity, and matched contributor/exclusion counts, including the old ANY-block behavior and US 18–63 versus current US 19–64 mapping. Keep unmatched events and non-recoverable source paths explicit.
2. **Plans 06 and 07, display versus inference.** Correct the candidate pooled analogue docstring's description of historical aggregation. Require numeric fixtures on both sides for unequal counts, empty bins, zero-valued bout samples, 0/9 s endpoints and degenerate reference spread. Preserve the currently selected Figure 1 and 2 definitions and label stage-4 counts in samples per fish.
3. **Plans 04 and 04.1, Gate L.** Before reporting legacy agreement or moving to a learner representation, require an authenticated same-cohort run with stage-by-stage candidate/retained/finite/model-used counts by fish, original CS ID and variant. Verify the three-per-block and six-per-epoch gates, complete-feature attrition, missing/zero/infinite values, control anchoring and model fallback, and classification versus unclassified/failed state. Carry source hashes and settings. Report historical LogMedian separately if its source-bound inputs can be recovered. Any generalization or false-positive claim requires independent validation under the approved representation.

## Reproduction

The embedded PowerShell command ran the full fixture with installed Python 3.14 and `src` on its path. Stages 3/4 and the four preparation checks also passed under `.venv-trace` (Python 3.12.14, NumPy 2.3.5, pandas 2.3.3). The root `.venv` launcher failed in the sandbox and `.venv-trace` lacked `statannotations`, which stage 5 imports. Stage 5 ran through its actual producer with temporary paths and context setup bypassed. All 13 targeted tests passed.

```powershell
.\.venv-trace\Scripts\python.exe -m unittest discover -s tests -p 'test_legacy_learner_adapter.py'
.\.venv-trace\Scripts\python.exe -m unittest discover -s tests -p 'test_per_trial_scaled_vigor.py'
.\.venv-trace\Scripts\python.exe -m unittest discover -s tests -p 'test_figure2_delay_logmedian.py'
```

<details>
<summary>Exact fixture command and producer hashes</summary>

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
@'
import hashlib, importlib.util, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from classical_conditioning.figures import per_trial_scaled_vigor as current
from classical_conditioning.analysis.legacy_learners import build_legacy_input
from classical_conditioning.analysis.legacy_learner_worker import SCRIPTS

base = Path.cwd()
sys.path.insert(0, str(base/'legacy/helpers'))
def load(name, file):
    path = base/'legacy/scripts'/file
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    print(file, hashlib.sha256(path.read_bytes()).hexdigest())
    return result

s3 = load('s3', '3_FishGrouping.py')
s4 = load('s4', '4_ScaledVigorPlotting.py')
s5 = load('s5', '5_NormalizedVigorPlotting.py')
rows = [(f,t,v,b) for f in ('A','B') for t,v,b in
        [(-18.5,1,True),(-17.5,2,True),(-16.5,3,True),(-0.5,2,True),(1.2,0,False)]]
rows += [('A',.1,2,True), ('A',.2,4,True), ('A',.3,6,True), ('B',.1,10,True), ('B',2.2,0,True)]
frames = pd.DataFrame(rows,columns=['Fish','Trial time (s)','Vigor (deg/ms)','Bout'])
frames = frames.assign(**{'Exp.':'delay','Trial number':5,'Block name':'train'})
with TemporaryDirectory(dir=base) as directory:
    root = Path(directory)
    stage3 = s3.process_data(frames.copy(),1,1,['Fish','Trial number'],'Trial time (s)',15)
    stage3.to_pickle(root/'aggregate_delay_CS.pkl',compression='gzip')
    s4.path_all_fish = s4.path_scaled_vigor_fig = s4.path_pooled_data = root
    s4.csus, s4.time_frame_col, s4.binning_windows, s4.x_lim = 'CS','Trial time (s)',[1],(-20,20)
    s4.APPLY_FISH_DISCARD = False
    s4.run_build_pooled_outputs()
    pooled = pd.read_pickle(next(root.glob('SV lineplot*')), compression='gzip')
    h = pooled.set_index('Trial time (s)').loc[[.5,1.5,2.5],['Scaled vigor (AU)','Count']]
    print('HISTORICAL', h.to_numpy().tolist())
    np.testing.assert_allclose(h, [[31/12,2],[np.nan,0],[-.75,.5]])

with TemporaryDirectory(dir=base) as directory:
    root = Path(directory)
    source = pd.DataFrame({'Trial time (s)':[-15,-1,0,9,10], 'Vigor (deg/ms)':[1,1,7,9,99]})
    source = source.assign(**{'Strain':'x','Age (dpf)':7,'Exp.':'delay','ProtocolRig':'r',
                              'Day':'d','Fish no.':1,'Fish':'A','Trial number':5,'Block name':'',
                              'US beg':0,'Scaled vigor (AU)':0.})
    source.to_pickle(root/'delay_CS.pkl',compression='gzip')
    s5.path_all_fish = s5.path_pooled_data = root
    s5.RUN_PROCESS, s5.APPLY_FISH_DISCARD, s5.APPLY_MAX_NAN_FRAC_PER_WINDOW = True,False,False
    s5.csus, s5.cr_window, s5.cond_types = 'CS',(0,9),['delay']
    s5.blocks_dict = s3.config.blocks_dict
    s5.ensure_context = lambda: None
    trial = s5.run_data_aggregation()
    actual = trial[['Mean 15 s before','Mean CR','Normalized vigor']]
    print('STAGE5',actual.to_numpy().tolist())
    np.testing.assert_allclose(actual,[[3,8,8/3]])

profiles = frames.assign(bin=np.floor(frames['Trial time (s)'])+.5,
                         intensity=frames['Vigor (deg/ms)'].where(frames.Bout))
profiles = profiles.groupby(['Fish','Trial number','bin']).intensity.mean().reset_index()
profiles = profiles.rename(columns={'Fish':'Recording ID','bin':'Time bin center (s)',
                                    'intensity':'Conditional intensity mean'})
profiles = profiles.assign(**{'Trial type':'CS','Metric ID':'m','Valid expected fraction':1.})
scaled = current.scale_per_trial_conditional_vigor(profiles,clip=False)
mapping = {'A':'delay','B':'delay'}
equal = current.summarize_equal_fish_scaled_vigor(scaled,metric_id='m',condition_by_recording=mapping)
eq = equal.set_index('Time bin center (s)').loc[[.5,1.5,2.5],
            ['Mean per-trial scaled vigor','Contributing fish','Fish coverage fraction']]
analog = current.summarize_legacy_pooled_scaled_vigor(scaled,metric_id='m',condition_by_recording=mapping)
print('EQUAL',eq.to_numpy().tolist())
print('ANALOG', analog.set_index('Time bin center (s)').loc[[.5,1.5,2.5],
      ['Pooled pre-rescale vigor','Mean per-trial scaled vigor']].to_numpy().tolist())
np.testing.assert_allclose(eq, [[29/8,2,1],[np.nan,0,0],[-.75,1,.5]])

keys = ['experiment_id','condition_id','fish_id']
cohort = pd.DataFrame([('allDelay','delay','A',True),('allDelay','control','B',True)],
                      columns=keys+['primary_included'])
rows = []
for r in cohort.itertuples(index=False):
    for t in range(5,95):
        baseline = 0 if r.fish_id == 'A' and t == 5 else 2
        response = 0 if r.fish_id == 'A' and t == 6 else (np.nan if r.fish_id == 'A' and t == 7 else 4)
        rows.append((r.experiment_id,r.condition_id,r.fish_id,t,'CS','m',baseline,response))
outcomes = pd.DataFrame(rows,columns=keys+['trial_number','alignment','metric_id',
                                          'baseline_conditional_intensity','conditional_intensity'])
translated = build_legacy_input(cohort,outcomes,'m')
np.testing.assert_allclose(translated.loc[translated.Fish.eq('A'),'Normalized vigor'].head(3),[np.inf,0,np.nan])
for variant, file in SCRIPTS.items():
    legacy = load(variant,file)
    prepared = legacy.prepare_data(translated, legacy.analysis_cfg)
    a = prepared.loc[prepared.Fish_ID.eq('A') & prepared['Trial number'].le(4)]
    cols = ['Trial number','Block name 5 trials','Normalized vigor'] + (
        ['Log_Baseline','Log_Response'] if 'Log_Baseline' in a else [])
    print(variant,len(prepared),a[cols].values.tolist())
    assert len(prepared) == (90 if variant == 'legacy-wip' else 179)
    assert a['Trial number'].tolist() == ([] if variant == 'legacy-wip' else [1,2,4])

'@ | python -
```

</details>
