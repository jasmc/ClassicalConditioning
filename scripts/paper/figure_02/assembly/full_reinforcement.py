"""Figure 2 only. Run with Analysis .venv -I -S -B, from Analysis, in a fresh revision."""
import ast
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from datetime import datetime, timezone

root = Path.cwd()
assert root == Path('F:/Analysis + Paper/Analysis') and __debug__
sys.path.insert(0, str(root / '.venv/Lib/site-packages'))
import numpy as np
import pandas as pd

home = root.parent
paper = home / 'Paper Figures/Workspace/Figures/figure-02'
processed = home / 'Processed Data/paper-behavioral-reanalysis'
assembly = paper / 'assembly'
old = assembly / 'versions/figure-02-event-windows-20261207-v1'
parent = old.parent / 'figure-02-presentation-289-20261206-v2'
study = assembly / 'studies/main-pipeline-20261227-v01'
num = processed / 'figure-02-main-pipeline-20261227-v01'
events = processed / 'cs-us-event-windows-20261207-v1'
catalog = processed / 'fish-experiment-memberships-20261224-v1'
phase = home / 'Processed Data/behavioral-reanalysis-review-20261204/training-first-20261205/phase-resolution-v1'
src = root / 'src/classical_conditioning'
scripts = root / 'scripts/paper/figure_02'
version = 'figure-02-full-reinforcement-20261228-v01'
out = processed / version
art = study.parent / version
assays = ['Delay', '3 s trace', '10 s trace']
dirs = ['delay', 'trace3', 'trace10']
inputs = {}


def checked(path):
    assert home in path.parents and '..' not in path.parts
    for part in reversed(path.parents):
        if part != home and home not in part.parents:
            continue
        assert not part.is_junction() and not part.is_symlink(), part
    assert not path.is_junction() and not path.is_symlink()
    return path


def sha(path):
    with checked(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path, expected=None):
    value = sha(path)
    if expected is not None:
        assert value == expected, (path, value, expected)
    inputs[str(path)] = value
    return path


def read(path):
    return json.loads(bind(path).read_bytes())


def save(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)


reviewed = read(study / 'manifest.json')
old_m = read(old / 'manifest.json')
recent = read(num / 'manifest.json')
catalog_m = read(catalog / 'manifest.json')


def verified(path):
    return bind(path, reviewed['inputs'][str(path)])


def prior(relative):
    return bind(old / relative, old_m['files'][relative])


def cohort():
    for path in (old / 'manifest.json', num / 'manifest.json', events / 'manifest.json',
                 parent / 'fish-bins.parquet', catalog / 'fish-catalogue.tsv',
                 old / 'roster.csv', events / 'window-inputs.json', events / 'window-outcomes.parquet'):
        verified(path)
    assert sha(events / 'window-outcomes.parquet') == recent['ledger_sha256']
    for name in ['fish-catalogue.tsv', 'membership-evidence.tsv']:
        bind(catalog / name, catalog_m['outputs'][name])
    roster = pd.read_csv(prior('roster.csv'))
    m = pd.read_csv(catalog / 'membership-evidence.tsv', sep='\t')
    cat = pd.read_csv(catalog / 'fish-catalogue.tsv', sep='\t')
    signed = json.loads(bind(src / 'config/reviewed_cs_us_pairs.json',
                             recent['code'][str(src / 'config/reviewed_cs_us_pairs.json')]).read_bytes())['recordings']
    phases = json.loads(bind(phase / 'resolved-phases.json',
                             read(events / 'window-inputs.json')['phase_map_sha256']).read_bytes())['recordings']
    status = pd.read_csv(bind(phase / 'fish-phase-status.csv')).set_index('recording_id')
    a = m.merge(cat, on=['Fish key','Fish ID','Source experiment'], validate='many_to_one')
    assert len(a) == len(m) == len(roster) and a['Condition ID'].equals(a['Source condition'])
    a = a.rename(columns={'Fish ID':'fish_id','Roster protocol SHA-256':'protocol_sha256',
                          'Group':'group','Training schedule':'schedule','Roster panels':'panel_ids'})
    joined = roster.merge(a, on=['fish_id','protocol_sha256','group','schedule','panel_ids'],
                          validate='one_to_one')
    assert len(joined) == len(roster)
    assert joined['Fish key'].nunique()==289
    assert joined.groupby('fish_id')['Fish key'].nunique().eq(1).all()
    assert joined.groupby('fish_id').protocol_sha256.nunique().eq(1).all()
    assert joined['Figure 2 assay'].eq(joined.assay.map(dict(zip(assays,['Delay','Fixed 3-s Trace','Fixed 10-s Trace'])))).all()
    bind(phase / 'fish-phase-status.csv',read(phase/'resolved-phases.json')['artifacts']['fish-phase-status.csv'])
    partial = cat[cat['Condition ID'].eq('tracepartiallyreinforced')]
    assert partial['Fish key'].is_unique
    ids = set(partial['Fish ID'])
    assert ids == {f for f,d in signed.items() if d['family']=='partial-3s'} == set(
        status.index[status.family.eq('partial-3s')])
    remove = ids & set(roster.fish_id)
    assert remove == set(joined.loc[joined.schedule.eq('partial-3s'),'fish_id'])
    assert ids - remove == {'20230816_04','20230824_04'}
    audits = []
    for _, fish in partial.iterrows():
        f = fish['Fish ID']
        d, record = signed[f], phases[f]
        pairs = [(r['nominal_paired_cs'],r['us']) for r in record['exposures']
                 if r['nominal_paired_cs'] is not None]
        assert d['protocol_sha256'] == status.loc[f,'protocol_sha256'] == record['protocol_sha256']
        assert len(d['pairs']) == int(fish['Matched pairs by block'])
        assert len(pairs) == status.loc[f,'paired_train_count']
        assert set(map(tuple,d['pairs'])) - set(pairs) == ({(30,31)} if f=='20230824_04' else set())
        assert not set(pairs) - set(map(tuple,d['pairs']))
        if f in remove:
            row = joined[joined.fish_id.eq(f)].squeeze()
            assert row.protocol_sha256 == d['protocol_sha256'] and row.group == '3 s trace'
        audits.append([f,fish['Fish key'],d['protocol_sha256'],len(d['pairs']),len(pairs),
                       'exclude B/E/H' if f in remove else 'already absent'])
    selected = joined[~joined.fish_id.isin(ids)].copy()
    assert len(selected)==279 and selected.fish_id.nunique()==254
    assert not selected.duplicated(['fish_id','assay']).any()
    assert set(selected.loc[selected.group=='3 s trace','Matched pairs by block'].astype(int))=={46}
    assert set(selected.loc[selected.group=='Control','Matched pairs by block'].astype(int))=={0}
    assert set(selected.loc[selected.assay!='3 s trace','fish_id']).isdisjoint(ids)
    assert selected.loc[selected.group=='3 s trace','schedule'].eq('standard 94 CS/79 US').all()
    assert hashlib.sha256('\n'.join(sorted(remove)).encode()).hexdigest()=='8190fc2330663ee6e9e0e214f0d8b4abf8c90912f7e9f19b63bd9bacb7edb2c5'
    # The reviewed log can disagree with the nominal phase screen.
    # This is the protocol identity for the two absent acquisitions too.
    for f in ids:
        assert phases[f]['protocol_sha256']==signed[f]['protocol_sha256']
    exclusions = pd.DataFrame(audits,columns=['fish_id','key','protocol_sha256','reviewed_pairs','nominal_pairs','decision'])
    # Keep historical assignments in the catalogue. The fit receives candidate memberships only.
    selected=selected[[*roster.columns,'Fish key','Source experiment','Source condition','Figure 2 assay',
                       'Eligible D/E/F blocks','Shared trace control','Matched pairs by block']]
    return selected, exclusions


def ledger(roster):
    w = pd.read_parquet(events / 'window-outcomes.parquet')
    keys = ['fish_id','assay','group']
    w = w[w.figure2].merge(roster[keys], on=keys, validate='many_to_one')
    assert len(w)==len(roster)*180 and not w.duplicated(keys+['margin_ms','acquisition_cs']).any()
    assert set(w.margin_ms)=={0,100} and set(w.acquisition_cs)==set(range(5,95))
    pd.testing.assert_series_equal(w.groupby(keys).size(), roster.groupby(keys).size()*180)
    np.testing.assert_allclose(w.response_minus_baseline_log_median, w.response_log_median-w.baseline_log_median)
    return w


def numerical_source(path, namespace, functions=None, constants=()):
    """Load only pure numerical definitions. Skip legacy IO, path discovery and project imports."""
    tree = ast.parse(bind(path).read_text(encoding='utf-8-sig'))
    keep = []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module.split('.')[0] in {
                'numpy','pandas','scipy','statsmodels','patsy','types','threadpoolctl','__future__'}:
            keep.append(n)
        if isinstance(n, ast.FunctionDef) and (functions is None or n.name in functions):
            keep.append(n)
        if isinstance(n, ast.Assign) and getattr(n.targets[0],'id',None) in constants:
            keep.append(n)
    tree.body = keep
    exec(compile(tree,str(path),'exec'),namespace)


def engine():
    import warnings
    from typing import Any
    from threadpoolctl import threadpool_limits
    analysis = src / 'analysis'
    inference = analysis / 'inference'
    for name in ['panel_g_review.py','panel_g_fast_lmm.py']:
        expected, = [v for k,v in old_m['inputs_and_sources'].items() if k.endswith(name)]
        assert hashlib.sha256(bind(inference/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected
    env = dict(np=np,pd=pd,json=json,warnings=warnings,threadpool_limits=threadpool_limits,
               Any=Any, Path=Path, __name__='figure2_numerics')
    numerical_source(inference/'learning_onset.py',env,['_fixed_covariance'],['BLOCK_ORDER'])
    numerical_source(inference/'panel_g_review.py',env,
                     ['phase_features','prepare_input','formula','design_for','estimate'],
                     ['PHASE_TERMS','PHASE_WINDOWS'])
    env['review'] = types.SimpleNamespace(**env)
    numerical_source(inference/'panel_g_fast_lmm.py',env)
    numerical_source(scripts/'panel_g/reproduction/render_legacy_metric_lme.py',env,[],
                     ['BLOCK_FORMULA','LOCAL_FORMULA'])
    numerical_source(analysis/'bout_block_statistics.py',env,['exact_sign','independent_test'],['PAIRS','VALUE'])
    numerical_source(scripts/'trace10/trace10_panel_statistics.py',env,['blocks','separate_tests'])
    numerical_source(scripts/'assembly/review_main_windows.py',env,['compute'])
    env['assays'] = assays
    numerical_source(src/'figures/pooled_log_heatmap.py',env,['pool_equal_fish'])
    numerical_source(prior('statistics_engine.py'),env,None,['BIN_STARTS','ORDINALS','SCALE_CONSTANT'])
    return types.SimpleNamespace(**env)


def refit(w, dest, run):
    data = w.rename(columns={'acquisition_cs':'trial_number','baseline_log_median':'baseline_logmedian',
                             'response_log_median':'response_logmedian'}).copy()
    # The locked fitter uses delay as its internal binary conditioned code for all assays.
    data['condition_id'] = np.where(data.group.eq('Control'),'control','delay')
    samples = {g:data[data.condition_id.eq(g)].pivot(index='fish_id',columns='trial_number',
                values='response_minus_baseline_log_median').sort_index().reindex(columns=run.ORDINALS).to_numpy()
               for g in ('control','delay')}
    fitted = run.review.prepare_input(data)
    print(dest, len(fitted), fitted.fish_key.nunique(), flush=True)
    with run.threadpool_limits(limits=1):
        run.observed(samples,dest)
        run.block_models(fitted,dest)
        run.fit_trial(fitted,samples,dest)


if __name__=='__main__':
    commands=('fit','tables','draw','verify','catalog','check','finish','audit')
    if len(sys.argv)!=2 or sys.argv[1] not in commands:
        raise SystemExit('Choose one of '+', '.join(commands))
    if sys.argv[1]!='audit':
        assert not checked(out/'manifest.json').exists()
        assert not checked(art/'manifest.json').exists()
        assert not checked(processed/'fish-experiment-memberships-20261228-v01'/'manifest.json').exists()

if __name__=='__main__' and sys.argv[1]=='fit':
    roster, exclusions = cohort()
    print(exclusions.groupby(['decision','reviewed_pairs']).size())
    w = ledger(roster)
    run = engine()
    print(roster.groupby(['assay','group']).size(),flush=True)
    checked(out).mkdir()
    roster.to_csv(out/'roster.csv',index=False)
    exclusions.to_csv(out/'schedule-audit.csv',index=False)
    w.to_parquet(out/'window-outcomes.parquet',index=False)
    (out/'fit-source.py').write_bytes(checked(Path(__file__)).read_bytes())
    dest = out/'trace3'
    dest.mkdir()
    refit(w[w.margin_ms.eq(100)&w.assay.eq('3 s trace')],dest,run)
    save(out/'fit-execution.json',dict(utc=datetime.now(timezone.utc).isoformat(),inputs=inputs,
         producer=sha(Path(__file__)),files={f.name:sha(f) for f in dest.iterdir()}))

alt = paper.parents[1] / 'Shared Studies/cross-figure-reviews/delay-trace-20261227-v12'
v12 = processed / 'delay-mk801-blocks-20261227-v12'
alt_m = read(alt/'manifest.json')
combined = read(v12/'manifest.json')
response = 'response_minus_baseline_log_median'


def tab(folder,key,manifest):
    return pd.read_csv(bind(folder/key,manifest['files'][key]),float_precision='round_trip')


def table(folder,key):
    return pd.read_csv(folder/(key+'.csv'),float_precision='round_trip')


def summaries(w):
    rows = []
    for (a,g), part in w.groupby(['assay','group']):
        z = part[part.margin_ms.eq(0)].sort_values(['fish_id','acquisition_cs'])
        p = part[part.margin_ms.eq(100)].sort_values(['fish_id','acquisition_cs'])
        common = p.arithmetic_ratio_defined_both
        x,y = p.arithmetic_ratio.to_numpy(),z.arithmetic_ratio.to_numpy()
        cross = ((x-1)*(y-1)<0).sum()
        overlap = lambda t: t.baseline_unrelated_us_ids.ne('') | t.response_unrelated_us_ids.ne('')
        for q in (p,z):
            rows.append(dict(assay=a,group=g,margin_ms=int(q.margin_ms.iloc[0]),fish_trials=len(q),
                 paired=q.paired_us.count(),ratio_defined=q.arithmetic_ratio.count(),
                 ratio_common_defined=common.sum(),log_difference_defined=q[response].count(),
                 baseline_overlap=q.baseline_unrelated_us_ids.ne('').sum(),
                 response_overlap=q.response_unrelated_us_ids.ne('').sum(),
                 median_common_ratio_delta=np.nanmedian(x-y),crossed_one_on_common=cross,
                 overlap_trials_100ms=overlap(p).sum(),overlap_trials_0ms=overlap(z).sum(),scope='figure2',
                 defined_with_overlap=(overlap(q)&q[response].notna()).sum()))
    result = pd.DataFrame(rows).sort_values(['assay','group','margin_ms']).reset_index(drop=True)
    before = pd.read_csv(prior('window-summary.csv'))
    retained = before.group.ne('3 s trace')
    pd.testing.assert_frame_equal(before[retained],result[before.columns][retained],check_dtype=False)
    return result


def compare_bands(folder):
    fits = read(folder/'trial-fit.json')
    attempts = read(folder/'bootstrap-diagnostics.json')
    assert fits['phase_model'][-1]['converged']
    assert len(attempts)==999 and all(t['accepted'] for t in attempts)
    c = table(folder,'trial-contrasts')
    y = table(folder,'observed-trajectory')
    with np.load(bind(folder/'contrast-bootstrap-draws.npz')) as boot:
        for method in ('mixed','unsmoothed'):
            draws = boot[method]
            assert draws.shape==(999,180)
            vals = np.hstack([c[f'{method}_{q}_estimate'] for q in ('gap','change')])
            sd = draws.std(axis=0,ddof=1)
            critical = np.sort((abs(draws-vals)/sd).max(axis=1))
            delta = (.9*critical[948]+.1*critical[949])*sd
            np.testing.assert_allclose(delta, np.hstack([c[f'{method}_{q}_upper'] for q in ('gap','change')])-vals,atol=1e-10)
            np.testing.assert_allclose(vals[90:],vals[:90]-vals[:10].mean(),atol=1e-12)
            np.testing.assert_array_equal(np.abs(vals)>delta,np.hstack([c[f'{method}_{q}_marked'] for q in ('gap','change')]))
    return fits


def rebuild(roster,w,run):
    import shutil
    summaries(w).to_csv(out/'window-summary.csv',index=False)
    for k in recent['files']:
        bind(num/k,recent['files'][k])
    previous = table(num,'blocks')
    tests = table(num,'holm18')
    assert roster.to_csv(index=False).encode()==(out/'roster.csv').read_bytes()
    pd.testing.assert_frame_equal(w,pd.read_parquet(out/'window-outcomes.parquet'))
    fit = read(out/'fit-execution.json')
    bind(out/'fit-source.py',fit['producer'])
    for k,v in fit['files'].items():
        bind(out/'trace3'/k,v)
    for k,v in fit['inputs'].items():
        if k not in inputs:
            assert Path(k).is_relative_to(home)
            bind(checked(Path(k)),v)
        assert inputs[k]==v
    bins = parent/'fish-bins.parquet'
    base = pd.read_parquet(bins)
    base = base[base.fish_id.isin(roster.fish_id)]
    assert len(base)==254*3600 and not base.duplicated(['fish_id','acquisition_cs','bin_start_ms']).any()
    base.to_parquet(out/'fish-bins.parquet',index=False)
    summaries_by_assay = []
    scope = []
    for i,(assay,name) in enumerate(zip(assays,dirs)):
        sub = roster[roster.assay.eq(assay)]
        target = out/name
        target.mkdir(exist_ok=True)
        for margin in [0,100]:
            block,t,changes = run.compute(w,i,margin)
            assert t.p_holm18.notna().all() and len(t)==18
            baseline = previous[previous.assay.eq(assay)&previous.margin_ms.eq(margin)&previous.fish_id.isin(sub.fish_id)]
            pd.testing.assert_frame_equal(block.reset_index(drop=True),baseline.iloc[:,:8].set_axis(block.columns,axis=1).reset_index(drop=True),
                                          check_dtype=False,atol=1e-12,rtol=0)
            if i!=1:
                pd.testing.assert_frame_equal(t,tests[tests.assay.eq(assay)&tests.margin_ms.eq(margin)].iloc[:,:-2].reset_index(drop=True),check_dtype=False)
            summaries_by_assay.append((block.assign(assay=assay,margin_ms=margin),
                                      t.assign(assay=assay,margin_ms=margin),
                                      changes.assign(assay=assay,margin_ms=margin)))
            if margin==100:
                for k,v in [('fish-blocks',block),('block-Holm18',t),('paired-block-changes',changes)]:
                    v.to_csv(target/(k+'.csv'),index=False)
        run.heatmaps(sub,assay,target,out/'fish-bins.parquet')
        hm = table(target,'heatmap-cells')
        before = pd.read_csv(prior(name+'/heatmap-cells.csv'),float_precision='round_trip')
        control = hm.condition_id.eq('Control')
        pd.testing.assert_frame_equal(before[control],hm[control],check_exact=True)
        if i!=1:
            pd.testing.assert_frame_equal(before,hm,check_exact=True)
            for key in ['block-model-fit.json','block-models.csv','trial-contrasts.csv',
                        'trial-fit.json','bootstrap-diagnostics.json','contrast-bootstrap-draws.npz',
                        'observed-trajectory.csv']+(['GAMM-fit.json','GAMM.csv'] if not i else []):
                shutil.copyfile(prior(name+'/'+key),target/key)
        primary = w[w.assay.eq(assay)&w.margin_ms.eq(100)]
        estimates = table(target,'observed-trajectory')
        contrast = table(target,'trial-contrasts')
        info = compare_bands(target)
        mats = []
        for g in ['Control',assay]:
            s = primary[primary.group.eq(g)]
            a = s.pivot(index='fish_id',columns='acquisition_cs',values=response).sort_index(axis=1)
            mats.append(a)
            obs = estimates[estimates.group.eq('control' if g=='Control' else 'delay')]
            np.testing.assert_allclose(a.median(),obs['median'],atol=1e-13)
            np.testing.assert_array_equal(a.count(),obs.contributing_fish)
            assert obs.roster_fish.eq(len(a)).all()
            b = block[block.condition_id.eq('control' if g=='Control' else 'delay' if not i else 'trace')]
            assert set(b.fish_id)==set(a.index)
            bins_g = base[base.fish_id.isin(a.index)]
            support = bins_g.groupby(['acquisition_cs','bin_start_ms']).delta_log_vigor.count()
            np.testing.assert_array_equal(support,hm[hm.condition_id.eq(g)].contributing_fish)
            bin_counts = bins_g.delta_log_vigor.notna().groupby(bins_g.fish_id).sum()
            for f, values in a.iterrows():
                blocks = b[b.fish_id.eq(f)]
                counts = [values.loc[k:k+4].count() for k in (10,65,90)]
                np.testing.assert_array_equal(counts,blocks.eligible_log_trials)
                scope.append([assay,g,f,int(bin_counts[f]),
                              *counts,values.count()])
        assert info['fish_trials']==sum(x.count().sum() for x in mats)
        np.testing.assert_allclose(mats[0].mean()-mats[1].mean(),contrast.unsmoothed_gap_estimate,atol=1e-12)
        print(assay,info['fish_trials'],info['model_refits_succeeded'],flush=True)
    for k,frames in zip(['blocks','holm18','changes'],zip(*summaries_by_assay)):
        pd.concat(frames,ignore_index=True).to_csv(out/(k+'.csv'),index=False)
    contributions = pd.DataFrame(scope,columns=['assay','group','fish_id','defined_bins','PT','ET','LT','defined_trials'])
    assert contributions.defined_bins.gt(0).all() and contributions.defined_trials.gt(0).all()
    contributions.to_csv(out/'contributors.csv',index=False)
    print(contributions.groupby(['assay','group']).agg({'defined_bins':'size','defined_trials':'sum'}))
    print(contributions.assign(**{b:contributions[b]>=3 for b in ['PT','ET','LT']}).groupby(['assay','group'])[['PT','ET','LT']].sum())


if __name__=='__main__' and sys.argv[1]=='tables':
    roster, exclusions = cohort()
    rebuild(roster,ledger(roster),engine())
import re
import io
import base64
import copy
from xml.etree import ElementTree as ET
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

ET.register_namespace('', 'http://www.w3.org/2000/svg')
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
link = '{http://www.w3.org/1999/xlink}href'
main = 'figure-02-main-pipeline-20261227-v01'


def alternative(run):
    fish = tab(v12,'fish.csv',combined)
    orig = tab(v12,'tests.csv',combined)
    summary = tab(v12,'summary.csv',combined)
    pairs = tab(v12,'changes.csv',combined)
    dest = out/'alternative'
    dest.mkdir(exist_ok=True)
    b = table(out/'trace3','fish-blocks')
    zero = table(out,'blocks').query('margin_ms==0').loc[lambda t:t.assay.eq(assays[1])]
    phases = ['PT','ET','LT']
    z = b.rename(columns={run.VALUE:'estimate','Selected block order':'order','Selected block':'phase'}).copy()
    z['scope']='D'
    z['estimate_0ms']=zero.iloc[:,2].to_numpy()
    z['defined_0ms']=zero.eligible_log_trials.to_numpy()
    z['eligible_0ms']=zero.Eligible.to_numpy()
    z.loc[~z.Eligible,'estimate']=np.nan
    z.loc[~z.eligible_0ms,'estimate_0ms']=np.nan
    z['changed']=(z.estimate-z.estimate_0ms).abs().gt(1e-12)
    sub = fish[fish.scope.eq('D')&fish.fish_id.isin(b.fish_id)]
    pd.testing.assert_frame_equal(z.reset_index(drop=True),sub.reset_index(drop=True),atol=1e-12,rtol=0)
    t = table(out/'trace3','block-Holm18')
    t['scope']='D'
    t['family_scope']='18 planned within D'
    t['unavailable']=np.nan
    changes = table(out/'trace3','paired-block-changes').drop(columns='panel').assign(scope='D')
    early = changes[changes.left.eq(0)&changes.right.eq(1)]
    dates = early.groupby([early.fish_id.str[:8],'condition']).change.median().unstack().dropna()
    date_check = run.exact_sign(dates.trace-dates.control)
    for frame in [t,changes]:
        for col in ['left','right']:
            frame[col]=frame[col].map(dict(enumerate(phases)))
    def swap(base,new):
        return pd.concat([new[base.columns] if k=='D' else df for k,df in base.groupby('scope',sort=False)],ignore_index=True)
    t['p_holm108']=np.nan
    tests = swap(orig,t)
    assert len(tests)==108 and tests.p_raw.isna().sum()==2
    tests['p_holm108']=multipletests(tests.p_raw.fillna(1.),method='holm')[1]
    tests.loc[tests.p_raw.isna(),'p_holm108']=np.nan
    tests['stars']=tests.p_holm108.map(lambda q:'unavailable' if pd.isna(q) else '*'*sum(q<k for k in [.05,.01,.001,.0001]) or 'ns')
    other=tests.scope.ne('D')
    assert orig.loc[other,'stars'].equals(tests.loc[other,'stars'])
    print('Alternative changes outside D',((tests.p_holm108-orig.p_holm108).abs()[other]>1e-12).sum())
    print(tests.loc[~other&tests.stars.ne('ns'),['family','condition','left','right','p_holm108','stars']])
    stats = []
    for (arm,k),data in z.groupby(['condition_id','order']):
        a = np.sort(data.estimate.dropna().to_numpy())
        n = len(a)
        rank = max(i for i in range(1,n//2+1) if 2*binom.cdf(i-1,n,.5)<=.05)
        stats.append(['D',arm,phases[k],len(data),n,int(data.eligible_log_trials.sum()),
                      int(data[data.Eligible].eligible_log_trials.sum()),np.median(a),a[rank-1],a[-rank],
                      rank,1-2*binom.cdf(rank-1,n,.5),sum(a<-.4),sum(a>.4),data.estimate_0ms.median()])
    for name,frame in [('summary',swap(summary,pd.DataFrame(stats,columns=summary.columns))),
                       ('fish',swap(fish,z)),('tests',tests),('changes',swap(pairs,changes))]:
        frame.to_csv(dest/(name+'.csv'),index=False)
    save_path = dest/'date-sensitivity.json'
    save_path.write_text(json.dumps(dict(scope='D',paired_dates=len(dates),**date_check),indent=2,default=float))
    return tests


def find(doc, key):
    el=doc.find(f".//*[@id='{key}']")
    assert el is not None, key
    return el


def heat_layer(doc):
    from PIL import Image
    from matplotlib import colormaps,colors
    cmap=colormaps['managua_r'].copy()
    cmap.set_bad('black')
    image = find(doc,'heatmap-1-1')[1][0]
    prev = np.array(Image.open(io.BytesIO(base64.b64decode(image.get(link).split(',')[-1]))))
    h,w,_ = prev.shape
    def pixels(folder):
        table_ = table(folder/'trace3','heatmap-cells')
        raw = table_[table_.condition_id.eq(assays[1])].robust_z.to_numpy().reshape(90,40)
        rgba = cmap(colors.Normalize(-2,2)(raw),bytes=True)
        return rgba[((np.arange(h)+.5)*90/h).astype(int)[:,None],((np.arange(w)+.5)*40/w).astype(int)][::-1]
    np.testing.assert_array_equal(prev,pixels(old))
    buffer = io.BytesIO()
    Image.fromarray(pixels(out)).save(buffer,format='PNG')
    image.set(link,'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode())
    return int(np.any(pixels(old)!=pixels(out),axis=2).sum())


def coords(el):
    return np.array([float(i) for i in re.findall(r'-?\d+(?:\.\d+)?',el.get('d'))]).reshape(-1,2)


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-6)


def segment(path,xy):
    path.set('d',' '.join(('M' if i==0 else 'L')+f' {x:.7f} {y:.7f}' for i,(x,y) in enumerate(xy)))
    near(coords(path),xy)


def trial_layer(doc):
    # Rebuild polygons even when the point estimate is unchanged. Control draws
    # depend on the conditioned population through the original RNG stream.
    before,after = [table(k/'trace3','trial-contrasts') for k in (old,out)]
    for key,folder,new,prev in [('observed',out,'observed-trajectory','observed-trajectory'),
                                ('fitted',out,'trial-contrasts','trial-contrasts')]:
        ax = find(doc,'trial-'+key+'-h')
        (xmin,ymax),(xmax,_),(_,ymin) = coords(ax[0][0])[:3]
        x = xmin+(xmax-xmin)*np.arange(1,91)/91
        y = lambda vals:(ymin+ymax)*.5-(ymax-ymin)*vals/.6
        for g in range(2 if key=='observed' else 1):
            def values(source):
                if key=='observed':
                    t=table(source/'trace3',prev)
                    t=t[t.group.eq(['control','delay'][g])]
                    cols=['median','lower','upper']
                else:
                    t=table(source/'trace3',new)
                    cols=['mixed_gap_'+s for s in ('estimate','lower','upper')]
                assert np.array_equal(t.acquisition_cs,np.arange(5,95))
                return t[cols].to_numpy().T
            line = ax[6+g if key=='observed' else 5][0]
            band = ax[4+g]
            path = band[0][0]
            y0 = float(band[1][0].get('y'))
            for step,source in enumerate([old,out]):
                med,lo,hi=y(values(source))
                xy=np.c_[x,med]
                points=np.vstack([[x[0],hi[0]],np.c_[x,lo],[x[-1],hi[-1]],np.c_[x[::-1],hi[::-1]]])
                points[:,1]-=y0
                if not step:
                    near(coords(line),xy)
                    near(coords(path),points)
                else:
                    segment(line,xy)
                    segment(path,points)
                    path.set('d',path.get('d')+' z')
    for method in ('mixed','unsmoothed'):
        rows = find(doc,'h-'+method+'-significant-trials')
        stamps = lambda t:x[t[method+'_gap_marked']]
        near([coords(k)[0,0] for k in rows],stamps(before))
        template=rows[0]
        rows[:]=[]
        for col in stamps(after):
            v=copy.deepcopy(template)
            points=coords(v)
            points[:,0]=col
            segment(v,points)
            rows.append(v)
        near([coords(k)[0,0] for k in rows],stamps(after))
    assert np.array_equal(before.mixed_gap_marked,after.mixed_gap_marked)


def block_layer(doc,run):
    ax = find(doc,'block-plot-e')
    strip = find(doc,'block-comparisons-e')
    eligible = table(out/'trace3','fish-blocks').query('Eligible')
    prior_b = table(num,'blocks').loc[lambda t:t.margin_ms.eq(100)&t.assay.eq(assays[1])&t.Eligible]
    matrix = lambda t:t[t.condition_id.eq('trace')].pivot(index='fish_id',columns='Selected block order',values=t.columns[2])
    original,current = map(matrix,[prior_b,eligible])
    for n in list(ax):
        fish=n.get('data-acquisition')
        if fish and fish not in set(eligible.fish_id):
            ax.remove(n)
    assert set(q.get('data-acquisition') for q in ax if q.get('data-acquisition'))==set(eligible.fish_id)
    low,high=coords(ax[0][0])[[0,2],1]
    y = lambda v:(low+high)*.5-(low-high)*v/.8
    for n in ax:
        f=n.get('data-acquisition')
        if f in current.index:
            near([float(k.get('y')) for k in n.findall('.//{*}use')],y(current.loc[f].dropna().to_numpy()))
    prev,curr = [np.nanpercentile(df,[25,50,75],axis=0) for df in (original,current)]
    for sign in (-1,1):
        assert (original*sign>.40).sum().equals((current*sign>.40).sum())
    for i,rec in enumerate(find(doc,'LineCollection_6')):
        xy=coords(rec)
        near(xy[:,1],y(prev[[0,2],i]))
        xy[:,1]=y(curr[[0,2],i])
        segment(rec,xy)
    for suffix,k in [(371,0),(372,2),(374,1)]:
        n=find(doc,'line2d_'+str(suffix))
        marks=n.findall('.//{*}use')
        near([float(m.get('y')) for m in marks],y(prev[k]))
        for marker,val in zip(marks,y(curr[k]),strict=True):
            marker.set('y',str(val))
        if k==1:
            xy=coords(n[0])
            xy[:,1]=y(curr[k])
            segment(n[0],xy)
    stars=table(out/'trace3','block-Holm18')
    significant=stars[stars.stars.ne('ns')&stars.family.ne('change')]
    assert len(significant)==6
    def sig(family,arm,left,right):
        return significant.loc[lambda t:t.family.eq(family)&t.condition.eq(arm)&t.left.eq(left)&t.right.eq(right),'stars'].item()
    for entry,offset in [(77,0),(78,2)]:
        assert find(doc,f'text_{entry}')[0].text=='†'+sig('zero','control',offset,offset)
    dagger=copy.deepcopy(find(doc,'text_77'))
    dagger.set('id','trace3-early-test-sign')
    dagger.attrib.pop('transform')
    dagger[0].set('x',find(doc,'line2d_374')[1][1].get('x'))
    dagger[0].set('y', '191.65')
    dagger[0].attrib.pop('transform',None)
    dagger[0].text='†'+sig('zero','trace',1,1)
    ax.append(dagger)
    for i in [0,1]:
        strip[4+i][0].text=sig('within','trace',i,i+1)
    strip[-1][0].text=sig('between','trace vs control',1,1)
    assert sorted(t.text.replace('†','') for group in (ax,strip) for t in group.findall('.//{*}text')
                  if '*' in str(t.text))==sorted(significant.stars)

def alternative_block(doc,tests):
    ax = find(doc,'block-D')
    keep = table(out/'alternative','fish').query('scope=="D" and Eligible')
    original = tab(v12,'fish.csv',combined).query('scope=="D" and Eligible')
    for item in list(ax):
        if item.get('id','').startswith('fish-D-') and item.get('id')[7:] not in set(keep.fish_id):
            ax.remove(item)
    assert {q.get('id')[7:] for q in ax if q.get('id','').startswith('fish-D-')}==set(keep.fish_id)
    Y = lambda t:366-t*58/.8
    for fish,frame in keep.groupby('fish_id'):
        g=find(doc,'fish-D-'+fish)
        near([float(pt.get('cy')) for pt in g.findall('{*}circle')],Y(frame.estimate.clip(-.4,.4)))
    summary = table(out/'alternative','summary').query('scope=="D" and arm=="trace"')
    points = []
    for i,rec in enumerate(summary.itertuples()):
        grp = find(doc,'ci-D-trace-'+rec.phase)
        grp.set('data-n',str(rec.n))
        x = float(grp[3].get('cx'))
        a,b,m=Y(rec.low),Y(rec.high),Y(rec.median)
        segment(grp[0],[(x,a),(x,b)])
        segment(grp[1],[(x-2.45,a),(x+2.45,a)])
        segment(grp[2],[(x-2.45,b),(x+2.45,b)])
        grp[3].set('cy',str(m))
        points.append((x,m))
        if i:
            segment(ax[list(ax).index(grp)-1],points[-2:])
    assert summary.above.tolist()==[3,0,0] and summary.below.sum()==0
    sig = tests[tests.scope.eq('D')&tests.stars.str.startswith('*')&tests.family.ne('change')]
    assert len(sig)==4
    for row in list(ax)[-8:]:
        ax.remove(row)
    x = lambda i:91+137*(.63+.16*i)
    for row in sig.itertuples():
        k=['PT','ET','LT'].index(row.left)
        if row.family=='zero':
            assert row.condition=='trace'
            ET.SubElement(ax,'{http://www.w3.org/2000/svg}text',{'x':str(x(k)),'y':'343.9',
                'text-anchor':'middle','style':'font-family:Arial;font-size:8px;fill:#000000'}).text='†'+row.stars
            continue
        start,end=x(k),x(k+1)
        level,color=331-6*k,'#f15a29'
        if row.family=='between':
            start,end,level,color=91+137*(.05+.16*k),x(k),318,'#000000'
        for l,h in [((start,level),(end,level)),((start,level),(start,level+1.6)),((end,level),(end,level+1.6))]:
            el=ET.SubElement(ax,'{http://www.w3.org/2000/svg}path',{'stroke':color,'stroke-width':'.76','fill':'none'})
            segment(el,[l,h])
        ET.SubElement(ax,'{http://www.w3.org/2000/svg}text',{'x':str((start+end)/2),'y':str(level-2),
            'text-anchor':'middle','style':f'font-family:Arial;font-size:8px;font-weight:bold;fill:{color}'}).text=row.stars


def supplement():
    # Keep historical contrast display logic. Only this study's three subfolders are readable.
    os.environ['MPLCONFIGDIR']=str(out)
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D
    env = dict(np=np,pd=pd,json=json,plt=plt,mpl=mpl,Path=Path,__file__=str(out/'render.py'),
               FuncFormatter=FuncFormatter,Line2D=Line2D)
    tree = ast.parse(prior('render.py').read_text(encoding='utf-8-sig'))
    keep = []
    for n in tree.body:
        if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','').isupper():
            keep.append(n)
        if isinstance(n,ast.FunctionDef) and n.name in ('make_supplement','phase_trial','phase_guides','read_assays'):
            if n.name=='make_supplement':
                cutoff = next(i for i,s in enumerate(n.body) if isinstance(s,ast.Assign) and getattr(s.targets[0],'id','')=='content')
                n.body=n.body[:cutoff]
            keep.append(n)
    tree.body=keep
    exec(compile(tree,'December supplement','exec'),env)
    env['OUT']=out
    mpl.rcParams.update(env['RENDER_STYLE'])
    env['make_supplement'](env['read_assays']())
    (out/'trial-comparisons.svg').replace(art/(version+'-contrasts.svg'))


def draft():
    checked(art).mkdir(exist_ok=True)
    run=engine()
    tests=alternative(run)
    svg = study/(main+'.svg')
    for file,h in reviewed['files'].items():
        bind(study/file,h)
    assert checked(art).parent==study.parent
    doc=ET.parse(svg)
    print('Changed pixels in heatmap',heat_layer(doc))
    block_layer(doc,run)
    trial_layer(doc)
    for key in 'ACDFGI':
        el='figure-02-layout-'+key
        assert ET.tostring(find(doc,el))==ET.tostring(find(ET.parse(svg),el))
    doc.write(art/(version+'.svg'),encoding='utf-8',xml_declaration=True)
    alt_file=bind(alt/'Figure-2.svg',alt_m['files']['Figure-2.svg'])
    alt_doc=ET.parse(alt_file)
    heat_layer(alt_doc)
    trial_layer(alt_doc)
    alternative_block(alt_doc,tests)
    alt_doc.write(art/(version+'-alternative.svg'),encoding='utf-8',xml_declaration=True)
    supplement()


if __name__=='__main__' and sys.argv[1]=='draw':
    draft()

def verify_from_measurements():
    roster, exclusions = cohort()
    hist = pd.read_csv(prior('roster.csv'))
    removed = set(exclusions.fish_id)
    assert set(hist.fish_id)-set(roster.fish_id)==removed.intersection(hist.fish_id)
    assert len(set(hist.fish_id))==289
    assert len(hist)==314 and roster['Fish key'].nunique()==254
    assert set(roster.fish_id)==set(table(out,'contributors').fish_id)
    for k in ['blocks','changes','contributors']:
        assert set(table(out,k).fish_id)<=set(roster.fish_id)
    assert not removed.intersection(table(out/'alternative','fish').fish_id)
    assert not set(table(out/'alternative','fish').fish_id)&removed
    for target in ('fish-bins','window-outcomes'):
        assert set(pd.read_parquet(out/(target+'.parquet'),columns=['fish_id']).fish_id)==set(roster.fish_id)
    for k in ('','-alternative'):
        view=art/(version+k+'.svg')
        tree=ET.parse(view)
        assert not any(f in view.read_text('utf8') for f in removed)
        ids=[t.get('id') for t in tree.iter() if t.get('id')]
        assert not any(t.get(link,'').startswith(('file:','http:','https:')) for t in tree.iter())
        assert len(set(ids))==len(ids)
        refs = {t.get(link)[1:] for t in tree.iter() if t.get(link,'').startswith('#')}
        assert refs<=set(ids),refs-set(ids)
        assert len(find(tree,'h-mixed-significant-trials'))==53
        assert len(find(tree,'h-unsmoothed-significant-trials'))==25
    w = ledger(roster)
    primary=w[w.margin_ms.eq(100)]
    assert primary[primary.group.eq('3 s trace')].groupby('fish_id').paired_us.count().eq(46).all()
    assert primary[primary.group.eq('Control')].paired_us.isna().all()
    assert len(primary[primary.group.eq('3 s trace')])==7290
    assert not primary.loc[primary.acquisition_cs.isin([*range(10,15),*range(65,70),*range(90,95)]),
                           ['baseline_unrelated_us_ids','response_unrelated_us_ids']].ne('').any().any()
    assert roster[roster.fish_id.eq('20230419_10')].group.tolist()==['3 s trace']
    assert roster[roster.fish_id.eq('20221118_01')].group.tolist()==['Delay']
    example = assembly/'studies/supplements/trace-example-20261227-v01'
    example_m = read(example/'manifest.json')
    for nm in ['legend.md','Trace-example.svg','Trace-example.png']:
        bind(example/nm,example_m['files'][nm])
    assert '20230419_10' in (example/'legend.md').read_text(encoding='utf8')
    m=read(phase/'resolved-phases.json')
    assert m['recordings']['20230824_04']['exposures'][12]['since_cs_offset_ms']==3000
    full = table(num,'blocks')
    b=full[full.assay.eq(assays[1])&full.margin_ms.eq(100)&full.fish_id.isin(removed)]
    assert b[b.fish_id.eq('20230824_07')].eligible_log_trials.tolist()==[1,1,1]
    assert b.Eligible.sum()==96
    before=table(num,'holm18').query('margin_ms==100 and panel=="E"').reset_index(drop=True)
    after=table(out/'trace3','block-Holm18')
    cols=['family','condition','left','right']
    assert before[cols].equals(after[cols])
    after[cols+['p_raw','p_holm18','stars']].assign(
        previous_holm18=before.p_holm18,previous_stars=before.stars).to_csv(out/'E-comparison.csv',index=False)
    fit_record = read(out/'fit-execution.json')
    for key,h in fit_record['files'].items():
        bind(out/'trace3'/key,h)
    trajectory=[]
    for i,(assay,folder) in enumerate(zip(assays,dirs)):
        f=out/folder
        fits=compare_bands(f)
        assert fits['model_refits_succeeded']==999
        phase_fit=fits['phase_model'][-1]
        assert phase_fit['diagnostic_status']=='ok' and phase_fit['converged']
        b=read(f/'block-model-fit.json')
        assert b['block']['converged'] and all(row['converged'] for row in b['local'])
        if i!=1:
            for path in f.iterdir():
                if path.suffix!='.csv' or path.stem in ('observed-trajectory','trial-contrasts','block-models','GAMM'):
                    assert sha(path)==sha(prior(folder+'/'+path.name))
        estimates=table(f,'observed-trajectory')
        gaps=table(f,'trial-contrasts')
        assert len(gaps)==90 and len(estimates)==180
        data=primary[primary.assay.eq(assay)]
        for label in (assay,'Control'):
            part=data[data.group.eq(label)]
            xx=part.pivot(index='fish_id',columns='acquisition_cs',values=response).sort_index(axis=1)
            assert xx.shape==(len(roster[roster.group.eq(label)&roster.assay.eq(assay)]),90)
            if i==1:
                if label==assay:
                    rng=np.random.default_rng(10)
                ids=rng.choice(len(xx),size=(5000,len(xx)),replace=True)
                t=estimates.loc[estimates.group.eq('control' if label=='Control' else 'delay')]
                rng_estimates=np.nanmedian(xx.to_numpy()[ids],axis=1)
                near(np.nanpercentile(rng_estimates,[2.5,97.5],axis=0),t[['lower','upper']].to_numpy().T)
        for policy,base in [('December',old),('Fully reinforced',out)]:
            cur=table(base/folder,'trial-contrasts')
            rows=cur[cur.mixed_gap_marked]
            endpoints=[None,None] if rows.empty else [int(rows.acquisition_cs.min()),int(rows.acquisition_cs.max())]
            et=cur.loc[cur.acquisition_cs.eq(65)].iloc[0]
            trajectory.append([assay,policy,*endpoints,len(rows),int(cur.unsmoothed_gap_marked.sum()),
                               et.mixed_gap_estimate,et.mixed_gap_lower,et.mixed_gap_upper])
    pd.DataFrame(trajectory,columns=['assay','roster','from_CS','through_CS','smoothed','unsmoothed',
        'test1_gap','test1_lower','test1_upper']).to_csv(out/'trajectory-comparison.csv',index=False)
    for panel in 'DEF':
        t=table(out,'holm18')
        for margin in (0,100):
            family=t[t.panel.eq(panel)&t.margin_ms.eq(margin)]
            ordered=family.sort_values('p_raw')
            near(ordered.p_holm18,np.minimum(1,np.maximum.accumulate(ordered.p_raw.to_numpy()*np.arange(18,0,-1))))
    a=table(out/'alternative','tests')
    before=tab(v12,'tests.csv',combined)
    compare=a.assign(original=before.p_holm108,previous_stars=before.stars)
    compare.loc[(compare.original-compare.p_holm108).abs().gt(1e-12)].to_csv(out/'alternative/adjustment-changes.csv',index=False)
    assert not any(set(frame.fish_id)&removed for frame in [table(out/'alternative','changes'),table(out,'changes')])
    return roster,exclusions


if __name__=='__main__' and sys.argv[1]=='verify':
    verify_from_measurements()
    print('Bound tables, contributor identities, pointwise intervals, trial gaps and simultaneous bands passed.')

def reader():
    """Only candidate paths are returned to downstream Figure 2 loaders."""
    roster, exclusions = cohort()
    d = read(out/'manifest.json')
    assert d['version']==version and d['figure']==2
    assert (out/'roster.csv').read_bytes()==roster.to_csv(index=False).encode()
    for k,h in d['files'].items():
        assert not Path(k).is_absolute() and '..' not in Path(k).parts
        bind(out/k,h)
    return roster, pd.read_parquet(out/'window-outcomes.parquet'), out/'fish-bins.parquet'


def main_legend():
    legend = study/(main+'-legend.md')
    content=bind(legend,reviewed['files'][legend.name]).read_text(encoding='utf-8-sig')
    body=content[content.index('**a–c**'):]
    body=body.replace(events.name,version).replace(num.name,version)
    body=body.replace('Each model required an optimizer retry.',
        'The primary 3 s Trace fit converged on the first attempt. Delay and 10 s Trace required a retry.')
    body=body.replace('All three yielded 999',
        'Of the 999 whole-fish draws in the 3 s analysis, 520 required a second optimizer. All three yielded 999')
    assert 'Each model required' not in body and version in body
    start = """# Figure 2 | Population responses during Delay and Trace conditioning

Review candidate · 28 December 2026

Control and conditioned counts are 35 and 40 for Delay, 76 and 81 for fixed 3 s Trace, and 25 and 22 for fixed 10 s Trace. All 81 conditioned fish in the 3 s assay received the full schedule of 46 paired training cues. All 35 partially reinforced 3 s Trace acquisitions in the preceding roster were removed from the three panels and their supporting analyses. Controls from the same experiment remain eligible. The 25 shared controls enter both Trace assays with their respective windows. This yields 254 acquisitions and 279 assay memberships. The corrected Delay acquisition 20221118_01 has partial clock alignment during priming. Capture timing supports all displayed cues. Whole-fish review remains open.

"""
    extra = """
## Supporting material

[Contrasts and changes from Pre](./VERSION-contrasts.svg) · [Contributors](<DATA/contributors.csv>) · [Paired changes](<DATA/changes.csv>) · [Sensitivity analysis](<DATA/holm18.csv>) · [Source and fit records](<DATA/manifest.json>)

Pre, early test and late test contribute 75, 70 and 67 controls and 77, 78 and 71 conditioned fish in E, respectively. Tests of paired changes use the intersection of contributing fish. The response is measured on the natural log scale.

The supplement shows the smoothed baseline-adjusted and unsmoothed observed-mean gaps above, and changes relative to the average of the first ten displayed trials below. Shading uses the same simultaneous bands as the main analysis. The dashed exploratory additive model applies to Delay only. The numerical tables code conditioned fish as `delay` inside the binary trajectory fitter and as `trace` in Trace block analyses. The assay and roster identify the actual group.
"""
    return start+body.strip()+'\n'+extra.replace('VERSION',version).replace('DATA','../../../../../../../Processed Data/'+processed.name+'/'+version)


def alternative_legend():
    source=bind(alt/'legend.md',alt_m['files']['legend.md']).read_text('utf-8-sig')
    lines=source.splitlines()
    summary=table(out/'alternative','summary')
    assert summary[summary.scope.eq('D')&summary.arm.eq('trace')].n.tolist()==[77,78,71]
    intro = """# Alternative Figure 2 | Trace conditioning

Figure 2 candidate · 28 December 2026

[A–G](VERSION-alternative.svg) · [Preview](VERSION-alternative.png) · [Revised roster](<DATA/roster.csv>)

**A** shows the two nominal intervals from cue offset to shock onset. **B and C** compare within-assay heatmaps for 3 s and 10 s Trace. **D and E** summarize the three five-trial blocks. **F and G** show observed trajectories and estimated differences. The 3 s assay includes 81 conditioned fish with 46 paired training cues and 76 controls. The 10 s assay includes 22 conditioned fish and 25 controls. The 25 shared controls have separate measurement windows in the two assays. Both comparisons use the same acquisitions as the corresponding columns of the [nine-panel candidate](VERSION-legend.md).

The [example](<../supplements/trace-example-20261227-v01/legend.md>) shows fully reinforced acquisition 20230419_10.

"""
    table_lines='\n'.join(lines[52:58]).replace('116 | 110 | 111 | 101','81 | 77 | 78 | 71')
    assert '77 | 78 | 71' in table_lines
    methods='\n'.join(lines[61:72]).split('The shift in Figure 2 E')[0]
    methods=methods.replace('../../../../../Processed Data/'+v12.parent.name+'/'+v12.name,'DATA/alternative')
    methods=methods.replace('Figure 1 H and J and Figure 2 D and E','D and E')
    methods=methods.replace('../../../../../Analysis/docs/','../../../../../../../Analysis/docs/')
    legend=intro+table_lines+'\n\n'+methods+"""

For the early test in E, the 10 s group comparison gives P = 0.02342 within 18 and P = 0.12098 across 108. The planned family includes the original Delay and drug comparisons. Their raw observations are fixed. The shared correction changes some adjusted probabilities, with identical stars outside D. Two unavailable comparisons keep their reserved positions. Thin paths connect consecutive eligible blocks. The coloured triangles show values beyond the display limits.

**F and G** use the trial estimates and bands from H and I of the [matching main analysis](VERSION-legend.md). Each upper curve shows group medians and pointwise whole-fish intervals. Lower curves show adjusted Control minus conditioned differences. Marks identify simultaneous bands excluding zero. The primary 3 s fit converged on its first attempt. The 10 s model required a retry. Each yielded all 999 successful whole-fish refits. Acquisition CS20–72 corresponds to Train 6 through Test 8 for the 3 s smoothed contrast. The timing of this difference does not establish a learning onset.

[Date sensitivity](<DATA/alternative/date-sensitivity.json>) uses the date median of paired ET minus PT changes in each arm. Across 27 shared dates the median of Trace minus Control was −0.08587 log units, with two-sided unadjusted sign-test P = 0.01916. Fish and dates answer different questions. Neither contrast directly compares the two intervals.
"""
    assert 'partial reinforcement, and' not in legend and '0.1249' not in legend
    return legend.replace('VERSION',version).replace('DATA','../../../../../../../Processed Data/'+processed.name+'/'+version)


def catalog_candidate(roster,audit):
    """Add a candidate field keyed to the original inventory without reassigning the experiment."""
    import tempfile
    from os import environ
    # Workbook support is optional for the numerical and graphical stages.
    sys.path.append(environ.get('FIGURE2_WORKBOOK_PACKAGES','C:/Users/joaquim/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import TableColumn
    rev = checked(processed/'fish-experiment-memberships-20261228-v01')
    rev.mkdir(exist_ok=True)
    tempfile.tempdir=str(rev)
    def historical(name):
        return bind(catalog/name,catalog_m['outputs'][name])
    cat = pd.read_csv(historical('fish-catalogue.tsv'),sep='\t',dtype=str,keep_default_na=False)
    members = pd.read_csv(historical('membership-evidence.tsv'),sep='\t',keep_default_na=False)
    keys = set(roster['Fish key'])
    retained = members[members['Fish key'].isin(keys)].copy()
    assert len(retained)==279 and len(keys)==254
    assert set(zip(retained['Fish key'],retained['Fish ID'],retained['Group'],retained['Roster protocol SHA-256']))==set(
        zip(roster['Fish key'],roster.fish_id,roster.group,roster.protocol_sha256))
    assert set(retained['Fish key']).isdisjoint(audit.key)
    cat['Figure 2 candidate'] = cat.iloc[:,42].where(cat['Fish key'].isin(keys),'')
    assert cat['Figure 2 candidate'].ne('').sum()==254
    assert set(cat.loc[cat.iloc[:,42].ne('')&cat['Figure 2 candidate'].eq(''),'Fish key'])==set(
        audit[audit.decision.eq('exclude B/E/H')].key)
    cat.to_csv(rev/'fish-catalogue.tsv',index=False,sep='\t',encoding='utf-8-sig')
    retained.to_csv(rev/'membership-evidence.tsv',index=False,sep='\t',encoding='utf-8-sig')
    audit.to_csv(rev/'membership-changes.tsv',index=False,sep='\t',encoding='utf-8-sig')
    notes=[
        ['Scope','Figure 2 candidate only','28 December 2026'],
        ['Candidate','254 acquisitions, 279 memberships, 25 controls shared across assays',version],
        ['Assignment','Selected Figure 2 columns and worksheets record the frozen presentation. The new candidate column is separate.','Fish inventory'],
        ['Analysis','Full reinforcement for fixed 3 s Trace. All unrelated conditions retain their original scope.','Figure 2 candidate'],
        ['Eligibility','At least three defined trials per block. The acquisition roster precedes outcome eligibility.','Figure 2 candidate'],
        ['Absent','Two partial schedules were already absent. The phase screen undercounts one reviewed pair in 20230824_04.','Schedule decisions']]
    pd.DataFrame(notes[1:],columns=notes[0]).to_csv(rev/'review-limits.tsv',index=False,sep='\t')
    book,=[k for k in catalog_m['outputs'] if k.endswith('.xlsx')]
    bookfile=historical(book)
    wb=load_workbook(bookfile,keep_links=False)
    inventory=wb.worksheets[1]
    assert inventory.cell(4,43).value==cat.columns[42] and inventory.max_column==46
    assert len(inventory.tables)==1
    ref=inventory.tables[list(inventory.tables)[0]]
    inventory.cell(4,47,'Figure 2 candidate')
    inventory.column_dimensions['AU'].width=55
    ref.tableColumns.append(TableColumn(id=47,name='Figure 2 candidate'))
    ref.ref='A4:AU'+str(inventory.max_row)
    if ref.autoFilter:
        ref.autoFilter.ref=ref.ref
    for i,(k,v) in enumerate(zip(cat['Fish key'],cat['Figure 2 candidate'],strict=True),5):
        assert inventory.cell(i,1).value==k
        inventory.cell(i,47,v or None)
    for name,rows in [('Figure 2 candidate',[retained.columns.tolist(),*retained.values.tolist()]),
                      ('Schedule decisions',[audit.columns.tolist(),*audit.values.tolist()]),
                      ('Candidate scope',notes)]:
        sheet=wb.create_sheet(name)
        for row in rows:
            sheet.append(row)
        for col in sheet[1]:
            col.font=Font(name='Calibri',size=11,color='FFFFFF',bold=True)
            col.fill=PatternFill('solid',fgColor='154D62')
            sheet.column_dimensions[get_column_letter(col.column)].width=min(105,max(18,max(
                len(str(c.value)) for c in sheet[get_column_letter(col.column)])+2))
        sheet.freeze_panes='B2'
        sheet.auto_filter.ref=sheet.dimensions
    wb.active=wb['Figure 2 candidate']
    for q in wb.worksheets:
        q.sheet_view.tabSelected = q.title == 'Figure 2 candidate'
    from openpyxl.workbook.views import BookView
    wb.views=[BookView(activeTab=8)]
    wb.views[0].firstSheet=8
    wb.save(rev/book)
    copy_book=load_workbook(rev/book,read_only=True)
    assert copy_book.active.title=='Figure 2 candidate' and copy_book.active.max_row==280
    assert set((row[1],row[0],row[5]) for row in list(copy_book['Figure 2 candidate'].values)[1:])==set(zip(roster['Fish key'],roster.fish_id,roster.group))
    assert [row[46] or '' for row in list(copy_book.worksheets[1].values)[4:]]==cat.iloc[:,46].tolist()
    copy_book.close()
    return rev


if __name__=='__main__' and sys.argv[1]=='catalog':
    roster, audit = cohort()
    snapshot = table(out,'roster')
    pd.testing.assert_frame_equal(roster.reset_index(drop=True).astype(str),snapshot[roster.columns].astype(str))
    roster.to_csv(out/'roster.csv',index=False)
    catalog_candidate(roster,audit)

def legend_files():
    from urllib.parse import unquote
    main_md=main_legend()
    main_md=main_md.replace('We excluded partially reinforced 3 s Trace acquisitions from all Figure 2 analyses.',
        'We removed the 35 partially reinforced acquisitions in the preceding 3 s Trace group from all three rows.')
    main_md=main_md.replace('Some models', 'Some models')
    main_md=main_md.replace('All three yielded 999 successful bootstrap refits out of 999.',
                             'All three assays yielded 999 successful bootstrap refits each.')
    alt_md=alternative_legend()
    alt_md=alt_md.replace('The coloured triangles show values beyond the display limits.',
                          'Triangles indicate observations beyond ±0.40. Numbers give the counts.')
    alt_md=alt_md.replace('(<../../../../../Analysis/docs/', '(<../../../../../../../Analysis/docs/')
    for ext,words in [('',main_md),('-alternative',alt_md)]:
        path=art/(version+ext+'-legend.md')
        path.write_text(words.strip()+'\n',encoding='utf8')
        for address in re.findall(r'\]\(([^)]+)\)',path.read_text('utf8')):
            dest=unquote(address.strip('<>').split('#')[0])
            assert not Path(dest).is_absolute()
            target=Path(os.path.normpath(art/dest))
            if target!=out/'manifest.json':
                assert checked(target).is_file(),target
        assert '116 conditioned' not in words and '116 fixed' not in words
    return main_md,alt_md


def effects(roster,w):
    old_r=pd.read_csv(prior('roster.csv'))
    data=table(out,'contributors')
    report=[]
    for i,(assay,path) in enumerate(zip(assays,dirs)):
        for group in ('Control',assay):
            row=dict(assay=assay,group=group,panels='ABC'[i]+'DEF'[i]+'GHI'[i],
                     previous=len(old_r[old_r.assay.eq(assay)&old_r.group.eq(group)]))
            s=data[data.assay.eq(assay)&data.group.eq(group)]
            row.update(roster=len(s),heatmap=s.defined_bins.gt(0).sum(),any_block=s[['PT','ET','LT']].ge(3).any(axis=1).sum(),
                       PT=s.PT.ge(3).sum(),ET=s.ET.ge(3).sum(),LT=s.LT.ge(3).sum(),model=s.defined_trials.gt(0).sum(),
                       defined_trials=s.defined_trials.sum(),scheduled=len(s)*90)
            report.append(row)
    result=pd.DataFrame(report)
    result.to_csv(out/'panel-counts.csv',index=False)
    assert result.roster.sum()==279 and result.previous.sum()==314
    block=table(out,'blocks')
    phase_stats=[]
    for (a,arm,phase_name,margin),sub in block[block.Eligible].groupby(['assay','condition_id','Selected block','margin_ms']):
        vals=sub.iloc[:,2]
        phase_stats.append([a,arm,phase_name,margin,len(vals),vals.quantile(.25),vals.median(),vals.quantile(.75),
                            sum(vals<-.4),sum(vals>.4)])
    pd.DataFrame(phase_stats,columns=['assay','arm','phase','margin_ms','n','q1','median','q3','below','above']).to_csv(
        out/'block-summaries.csv',index=False)
    table(out,'blocks').query('margin_ms==100').to_csv(out/'primary-blocks.csv',index=False)
    table(out,'holm18').query('margin_ms==100').to_csv(out/'primary-tests.csv',index=False)
    table(out,'changes').query('margin_ms==100').to_csv(out/'primary-changes.csv',index=False)
    controls=[set(roster.fish_id[roster.group.eq('Control')&roster.assay.eq(label)]) for label in assays]
    assert len(controls[1]&controls[2])==25 and controls[2]<=controls[1]
    sub=roster[roster['Source experiment'].str.startswith('2023 08_Fully')]
    assert sub.group.value_counts().to_dict()=={'Control':19,'3 s trace':19}
    # Independent phase counts, including the nominal catch schedule.
    schedules=w[w.acquisition_cs.between(15,64)&w.margin_ms.eq(100)&w.assay.eq(assays[1])]
    paired=schedules.groupby('fish_id').paired_us.count()
    assert dict(paired.value_counts())=={0:76,46:81}
    exposure=roster[roster.assay.eq(assays[1])][['fish_id','Fish key','protocol_sha256','Source condition','group']].copy()
    exposure['training_pairs']=exposure.fish_id.map(paired)
    exposure['reviewed_schedule']=exposure.group.map({'Control':'unpaired','3 s trace':'full'})
    exposure.to_csv(out/'trace3/schedule.csv',index=False)
    primary=w[w.margin_ms.eq(100)]
    assert len(primary)==25110
    for folder,label in zip(dirs,assays):
        trials=primary[primary.assay.eq(label)]
        c=table(out/folder,'trial-contrasts')
        score=trials.groupby(['group','acquisition_cs'])[response].mean().unstack()
        near(score.loc['Control']-score.loc[label],c.unsmoothed_gap_estimate)
        diag=read(out/folder/'trial-fit.json')
        assert diag['phase_model'][-1]['fish_count']==len(roster.loc[roster.assay.eq(label)])
        assert diag['fish_trials']==trials[response].count()
        if folder=='trace3':
            assert sum(len(k['attempts'])==2 for k in read(out/folder/'bootstrap-diagnostics.json'))==520
            # Reconstruct the displayed B rows independently of the pooling routine.
            cells = table(out/folder,'heatmap-cells')
            frames = pd.read_parquet(out/'fish-bins.parquet')
            members=roster[roster.assay.eq(label)]
            for group in ('Control',label):
                sub=frames[frames.fish_id.isin(members[members.group.eq(group)].fish_id)]
                raw = sub.pivot(index=['acquisition_cs','bin_start_ms'],columns='fish_id',values='delta_log_vigor').mean(axis=1)
                raw = raw.to_numpy().reshape(90,40)
                baseline=raw[:,5:20]
                centre=np.nanmedian(baseline,axis=1,keepdims=True)
                denom=np.nanmedian(abs(baseline-centre),axis=1,keepdims=True)/.6744897501960817
                near(((raw-centre)/denom).ravel(),cells[cells.condition_id.eq(group)].robust_z)
    in186=old_r.iloc[184:257]
    assert set(in186.fish_id)==set(sub.fish_id)|set(in186.loc[in186.schedule.eq('partial-3s'),'fish_id'])
    assert len(in186)==73 and in186.schedule.eq('partial-3s').sum()==35
    exact=table(num,'blocks').query('margin_ms==100')
    old_tests=table(num,'holm18').query('panel=="E" and margin_ms==100')
    ratings=[]
    for label,bb,tt in [('December 27',exact.loc[exact.assay.eq(assays[1])],old_tests),
                         ('Candidate',table(out/'trace3','fish-blocks'),table(out/'trace3','block-Holm18'))]:
        et=bb[bb.Eligible&bb['Selected block'].eq('ET')]
        tr=et.loc[et.condition_id.eq('trace')].iloc[:,2].to_numpy()
        co=et.loc[et.condition_id.eq('control')].iloc[:,2].to_numpy()
        test=tt[tt.family.eq('between')&tt.left.eq(1)].iloc[0]
        u=tr[:,None]-co[None,:]
        rel=(u>0).mean()+.5*(u==0).mean()
        near(rel,test.probability_conditioned_greater)
        ratings.append([label,len(tr),len(co),np.median(tr),np.median(co),rel,test.p_holm18])
    pd.DataFrame(ratings,columns=['candidate','trace','controls','trace_median','control_median','probability_trace_higher','holm18']).to_csv(
        out/'early-test.csv',index=False)
    table(out/'trace3','trial-contrasts').loc[lambda t:t.mixed_gap_marked].to_csv(out/'trace3/supported-gaps.csv',index=False)
    return result


def complete():
    ro,ex=verify_from_measurements()
    w=ledger(ro)
    assert not w.fish_id.isin(ex.fish_id).any()
    assert ro.fish_id.isin(ex.fish_id).sum()==0
    assert set(ro.assay)==set(assays)
    effects(ro,w)
    legend_files()
    print('Saved and checked paired legends, tables, ledger and contributors.')


if __name__=='__main__' and sys.argv[1]=='check':
    complete()


def finalize():
    from importlib.metadata import version as package_version
    from urllib.parse import unquote
    import platform
    assert (art/'README.md').is_file()
    assert (out/'primary-tests.csv').is_file()
    inventory=checked(processed/'fish-experiment-memberships-20261228-v01')
    assert checked(out).is_dir() and checked(art).is_dir()
    assert not any((d/'manifest.json').exists() for d in (out,art,inventory))
    assert not (out/'manifest.json').exists()
    assert not (inventory/'manifest.json').exists()
    assert not (art/'manifest.json').exists()
    assert sha(out/'fit-source.py')==read(out/'fit-execution.json')['producer']
    scripts_used=[Path(__file__),Path(__file__).with_name('preview_full_reinforcement.cjs')]
    # Pin the complete source copies and display reference, including frozen evidence.
    assert bind(root/'uv.lock').is_file()
    assert bind(assembly/'studies/main-pipeline-20261227-v01'/('figure-02-main-pipeline-20261227-v01.svg')).is_file()
    assert len(table(out/'trace3','fish-blocks')) == 3*157
    assert len(pd.read_csv(out/'trace3/fish-blocks.csv').query('Eligible').fish_id.unique())==156
    assert len(read(phase/'resolved-phases.json')['recordings'])>0
    assert sha(out/'fit-source.py')==read(out/'fit-execution.json')['producer']
    assert read(out/'trace3/trial-fit.json')['phase_model'][-1]['fish_count']==157
    assert table(out/'trace3','observed-trajectory').contributing_fish.sum()==12871
    assert not table(out,'roster').schedule.str.startswith('partial-').any()
    assert set(table(out/'alternative','fish').loc[lambda t:t.scope.eq('D')].fish_id)==set(
        table(out,'roster').loc[lambda t:t.assay.eq(assays[1])].fish_id)
    for f in scripts_used:
        bind(f)
    for k in catalog_m['outputs']:
        bind(catalog/k,catalog_m['outputs'][k])
    roster, audit=cohort()
    engine()
    read(events/'manifest.json')
    for name in ('window-inputs.json','window-outcomes.parquet','timing-execution.json','trace-execution.json',
                 'replay-comparison.json','reviewed_cs_us_pairs.json'):
        bind(events/name,read(events/'manifest.json')['files'][name])
    for rel,v in recent['files'].items():
        bind(num/rel,v)
    for fn in reviewed['files']:
        bind(study/fn,reviewed['files'][fn])
    for loc,expected in reviewed['inputs'].items():
        # Stored legacy paths are only matched against explicit, existing home roots.
        key=Path(loc)
        if key.is_relative_to(assembly) or key.is_relative_to(paper/'frozen'):
            if checked(key).is_file():
                bind(key,expected)
    for f in ('Figure-2.svg','legend.md'):
        bind(alt/f,alt_m['files'][f])
    for f in ('fish.csv','tests.csv','changes.csv','summary.csv','prepare.py'):
        bind(v12/f,combined['files'][f])
    for f in ('legend.md','Trace-example.svg','Trace-example.png'):
        h=read(assembly/'studies/supplements/trace-example-20261227-v01/manifest.json')
        bind(assembly/'studies/supplements/trace-example-20261227-v01'/f,h['files'][f])
    snap=read(out/'fit-execution.json')
    bind(out/'fit-source.py',snap['producer'])
    for k,v in snap['inputs'].items():
        assert Path(k).is_relative_to(home)
        bind(Path(k),v)
    for k,v in snap['files'].items():
        bind(out/'trace3'/k,v)
    for f in ('bootstrap-diagnostics.json','trial-fit.json','trial-contrasts.csv',
              'observed-trajectory.csv','trial-comparisons.svg','render.py','statistics_engine.py'):
        prior(f if f.endswith(('.py','.svg')) else 'trace3/'+f)
    for key in ('delay','trace10'):
        for f in (out/key).iterdir():
            if f.suffix not in ['.csv'] or f.stem in ('observed-trajectory','trial-contrasts','block-models','GAMM'):
                assert sha(f)==sha(prior(key+'/'+f.name))
    assert roster.to_csv(index=False).encode()==(out/'roster.csv').read_bytes()
    checked(out/'window-outcomes.parquet')
    assert set(table(out,'contributors').fish_id)==set(roster.fish_id)
    for file in art.glob('*.md'):
        for item in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            path=Path(os.path.normpath(art/unquote(item.strip('<>').split('#')[0])))
            if path not in (out/'manifest.json',art/'manifest.json',inventory/'manifest.json'):
                assert checked(path).is_file()
    keys = set(audit.fish_id)
    for f in out.rglob('*.csv'):
        if f.name!='schedule-audit.csv':
            body=checked(f).read_text('utf8')
            assert not any(q in body for q in keys),f
    for name in ['fish-bins','window-outcomes']:
        staged=pd.read_parquet(out/(name+'.parquet'),columns=['fish_id'])
        assert set(staged.fish_id)==set(roster.fish_id)
    assert not table(out,'roster').schedule.eq('partial-3s').any()
    assert roster['Fish key'].nunique()==254 and len(roster)==279
    assert num.name=='figure-02-main-pipeline-20261227-v01'
    assert len(table(out/'trace3','fish-blocks'))==471
    assert table(out/'trace3','fish-blocks').Eligible.sum()==438
    assert not set(table(out/'alternative','fish').fish_id)&keys
    assert audit.reviewed_pairs.value_counts().to_dict()=={39:33,35:4}
    assert checked(out/'fit-source.py').is_file()
    assert not (out/'trial-comparisons.svg').exists()
    assert len(table(out/'trace3','fish-blocks'))==471
    assert table(out/'trace3','fish-blocks').Eligible.sum()==438
    assert len(table(out,'holm18'))==108 and len(table(out,'primary-tests'))==54
    assert read(out/'alternative/date-sensitivity.json')['paired_dates']==27
    assert len(table(out/'alternative','adjustment-changes').query('scope!="D"'))==12
    assert (art/(version+'-alternative-legend.md')).is_file()
    for prefix in ('','-alternative','-contrasts'):
        svgfile=art/(version+prefix+'.svg')
        tree=ET.parse(svgfile)
        assert not any(f in svgfile.read_text('utf8') for f in keys)
        img=art/(version+prefix+'.png')
        from PIL import Image
        with Image.open(checked(img)) as im:
            assert im.size=={'':(1308,1255),'-alternative':(1542,1992),'-contrasts':(1230,627)}[prefix]
            im.verify()
    def members(base):
        return {f.relative_to(base).as_posix():sha(f) for f in sorted(base.rglob('*')) if checked(f).is_file() and f!=base/'manifest.json'}
    now=datetime.now(timezone.utc).isoformat()
    producer={str(f):sha(f) for f in scripts_used}
    catalog_files=members(inventory)
    save(inventory/'manifest.json',dict(scope='Figure 2 candidate field. Original source, historical and selected assignments retained as separate fields.',
        utc=now,script=producer,prior_catalog_sha256=sha(catalog/'manifest.json'),
        decision='Exclude the reviewed partial-3s schedule only in Figure 2 candidates.',
        population=254,shared_trace_controls=25,assay_assignments=279,
        counts=roster.groupby(['assay','group']).size().rename('memberships').reset_index().to_dict('records'),
        reference=str(out/'roster.csv'),roster_sha256=sha(out/'roster.csv'),
        outputs=catalog_files))
    bind(inventory/'manifest.json')
    verified(parent/'fish-bins.parquet')
    inputs.pop(str(out/'manifest.json'),None)
    inputs_copy={k:v for k,v in inputs.items() if not Path(k).is_relative_to(out)}
    audit_links=(art/'README.md').read_text('utf8')
    for href in re.findall(r'\]\(([^)]+)\)',audit_links):
        loc=Path(os.path.normpath(art/unquote(href.strip('<>').split('#')[0])))
        if loc not in (art/'manifest.json',out/'manifest.json',inventory/'manifest.json'):
            assert checked(loc).is_file()
    assert inputs_copy[str(verified(old/'roster.csv'))]==sha(prior('roster.csv'))
    assert all(Path(k).is_relative_to(home) and sha(Path(k))==v for k,v in inputs_copy.items())
    # The execution record retains original optimizer attempts. A complete family
    # requires all planned positions even when a test is unavailable.
    run_detail={}
    for dirname in dirs:
        info=compare_bands(out/dirname)
        accepted=read(out/dirname/'bootstrap-diagnostics.json')
        run_detail[dirname]=dict(source='refit' if dirname=='trace3' else 'verified carry forward',
            defined=info['fish_trials'],fit_fish=info['phase_model'][-1]['fish_count'],
            final_status=info['phase_model'][-1]['diagnostic_status'],
            point_fit_attempts=len(info['phase_model']),accepted=info['model_refits_succeeded'],
            optimizer_retries=sum(len(k['attempts'])>1 for k in accepted))
    command='.venv/Scripts/python.exe -I -S -B -X utf8 scripts/paper/figure_02/assembly/full_reinforcement.py '
    common=dict(version=version,figure=2,utc=now,scope='Author exclusion for Figure 2 alone. Review candidate. No release or freeze.',
        analysis_at_start='4b4c1cc4c3c269c99002d1f90790251ddacff262',producer=producer,
        interpreter=sys.executable,python=platform.python_version(),packages={x:package_version(x)
        for x in ('numpy','pandas','pyarrow','statsmodels','scipy','matplotlib','Pillow','patsy')},
        execution=[command+x for x in ('fit','tables','draw','verify','catalog','draw','check','finish')],
        png_renderer='Bundled Node with sharp, scripts/paper/figure_02/assembly/preview_full_reinforcement.cjs after draw',
        scientific_status='Observational candidate. Author decision applies to selection only. Final whole-fish review open.')
    inventory_sha=sha(inventory/'manifest.json')
    result=members(out)
    save(out/'manifest.json',dict(**common,inputs=inputs_copy,files=result,
        selection=dict(candidate='roster.csv',source=sha(prior('roster.csv')),memberships=len(roster),
                       distinct=roster.fish_id.nunique(),partial_retained=0,partial_removed=35,already_out=2,
                       removed_id_sha256=hashlib.sha256('\n'.join(sorted(audit[audit.decision.eq('exclude B/E/H')].fish_id)).encode()).hexdigest(),
                       selected_rule='intersect full catalogue key, checked protocol and schedule before contributing or resampling',
                       audit_only='schedule-audit.csv records the 37 source schedules. This table is never used as measurements.',
                       catalogue=str(inventory/'manifest.json'),catalogue_sha256=inventory_sha),
        methods=dict(policy='Dec 4 with Dec 5 refinements. Dec 7 ledger and Dec 27 analysis. Reuse the authenticated per-fish products.',
             margins_ms=[100,0],eligibility='>=3 of 5',blocks=['10-14','65-69','90-94'],
             fitter='All three groups use control/delay binary coding within an assay. See roster.csv and group for assignment.',
             multiple='18 per panel and margin in main assembly. Alternative uses 108 planned, 106 estimable, preserving unavailable positions.',
             observed='5000 fish bootstrap draws, seed 10. Simultaneous 999-refit gaps and changes from Pre, seed 20261205.',
             other='Retained Delay exploratory additive fit, recomputed H global and local block models, both 90-trial comparisons and all 180-element bands per method.',
             data='Conditioned minus baseline median log angular speed. The ratio is ancillary. No new signal processing.'),
        diagnostics=run_detail,fit_utc=snap['utc'],fit_source=snap['producer'],
        record='fit-execution.json binds the completed fit to its original local producer. Later producer includes rendering, tables, evidence and catalogue. Stages require a new version and fresh destinations.',
        limits=['Saved December evidence only. No raw-drive access or original log replay. Whole-fish and acquisition-date dependence remain open.',
                'Earlier presentations are historical. Candidate files do not update any publication selector.'],
        verification=['Cross-checked partial identities against both full-key inventory and protocol-bound phase and reviewed pairs.',
                      'Reconstructed 3 s robust Z, support, medians, pointwise intervals, both margins and Holm18.',
                      'All retained fish included in contribution checks. No partial identities in plotted inputs, contributor, paired change or test tables.',
                      'Independently reconstructed all simultaneous limits and Pre changes from the retained bootstrap matrices. Matched fitted and observed SVG data paths to source and candidate.',
                      'Independent check matched cohort, ET contributors, early-test sign and ranks, model sample, all 360 H interval endpoints and diagnostic attempts.']))
    bind(out/'manifest.json')
    save(art/'manifest.json',dict(**common,entry=version+'.svg',legend=version+'-legend.md',preview=version+'.png',
         inputs={str(out/'manifest.json'):sha(out/'manifest.json'),str(study/'manifest.json'):sha(study/'manifest.json'),
                 str(alt/'manifest.json'):sha(alt/'manifest.json')},
         files=members(art),roles=dict(main='B, E and H conditioned Trace revised. A/C/D/F/G/I match predecessor SVG groups exactly.',
             alternative='Trace-only v12 companion. B/D/F recomputed, E shares Holm108. Example 20230419_10 retained.',
             supplement='Trial comparisons rebuilt from candidate curves. Delay-only GAMM retained.'),
         review=dict(reference='December 16 full Figure 2 freeze and December 27 candidate at 173 x 166 mm.',
             scope='Review package only. Assembly style and geometry retained. No state updates.',
             evidence='Verified baseline heatmap pixels before swapping, fish markers, quartiles, adjusted labels, trajectories, intervals and trial marks.',
             scales='Shared scale plus or minus 2 robust units, 0.4 block and 0.30 trial limits. Both row E and alternative D include the early-test zero mark.',
             style='Reviewed main and alternative PNG at final layout. Reused main plot styling and positions. Raised new early-test mark for clearance.',
             provenance='Study contains self-contained SVGs, PNGs, legends, supporting comparisons and linked numerical records.')))
    rd,window,bins_path=reader()
    assert len(rd)==279 and len(window)==50220
    print('Bound',len(result),'numerical artifacts and',len(members(art)),'study files')


if __name__=='__main__' and sys.argv[1]=='finish':
    finalize()

def checked_candidate():
    """Audit the saved selection and contributor joins without resolving a prior package location."""
    selected,windows,bins=reader()
    for folder in (out,art,processed/'fish-experiment-memberships-20261228-v01'):
        manifest=read(folder/'manifest.json')
        for k,expected in manifest.get('files',manifest.get('outputs',{})).items():
            assert not Path(k).is_absolute() and '..' not in Path(k).parts
            bind(folder/k,expected)
    workbook=processed/'fish-experiment-memberships-20261228-v01'
    membership=pd.read_csv(workbook/'membership-evidence.tsv',sep='\t')
    assert set(zip(membership['Fish key'],membership['Group'],membership['Roster protocol SHA-256']))==set(
        zip(selected['Fish key'],selected.group,selected.protocol_sha256))
    excluded=set(table(out,'schedule-audit').fish_id)
    assert set(windows.fish_id)==set(selected.fish_id)
    assert set(windows.fish_id).isdisjoint(excluded)
    assert len(windows)==279*90*2
    assert len(selected)==279 and selected['Fish key'].nunique()==254
    assert set(table(out/'alternative','fish').query('scope=="D"').fish_id)==set(
        selected[selected.assay.eq('3 s trace')].fish_id)
    assert set(pd.read_parquet(bins,columns=['fish_id']).fish_id)==set(selected.fish_id)
    for p in (out,art):
        for f in p.rglob('*'):
            if checked(f).is_file() and f.suffix in ('.md','.svg','.tsv','.csv','.parquet','.npz','.json','.py','.png'):
                assert f.name=='manifest.json' or f.relative_to(p).as_posix() in read(p/'manifest.json')['files']
    print('Membership, ledger, hashes, linked tables and study package verified.')


if __name__=='__main__' and sys.argv[1]=='audit':
    checked_candidate()

