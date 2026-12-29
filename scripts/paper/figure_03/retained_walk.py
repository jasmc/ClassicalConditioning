"""Descriptive Delay walks. Apply both historical lists before extracting trial data."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import three_vigor_pipelines as audit

v, r = audit.p, audit.r
RUN = 'delay-random-walk-after-discards-20261229-v01'
DATA, VIEW = v.db / RUN, v.study.parent / RUN
PARENT = 'be323c54075314284494dfa0cc7fe81806d5e6bf885ae0fb0c704bae6d821f28'
STAGES = {'Pre': (5, 14), 'Training': (15, 64), 'Early': (65, 69), 'Later': (70, 94)}
WINDOWS = {'All Pre': (5,14), 'Late Pre': (10,14), 'Last ten': (55,64),
           'Last five': (60,64), 'Test 1': (65,65), 'Test 1-5': (65,69),
           'Test 21-30': (85,94)}


def select(inputs):
    def bind(path, digest):
        return audit.verify_file(inputs, Path(path), digest)

    def parent(folder, digest):
        rec = v.get(bind(folder/'manifest.json', digest))
        assert rec['status']=='complete' and rec['completed_utc'] and rec['revision']==folder.name
        return rec

    past = parent(audit.DATA, PARENT)
    obs = parent(r.DATA, audit.s.BIND[r.DATA])
    assert v.sha(audit.w.f.__file__)==past['source_sha256'][str(Path(audit.w.f.__file__))]
    inputs[str(audit.w.f.__file__)]=v.sha(audit.w.f.__file__)
    for module in (audit, r, r.walk, v):
        path = Path(module.__file__)
        bind(path, {**past['source_sha256'], **obs['source_sha256']}[str(path)])
    models = v.src/'trajectories/manifest.json'
    bind(models,obs['input_sha256'][str(models)])
    bind(Path(r.walk.models.__file__), v.get(models)['files']['sources/models.py'])
    bind(v.root/'uv.lock', past['source_sha256'][str(v.root/'uv.lock')])
    for path in (audit.CAT/'manifest.json', audit.L22, audit.L25):
        bind(path, audit.BIND[path])
    bind(audit.s.DATA/'manifest.json',audit.BIND[audit.s.DATA/'manifest.json'])
    assert audit.CAT == max(v.db.glob('fish-experiment-memberships-*/'))
    for key in ('processing.tsv','fish-catalogue.tsv'):
        bind(audit.CAT/key, v.get(audit.CAT/'manifest.json')['outputs'][key])
    for folder in (v.o,v.q):
        m = v.get(bind(folder/'manifest.json',obs['input_sha256'][str(folder/'manifest.json')]))
        assert m['elapsed_s']>0 and m['stage']==folder.name and m['revision']==v.src.name
        for key in m['files']:
            if not key.startswith('samples/'):
                bind(folder/key,m['files'][key])
    assert v.get(v.q/'manifest.json')['bindings'][str(v.o/'manifest.json')]==v.sha(v.o/'manifest.json')
    inv = pd.read_csv(v.o/'inventory.csv',dtype={'day':str}).query('primary').set_index('fish').sort_index()
    bind(audit.s.DATA/'roster.csv',v.get(audit.s.DATA/'manifest.json')['files']['roster.csv'])
    roster = audit.audit(inv,inputs)
    saved = pd.read_csv(bind(audit.DATA/'audit.csv',past['files']['audit.csv']),dtype={'line25':str}).set_index('fish')
    for field in roster:
        pd.testing.assert_series_equal(roster[field],saved[field].fillna(''),check_dtype=False)
    assert roster.index.is_unique and roster['Fish key'].is_unique
    keep = roster.loc[~(roster.list22 | roster.list25)].copy()
    assert keep.schedule.eq(r.pooled.STD).all() and keep['mode'].eq('observation_only').all()
    assert keep.condition.value_counts().to_dict()=={'Delay':19, 'Control':15}
    keep['day'] = inv.loc[keep.index,'day']
    keep = keep.sort_values(['condition','series','day','fish'],ascending=[False,True,True,True])
    keep['label'] = keep.condition.map({'Delay':'D','Control':'U'}) + (
        keep.groupby('condition').cumcount()+1).astype(str).str.zfill(2)

    assert not keep.index.intersection(roster.index[roster.either]).size
    print(roster.groupby(['condition','either']).size(),flush=True)
    return keep,obs


def measurements(keep,obs,inputs):
    # Rebuild trial data only after selection. No previous curve or scores enter.
    def read(folder,name):
        return pd.read_parquet(folder/name,filters=[('fish','in',keep.index.tolist())])

    idx = pd.MultiIndex.from_product([keep.index,range(5,95)],names=['fish','trial'])
    t = read(v.o,'scheduled.parquet').set_index(['fish','trial'],verify_integrity=True).loc[idx]
    se = read(v.q,'trial-precision.parquet').set_index(['fish','trial'],verify_integrity=True).loc[idx]
    win = read(v.q,'windows.parquet').set_index(['fish','trial','window'],verify_integrity=True)
    assert t.condition.equals(t.index.get_level_values('fish').map(keep.condition).to_series(index=idx))
    np.testing.assert_allclose(se.observed.mask(t.shock_overlap_100ms),t.raw,equal_nan=True)
    data = t[['raw','cue_ms','shock_overlap_100ms']].join(se[['se','low','high']])
    data.loc[t.shock_overlap_100ms,['se','low','high']] = np.nan
    bounds = [r.event_windows(z.cue_ms,z.cue_ms+z.endpoint_relative_ms,100) for z in t.itertuples()]
    clean = ~t.shock_overlap_100ms
    for j,key in enumerate(('baseline','response')):
        n = np.array([np.diff(r.grid_edges(epoch,u[j]))[0] if pd.notna(epoch)
                      else np.ceil((u[j][1]-u[j][0])*.7) for epoch,u in zip(t.capture_epoch_ms,bounds)])
        valid = t[key+'_valid_nodes_100ms']
        moving = t[key+'_moving_nodes_100ms']
        clean = clean & (valid>=.9*n) & (moving>0)
        b = win.xs(key,level='window').loc[idx]
        np.testing.assert_allclose(b.moving_fraction,moving/valid,equal_nan=True)
        data[key+'_fraction'] = moving/valid
        data[key+'_tracking'] = valid/n
        data[key+'_bouts'] = b.nb
    diff = t.response_vigor_log_median_100ms-t.baseline_vigor_log_median_100ms
    np.testing.assert_allclose(diff.where(clean),t.raw,equal_nan=True)
    lags = []
    for fish in keep.index:
        event, = [Path(k) for k in obs['input_sha256'] if fish in Path(k).parts
                  and k.replace('_','-').endswith('stimulus-events.parquet')]
        ev = pd.read_parquet(audit.verify_file(inputs,event,obs['input_sha256'][str(event)]))
        cs = np.sort(ev.loc[ev.Type=='Cycle','Beg'].to_numpy())[4:94]
        us = np.sort(ev.loc[ev.Type=='Reinforcer','Beg'].to_numpy())
        np.testing.assert_array_equal(cs,t.loc[fish].cue_ms)
        ix = us.searchsorted(cs,'left')-1
        assert ix.min()>=0
        lags.extend((cs-us[ix])/1000)
        key = 'samples/'+fish+'.npz'
        with np.load(audit.verify_file(inputs,v.o/key,v.get(v.o/'manifest.json')['files'][key])) as samples:
            logs = samples['logs']
            raw = t.loc[fish].raw.to_numpy()
            direct = [np.median(logs[c:d])-np.median(logs[a:b]) if np.isfinite(y) else np.nan
                      for y,(_,__,a,b,c,d) in zip(raw,samples['off'],strict=True)]
            np.testing.assert_allclose(direct,raw,atol=1.e-9,equal_nan=True)
    data['lag_s'] = lags
    data['trial'] = idx.get_level_values('trial')
    data['phase'] = np.tile(np.repeat(list(STAGES),[10,50,5,25]),len(keep))
    data['low_motion'] = (data.baseline_fraction<.1) | (data.response_fraction<.1)
    data['screened'] = data.phase.eq('Training') & data.lag_s.lt(30)
    data['use'],data['error'] = r.mask(data)
    assert np.isfinite(data.use).equals(np.isfinite(data.error))
    data['reason'] = np.select([data.shock_overlap_100ms, data.baseline_tracking.lt(.9) |
        data.response_tracking.lt(.9), data.baseline_fraction.eq(0) | data.response_fraction.eq(0),
        data.raw.isna(), data.screened, data.se.isna()],
        ['overlap','tracking','no movement','no positive vigor','previous US','no SE'],default='used')
    assert data.reason.eq('used').equals(data.use.notna())
    return data


def fit(keep,data):
    results = []
    windows = []
    for fish,rec in keep.iterrows():
        d = data.loc[fish].copy().set_index('trial')
        for phase,(start,end) in STAGES.items():
            block = d.loc[start:end]
            assert block.phase.eq(phase).all()
            curve = r.walk.smooth(block.use.to_numpy(),block.error.to_numpy())
            d.loc[start:end,['lower','walk','upper']] = np.where(block.use.notna().to_numpy()[:,None],curve,np.nan)
            take = np.flatnonzero(block.use.notna())
            if len(take)>=2:
                for j in (take[0],take[-1]):
                    check = audit.w.f.summarize(audit.w.f.posterior(block.use.values,block.error.values,[j],144))
                    np.testing.assert_allclose(curve[j],[check['low'],check['estimate'],check['high']],atol=2e-8,rtol=0)
        assert d.walk.notna().equals(d.use.notna())
        for period,(a,b) in WINDOWS.items():
            slots = d.loc[a:b]
            windows.append(dict(label=rec.label,period=period,scheduled=len(slots),
                measurable=slots.raw.count(),used=slots.use.count(),low_motion=(slots.low_motion & slots.use.notna()).sum(),
                raw_log=slots.use.mean(),walk_log=slots.walk.mean(),
                measured=','.join(str(i) for i in slots.index[slots.use.notna()])))
        results.append(d.assign(label=rec.label).reset_index())
    return pd.concat(results,ignore_index=True),pd.DataFrame(windows)


def references(keep,trials):
    y = trials.pivot(index='label',columns='trial',values='use')
    curves = trials.pivot(index='label',columns='trial',values='walk')
    info = keep.set_index('label').loc[y.index]
    late = y.loc[:,10:14]
    means = late.mean(axis=1).where(late.count(axis=1)>=3)
    table,links = [],[]
    for label,row in info.iterrows():
        other = info.condition.eq('Control') & info.series.eq(row.series) & (info.index!=label)
        match = other & means.sub(means[label]).abs().le(.10)
        for mode,mask in [('inclusive',match),('other_days',match & info.day.ne(row.day))]:
            pool = info.index[mask]
            assert label not in pool and pool.isin(keep.label).all()
            for peer in pool:
                links.append(dict(label=label,mode=mode,peer=peer,series=row.series,
                                  same_day=info.at[peer,'day']==row.day,pre_gap=means[peer]-means[label]))
            for trial,col in curves.loc[pool].items():
                actual = col.dropna()
                table.append(dict(label=label,mode=mode,trial=trial,pool=len(pool),
                    members='|'.join(actual.index),n=len(actual),median=actual.median() if len(actual)>=3 else np.nan))
    return pd.DataFrame(table),pd.DataFrame(links)


def save(folder,files,metadata):
    assert not folder.exists() and folder.parent.resolve(strict=True)==folder.parent
    folder.mkdir()
    for name,payload in files.items():
        path = folder/name
        with path.open('xb') as f:
            f.write(payload)
        assert path.read_bytes()==payload
    meta = dict(metadata,files={key:v.sha(folder/key) for key in files},
                elapsed_end=r.START(),status='complete',revision=RUN)
    with (folder/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    assert v.get(folder/'manifest.json')==meta
    print(folder,v.sha(folder/'manifest.json'),flush=True)


def base():
    return dict(started_utc=r.START(),head=v.git('rev-parse','HEAD'),chat=os.environ['CODEX_THREAD_ID'],
                command=sys.orig_argv,python=sys.version,versions=dict(numpy=np.__version__,pandas=pd.__version__,
                scipy=scipy.__version__),cwd=str(Path.cwd()),source_sha256={str(Path(__file__)):v.sha(__file__)})


def compute():
    assert Path.cwd()==v.root and __debug__ and not DATA.exists() and not VIEW.exists()
    meta = base()
    inputs = {}
    assert RUN==DATA.name==VIEW.name and VIEW.parent.resolve(strict=True)==VIEW.parent
    assert DATA.parent.resolve(strict=True)==DATA.parent
    keep,obs = select(inputs)
    data = measurements(keep,obs,inputs)
    trials,windows = fit(keep,data)
    reference,links = references(keep,trials)
    roster = keep.reset_index()
    index = roster[['label','condition','series','day','schedule',next(key for key in keep if 'advi' in key)]].copy()
    index['usable'] = index.label.map(trials.groupby('label').use.count())
    index['measured'] = index.label.map(trials.groupby('label').raw.count())
    for name,d in reference.groupby('mode'):
        index[name] = index.label.map(d.groupby('label').pool.first())
    assert set(trials.label)==set(keep.label)==set(reference.label)
    assert len(trials)==90*len(keep) and len(reference)==2*len(trials)
    assert links.peer.isin(keep.label[keep.condition.eq('Control')]).all()
    assert links.label.ne(links.peer).all()
    assert not keep.either.any()
    assert trials.groupby('label').trial.nunique().eq(90).all()
    assert trials.loc[trials.screened & trials.raw.notna(),'label'].str.startswith('U').all()
    assert reference.loc[reference.n<3,'median'].isna().all()
    assert not links.loc[links['mode'].eq('other_days'),'same_day'].any()
    assert trials.loc[trials.phase.ne('Training'),'screened'].sum()==0
    assert trials.loc[trials.walk.notna(),'lower'].lt(trials.walk.dropna()).all()
    assert trials.loc[trials.walk.notna(),'upper'].gt(trials.walk.dropna()).all()
    meta.update(input_sha256=inputs,scope='Exploratory intersection. Pending author review. No classification.',
        selection='Both historical flags absent. Prior audit and original lists, catalog, schedule, QC, pulses, execution rechecked before measurement.',
        model='Independent Gaussian walk on log vigor per fish per phase. Initial SD 1.7, step SD .04, additional SD half-normal scale .05 integrated [0,.5] with 96 nodes. Mean and pointwise 95% equal tails. Measured supported slots only. No phase extrapolation.',
        reference='Same series retained unpaired peers including same day, also day held out. Exclude self everywhere. Both with >=3 eligible late Pre slots and raw log means within .10. Descriptive trial median of supported walks with >=3 peers. No alignment, variability gate or cross-year borrowing.',
        windows=WINDOWS,stages=STAGES,trial_rules=r.RULE.split('Sensitivity:')[0],
        checks='Rebuilt all retained raw contrasts from moving samples, clocks and masks. Checked aided and unaided slots. No pooled fit.',
        reasons=trials.reason.value_counts().to_dict())
    meta['windows'] = {k:list(x) for k,x in WINDOWS.items()}
    meta['stages'] = {k:list(x) for k,x in STAGES.items()}
    for path,digest in {**inputs,**meta['source_sha256']}.items():
        assert v.sha(path)==digest,path
    assert meta['head']==v.git('rev-parse','HEAD')
    tables = dict(roster=roster,index=index,trials=trials,windows=windows,references=reference,peers=links)
    files = {k+'.csv':x.to_csv(index=False).encode() for k,x in tables.items()}
    save(DATA,{**files,'producer.py':Path(__file__).read_bytes()},meta)
    print(index[['label','usable','inclusive','other_days']].to_string(index=False),meta['reasons'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        compute()
