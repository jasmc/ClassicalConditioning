"""Fixed 3 s Trace acquisition gate and per-cue observations for the exploratory walk."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
from classical_conditioning.analysis import cs_us_windows as win
from scripts.paper.figure_02 import population as fig2
from scripts.paper.figure_03 import walk_population as P
from scripts.paper.figure_03.delay_dynamics import support as boot, common

b,v,g = P.b,P.v,P.g
RUN = 'trace3-strict-late-20261230-v01'
DATA, VIEW = b.DB/RUN,P.VIEW.parent/RUN
PIN = '02972cba7ea40d8efacb5c5ed8918c9d6d1a28cf4e4f716d742b23d93afc8602'
LED = b.DB/'cs-us-event-windows-20261207-v1'
OUTSIDE = ['20250716_06','20250716_08','20230803_10']


def sources(log):
    m = v.get(b.bind(log,P.DATA/'manifest.json',PIN))
    assert m['revision']==P.RUN and m['status']=='complete' and m['elapsed_end']>m['started_utc']
    assert m['methods']['Strict late']=='Drift-Adjusted-Late-15'
    for k,h in m['files'].items():
        b.bind(log,P.DATA/k,h)
    for k,h in m['source_sha256'].items():
        if k==g.__file__:
            orig = b.bind(log,P.DATA/'population.py',h)
            def stable(path):
                return [s for s in Path(path).read_text().splitlines() if not s.startswith(('CATALOG = ','CATALOG_SHA = '))]
            assert stable(orig)==stable(k)
        else:
            b.bind(log,Path(k),h)
    for mod in (boot,common):
        path = Path(mod.__file__)
        prec = v.get(b.bind(log,v.q/'manifest.json',m['input_sha256'][str(v.q/'manifest.json')]))
        b.bind(log,path,prec['files']['sources/'+path.name])
    t = v.get(b.bind(log,LED/'manifest.json','4ead9b0e8285ebe521c5ad9ed019e306fef18cf382f8d08accbfdbd257cd2c55'))
    for k,h in t['files'].items():
        b.bind(log,LED/k,h)
    assert Path(win.__file__).read_bytes().replace(b'\r\n',b'\n')==(LED/'cs_us_windows.py').read_bytes()
    b.bind(log,fig2.SCHEDULES,t['files']['reviewed_cs_us_pairs.json'])
    ledger = pd.read_parquet(LED/'window-outcomes.parquet').query("assay=='3 s trace' and margin_ms==100")
    assert len(ledger)==192*90 and not ledger.duplicated(['fish_id','acquisition_cs']).any()
    return ledger


def inventory(log):
    prior = v.get(b.bind(log,g.RUN/'manifest.json',g.MANIFEST_SHA))['input_sha256']
    bundle = g._catalog(prior)
    b.bind(log,g.CATALOG/'manifest.json',g.CATALOG_SHA)
    source = v.get(b.bind(log,g.SOURCE_CATALOG/'manifest.json',prior[str(g.SOURCE_CATALOG/'manifest.json')]))
    for k in bundle:
        for folder in (g.CATALOG,g.SOURCE_CATALOG):
            b.bind(log,folder/k,source['outputs'][k])
    def read(name):
        return pd.read_csv(BytesIO(bundle[name+'.tsv']),sep='\t',dtype=str,keep_default_na=False).set_index('Fish ID')
    path = b.QC/'acquisitions.csv'
    assert json.loads(bundle['provenance.json'])['inputs'][path.relative_to(v.root.parent).as_posix()]==b.SNAP
    q = pd.read_csv(b.bind(log,path,b.SNAP),dtype=str,keep_default_na=False)
    q = q[q.assignments.str.startswith('3 s trace / ')].set_index('recording_id',verify_integrity=True).sort_index()
    q.index.name='fish'
    sha, = q.policy_sha256.unique()
    policy=v.get(b.bind(log,b.QC/'current-policy.json',sha))
    assert (policy['terminal_min_exclusive_ms'],policy['pulse_duration_tolerance_ms'],policy['timing_tolerance_ms'])==(475,25,200)
    assert q.whole_fish_decision.eq(g.PENDING).all()
    assert q.index[q.explicit_author_hold.ne('')].tolist()==['20230425_02']
    assert q.loc[q.current_rule_eligible.eq('true'),'explicit_author_hold'].eq('').all()
    cat=read('fish-catalogue')
    a=cat.loc[q.index]
    pr=read('processing').loc[q.index]
    assert len(a)==len(pr)==len(q)==234 and a['Fish key'].is_unique
    for field in ('Fish key','Source experiment'):
        assert a[field].equals(pr[field])
    for name,key in [('QC status','status'),('Whole fish review','whole_fish_decision'),('Training check','training_check'),
                     ('Terminal check','terminal_check'),('Receipt SHA-256','receipt_sha256'),
                     *[(x.title()+' SHA-256',x+'_sha256') for x in ('protocol','camera','tracking')]]:
        assert pr[name].equals(q[key]),name
    assert a.Dose.isin(['','0']).all() and a.Date.eq(q.index.str[:8]).all()
    control=q.assignments.str.contains('Control')
    partial=q.schedule.eq('partial-3s')
    assert control.equals(a['Assigned filename condition'].str.lower().str.startswith('control'))
    assert partial.equals(a['Assigned filename condition'].eq('tracePartiallyReinforced'))
    assert a.loc[~control,'Observed protocol by block'].eq('Fixed 3 s trace').all()
    assert a.loc[~partial,'Matched pairs by block'].eq(control[~partial].map({True:'0',False:'46'})).all()
    assert a['CS count by block'].eq('94').all() and a['US count by block'].equals(q.logged_us)
    f2=fig2.require_roster(fig2.roster()).query("assay=='3 s trace'").set_index('fish_id',verify_integrity=True)
    m=v.get(b.bind(log,fig2.RUN/'manifest.json',fig2.MANIFEST_SHA))
    for k in ['roster.csv','schedule-audit.csv']:
        b.bind(log,fig2.RUN/k,m['files'][k])
    assert f2['Fish key'].equals(a.loc[f2.index,'Fish key']) and f2.protocol_sha256.equals(q.loc[f2.index,'protocol_sha256'])
    assert f2.group.eq('Control').equals(control.loc[f2.index])
    assert set(q.index[partial])==set(pd.read_csv(fig2.RUN/'schedule-audit.csv').fish_id)
    cols=['Fish key','Source experiment','Assigned filename condition','Dose','Chemical','Discarded','Discard reason / scope',
          'Matched pairs by block','Observed protocol by block','CS count by block','US count by block','Notes and conflicts']
    sheet=q[['assignments','schedule','status','current_rule_reasons','current_rule_advisories','whole_fish_decision',
             'training_check','terminal_check','terminal_logged_ms','clock_issue','protocol_sha256','camera_sha256',
             'tracking_sha256','receipt_sha256','historical_disposition']].join(a[cols])
    sheet['explicit_author_hold']=q.explicit_author_hold
    sheet['condition']=np.where(control,'Control','Trace')
    sheet['arm']=np.select([control,partial],['Control','Partial'],default='Full')
    sheet['stratum']=sheet.arm.where(~partial,'Partial '+a['Matched pairs by block']+'/'+q.logged_us)
    sheet['day']=a.Date
    sheet['series']=a.Date.str[:4].astype(int)
    sheet['batch']=a['Source experiment'].str.split('_').str[0]+' · '+a.Date.str[:4]
    sheet['shared']=q.assignments.str.contains('10 s')
    sheet['figure2']=q.index.isin(f2.index)
    sheet['scope']=np.select([q.current_rule_eligible.ne('true'),q.logged_us.eq('72')],
                             ['Technical hold','Unmatched shocks'],default='Screen')
    sheet['reason']=np.select([sheet.scope.eq('Technical hold'),sheet.scope.eq('Unmatched shocks')],
        [q.current_rule_reasons,'39 Training shocks. No unpaired schedule with this exposure.'],default='Observation checks passed')
    sheet['label']=sheet.arm.str[0].replace('C','U')+(sheet.groupby('arm').cumcount()+1).astype(str).str.zfill(3)
    assert sheet.arm.value_counts().to_dict()=={'Control':105,'Full':92,'Partial':37}
    assert sheet.shared.sum()==32 and sheet.scope.value_counts().to_dict()=={'Screen':189,'Technical hold':31,'Unmatched shocks':14}
    assert q.status.eq('passed and analyzed').equals(q.current_rule_eligible.eq('true'))
    assert sheet.loc[sheet.scope=='Technical hold','reason'].ne('').all()
    # Census outside the untreated one-session assignment. Keep aliases separate from biological counts.
    fixed=cat['Observed protocol by block'].str.contains('Fixed 3 s trace') | cat['Intended protocol'].eq('Fixed 3 s trace')
    experiment=cat['Source experiment'].isin(cat.loc[fixed,'Source experiment'])
    related=experiment & (fixed | cat['Assigned filename condition'].str.lower().str.startswith('control'))
    extra=cat[related & ~cat.index.isin(q.index)][cols+['Intended protocol','Assigned schedule','Stimulus log paths']].copy()
    assert set(OUTSIDE)<=set(extra.index)
    extra['reason']=np.select([extra.index.isin(OUTSIDE),extra.index=='20230519_12',
        extra['Source experiment'].str.contains('2P Data|2-P'),extra['Source experiment'].str.contains('ca8'),
        extra['Source experiment'].str.contains('memory|Spaced')],
        ['Incomplete schedule outside assignments','Paired label with unpaired timing','Imaging protocol or alias',
         'Ablation experiment','Different blocks or retention schedule'],default='Treatment or unmatched protocol')
    extra['Overall']='Unclassified'
    return q,pr,sheet,extra


def protocol(k,r,sheet,log):
    path=b.bind(log,Path(r.protocol_path),r.protocol_sha256)
    e=P.raw.measurements(path.read_bytes())
    cs,us=e['CS'],e['US']
    assert len(cs)==94 and len(us)==int(r.logged_us) and k in path.name
    pairs=win.resolve_pairs(k,sheet.at[k,'arm']!='Control',r.protocol_sha256,len(cs),len(us))
    assert len(pairs)==int(sheet.at[k,'Matched pairs by block'])
    assert all(15<=i<=64 for i in pairs)
    gap=[us[u][0]-cs[i][1] for i,u in pairs.items()]
    if gap:
        sheet.loc[k,['min_gap_ms','max_gap_ms']]=[min(gap),max(gap)]
    if sheet.at[k,'scope']=='Technical hold':
        return None
    assert not gap or min(gap)>=2800 and max(gap)<=3200
    assert all(9800<=cs[i][1]-cs[i][0]<=10200 for i in range(5,95))
    return cs,us,pairs


def verify_case(k,r,proc,log,us):
    receipt=b.bind(log,b.pc(Path(r.receipt)),r.receipt_sha256)
    doc=v.get(receipt)
    if r.schedule=='partial-3s':
        assert doc['recording_id']==k and doc['status']=='verified' and not doc['primary_outputs']
        assert doc['acquisition_scope']=='whole source' and doc['terminal_us']==len(us)
        for name,h in doc['producer_sha256'].items():
            root=receipt.parents[2]
            path=root/name
            if not path.exists() or v.sha(path)!=h:
                path=root/'producer-versions'/(h+'-'+name)
            b.bind(log,path,h)
        run=receipt
    else:
        run=b.execution(k,proc,log)
        rec=v.get(run)
        assert rec['active_recording_ids']==[k] and rec['status']=='complete' and not rec['stage_errors']
        assert rec['behavior_clock']=='native-capture-clock-v1' and rec['behavior_grid']=='common-700hz-v1'
    p=b.bind(log,b.pc(Path(r.pulse_table)),json.loads(r.current_rule_evidence)[r.pulse_table])
    if p.suffix=='.json':
        z=v.get(p)
        z=pd.DataFrame(z['train']+[z['terminal']]).rename(columns={'ordinal':'us'})
    else:
        z=pd.read_csv(p).rename(columns={'us_ordinal':'us','logged_duration_ms':'duration_ms','alignment_status':'onset_status',
                        'detector_valid_nodes_0_to_5s':'valid_nodes','moving_nodes_0_to_5s':'moving_nodes'})
        assert z.recording_id.eq(k).all()
    assert z.us.tolist()==[*range(19,len(us)-14),len(us)]
    assert z.duration_ms.tolist()==[us[i][1]-us[i][0] for i in z.us]
    assert z.onset_status.eq('supported').all() and z.valid_nodes.eq(3500).all() and z.moving_nodes.gt(0).all()
    assert z.duration_ms.iloc[:-1].between(75,125).all() and z.duration_ms.iloc[-1]>475
    return str(run),z[['us','duration_ms','valid_nodes','moving_nodes']].assign(fish=k)


def precision(rng,values,groups):
    """Match support.runfish's shared-bout draws, including RNG advancement for diagnostics."""
    used=[np.unique(ids) for ids in groups]
    ids=np.union1d(*used)
    shared=len(np.intersect1d(*used))
    w=np.zeros((boot.B,len(ids)),np.int32)
    for keys in ([ids] if shared else used):
        n=len(keys)
        if n:
            w[:,np.searchsorted(ids,keys)]=rng.multinomial(n,np.full(n,1/n),size=boot.B)
            rng.integers(0,max(n-1,1),(1000,(n+1)//2))
    draws=[]
    for x,group,keys in zip(values,groups,used):
        draws.append(boot.bootstrap(x,np.searchsorted(ids,group),w))
        for size in (1,2,4,8,16):
            if len(keys)>=4 and size<=len(keys)//2:
                for _ in range(3):
                    rng.permutation(np.searchsorted(ids,keys))
    return boot.stats(draws[1]-draws[0])


def measure(task):
    k,r,events=task
    bindings={}
    samples,(valid,bouts),epoch=P.raw.physical_samples(dict(r,fish=k),bindings)
    log={str(b.pc(Path(p))):h for p,h in bindings.items()}
    pos=samples[1]>0
    ids,logs=samples[0][pos],np.log(samples[1][pos])
    group=np.searchsorted(bouts.first_grid_id.to_numpy(),ids,'right')-1
    assert (group>=0).all() and (ids<=bouts.last_grid_id.to_numpy()[group]).all()
    rng=np.random.default_rng([boot.SEED,int(k.replace('_',''))])
    cs,us,pairs=events
    shocks=list(us.values())
    rows=[]
    for i in range(5,95):
        onset,end=cs[i]
        u=pairs.get(i)
        endpoint=win.resolve_endpoint(onset,end,13000,us[u][0] if u else None)
        lag=(onset-max(a for a,z in shocks if a<onset))/1000
        row=dict(fish=k,trial=i,cue_ms=onset,cs_end_ms=end,paired_us=u,endpoint_ms_from_cue=endpoint-onset,
                 capture_epoch_ms=epoch,lag_s=lag,phase=next(n for n,(a,z) in b.saved.STAGES.items() if a<=i<=z))
        values,groups=[],[]
        for side,limits in zip(['baseline','response'],win.event_windows(onset,endpoint,100)):
            hits=win.overlap_ids(shocks,limits,u)
            row[side+'_overlap']='|'.join(map(str,hits))
            count=win.counts_in_runs(valid,limits,epoch)
            motion=win.counts_in_runs(bouts,limits,epoch)
            sl=win.grid_slice(ids,epoch,limits)
            x=logs[sl]
            values.append(x)
            groups.append(group[sl])
            length=np.diff(win.grid_edges(epoch,limits))[0]
            assert len(x)<=motion<=count<=length
            row.update({side+'_'+n:value for n,value in dict(valid=count,moving=motion,positive=len(x),
                median=np.median(x) if len(x) else np.nan,bouts=len(np.unique(group[sl])),
                tracking=count/length,fraction=motion/count if count else np.nan).items()})
        row['shock_overlap_100ms']=bool(row['baseline_overlap'] or row['response_overlap'])
        row['valid_boot'],row['se'],row['low'],row['high']=precision(rng,values,groups)
        row['contrast']=row['response_median']-row['baseline_median']
        rows.append(row)
    x=pd.DataFrame(rows)
    tracked=(x.baseline_tracking>=.9)&(x.response_tracking>=.9)
    moving=(x.baseline_fraction>0)&(x.response_fraction>0)
    x['raw']=x.contrast.where(tracked & moving & ~x.shock_overlap_100ms)
    x.loc[x.shock_overlap_100ms,['se','low','high']]=np.nan
    x['low_motion']=(x.baseline_fraction<.1)|(x.response_fraction<.1)
    x['screened']=x.phase.eq('Training')&x.lag_s.lt(30)
    x['use'],x['error']=b.saved.r.mask(x)
    x['reason']=np.select([x.shock_overlap_100ms,~tracked,~moving,x.raw.isna(),x.screened,x.se.isna()],
            ['overlap','tracking','no movement','no positive vigor','previous US','no SE'],default='used')
    assert x.reason.eq('used').equals(x.use.notna())
    return k,x,log


def historical(sheet,log):
    import re
    root=Path('F:/Results (paper)')
    paths=[root/'2025_3sTrace/Processed data'/k for k in ['Discarded_fish_IDs.txt','Fish to discard.txt']]
    paths.extend(root/x/('All' if x.startswith('2023 08_') else '')/'Processed data/Fish to discard.txt'
                 for x in sorted(sheet['Source experiment'].unique()))
    hashes='''761f00207a1fd4fc53431bde3d69fdeffd65eeedb82898ebbb261c5784c9350e
de17609ec9021ad03019ff61e9add2f697216e3f980771ea5efd5df2bed709ba
f518aa3118e1cd91087e49741abebf133b2a17d61fbbc02b4b2bae3351f95b65
65b6ad16905d1d9379fab6f8899e090f0faf40c31a7b3ee662384c41ff879f9d
4c80521d180735d4a6a8213ad405cc8295dbd464155bba5d60d06568231f690f
850ca66d1be4e6f4d08b9b7fb096c6b05c2a3ba6758ee0d352c9b962107400a8
a8da91abe084ddc1fb856a72563274d0a10c86459c7b9788d987858ffb9c9fe8'''.splitlines()
    flags={i:[] for i in sheet.index}
    for path,h in zip(paths,hashes,strict=True):
        for n,line in enumerate(b.bind(log,path,h).read_text(encoding='utf8',errors='replace').splitlines(),1):
            for key in re.findall(r'\b\d{8}_\d+\b',line):
                if key in flags:
                    flags[key].append(f'{path.relative_to(root)} line {n} · {line[:180]}')
    sheet['historical']=[' | '.join(flags[i]) for i in sheet.index]
    assert sheet.historical.ne('').sum()==57


def write_new(path,body):
    with path.open('xb') as f:
        f.write(body)
    assert path.read_bytes()==body
    return v.sha(path)


def stage():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import pyarrow
    assert __debug__ and Path.cwd()==v.root and DATA.parent.resolve(strict=True)==DATA.parent
    assert not DATA.exists() and not VIEW.exists()
    log={}
    meta=b.saved.base()
    src=[Path(m.__file__) for m in (P,P.raw,b,b.audit,win,boot,common,g,fig2,b.saved,b.saved.r)]
    src+=[Path(__file__),v.root/'uv.lock',Path(P.raw.pool.__file__),Path(__import__('replay_stimulus_gates').__file__)]
    meta.update(source_sha256={str(k):v.sha(k) for k in src},input_sha256=log,revision=RUN,
                seed=boot.SEED,replicates=boot.B,pyarrow=pyarrow.__version__)
    ledger=sources(log)
    q,pr,a,out=inventory(log)
    historical(a,log)
    tasks=[]
    pulses=[]
    for k,r in q.iterrows():
        ev=protocol(k,r,a,log)
        if ev:
            path,z=verify_case(k,r,pr.loc[k],log,ev[1])
            a.loc[k,'execution']=path
            pulses.append(z)
            tasks.append((k,r,ev))
    assert len(tasks)==203
    assert set(ledger.fish_id)==set(a.index[a.figure2 | ((a.arm=='Partial')&(a.scope!='Technical hold'))])
    print('QC, schedules and receipts verified',flush=True)
    DATA.mkdir()
    files={}
    def save(name,body):
        files[name]=write_new(DATA/name,body)
    save('inputs.py',Path(__file__).read_bytes())
    for name,table in [('inventory',a),('variants',out.rename_axis('fish'))]:
        save(name+'.csv',P.w.csv(table.reset_index()))
    save('pulse_checks.csv',P.w.csv(pd.concat(pulses)))
    rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(measure,t) for t in tasks]
        for f in as_completed(futures):
            k,x,bindings=f.result()
            rows.append(x)
            log.update(bindings)
            if len(rows)%10==0:
                print(len(rows),k,flush=True)
    x=pd.concat(rows).sort_values(['fish','trial']).reset_index(drop=True)
    save('observations.parquet',x.to_parquet(index=False))
    save('execution.json',json.dumps(dict(meta,files=files,status='observations calculated'),indent=2).encode())
    assert len(x)==18270 and x.shock_overlap_100ms.sum()==780
    check=ledger.sort_values(['fish_id','acquisition_cs'])
    sub=x[x.fish.isin(check.fish_id)]
    assert sub.fish.tolist()==check.fish_id.tolist()
    for i,j in [('trial','acquisition_cs'),('cue_ms','cue_ms'),('endpoint_ms_from_cue','endpoint_ms_from_cue'),
                ('contrast','response_minus_baseline_log_median'),('paired_us','paired_us')]:
        np.testing.assert_allclose(sub[i],pd.to_numeric(check[j]),equal_nan=True,rtol=0,atol=1e-11)
    for side in ['baseline','response']:
        for i,j in [('valid','detector_valid_samples'),('moving','moving_samples'),('positive','positive_samples'),('median','log_median')]:
            np.testing.assert_allclose(sub[side+'_'+i],check[side+'_'+j],rtol=0,atol=1e-11,equal_nan=True)
        assert sub[side+'_overlap'].ne('').tolist()==check[side+'_unrelated_us_ids'].ne('').tolist()
    for name,h in meta['source_sha256'].items():
        b.bind({},Path(name),h)
    meta.update(files=files,status='complete',elapsed_end=b.saved.r.START(),verified_against_ledger=len(sub),slots=len(x))
    print(write_new(DATA/'measurements.json',json.dumps(meta,indent=2).encode()),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure',action='store_true',required=True)
    parser.parse_args()
    stage()
