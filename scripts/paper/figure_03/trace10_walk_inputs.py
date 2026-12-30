"""Fixed 10 s Trace acquisition gate and per-cue observations for the exploratory walk."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
from classical_conditioning.analysis import cs_us_windows as win
from scripts.paper.figure_03 import trace_walk_inputs as I

P,b,v,g,boot,fig2 = I.P,I.b,I.v,I.g,I.boot,I.fig2
RUN = 'trace10-strict-late-20261230-v01'
DATA, VIEW = b.DB/RUN,P.VIEW.parent/RUN
LED = b.DB/'cs-us-event-windows-20261207-v1'
OUTSIDE = ['20250716_06','20250716_08']


def sources(log):
    I.sources(log)
    prior=v.get(b.bind(log,I.DATA/'manifest.json','426931d0b514ddffd031176c6853c7b45d86e1c03333c2be455ffae8d5d41d80'))
    assert prior['status']=='complete' and prior['checks']['delay_calls']==158
    b.bind(log,Path(I.__file__),prior['files']['inputs.py'])
    b.bind(log,I.DATA/'inventory.csv',prior['files']['inventory.csv'])
    done=v.get(b.bind(log,b.DB/'fixed10-completion-20261227-v1/execution-results.json',
              'd3890db119c5fea94a2a823450f949dffb7258dcc637db3b9faea85efce82a19'))
    assert done['source_match'] and all(done['results'].values())
    assert sorted(done['results'])==['20230306_02','20230306_03','20230306_05','20230309_07']
    ledger=pd.read_parquet(LED/'window-outcomes.parquet').query("assay=='10 s trace' and margin_ms==100")
    assert len(ledger)==4230 and not ledger.duplicated(['fish_id','acquisition_cs']).any()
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
    q = q[q.assignments.str.contains('10 s trace / ')].set_index('recording_id',verify_integrity=True).sort_index()
    q.index.name='fish'
    sha, = q.policy_sha256.unique()
    policy=v.get(b.bind(log,b.QC/'current-policy.json',sha))
    assert (policy['terminal_min_exclusive_ms'],policy['pulse_duration_tolerance_ms'],policy['timing_tolerance_ms'])==(475,25,200)
    assert q.whole_fish_decision.eq(g.PENDING).all()
    assert q.index[q.explicit_author_hold.ne('')].tolist()==['20250715_08','20250716_05','20250716_07']
    assert q.loc[q.current_rule_eligible.eq('true'),'explicit_author_hold'].eq('').all()
    cat=read('fish-catalogue')
    a=cat.loc[q.index]
    pr=read('processing').loc[q.index]
    assert len(a)==len(pr)==len(q)==65 and a['Fish key'].is_unique
    for field in ('Fish key','Source experiment'):
        assert a[field].equals(pr[field])
    for name,key in [('QC status','status'),('Whole fish review','whole_fish_decision'),('Training check','training_check'),
                     ('Terminal check','terminal_check'),('Receipt SHA-256','receipt_sha256'),
                     *[(x.title()+' SHA-256',x+'_sha256') for x in ('protocol','camera','tracking')]]:
        assert pr[name].equals(q[key]),name
    assert a.Dose.isin(['','0']).all() and a.Date.eq(q.index.str[:8]).all()
    control=q.assignments.str.contains('Control')
    short=q.schedule.eq('shortened-10s')
    assert control.equals(a['Assigned filename condition'].eq('control'))
    assert a['Source experiment'].eq('2023 03_3-s vs 10-s fixed trace').all()
    assert a.loc[~control,'Observed protocol by block'].eq('Fixed 10 s trace').all()
    assert a.loc[control,'Observed protocol by block'].eq('Unpaired timing pattern').all()
    assert a['Matched pairs by block'].eq(np.select([control,short],['0','36'],default='46')).all()
    assert a['CS count by block'].equals(q.logged_cs)
    assert a.loc[~short,'US count by block'].eq('79').all() and q.logged_us[~short].eq('79').all()
    assert a.loc[short,'US count by block'].eq('54').all() and q.logged_us[short].isin(['54','55']).all()
    prior3=pd.read_csv(I.DATA/'inventory.csv',dtype=str).set_index('fish')
    shared=prior3.loc[prior3.shared.eq('True')]
    assert shared.index.equals(q.index[control]) and shared['Fish key'].equals(a.loc[control,'Fish key'])
    assert shared.protocol_sha256.equals(q.loc[control,'protocol_sha256'])
    f2=fig2.require_roster(fig2.roster()).query("assay=='10 s trace'").set_index('fish_id',verify_integrity=True)
    m=v.get(b.bind(log,fig2.RUN/'manifest.json',fig2.MANIFEST_SHA))
    for k in ['roster.csv','schedule-audit.csv']:
        b.bind(log,fig2.RUN/k,m['files'][k])
    assert f2['Fish key'].equals(a.loc[f2.index,'Fish key']) and f2.protocol_sha256.equals(q.loc[f2.index,'protocol_sha256'])
    assert f2.group.eq('Control').equals(control.loc[f2.index])
    cols=['Fish key','Source experiment','Assigned filename condition','Dose','Chemical','Discarded','Discard reason / scope',
          'Matched pairs by block','Observed protocol by block','CS count by block','US count by block','Notes and conflicts']
    sheet=q[['assignments','schedule','status','current_rule_reasons','current_rule_advisories','whole_fish_decision',
             'training_check','terminal_check','terminal_logged_ms','clock_issue','protocol_sha256','camera_sha256',
             'tracking_sha256','receipt_sha256','historical_disposition']].join(a[cols])
    sheet['explicit_author_hold']=q.explicit_author_hold
    sheet['condition']=np.where(control,'Control','Trace')
    sheet['logged_us']=q.logged_us
    sheet['arm']=np.where(control,'Control','Paired')
    sheet['stratum']=np.select([control,short],['Control','Shortened'],default='Full')
    sheet['day']=a.Date
    sheet['series']=a.Date.str[:4].astype(int)
    sheet['batch']=a['Source experiment'].str.split('_').str[0]+' · '+a.Date.str[:4]
    sheet['shared']=q.assignments.str.contains('3 s')
    sheet['figure2']=q.index.isin(f2.index)
    sheet['scope']=np.where(q.current_rule_eligible.eq('true'),'Screen','Technical hold')
    sheet['reason']=q.current_rule_reasons.where(sheet.scope.ne('Screen'),'Observation checks passed')
    sheet['label']=sheet.arm.str[0].replace('C','U')+(sheet.groupby('arm').cumcount()+1).astype(str).str.zfill(3)
    assert sheet.shared.equals(control) and sheet.stratum.value_counts().to_dict()=={'Control':32,'Full':30,'Shortened':3}
    passed=sheet.scope.eq('Screen')
    assert sheet[passed].arm.value_counts().to_dict()=={'Control':26,'Paired':24}
    assert set(sheet.index[passed & ~sheet.figure2])=={'20230306_02','20230306_03','20230309_07'}
    assert not (short & passed).any() and not (sheet.figure2 & ~passed).any()
    assert q.status.eq('passed and analyzed').equals(passed) and sheet.loc[~passed,'reason'].ne('').all()
    fixed=cat['Observed protocol by block'].str.contains('Fixed 10 s trace') | cat['Intended protocol'].eq('Fixed 10 s trace')
    related=fixed | (cat['Source experiment'].isin(a['Source experiment']) & cat['Assigned filename condition'].eq('control'))
    extra=cat[related & ~cat.index.isin(q.index)][cols+['Intended protocol','Assigned schedule','Stimulus log paths']].copy()
    assert set(OUTSIDE)==set(extra.index) and extra['Observed protocol by block'].eq('Unresolved').all()
    extra['reason']='Incomplete 54 CS/54 US control outside assignments'
    extra['Overall']='Unclassified'
    return q,pr,sheet,extra


def protocol(k,r,sheet,log):
    path=b.bind(log,Path(r.protocol_path),r.protocol_sha256)
    if r.schedule=='shortened-10s':
        assert sheet.at[k,'scope']=='Technical hold' and r.explicit_author_hold
        return None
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
    assert not gap or min(gap)>=9800 and max(gap)<=10200
    assert all(9800<=cs[i][1]-cs[i][0]<=10200 for i in range(5,95))
    return cs,us,pairs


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
        endpoint=win.resolve_endpoint(onset,end,20000,us[u][0] if u else None)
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
        row['valid_boot'],row['se'],row['low'],row['high']=I.precision(rng,values,groups)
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
    paths=[root/'2025_10sTrace/Processed data'/k for k in ['Discarded_fish_IDs.txt','Fish to discard.txt']]
    paths.append(root/'2023 03_3-s vs 10-s fixed trace/Processed data/Fish to discard.txt')
    hashes=['e85822cab8329cbd3972c35450d2d5c5bf57914faef90bde08910a26b8dca1ae',
            '37fe1ed1a6a723917c20471a723ce9b096cd6dc4c818cdd410818df41afbdc2a',
            '65b6ad16905d1d9379fab6f8899e090f0faf40c31a7b3ee662384c41ff879f9d']
    flags={i:[] for i in sheet.index}
    for path,h in zip(paths,hashes,strict=True):
        for n,line in enumerate(b.bind(log,path,h).read_text(encoding='utf8',errors='replace').splitlines(),1):
            for key in re.findall(r'\b\d{8}_\d+\b',line):
                if key in flags:
                    flags[key].append(f'{path.relative_to(root)} line {n} · {line[:180]}')
    sheet['historical']=[' | '.join(flags[i]) for i in sheet.index]


def stage():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import pyarrow
    assert __debug__ and Path.cwd()==v.root and DATA.parent.resolve(strict=True)==DATA.parent
    assert not DATA.exists() and not VIEW.exists()
    log={}
    meta=b.saved.base()
    src=[Path(m.__file__) for m in (P,P.raw,b,b.audit,win,boot,I.common,I,g,fig2,b.saved,b.saved.r)]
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
            path,z=I.verify_case(k,r,pr.loc[k],log,ev[1])
            a.loc[k,'execution']=path
            pulses.append(z)
            tasks.append((k,r,ev))
    assert len(tasks)==50
    assert set(ledger.fish_id)==set(a.index[a.figure2])
    print('QC, schedules and receipts verified',flush=True)
    DATA.mkdir()
    files={}
    def save(name,body):
        files[name]=I.write_new(DATA/name,body)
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
    assert len(x)==4500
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
    print(I.write_new(DATA/'measurements.json',json.dumps(meta,indent=2).encode()),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure',action='store_true',required=True)
    parser.parse_args()
    stage()
