"""Descriptive, stratified summaries of the common pre, training and retention cues."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.workflows.delay import untreated_measure as measure
from scripts.workflows.delay.untreated_intake import (ROOT, PROJECT, CHAT, READ, NOW, verified,
    sha, write_json_atomic, project, need)
from scripts.workflows.delay.experiment_e_summary import median, PHASES
from scripts.workflows.delay import experiment_e_bins as eb
from scripts.workflows.delay import experiment_e_plots as ep

DISPLAY=ROOT/'display'
SIZES={('E','control'):11,('E','delay'):16,('D','delay'):14,('G','control'):4,('G','delay'):4}
KEYS=['cohort','arm']
REF_SHA='46b9feb66fe984f7d87dba7afe43fd7eecfe0eded6fda742c28add1dc516633a'


def previous():
    need(sha(eb.STUDY/'manifest.json')==REF_SHA,'previous E figure')
    tables,h=ep.checked_tables()
    need(h==READ(eb.STUDY/'manifest.json')['tables_sha256'],'E inputs')
    ledger,roster=eb.inputs()
    roster={i:r for i,r in roster.items() if r['dose_mg_l']==0 and r['exposure']=='none'}
    out={}
    for name,t in tables.items():
        subset=t[t.mg_l.eq(0)].copy()
        if 'display' in subset:subset=subset[subset.display.lt(90)].copy()
        if name in ['fish','trials']:
            identity='fish' if name=='fish' else 'recording_id'
            need(set(subset[identity])==set(roster) and
                 all(roster[i]['arm']==a for i,a in zip(subset[identity],subset.arm)),name)
        subset.insert(0,'cohort','E')
        out[name]=subset
    return out,roster,ledger,h


def validate():
    roster=verified()
    ledger=READ(ROOT/'analysis.json')
    need(ledger['producer']==sha(Path(measure.__file__)) and ledger['pin']==sha(ROOT/'manifest.json'),
         'processing pin')
    need(not ledger['errors'] and set(ledger['blocks'])=={rid+'/B'+k for rid in roster for k in ('1','2')}
         and ledger['status']=='measurements complete, eligibility pending','unfinished')
    raw={}
    for g in 'DG':
        intake=READ(ROOT/f'intake-{g}.json')
        need(intake['status']=='complete' and intake['pin']==ledger['pin'] and not intake['errors'],g)
        raw.update(intake['completed'])
    need(raw.keys()==ledger['blocks'].keys(),'unmatched intake')
    for tag,b in ledger['blocks'].items():
        rid,k=tag.split('/B')
        pr=project(rid,int(k))
        need(sha(pr/'Metadata'/f'{rid}_source_manifest.json')==raw[tag]['receipt']==b['source_manifest_sha256'],tag)
        report=pr/'Quality checks'/rid/'protocol_verification.json'
        need(sha(report)==b['protocol_report_sha256'] and
             READ(report)['review']==roster[rid]['blocks'][k]['review'],tag)
        for stage,tail in [('grid700','grid700-preprocess'),('metrics','candidate-grid700'),
                           ('movement','movement-candidate-grid700')]:
            need(sha(pr/'Metadata'/f'{rid}_{tail}_complete.json')==b['verified_markers'][stage],tag)
    return roster,ledger


def observed(rid,row,ledger):
    tables=[]
    bins=[]
    for k in (1,2):
        tag=rid+f'/B{k}'
        b=ledger['blocks'][tag]
        win,cell=Path(b['windows_path']),Path(b['bins_path'])
        need(sha(win)==b['windows_sha256'] and sha(cell)==b['bins_sha256'],tag)
        t=pd.read_parquet(win)
        need(t.recording_id.eq(rid).all() and t.block.eq(k).all() and t.arm.eq(row['arm']).all()
             and t.cohort.eq(row['group']).all() and t.mg_l.eq(0).all() and t.schedule.eq('none').all(),tag)
        t=t[t.phase.ne('startup')].copy()
        need(list(t.cs)==(list(range(5,65)) if k==1 else list(range(1,31))),tag)
        if k==2:need(t.paired_us.isna().all() and t.phase.eq('retention').all(),tag)
        t['display']=np.arange(len(t))+60*(k-1)
        t['sheet']=row['sheet']['sheet']
        # Pairing was verified above. Keep the two clock tables numeric even when
        # the entire test phase has no paired US identities.
        tables.append(t.drop(columns=['paired_us','missing']))
        with np.load(cell) as npz:
            v=npz['logs']
            need(v.shape==(len(t),40) and np.array_equal(npz['counts']>0,np.isfinite(v)),tag)
            bins.append(v)
    return pd.concat(tables,ignore_index=True),np.vstack(bins)


def heatmaps(g,arm,logs):
    x=np.stack(logs)
    centered=x-median(x[:,:,5:20],axis=2)[:,:,None]
    n=np.isfinite(centered).sum(axis=0)
    mean=np.divide(np.nansum(centered,axis=0),n,out=np.full((90,40),np.nan),where=n>0)
    loc=median(mean[:,5:20],axis=1)[:,None]
    scale=median(np.abs(mean[:,5:20]-loc),axis=1)[:,None]/0.6744897501960817
    z=np.divide(mean-loc,scale,out=np.full_like(mean,np.nan),where=scale>0)
    return pd.DataFrame(dict(cohort=g,mg_l=0,arm=arm,display=np.repeat(np.arange(90),40),
                      second=np.tile(np.arange(-20,20),90),n=n.ravel(),mean=mean.ravel(),
                      center=np.repeat(loc,40),scale=np.repeat(scale,40),z=z.ravel()))


def summarize(g,arm,t,ledger,rng):
    fish,curves=[],[]
    ids=sorted(t.recording_id.unique())
    need(len(ids)==SIZES[g,arm] and len(t)==90*len(ids),'incomplete stratum')
    draws=rng.integers(len(ids),size=(5000,len(ids)))
    for margin,suffix in [(100,''),(0,'_zero_margin')]:
        outcome='log_median_difference'+suffix
        y=t.pivot(index='recording_id',columns='display',values=outcome).loc[ids,range(90)].to_numpy()
        for rid,row in zip(ids,y):
            for phase,(k,start) in PHASES.items():
                j=start-5 if k==1 else 60+start-1
                w=row[j:j+5]
                n=np.isfinite(w).sum()
                v=median(w) if n>=3 else np.nan
                if margin==100:
                    saved=ledger['blocks'][f'{rid}/B{k}']['phase_summary'][phase]
                    need(n==saved['defined'] and (v==saved['median'] if n>=3 else saved['median'] is None),rid)
                fish.append(dict(cohort=g,fish=rid,mg_l=0,arm=arm,margin=margin,phase=phase,
                                 block=k,first_cs=start,defined=n,value=v))
        has_us=t['baseline_other_us'+suffix].gt(0)|t['response_other_us'+suffix].gt(0)
        overlap=(has_us & t[outcome].notna()).groupby(t.display).sum()
        for j in range(90):
            vals=y[:,j]
            dist=median(vals[draws],axis=1)
            finite=dist[np.isfinite(dist)]
            lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
            curves.append(dict(cohort=g,mg_l=0,arm=arm,margin=margin,display=j,block=1+j//60,
                cs=j+5 if j<60 else j-59,n=np.isfinite(vals).sum(),unrelated_us=overlap.loc[j],
                defined_draws=len(finite),median=median(vals),low=lo,high=hi))
    return pd.DataFrame(fish),pd.DataFrame(curves)


def timing(g,rid,r,ledger):
    b=r['blocks']['2']
    if g=='E':
        path=Path(b['raw']['protocol'])
        h=b['protocol']['protocol_sha256']
    else:
        path=Path(b['paths']['protocol'])
        h=b['protocol_sha']
    need(sha(path)==h,'changed stimulus log')
    raw=pd.read_csv(path,sep=r'\s+')
    cs=raw.loc[raw.Type.eq('Cycle')].reset_index(drop=True)
    us=raw.loc[raw.Type.eq('Reinforcer')].reset_index(drop=True)
    obs=[]
    for j,u in enumerate(us.iloc[:15].itertuples(),1):
        after=int(cs.Beg.lt(u.Beg).sum())
        duration=int(u.End-u.Beg)
        need(duration==ledger['blocks'][rid+'/B2']['pulse_qc'][j-1]['duration_ms'],rid)
        obs.append(dict(cohort=g,fish=rid,arm=r['arm'],us=j,after_cs=after,
                        duration_ms=duration,before_next_cs_ms=int(cs.Beg.iloc[after]-u.End),
                        protocol=str(path),sha256=h))
    need([v['after_cs'] for v in obs]==[0]*4+[4,7,10,12,14,17,19,21,24,26,28],rid)
    return obs


def audit_row(g,rid,r,ledger):
    b1,b2=[ledger['blocks'][f'{rid}/B{k}'] for k in (1,2)]
    def marks(b):
        return ', '.join(map(str,b['review_us']))
    terminal=[v for v in b2['pulse_qc'] if v['terminal']]
    need(len(terminal)==int(g!='G'),rid)
    if g=='E':
        key,=r['catalogue_keys']
        gap=r['last_cs_end_to_first_cs_ms']
    else:
        key=r['key']
        gap=r['gap_ms']
    return dict(cohort=g,fish=rid,arm=r['arm'],key=key,delay_minutes=gap/60000,
                B1_review_US=marks(b1),B2_review_US=marks(b2),
                terminal_check=('no terminal pulse in B2' if not terminal else
                                'review' if terminal[0]['review'] else 'passed pulse screen'),
                eligibility='pending author review')

def pulse_flags(g,rid,r,ledger):
    for k in (1,2):
        b=ledger['blocks'][f'{rid}/B{k}']
        flags=[v for v in b['pulse_qc'] if v['review']]
        need([v['us'] for v in flags]==b['review_us'],rid)
        for v in flags:
            stage='terminal' if v['terminal'] else 'B1 training' if k==1 else 'after B2 test'
            yield dict(cohort=g,fish=rid,arm=r['arm'],block=k,stage=stage,us=v['us'],
                       duration_ms=v['duration_ms'],duration_ok=v['duration_ok'],
                       onset=v['status'],valid_frames_5s=v['valid'],moving_frames_5s=v['moving'])


def paired(fish):
    x=fish.pivot(index=['cohort','arm','fish','margin'],columns='phase',values='value').reset_index()
    # CSV retains the column headers but has no field for the pivot axis name.
    x.columns.name=None
    x['early_minus_pre']=x.retention_early-x.baseline
    x['late_minus_pre']=x.retention_late-x.baseline
    return x


def check_tables(tables):
    t=tables['trials']
    need(t.groupby(KEYS).recording_id.nunique().to_dict()==SIZES,'membership')
    need(len(t)==49*90 and t.recording_id.nunique()==49 and t.mg_l.eq(0).all() and
         not t.duplicated(['recording_id','display']).any(), 'duplicate, incomplete or treated')
    need((t.block.eq(1)&t.cs.between(5,64)|t.block.eq(2)&t.cs.between(1,30)).all(),'clock boundaries')
    for margin,suffix in [(100,''),(0,'_zero_margin')]:
        f=tables['fish'].query('margin==@margin')
        curves=tables['curves'].query('margin==@margin').set_index(KEYS+['display']).sort_index()
        current=t.groupby(KEYS+['display'])['log_median_difference'+suffix]
        np.testing.assert_allclose(curves['median'],current.median(),rtol=0,atol=1e-12,equal_nan=True)
        np.testing.assert_equal(curves.n.to_numpy(),current.count().to_numpy())
        for phase,(k,start) in PHASES.items():
            w=t[t.block.eq(k)&t.cs.between(start,start+4)]
            ids=w.groupby('recording_id')['log_median_difference'+suffix]
            v=f[f.phase==phase].set_index('fish').sort_index()
            need(len(v)==49 and v.index.equals(ids.count().index),'phase identity')
            np.testing.assert_allclose(v.value,ids.median().where(ids.count()>=3),rtol=0,atol=1e-12,equal_nan=True)
    heat=tables['heat']
    z=heat[heat.second.between(-15,-1)].groupby(KEYS+['display']).z
    need(len(heat)==5*90*40 and not heat.duplicated(KEYS+['display','second']).any(),'cells')
    np.testing.assert_allclose(z.median().dropna(),0,atol=1e-12)
    np.testing.assert_allclose(z.apply(lambda x:x.abs().median() if x.notna().any() else np.nan).dropna(),
                               .6744897501960817,atol=1e-12)


def main():
    start=NOW()
    roster,ledger=validate()
    prev,eroster,eledger,h=previous()
    tables={k:[v] for k,v in prev.items()}
    audits=[audit_row('E',i,r,eledger) for i,r in eroster.items()]
    for group in ('D','G'):
        rng=np.random.default_rng(10)
        for arm in ('control','delay'):
            if (group,arm) not in SIZES:continue
            entries=[]
            for rid,row in sorted(roster.items()):
                if (row['group'],row['arm'])!=(group,arm):continue
                entries.append(observed(rid,row,ledger))
                audits.append(audit_row(group,rid,row,ledger))
            per_fish,cubes=zip(*entries)
            t=pd.concat([frame[list(prev['trials'].columns)] for frame in per_fish],ignore_index=True)
            fish,curves=summarize(group,arm,t,ledger,rng)
            tables['trials'].append(t)
            tables['fish'].append(fish)
            tables['curves'].append(curves)
            tables['heat'].append(heatmaps(group,arm,cubes))
    tables={k:pd.concat(parts,ignore_index=True) for k,parts in tables.items()}
    check_tables(tables)
    tables['paired']=paired(tables['fish'])
    tables['review']=pd.DataFrame(audits)
    pulses=[p for rid,row in eroster.items() for p in timing('E',rid,row,eledger)]
    pulses.extend(p for rid,row in roster.items() for p in timing(row['group'],rid,row,ledger))
    tables['pulses']=pd.DataFrame(pulses)
    flags=[p for rid,row in eroster.items() for p in pulse_flags('E',rid,row,eledger)]
    flags.extend(p for rid,row in roster.items() for p in pulse_flags(row['group'],rid,row,ledger))
    tables['flags']=pd.DataFrame(flags)
    need(DISPLAY.resolve()==DISPLAY,'location')
    DISPLAY.mkdir(exist_ok=True)
    need(not (DISPLAY/'manifest.json').exists(),'already published')
    retained=[]
    manifest=dict(chat=CHAT,started=start,producer=sha(Path(__file__)),files={},
                  inputs={str(ROOT/p):sha(ROOT/p) for p in ['analysis.json','manifest.json',
                          'intake-D.json','intake-G.json']},
                  E_figure=REF_SHA,E_tables=h,method='Stratified by experiment and original arm, no pooling. Reuse E 0 mg/L only. D and G each use seed 10 with 5000 whole-fish draws, identical across margins within arm.',
                  command='python -B -m scripts.workflows.delay.untreated_summary')
    for name,t in tables.items():
        path=DISPLAY/(name+'.csv')
        if path.exists():
            need(path.read_bytes()==t.to_csv(index=False).encode('utf-8'),f'unexpected partial table {name}')
            retained.append(path.name)
        else:
            t.to_csv(path,index=False,mode='x')
        if name!='review':
            pd.testing.assert_frame_equal(pd.read_csv(path,float_precision='round_trip'),t,
                                          check_dtype=False,check_exact=True)
        manifest['files'][path.name]=sha(path)
    manifest['retained_identical_tables']=retained
    if retained:
        manifest['prior_attempt']={'producer':'ef407bddede7a4f2cf2d8e866b98f8e477f5ad756942ec4be7af57b459424942',
            'status':'Stopped at paired CSV readback on pivot axis name. Retained files reproduced byte-for-byte.'}
    manifest['completed']=NOW()
    write_json_atomic(DISPLAY/'manifest.json',manifest)
    print(tables['paired'].query('margin==100').groupby(KEYS).count())


if __name__=='__main__':
    main()
