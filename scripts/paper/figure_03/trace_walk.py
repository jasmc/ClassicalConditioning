"""Replay the complete Delay benchmark and transfer Strict late to matched fixed Trace schedules."""
import argparse
from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import trace_walk_inputs as I

P,b,v,g,DATA=I.P,I.b,I.v,I.g,I.DATA
old,w,s=P.old,P.w,P.s
FIELDS=['Overall','Training','Test','Supported','Together','Rapid']
METHOD=P.RULES['Strict late']
RULE="""Exploratory Figure 3 screen · 3 s Trace · 30 December 2026
The universe is the provisional untreated, single-session 3 s assignment, once per acquisition.
Keep full and partial schedules separate. Partial labels give paired trials / total shocks.
79 shocks include 46 Training shocks. A 72-shock recording lacks a matching unpaired group.
No response from technical holds enters any fit. Historical flags are annotations only.
Every primary whole-fish decision is pending. Other schedules and treatments are inventoried separately.

During swimming take the median natural log of positive angular speeds in each window.
Subtract baseline [−15, −0.1) s from response [+0.1, endpoint −0.1) s relative to cue onset.
The endpoint is logged paired shock onset, or 13 s on omissions and unpaired trials.
Use the December 700 Hz movement grid. Require 90% valid tracking per side, movement,
positive speed and a paired whole-bout SE from 5,000 resamples. Reject unrelated shock
overlap and Training cues less than 30 s after the preceding shock onset.
Less than 10% moving is a warning. A missing cue never counts as a reduction.
Fit the Delay random walks separately on CS5–14, 15–64, 65–69 and 70–94.
Keep measured slots only. A single measured cue gets no fitted value.
Later Test is visual context. No search for earlier episodes or tuning on these outcomes.

Drift-Adjusted-Late-15. Use the supported mean of the Pre walk on CS10–14, at least 3.
Propagate covariance and scatter mixture uncertainty once. Require absolute raw slope
≤0.08 log units/cue. If its ±1.645 propagated SE interval overlaps this bound and ≥2
of CS12–14 are measured, reconsider a steeper slope using the lowest of the fitted,
raw and final-three means and at least the raw variance. Cap that fish at Potential.
Late Training requires ≥6/10 on CS55–64 including ≥2/5 at the end. Early Test
requires ≥3/5 on CS65–69 including ≥2/3 at the start. Use fitted means at measured
positions and the larger of raw sample variance or mean squared bout SE divided by n
as each target variance. Require measured reductions below both raw late Pre and
the same-slot median of ≥3 other controls. Training needs ≥3, including ≥2 of its
last five and a net measured decline there. Test needs ≥2 in the first three.

Fit one row per eligible unpaired peer, with intercept, fitted Pre and recording year
(2023 and 2025 replace Delay's 2022 and 2024). Require ≥6 peers, ≥2 per series and
≥3 within 0.15 of raw late Pre. The experiment check replaces year by six source × year
intercepts with the same minimum per series. Evaluate the individual lower Student tail
using residual SD × sqrt(1 + leverage) and n minus design rank degrees of freedom.
Exclude self everywhere. Rebuild all references after excluding the focal recording day.
Require persistence and each component below own anchor and the peer median.
Strong requires tail ≤0.05 and decline ≥1.645 screening SE. Potential requires ≤0.15 and
≥1.04 SE. Peer regression uncertainty is not propagated through the own-drop screen.
The adjusted prediction can extrapolate beyond same-series Pre.

Supported Test keeps the early Test grade when Training also passes. Overall includes
this route and two joint routes. Average late Training with early Test or measured Test 1
with equal weights. Use common peers for both components and double each joint tail.
The rapid route requires Strong Training and Test 1 below both raw references with
a drop ≥1 SE from raw Pre. Overall Strong needs supported Strong Test or a Strong joint
route. Other positives are additional Potential. Below needs both phases Below and
resolved joint checks. Everything else is unclassified. Neither negative tier rules
out learning. Shared controls and multiple screens preclude a prevalence estimate
or calibrated probability. No change to eligibility, scientific selection or manuscript.
"""


def assess(a,fish,ids,hits,phase,omit,levels):
    """Same adjusted predictor as compare_retained.assess, allowing named series."""
    case=a.loc[fish]
    pool=a.loc[ids]
    ref=pool[pool.preok & pool[phase]]
    counts=ref.series.value_counts().reindex(levels,fill_value=0)
    rec=dict(fish=fish,phase=phase,omit=omit,peers=len(ref),members='|'.join(ref.index),
             slot_pool='|'.join(ids),neighbors=int(ref.PreMean.sub(case.PreMean).abs().le(.15).sum()),
             series_counts=json.dumps(counts.to_dict()),grade='Unknown',cap=bool(case.cap),**hits)
    def stop(reason):
        return dict(rec,reason=reason)
    if not case.preok:
        return stop('Sparse late Pre' if case.PreN<3 else 'Late Pre drift')
    if not case[phase]:
        return stop('Too few measured cues')
    if len(ref)<6 or counts.min()<2:
        return stop('Too few reference controls')
    if rec['neighbors']<3:
        return stop('Too few similar Pre responses')
    periods={'Together':['Training','Test'],'Rapid':['Training','First']}.get(phase,[phase])
    if 'Training' in periods and (hits['train_comparable']<3 or hits['end_comparable']<2):
        return stop('Insufficient late control slots')
    if 'Test' in periods and hits['test_comparable']<2:
        return stop('Insufficient early control slots')
    if 'First' in periods and not hits['first_comparable']:
        return stop('Test 1 lacks reference')
    cols=[p+'Walk' if p!='First' else 'FirstMean' for p in periods]
    y=ref[cols].mean(axis=1).values
    focal=float(case[cols].mean())
    variance=case.PreVar+sum(case[k+'Var'] for k in periods)/len(cols)**2
    drop=case.PreWalk-focal
    design=np.column_stack([np.ones(len(ref)),ref.PreWalk,*[ref.series.eq(k) for k in levels[1:]]])
    point=np.array([1.,case.PreWalk,*[case.series==k for k in levels[1:]]])
    prediction,sd,h=old.predict(design,y,point)
    if not np.isfinite(sd) or sd<1e-10:
        return stop('Unresolved control fit')
    df=len(ref)-len(point)
    tail=min(1.,len(cols)*student.cdf((focal-prediction)/sd,df))
    repeated=True
    if 'Training' in periods:
        repeated &= hits['train_hits']>=3 and hits['end_hits']>=2 and case.lastMean<case.PreMean
    if 'Test' in periods:
        repeated &= hits['test_hits']>=2
    if 'First' in periods:
        repeated &= hits['first_hit'] and case.PreMean-case.FirstMean>=np.sqrt(case.PreVar+case.FirstVar)
    below=all(case[k]<case.PreWalk and case[k]<ref[k].median() for k in cols)
    same=ref[ref.series.eq(case.series)].PreWalk
    rec.update(grade='Below',level=focal,pre=case.PreWalk,drop=drop,z=drop/np.sqrt(variance),
               repeated=bool(repeated),below_both=bool(below),tail=tail,control_median=float(np.median(y)),
               prediction=prediction,prediction_sd=sd,df=df,leverage=h,same_min=same.min(),same_max=same.max(),
               outside=not same.min()<=case.PreWalk<=same.max())
    rec['grade']=s.phase_call(rec,'Adjusted',15,case.cap)
    return stop('Insufficient measured persistence' if not repeated else 'Not below both comparisons' if not below
                else 'Control tail or own drop below criterion' if rec['grade']=='Below' else 'Supported')


def score(a,t,adjust):
    f,diag=s.drift(a,t)
    f['cap']=diag.reconsider
    if adjust=='Experiment':
        f['series']=f.batch
    levels=sorted(f.series.unique().tolist())
    assert len(levels)==(6 if adjust=='Experiment' else 2)
    assert f.index.is_unique and f['Fish key'].is_unique
    slots=t.pivot(index='fish',columns='trial',values='use')
    assert set(slots.index)==set(f.index)
    ev,dec=[],[]
    for k,target in f.iterrows():
        for omit in (False,True):
            ids=f.index[f.condition.eq('Control') & (f.index!=k) & (~f.day.eq(target.day) if omit else True)]
            assert k not in ids and (not omit or target.day not in f.loc[ids,'day'].values)
            assert f.loc[ids,'condition'].eq('Control').all()
            hits=old.support(f,slots,k,ids)
            rows={p:assess(f,k,ids,hits,p,omit,levels) for p in w.PHASES}
            late=rows['Training']['grade']
            if late!='Strong':
                rows['Rapid'].update(grade='Unknown' if late=='Unknown' else 'Below',reason='Requires Strong late Training')
            ev.extend(rows.values())
            call=w.combine({p:r['grade'] for p,r in rows.items()},'Unknown','Late',target.return_pre)
            dec.append(dict(fish=k,omit=omit,**{j:call[j] for j in FIELDS+['corroborated','both_assessed','route']},
                            train_reason=rows['Training']['reason'],test_reason=rows['Test']['reason']))
    return pd.DataFrame(dec).assign(adjust=adjust),pd.DataFrame(ev).assign(adjust=adjust),diag


def replay():
    read=lambda n:pd.read_csv(P.DATA/(n+'.csv'),float_precision='round_trip')
    prev=read('trials')
    t=P.reconstruct(prev)
    np.testing.assert_allclose(t[['lower','walk','upper']],prev[['lower','walk','upper']],rtol=0,atol=2e-10,equal_nan=True)
    rows=prev.drop_duplicates('fish').set_index('fish')[['Fish key','condition','series','day','label']]
    d,e,_=score(P.summarize(t,rows),t,'Year')
    key=['fish','omit']
    saved=read('decisions').query("screen=='Strict late' and cohort=='Comparable'")
    fields=FIELDS+['route','both_assessed','corroborated']
    pd.testing.assert_frame_equal(saved.set_index(key)[fields].sort_index(),d.set_index(key)[fields].sort_index())
    ev=read('evidence').query("cohort=='Comparable' and pre_rule=='Drift'").rename(columns={'day_out':'omit'})
    key=key+['phase']
    cols=['peers','neighbors','tail','z','prediction','level','train_hits','test_hits','end_hits']
    pd.testing.assert_frame_equal(ev.set_index(key)[cols].sort_index(),e.set_index(key)[cols].sort_index(),
                                  rtol=1e-8,atol=1e-10)
    assert len(d)==158 and len(e)==632
    # Compare every seed-consuming step of one full recording to Delay's saved precision.
    k=t.fish.iloc[0]
    with np.load(v.o/'samples'/(k+'.npz')) as file:
        rng=np.random.default_rng([I.boot.SEED,int(k.replace('_',''))])
        logs,bouts=file['logs'],file['bout']
        out=[I.precision(rng,[logs[i:j],logs[u:z]],[bouts[i:j],bouts[u:z]]) for _,__,i,j,u,z in file['off']]
    check=pd.read_parquet(v.q/'trial-precision.parquet').query("fish==@k").sort_values('trial')
    np.testing.assert_allclose(out,check[['valid','se','low','high']],rtol=0,atol=1e-12,equal_nan=True)
    print('Delay matched, 90 bootstrap checks, 7110 trials, 632 scores and 158 decisions',flush=True)
    return d


def totals(d):
    rows=[]
    for (mode,omit),frame in d.groupby(['adjust','omit']):
        for scope,group in [('Assigned','arm'),('Screen','arm'),('Schedule','stratum'),('Both paired arms','condition')]:
            section=frame[frame.scope.eq('Screen')] if scope=='Screen' else frame
            for arm,x in section.groupby(group):
                assert x.fish.is_unique
                for field in FIELDS:
                    r=dict(adjust=mode,omit=omit,scope=scope,arm=arm,stage=field,total=len(x))
                    for tier in old.TIERS:
                        ids=x.loc[x[field].eq(tier),'fish']
                        name='Unclassified' if tier=='Unknown' else tier
                        r[name]=len(ids)
                        r[name+'_IDs']='|'.join(ids)
                    rows.append(r)
    return pd.DataFrame(rows)


def cue_support(log,inv,obs):
    """Require the saved 13 s clock and cue identity, including non-ledger acquisitions."""
    qc=pd.read_csv(b.bind(log,b.QC/'acquisitions.csv',b.SNAP),dtype=str).set_index('recording_id')
    for fish,slots in obs.groupby('fish'):
        r=qc.loc[fish]
        path=b.bind(log,b.pc(Path(r.cs_results)),json.loads(r.current_rule_evidence)[r.cs_results])
        x=pd.read_parquet(path)
        x=x[x.response_end_ms.eq(13000)]
        if 'assay' in x:
            assert x.assay.eq('3 s trace').all()
            assert x.group.eq('Control' if inv.at[fish,'arm']=='Control' else '3 s trace').all()
            assert x.tracking_support_version.eq(P.raw.DETECTOR_SETTINGS['id']).all()
            assert x.capture_epoch_ms.eq(slots.capture_epoch_ms.iloc[0]).all()
            ordinal='acquisition_cs'
        else:
            assert r.schedule=='partial-3s'
            ordinal='source_ordinal'
            assert x.sort_values(ordinal).onset_ms.tolist()[4:]==slots.cue_ms.tolist()
        assert x.recording_id.eq(fish).all() and sorted(x[ordinal])==list(range(1,95))
        assert x.loc[x[ordinal]>=5,'onset_status'].eq('supported').all(),fish
    assert obs.groupby('fish').size().eq(90).all()


def run(pin,write):
    assert __debug__ and Path.cwd()==v.root and (not write or not (DATA/'manifest.json').exists())
    meta=b.saved.base()
    log={}
    m=v.get(b.bind(log,DATA/'measurements.json',pin))
    assert m['revision']==I.RUN and m['status']=='complete' and m['verified_against_ledger']==17280
    assert m['head']==meta['head'] and m['elapsed_end']>m['started_utc']
    for name,h in m['files'].items():
        b.bind({},DATA/name,h)
    for path,h in m['source_sha256'].items():
        b.bind({},Path(path),h)
    I.sources(log)
    assert max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
    test=v.root/'tests/test_trace_walk.py'
    modules=[I,P,b,P.raw,old,g,v,s,w,b.saved,b.audit,b.saved.r,b.saved.r.walk,w.mix,I.boot,I.common]
    src=[Path(t.__file__) for t in modules]+[Path(__file__),v.root/'uv.lock',test]
    meta.update(source_sha256={str(k):v.sha(k) for k in src},input_sha256=log,revision=I.RUN,method=METHOD,
                status='exploratory',catalog=g.CATALOG.name)
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_'+name for name in
        ('figure3_population','compare_retained','walk_evidence','walk_selection','walk_population','trace_walk')])
    result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and not result.skipped
    bench=replay()
    inv=pd.read_csv(DATA/'inventory.csv',keep_default_na=False).set_index('fish',verify_integrity=True)
    all_obs=pd.read_parquet(DATA/'observations.parquet')
    cue_support(log,inv,all_obs)
    rows=inv[inv.scope.eq('Screen')][['Fish key','condition','series','batch','day','label']]
    assert rows.index.is_unique and rows['Fish key'].is_unique and len(rows)==189
    assert set(all_obs.fish)==set(inv.index[inv.scope!='Technical hold'])
    x=all_obs[all_obs.fish.isin(rows.index)].copy()
    assert x.groupby('fish').size().eq(90).all()
    t=P.reconstruct(x)
    a=P.summarize(t,rows)
    decisions,evidence=[],[]
    for mode in ('Year','Experiment'):
        d,e,diag=score(a,t,mode)
        for omit in (False,True):
            table=inv[['label','condition','arm','stratum','scope','reason','shared','day','batch','Fish key']].join(
                    d[d.omit.eq(omit)].set_index('fish'),validate='one_to_one')
            outside=table.scope.ne('Screen')
            assert table.Overall.isna().equals(outside)
            table.loc[outside,FIELDS]='Unknown'
            table.loc[outside,'route']=table.loc[outside,'reason']
            table['adjust'],table['omit']=mode,omit
            decisions.append(table.reset_index())
        evidence.append(e)
    decisions=pd.concat(decisions,ignore_index=True)
    summary=totals(decisions)
    print(summary.query("scope=='Assigned' and stage=='Overall'").iloc[:,:12].to_string(index=False),flush=True)
    tables=dict(benchmark=bench,decisions=decisions,evidence=pd.concat(evidence,ignore_index=True),summary=summary,
                trials=t,features=a.reset_index(),drift=diag.reset_index(),
                coverage=all_obs.join(inv[['stratum']],on='fish').groupby(['stratum','phase','reason']).size().rename('n').reset_index())
    if write:
        for path,h in meta['source_sha256'].items():
            b.bind({},Path(path),h)
        assert v.git('rev-parse','HEAD')==meta['head'] and max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
        files={k+'.csv':w.csv(y) for k,y in tables.items()}
        files.update({'rule.txt':RULE.encode(),'producer.py':Path(__file__).read_bytes(),'tests.py':test.read_bytes()})
        for mod in (P,b,w,s,g):
            files[Path(mod.__file__).name]=Path(mod.__file__).read_bytes()
        members={**m['files'],'measurements.json':pin}
        for name,body in files.items():
            members[name]=I.write_new(DATA/name,body)
        meta.update(files=members,status='complete',elapsed_end=b.saved.r.START(),checks=dict(tests=result.testsRun,
            delay_calls=len(bench),delay_scores=632,bootstrap_slots=90,delay_slots=7110,
            assigned=len(inv),screen=len(a),observed=int(t.use.count()),fitted=int(t.walk.count()),
            controls=int(a.condition.eq('Control').sum()),ledger_slots=m['verified_against_ledger'],clock_slots=len(all_obs)))
        print(I.write_new(DATA/'manifest.json',json.dumps(meta,indent=2).encode()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements')
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.measurements:
            run(args.measurements,args.publish)
        else:
            assert not args.publish
            I.sources({})
            replay()
