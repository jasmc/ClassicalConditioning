"""Strict late on 10 s Trace with shared controls remeasured at 20 s."""
import argparse
from pathlib import Path
import json
import unittest
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import trace10_walk_inputs as A, trace_walk as T

P,b,v,g,DATA,I,w=T.P,T.b,T.v,T.g,A.DATA,T.I,T.w
FIELDS=T.FIELDS
RULE="""Exploratory Figure 3 screen · 10 s Trace · 30 December 2026
One row per assigned untreated acquisition. The shared unpaired controls contribute once
using their 20 s windows. The shortened recordings lack complete Training and Test.
Two additional unresolved control recordings are listed outside the assignment.
The catalogue counts 54 completed shocks in each shortened recording. The two
16 July logs also contain an incomplete event. Whole-fish decisions remain pending.
Historical lists are annotations. Technical holds contribute no response to the fits.
The fixed 10 s gap begins at the end of the 10 s cue. The endpoint is the logged paired
shock onset or 20 s from cue onset for a catch, Pre, Test or unpaired observation.
There is only one experiment, so an experiment by year check would be identical.
""" + T.RULE[T.RULE.index('During swimming'):].replace(
    'The endpoint is logged paired shock onset, or 13 s on omissions and unpaired trials.\n','').replace(
    'The experiment check replaces year by six source × year\nintercepts with the same minimum per series. ','')


def cue_support(log,inv,obs):
    """Require the saved 20 s clock and cue identity, including non-ledger acquisitions."""
    qc=pd.read_csv(b.bind(log,b.QC/'acquisitions.csv',b.SNAP),dtype=str).set_index('recording_id')
    for fish,slots in obs.groupby('fish'):
        r=qc.loc[fish]
        path=b.bind(log,b.pc(Path(r.cs_results)),json.loads(r.current_rule_evidence)[r.cs_results])
        x=pd.read_parquet(path)
        x=x[x.response_end_ms.eq(20000)]
        assert x.assay.eq('10 s trace').all()
        assert x.group.eq('Control' if inv.at[fish,'arm']=='Control' else '10 s trace').all()
        assert x.tracking_support_version.eq(P.raw.DETECTOR_SETTINGS['id']).all()
        assert x.capture_epoch_ms.eq(slots.capture_epoch_ms.iloc[0]).all()
        ordinal='acquisition_cs'
        assert x.recording_id.eq(fish).all() and sorted(x[ordinal])==list(range(1,95))
        assert x.loc[x[ordinal]>=5,'onset_status'].eq('supported').all(),fish
    assert obs.groupby('fish').size().eq(90).all()


def run(pin,write):
    assert __debug__ and Path.cwd()==v.root and (not write or not (DATA/'manifest.json').exists())
    meta=b.saved.base()
    log={}
    m=v.get(b.bind(log,DATA/'measurements.json',pin))
    assert m['revision']==A.RUN and m['status']=='complete' and m['verified_against_ledger']==4230
    assert m['head']==meta['head'] and m['elapsed_end']>m['started_utc']
    for name,h in m['files'].items():
        b.bind({},DATA/name,h)
    for path,h in m['source_sha256'].items():
        if path==g.__file__:
            import hashlib
            measured='fish-experiment-memberships-20261230-v04'
            digest=m['input_sha256'][str(g.DB/measured/'manifest.json')]
            snapshot=Path(path).read_bytes().replace(g.CATALOG.name.encode(),measured.encode()).replace(
                     g.CATALOG_SHA.encode(),digest.encode())
            assert hashlib.sha256(snapshot).hexdigest()==h
        else:
            b.bind({},Path(path),h)
    inherited=g._catalog(v.get(b.bind(log,g.RUN/'manifest.json',g.MANIFEST_SHA))['input_sha256'])
    b.bind(log,g.CATALOG/'manifest.json',g.CATALOG_SHA)
    for name in inherited:
        b.bind(log,g.CATALOG/name,m['input_sha256'][str(g.DB/measured/name)])
    A.sources(log)
    prior=v.get(I.DATA/'manifest.json')
    b.bind(log,Path(T.__file__),prior['files']['producer.py'])
    assert '13 s' not in RULE and 'six source' not in RULE
    assert max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
    test=v.root/'tests/test_trace10_walk.py'
    modules=[A,T,I,P,b,P.raw,T.old,g,v,T.s,w,b.saved,b.audit,b.saved.r,b.saved.r.walk,w.mix,I.boot,I.common]
    src=[Path(t.__file__) for t in modules]+[Path(__file__),v.root/'uv.lock',test]
    meta.update(source_sha256={str(k):v.sha(k) for k in src},input_sha256=log,revision=A.RUN,method=T.METHOD,
                status='exploratory',catalog=g.CATALOG.name)
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_'+name for name in
        ('figure3_population','compare_retained','walk_evidence','walk_selection','walk_population','trace_walk','trace10_walk')])
    result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and not result.skipped
    bench=T.replay()
    inv=pd.read_csv(DATA/'inventory.csv',keep_default_na=False).set_index('fish',verify_integrity=True)
    all_obs=pd.read_parquet(DATA/'observations.parquet')
    cue_support(log,inv,all_obs)
    rows=inv[inv.scope.eq('Screen')][['Fish key','condition','series','batch','day','label']]
    assert rows.index.is_unique and rows['Fish key'].is_unique and len(rows)==50
    assert set(all_obs.fish)==set(inv.index[inv.scope!='Technical hold'])
    x=all_obs[all_obs.fish.isin(rows.index)].copy()
    assert x.groupby('fish').size().eq(90).all()
    t=P.reconstruct(x)
    a=P.summarize(t,rows)
    decisions,evidence=[],[]
    for mode in ('Year',):
        d,e,diag=T.score(a,t,mode)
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
    summary=T.totals(decisions).query("scope!='Both paired arms'")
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
        for mod in (T,I,P,b,w,T.s,g):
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
            T.replay()
