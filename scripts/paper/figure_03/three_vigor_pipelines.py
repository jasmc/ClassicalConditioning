"""Reconcile post-processing history and compare three exploratory Figure 3 screens."""
import json
import os
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import delay_vigor_pipelines as s, delay_walk_screen as w

p, r = s.p, s.r
pooled = r.pooled
RUN = 'delay-vigor-three-pipelines-20261229-v01'
DATA, VIEW = p.db / RUN, p.study.parent / RUN
TEST = p.root / 'tests/test_three_vigor_pipelines.py'
CAT = p.db / 'fish-experiment-memberships-20261229-v01'
L22 = Path('F:/Results (paper)/2022 11_Basic delay and (increasing) trace CC paradigm/Processed data/Discarded_fish_IDs.txt')
L25 = Path('F:/Results (paper)/2025_delay/Processed data/figures/Fish to discard.txt')
BIND = {
    CAT/'manifest.json': 'f46a86852728a65d69d0dda1593056f417ee9fd9cf03898ae5b3d9f2fa2f2243',
    s.DATA/'manifest.json': '77e5fa3341642116c20bc1d1819d78eacf044eae6986ef23de1af95f0244af51',
    w.DATA/'manifest.json': '3d11d861d09f3ff82152c8692ca9203590691867a915190f19c1f7855faea5b7',
    L22: '66178cfb325dd536f7150af974c4617035ada6bb9670c91bf72d29c6ffc188bb',
    L25: '50b0de47ba2d3e4e022e880db9a360a3e2ec615898c074f630a29d7fd6806c3f',
}
TARGETS = ['P08','P09','P19','P20']
TIERS = ['Strong','Additional','Below rule','Unclassified']
RULE = """Exploratory only. No primary cohort, no selection decisions. Reproduce earlier
comparisons on their entire provisional roster, then separately set aside the 2022
ID list, the 2025 block/viability list and the union of those lists BEFORE rebuilding
all reference populations, matches, series offsets and pooled models. List membership
is historical evidence only. Keep all per-fish fits invariant. Preserve original IDs.
A and C reproduce the fixed comparison (see fixed-rule.txt). A uses five-slot block
medians, C uses the individual walk. Both share empirical low level and decline ranks,
observed repetitions and a pooled statistical Test check. Also report raw block and
walk flags before the pooled check. B uses the separate walk decision (walk-rule.txt).
Strong Test plus any qualifying late support defines a comparable review list. In B
also show both upper tiers separately. A and C only grade Test, late support is binary.
No alternative rescues a failed Test. Denominators include unclassified cases.
Window audit is descriptive only. Raw mean log response at measured slots, at least
60% coverage except one observed Test 1. Compare with own raw late Pre and the median
of same-series standard controls with coverage, leaving each control out. Require >=3
controls to report the median. No Pre matching or significance in that audit. Keep
separate from the classifier references. All dates in the run name are local.
"""


def verify_file(files, path, digest):
    assert path.is_file() and p.sha(path) == digest, path
    files[str(path)] = digest
    return path


def verify_parents(files):
    for path, digest in BIND.items():
        verify_file(files,path,digest)
    for folder, mod in [(s.DATA,s), (w.DATA,w)]:
        meta = p.get(folder/'manifest.json')
        assert meta['status']=='complete' and meta['completed_utc'] and meta['revision']==folder.name
        for key,digest in meta['files'].items():
            verify_file(files,folder/key,digest)
        assert p.sha(mod.__file__)==p.sha(folder/'producer.py')
    for key in ('processing.tsv','fish-catalogue.tsv'):
        verify_file(files,CAT/key,p.get(CAT/'manifest.json')['outputs'][key])


def run_record(row, fish, files):
    receipt = verify_file(files,p.db/row['Receipt under reanalysis'],row['Receipt SHA-256'])
    if row['Execution record']:
        rec = verify_file(files,p.db/row['Execution record'],row['Record SHA-256'])
    else:
        info = p.get(receipt)
        if 'evidence_rows' in info:
            link, = [v for v in info['evidence_rows'] if v['recording_id']==fish]
            receipt = verify_file(files,p.db/'terminal-qc-20261205-v1'/'cases'/fish/'qc-receipt.json',
                                  link['case_receipt_sha256'])
            info = p.get(receipt)
        name, = [k for k in info['files'] if k.endswith('_pipeline_run.json')]
        rec = verify_file(files,receipt.parent/name,info['files'][name])
    evidence = p.get(rec)
    if fish=='20221118_01':
        assert evidence['recording_id']==fish and evidence['status']=='verified' and not evidence['primary_outputs']
        return str(rec),'nonstandard receipt only'
    assert fish in evidence['active_recording_ids'] and evidence['status']=='complete', (fish,evidence['status'])
    assert not evidence['stage_errors']
    return str(rec), evidence['assessment_status']['mode']


def historical(ids, old, more):
    lines = more.splitlines()
    result = pd.DataFrame(index=ids)
    result['list22'] = ids.isin(re.findall(r'\b\d{8}_\d+\b',old))
    result['reason25'] = [' | '.join(v[len(i):].strip() for v in lines if v.split()[:1]==[i]) for i in ids]
    result['list25'] = result.reason25.ne('')
    result['line25'] = ['|'.join(str(j) for j,v in enumerate(lines,1) if v.split()[:1]==[i]) for i in ids]
    result['either'] = result.list22 | result.list25
    return result


def pulse_info(row, files):
    evidence = json.loads(row.current_rule_evidence)
    path = p.db.parent/Path(row.pulse_table).relative_to('F:/Digested Data')
    verify_file(files,path,evidence[row.pulse_table])
    if path.suffix=='.json':
        src = p.get(path)
        v = pd.DataFrame(src['train']+[src['terminal']]).rename(columns={'ordinal':'us'})
    else:
        v = pd.read_csv(path).rename(columns={'us_ordinal':'us','logged_duration_ms':'duration_ms',
            'alignment_status':'onset_status','detector_valid_nodes_0_to_5s':'valid_nodes',
            'moving_nodes_0_to_5s':'moving_nodes'})
        assert v.recording_id.eq(row.name).all()
    assert v.us.tolist()==list(range(19,65))+[79]
    assert v.onset_status.eq('supported').all() and v.valid_nodes.eq(3500).all() and v.moving_nodes.gt(0).all()
    assert v.duration_ms.iloc[-1]>475
    return str(path),v.duration_ms.iloc[-1],v.moving_nodes.min()


def audit(inv,files):
    codes = pd.read_csv(s.DATA/'roster.csv').set_index('fish',verify_integrity=True).loc[inv.index]
    assert codes.code.is_unique and codes.code.str[0].eq(inv.condition.map({'Control':'U','Delay':'P'})).all()
    def read(stem):
        frame = pd.read_csv(CAT/(stem+'.tsv'),sep='\t',dtype=str,keep_default_na=False).set_index('Fish ID')
        out = frame.loc[inv.index]
        assert out.index.equals(inv.index) and out['Fish key'].is_unique
        return out
    cat, q = read('fish-catalogue'), read('processing')
    assert cat['Fish key'].equals(q['Fish key']) and q['Source experiment'].eq(inv.source_experiment).all()
    for key in ('protocol','camera','tracking','receipt'):
        assert q[key.title()+' SHA-256'].eq(inv[key+'_sha256']).all()
    assert q['QC status'].eq(inv.status).all() and inv.current_rule_eligible.all()
    assert q['Whole fish review'].eq('pending author adjudication').all()
    assert inv.whole_fish_decision.eq(q['Whole fish review']).all()
    assert q['Training check'].eq(inv.training_check).all() and q['Terminal check'].eq(inv.terminal_check).all()
    hist = historical(inv.index,L22.read_text(),L25.read_text())
    assert hist.list22.equals(cat.Discarded.eq('Yes'))
    info = pd.concat([codes, inv[['condition','series','schedule','current_rule_eligible','current_rule_advisories']],
           hist, cat[['Discarded','Discard reason / scope']], q[['Fish key','QC status','Training check',
           'Terminal check','Whole fish review','MK-801 decision only','Receipt under reanalysis']]],axis=1)
    info[['execution','mode']] = [run_record(row,i,files) for i,row in q.iterrows()]
    info[['pulse_table','terminal_ms','min_moving_nodes']] = [pulse_info(row,files) for _,row in inv.iterrows()]
    return info.sort_index().rename_axis('fish')


def scenarios(a):
    return {'Original':a.index, 'Without 2022 flags':a.index[~a.list22],
            'Without 2025 flags':a.index[~a.list25], 'Without either':a.index[~a.either]}


def subset_models(models, positions):
    return {(j,t):models[i,t] for j,i in enumerate(positions) for t in w.PERIODS if (i,t) in models}


def refit(ai,ao,ids):
    previous = pooled.SCENARIOS
    try:
        pooled.SCENARIOS = {'Pooled':{}}
        gates,_,fits,_ = pooled.analyze(ai.loc[ids],ao[ao.fish.isin(ids)].copy())
    finally:
        pooled.SCENARIOS = previous
    fits = fits.set_index('fit')
    for d in gates.itertuples():
        members = set(fits.loc[d.fit,'contributors'].split('|'))
        assert members <= set(ids) and d.fish not in members and ai.loc[list(members),'condition'].eq('Control').all()
        assert json.loads(fits.loc[d.fit,'attempts'])[-1][1] < .002
    return gates.set_index('fish').loc[ids],fits.reset_index()


def label(t, late):
    candidates = t.isin(TIERS[:2])
    return pd.DataFrame(dict(test=t,late=late,assessable=t.ne(TIERS[3]) & late.ne('Unclassified'),
         priority=t.eq('Strong') & late.eq('Support'),extra=t.eq('Additional') & late.eq('Support'),
         test_only=candidates & ~late.eq('Support'),late_only=~candidates & late.eq('Support')))


def screen(inv,y,se,curves,models,gate):
    for_trial = [s.period(inv,y,se,curves,j,False) for j in (False,True)]
    walk = curves[:,s.METHODS.index('Walk')]
    e,l = [w.endpoint(inv,y,se,walk,models,j) for j in ('Test','Training')]
    out = []
    for tag, method in [('A','Blocks'),('B','Walk'),('C','Walk')]:
        x,z = [d.xs(method,level='method') for d in for_trial]
        if tag=='B':
            t = e.category.map(dict(zip(w.TIER,TIERS)))
            late = l.category.map(dict(zip(w.TIER,['Support','Support','Below rule','Unclassified'])))
            detail = pd.concat([e.add_prefix('test_'),l.add_prefix('late_')],axis=1)
        else:
            t = s.combine(gate.category,x,z).result
            late = pd.Series(np.select([~z.eligible,z.flag],['Unclassified','Support'],default='Below rule'),index=t.index)
            detail = pd.concat([x.add_prefix('test_'),z.add_prefix('late_'),
                    gate[['category','reason','drop_z','tail','repeats']].add_prefix('direct_')],axis=1)
        assert t.notna().all() and late.notna().all()
        res = label(t,late)
        res['pipeline'] = tag
        res['late_grade'] = l.category if tag=='B' else late
        res['test_detail'] = detail.test_reason
        res['late_detail'] = detail.late_reason
        res['test_peers'],res['late_peers'] = detail.test_peers,detail.late_peers
        res['flag_before_direct'] = t.isin(TIERS[:2]) if tag=='B' else x.flag
        out.append(res.reset_index())
    return pd.concat(out,ignore_index=True),pd.concat([x.reset_index().assign(phase=k) for x,k in
          zip(for_trial,('Test','Training'))]).query("method in ['Blocks','Walk']"),pd.concat([e,l]).reset_index()


def replay(decisions,gate,original):
    g = original.query("scenario=='Pooled'").set_index('fish').loc[gate.index]
    assert g.category.equals(gate.category)
    for field in ('pre','test','drop_z','tail'):
        np.testing.assert_allclose(g[field],gate[field],rtol=2e-6,atol=2e-8,equal_nan=True)
    prior = pd.read_csv(s.DATA/'decisions.csv').query("scenario=='Primary'").set_index(['method','fish'])
    b = pd.read_csv(w.DATA/'decisions.csv').query("reference=='Main'").set_index('fish')
    for a in decisions.itertuples():
        if a.pipeline=='B':
            assert b.at[a.fish,'test']==w.TIER[TIERS.index(a.test)]
            assert b.at[a.fish,'training']==a.late_grade
        else:
            prev = prior.loc['Walk' if a.pipeline=='C' else 'Blocks',a.fish]
            assert prev.result==a.test and prev.priority==a.priority and prev.additional_supported==a.extra


def windows(inv, y):
    records = []
    eligible = inv.condition.eq('Control').to_numpy() & inv.schedule.eq(pooled.STD).to_numpy()
    P = s.average(y[:,5:10],3)
    for name,l,h in [('Full Pre',0,10),('Late Pre',5,10),('Last 10',50,60),('Last 5',55,60),
                     ('Test 1',60,61),('Tests 1-3',60,63),('Tests 1-5',60,65),('Tests 1-10',60,70)]:
        end = y[:,l:h]
        count = np.isfinite(end).sum(1)
        level = s.average(end,int(np.ceil(.60*(h-l))))
        for i, fish in enumerate(inv.index):
            keep = eligible & (np.arange(len(inv))!=i) & inv.series.eq(inv.series.iloc[i]).to_numpy() & np.isfinite(level)
            ref = np.median(level[keep]) if keep.sum()>=3 else np.nan
            ok = np.isfinite(level[i]) and np.isfinite(ref) and np.isfinite(P[i])
            records.append(dict(fish=fish,period=name,measured=count[i],slots=h-l,level=level[i],late_pre=P[i],
               n_controls=keep.sum(),control=ref,below_both=bool(level[i]<min(ref,P[i])) if ok else None))
    return pd.DataFrame(records)


def plot_data(info,tab):
    rows = []
    for fish, a in info[info.code.isin(TARGETS)].sort_values('code').iterrows():
        ref = info.index[info.condition.eq('Control') & info.series.eq(a.series) & ~info.either]
        assert fish not in ref and len(ref)>=3
        z = tab.loc[fish].copy()
        z['code'] = a.code
        z['historical'] = a.either
        z['control_pool'] = '|'.join(ref)
        vals = tab.loc[ref].Walk.unstack().T
        z['control_n'] = vals.count(axis=1)
        for key,q in [('q25',.25),('median',.5),('q75',.75)]:
            z[key] = vals.quantile(q,axis=1).where(z.control_n>=3)
        band = np.vstack([r.walk.smooth(z.Observed.to_numpy()[l:h],z.error.to_numpy()[l:h])
                              for l,h in r.PHASES.values()])
        z[['walk_low','walk_mid','walk_high']] = band
        np.testing.assert_allclose(z.walk_mid.where(z.included),z.Walk,equal_nan=True,atol=2e-8)
        z['short_swim'] = z[['baseline_fraction','response_fraction']].min(axis=1)<.10
        rows.append(z.reset_index().assign(fish=fish))
    return pd.concat(rows,ignore_index=True)


def summarize(res):
    rows = []
    for (key,group),d in res.groupby(['scenario','condition'],sort=False):
        shared = d.groupby('fish').assessable.all()
        for tag,z in d.groupby('pipeline'):
            assert len(z)==z.fish.nunique()==len(shared)
            rows.append(dict(scenario=key,condition=group,pipeline=tag,total=len(z),
                strong=z.test.eq(TIERS[0]).sum(),additional=z.test.eq(TIERS[1]).sum(),
                below=z.test.eq(TIERS[2]).sum(),unknown=z.test.eq(TIERS[3]).sum(),
                test_assessable=z.test.ne(TIERS[3]).sum(),both_assessable=z.assessable.sum(),
                priority=z.priority.sum(),extra=z.extra.sum(),train_only=z.late_only.sum(),
                unconfirmed_test=z.test_only.sum(),before_direct=z.flag_before_direct.sum(),
                priority_cases='|'.join(sorted(z.code[z.priority])),extra_cases='|'.join(sorted(z.code[z.extra])),
                common=shared.sum(),common_priority=(z.priority & z.fish.map(shared)).sum(),
                B_both_strong=(z.priority & z.late_grade.eq(w.TIER[0])).sum() if tag=='B' else None))
    return pd.DataFrame(rows)


def compute():
    assert Path.cwd()==p.root and __debug__
    start, head = r.START(),p.git('rev-parse','HEAD')
    files = {}
    verify_parents(files)
    inv, tr, dec, _, inputs = s.verified()
    files.update(inputs)
    info = audit(inv,files)
    wf, sources = w.verify()
    files.update(wf)
    sources.update({str(f):p.sha(f) for f in [Path(__file__),TEST,Path(w.__file__),Path(pooled.__file__),Path(p.__file__)]})
    wi,_,y,se,walk,models,_ = w.rebuild()
    ai,ao,paths,_ = pooled.verified_data()
    files.update({str(k):p.sha(k) for k in paths})
    assert wi.index.equals(info.index) and ai.index.equals(info.index)
    tab = tr.loc['Main'].sort_index()
    allcurves = tab[s.METHODS].to_numpy().reshape(len(info),90,len(s.METHODS)).transpose(0,2,1)
    np.testing.assert_allclose(allcurves[:,s.METHODS.index('Observed')],y,equal_nan=True)
    np.testing.assert_allclose(allcurves[:,s.METHODS.index('Walk')],walk,equal_nan=True,atol=2e-9)
    payload = {'audit':info.reset_index(),'cases':plot_data(info,tab)}
    tables = {k:[] for k in ['decisions','direct','fits','fixed','walk','windows']}
    for label_,ids in scenarios(info).items():
        sub = wi.loc[ids]
        pos = wi.index.get_indexer(ids)
        gate, fits = refit(ai,ao,ids)
        decisions, fixed, walked = screen(sub,y[pos],se[pos],allcurves[pos],subset_models(models,pos),gate)
        if label_=='Original':
            replay(decisions,gate,dec)
        for ref, col in [(fixed,'peers_list'),(walked,'members')]:
            for fish,members in zip(ref.fish,ref[col]):
                others = set(members.split('|'))-{''}
                assert fish not in others and others <= set(sub.index[sub.condition.eq('Control')])
        for key,frame in zip(tables,[decisions,gate.reset_index(),fits,fixed,walked,windows(sub,y[pos])]):
            if 'fish' in frame:
                frame = frame.join(info[['condition','code','series','either']].drop(columns=frame.columns,errors='ignore'),on='fish')
            tables[key].append(frame.assign(scenario=label_))
    payload.update({k:pd.concat(a,ignore_index=True) for k,a in tables.items()})
    payload['summary'] = summarize(payload['decisions'])
    assert all(p.sha(k)==v for k,v in {**sources,**files}.items()) and p.git('rev-parse','HEAD')==head
    meta = dict(revision=RUN,started_utc=start,head=head,command=sys.orig_argv,chat=os.environ.get('CODEX_THREAD_ID'),
                source_sha256=sources,input_sha256=files,versions=p.get(r.DATA/'manifest.json')['versions'],
                checks='Authenticated data, IDs, 75 pulse tables, receipts, matched sources and run records. '
                'Rebuilt the walk and direct fits. Reproduced original classifications. Verified contributors and convergence.',
                scope=RULE)
    return payload,meta


def main():
    assert DATA.parent.resolve(strict=True)==DATA.parent and not DATA.exists()
    payload, meta = compute()
    bundle = {k+'.csv':frame.to_csv(index=False).encode() for k,frame in payload.items()}
    bundle.update({'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),'rule.txt':RULE.encode(),
                   'fixed-rule.txt':s.RULE.encode(),'walk-rule.txt':w.RULE.encode(),'direct-rule.txt':(pooled.DATA/'rule.txt').read_bytes()})
    DATA.mkdir()
    for name,content in bundle.items():
        path = DATA/name
        path.write_bytes(content)
        assert path.read_bytes()==content
    meta.update(completed_utc=r.START(),status='complete',files={name:p.sha(DATA/name) for name in bundle})
    (DATA/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(RUN,p.sha(DATA/'manifest.json'))
    print(payload['summary'].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
