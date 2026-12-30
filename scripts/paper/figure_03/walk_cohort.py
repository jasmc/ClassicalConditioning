"""Authenticated whole-source Delay review. No primary cohort or scientific labels."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.pc_working_storage import canonical_pc_reference as pc
from scripts.paper.figure_03 import walk_selection as s
from scripts.paper.figure_03.delay_score_inputs import measurements

g, w, v, old = s.gate, s.w, s.v, s.old
saved = w.saved
audit = saved.audit
DB = g.DB
SNAP = 'b5a572a8ae9d4ad8409477c248583268d422f9d95d78ef3f86b0deacb774f0ed'
QC = DB/'cohort-observation-review-20261205-v1/snapshots'/SNAP
STD = saved.r.pooled.STD
STANDARD = 'Comparable'
NONSTD = 'Separate schedule'
HOLD = 'Technical hold'
PAST = '0792fdf1298c837077fcfe502aef060a0525378b1df75c9bc83e8724cae4fa45'
PRE_GATE = '0a4cb1c080eef44740ea397fdff5f06c36cdc104823ab7ecbbe86117083e68ac'
SHARD = DB/'delay-cs-us-event-window-shard-20261207-v1/input-provenance.json'
ARMS = {'Delay':48,'Control':46}
COHORTS = ['Comparable','Unlisted','Retained']
SPECIAL = {'20221122_03':'Diagnostic projection only. Partial priming alignment and routine clock failure.',
           '20221118_01':'Corrected Delay schedule. Partial priming alignment. No matched unpaired schedule.'}


def bind(log,path,h):
    path = Path(path)
    if path.resolve(strict=True)!=path or (str(path) in log and log[str(path)]!=h):
        raise ValueError(f'Unexpected path or conflicting binding {path}')
    return audit.verify_file(log,path,h)


def parents(log):
    def manifest(folder,h):
        m = v.get(bind(log,folder/'manifest.json',h))
        assert m['revision']==folder.name and m['status']=='complete'
        for name,digest in m['files'].items():
            bind(log,folder/name,digest)
        return m
    numerical = manifest(s.DATA,PAST)
    first = manifest(w.DATA,s.PRIOR)
    retain = manifest(g.RUN,g.MANIFEST_SHA)
    assert numerical['checks']['rules']==240 and first['checks']['roster']==34
    assert numerical['input_sha256'][str(w.DATA/'manifest.json')]==s.PRIOR
    # Gate identity changed only at the two catalogue binding lines since v01.
    snapshot = bind(log,w.DATA/'population.py',PRE_GATE).read_text(encoding='utf8')
    def unpin(t):
        return [r for r in t.splitlines() if not r.startswith(('CATALOG = ','CATALOG_SHA = '))]
    assert unpin(snapshot)==unpin(Path(g.__file__).read_text(encoding='utf8'))
    for m in (numerical,first,retain):
        for p,h in m['source_sha256'].items():
            if Path(p)==Path(g.__file__):
                assert h==PRE_GATE
            else:
                bind(log,p,h)
        for p,h in m['input_sha256'].items():
            bind(log,p,h)
    orig = manifest(audit.DATA,saved.PARENT)
    obs = manifest(audit.r.DATA,audit.s.BIND[audit.r.DATA])
    for m in (orig,obs):
        for p,h in m['source_sha256'].items():
            bind(log,Path(p).absolute(),h)
    for folder in (v.o,v.q):
        path = folder/'manifest.json'
        m = v.get(bind(log,path,obs['input_sha256'][str(path)]))
        assert m['stage']==folder.name and m['revision']==v.src.name and m['elapsed_s']>0
        for name,h in m['files'].items():
            bind(log,folder/name,h)
        for name,h in m['bindings'].items():
            path = Path(name)
            if path.drive=='C:' and path.parent.name=='delay_dynamics':
                path = folder/'sources'/path.name
            bind(log,path,h)
    assert v.get(v.q/'manifest.json')['bindings'][str(v.o/'manifest.json')]==log[str(v.o/'manifest.json')]
    assert log[str(SHARD)]=='5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767'
    for k,h in audit.BIND.items():
        bind(log,k,h)
    return obs


def current(log):
    prior = v.get(g.RUN/'manifest.json')['input_sha256']
    bundle = g._catalog(prior)
    bind(log,g.CATALOG/'manifest.json',g.CATALOG_SHA)
    source = v.get(bind(log,g.SOURCE_CATALOG/'manifest.json',prior[str(g.SOURCE_CATALOG/'manifest.json')]))
    for k in bundle:
        for folder in (g.CATALOG,g.SOURCE_CATALOG):
            bind(log,folder/k,source['outputs'][k])
    def read(name):
        return pd.read_csv(BytesIO(bundle[name+'.tsv']),sep='\t',dtype=str,keep_default_na=False).set_index('Fish ID')
    path = QC/'acquisitions.csv'
    record = json.loads(bundle['provenance.json'])
    assert record['inputs'][path.relative_to(v.root.parent).as_posix()]==SNAP
    q = pd.read_csv(bind(log,path,SNAP),keep_default_na=False,dtype=str)
    q = q[q.assignments.isin(['Delay / Delay','Delay / Control'])].set_index('recording_id',verify_integrity=True).sort_index()
    q.index.name = 'fish'
    q['condition'] = q.assignments.str.split(' / ').str[-1]
    assert q.condition.value_counts().to_dict()==ARMS and q.whole_fish_decision.eq(g.PENDING).all()
    sha, = q.policy_sha256.unique()
    policy = v.get(bind(log,QC/'current-policy.json',sha))
    assert policy['terminal_min_exclusive_ms']==475 and policy['pulse_duration_tolerance_ms']==25
    assert policy['timing_tolerance_ms']==200 and q.explicit_author_hold.eq('').all()
    cat = read('fish-catalogue').loc[q.index]
    proc = read('processing').loc[q.index]
    review = read('fish-review').reindex(q.index).fillna('')
    assert cat['Fish key'].is_unique and cat['Fish key'].equals(proc['Fish key'])
    assert (review['Fish key'].eq('')|review['Fish key'].eq(cat['Fish key'])).all()
    assert cat['Assigned filename condition'].str.lower().str.replace('nomk801','').equals(q.condition.str.lower())
    for col,name in [('QC status','status'),('Whole fish review','whole_fish_decision'),('Training check','training_check'),
                     ('Terminal check','terminal_check'),('Receipt SHA-256','receipt_sha256'),
                     *[(x.title()+' SHA-256',x+'_sha256') for x in ('protocol','camera','tracking')]]:
        assert proc[col].equals(q[name]),col
    inv = pd.read_csv(v.o/'inventory.csv',keep_default_na=False).set_index('fish',verify_integrity=True).sort_index()
    assert inv.index.equals(q.index) and inv.source_experiment.equals(proc['Source experiment'])
    for k in ['condition','schedule','protocol_sha256','tracking_sha256','camera_sha256','current_rule_reasons']:
        assert inv[k].equals(q[k]),k
    assert inv.resolved_dose.astype(str).isin(['0.0','']).all()
    assert inv.broad.equals(q.current_rule_eligible.eq('true'))
    assert cat['Figure 3 draft group'].equals(q.condition.where(inv.broad,''))
    assert cat.loc[inv.broad,'Matched pairs by block'].equals(
        q.loc[inv.broad,'condition'].map({'Delay':'46','Control':'0'}))
    assert (q.status.eq('passed and analyzed')==inv.broad).all()
    assert q.current_rule_signal_checks_complete.eq('true').equals(q.status.ne('clock or camera review'))
    hist = audit.historical(q.index,audit.L22.read_text(),audit.L25.read_text())
    assert set(q.index[hist.list22!=cat.Discarded.eq('Yes')])=={'20240624_03'}
    original = g.DelayInputs(scope='exploratory')
    original.require_targets(original.roster())
    kept = original.roster().set_index('fish')
    assert set(q.index[inv.primary & ~hist.either])==set(kept.index)
    assert kept['Fish key'].equals(cat.loc[kept.index,'Fish key'])
    group = pd.Series(np.select([~inv.broad,q.schedule.ne(STD)],[HOLD,NONSTD],default=STANDARD),index=q.index)
    assert set(q.index[group==NONSTD])==set(SPECIAL)
    assert q[group==STANDARD].condition.value_counts().to_dict()=={'Delay':42,'Control':37}
    assert (q[group==HOLD].current_rule_reasons!='').all()
    label = kept.label.reindex(q.index)
    for arm,prefix in [('Delay','D'),('Control','U')]:
        ids = q.index[(q.condition==arm)&label.isna()]
        start = (kept.condition==arm).sum()+1
        label.loc[ids] = [f'{prefix}{j:02}' for j in range(start,start+len(ids))]
    assert label.is_unique and label.notna().all()
    sheet = q[['condition','schedule','training_check','terminal_check','terminal_logged_ms','status',
               'current_rule_reasons','current_rule_advisories','whole_fish_decision','clock_issue',
               'protocol_sha256','camera_sha256','tracking_sha256','receipt_sha256','historical_disposition']].copy()
    sheet = sheet.join(inv[['primary','broad','day','series','source_experiment','resolved_dose','status']].rename(
        columns={'primary':'earlier75','status':'older_status'})).join(hist)
    sheet = sheet.join(cat[['Fish key','Discarded','Discard reason / scope']]).join(
        review[['Review topic','Review note','Processing evidence','Final release']])
    sheet['scope'],sheet['label'] = group,label
    sheet['retained'] = q.index.isin(kept.index)
    sheet['reason'] = [r.current_rule_reasons or SPECIAL.get(k,'Standard schedule. Observation checks passed.')
                       for k,r in q.iterrows()]
    return q,proc,sheet.sort_values('label'),original


def execution(k,row,log):
    # The five extra standard-schedule cases have two versions of the compact receipt.
    if row['Receipt under reanalysis'].endswith('verified-saved-inputs.json'):
        receipt = bind(log,DB/row['Receipt under reanalysis'],row['Receipt SHA-256'])
        e, = [r for r in v.get(receipt)['evidence_rows'] if r['recording_id']==k]
        case = bind(log,pc(Path(e['case_receipt'])),e['case_receipt_sha256'])
        bind(log,pc(Path(e['figure_inputs_manifest'])),e['figure_inputs_manifest_sha256'])
        doc = v.get(case)
        names = [name for name in doc.get('files',{}) if name.endswith('_pipeline_run.json')]
        if names:
            name, = names
            h = doc['files'][name]
            choices = [case.parent/name,case.parent/'evidence-v1'/name]
            path, = [i for i in choices if i.is_file() and v.sha(i)==h]
        else:
            h = e['pipeline_summary_sha256']
            path = pc(Path(doc['run']))
        return bind(log,path,h)
    path,mode = audit.run_record(row,k,log)
    return Path(path)


def review(log):
    obs = parents(log)
    q,proc,sheet,prior = current(log)
    sources = v.get(SHARD)
    event = {}
    pulse_rows = []
    for k,r in q.iterrows():
        # Raw stimulus logs are read only. Their digest is bound to the current acquisition.
        protocol = bind(log,Path(r.protocol_path),r.protocol_sha256)
        edges = measurements(protocol.read_bytes())
        assert len(edges['CS'])==94 and len(edges['US'])==79
        durations = [edges['US'][i][1]-edges['US'][i][0] for i in range(19,65)]
        end = edges['US'][79][1]-edges['US'][79][0]
        bad = [i for i,d in enumerate(durations,19) if not 75<=d<=125]
        sheet.loc[k,'duration_flags'] = ', '.join(f'{i} ({durations[i-19]} ms)' for i in bad)
        if sheet.at[k,'scope']==STANDARD:
            assert not bad and end>475
            assert all(9800<=edges['CS'][i][1]-edges['CS'][i][0]<=10200 for i in range(5,95))
        if r.status=='clock or camera review':
            assert not r.receipt and sheet.at[k,'scope']==HOLD
            continue
        receipt = bind(log,pc(Path(r.receipt)),r.receipt_sha256)
        if k=='20221122_03':
            hashes = {line.split(None,1)[1]:line.split()[0] for line in receipt.read_text().splitlines()}
            diag = v.get(bind(log,receipt.parent/'diagnostic-summary.json',hashes['diagnostic-summary.json']))
            assert 'diagnostic projection' in diag['classification']
            name, = [n for n in hashes if n.endswith('_pipeline_run.json')]
            path = bind(log,receipt.parent/name,hashes[name])
            assert v.get(path)['status']=='failed'
            p = bind(log,receipt.parent/'independent-train-terminal-700hz.csv',hashes['independent-train-terminal-700hz.csv'])
            z = pd.read_csv(p).rename(columns={'ordinal':'us','valid':'valid_nodes','moving':'moving_nodes'})
            sheet.loc[k,'execution'] = str(path)
        else:
            if k in ('20221118_01','20240624_03'):
                doc = v.get(receipt)
                assert doc['recording_id']==k and doc['status']=='verified' and not doc['primary_outputs']
                for name,h in doc['producer_sha256'].items():
                    root = receipt.parents[2]
                    src = root/name
                    if not src.is_file() or v.sha(src)!=h:
                        src = root/'producer-versions'/(h+'-'+name)
                    bind(log,src,h)
                for name,h in doc['files'].items():
                    bind(log,receipt.parent/name,h)
                path = receipt
            else:
                path = execution(k,proc.loc[k],log)
                run = v.get(path)
                assert run['active_recording_ids']==[k] and run['status']=='complete' and not run['stage_errors']
                assert run['behavior_clock']=='native-capture-clock-v1' and run['behavior_grid']=='common-700hz-v1'
                assert run['assessment_status']['mode']=='observation_only',(k,run['assessment_status']['mode'])
            sheet.loc[k,'execution'] = str(path)
            h = json.loads(r.current_rule_evidence)[r.pulse_table]
            p = bind(log,pc(Path(r.pulse_table)),h)
            if p.suffix=='.json':
                doc = v.get(p)
                z = pd.DataFrame(doc['train']+[doc['terminal']]).rename(columns={'ordinal':'us'})
            else:
                z = pd.read_csv(p).rename(columns={'us_ordinal':'us','logged_duration_ms':'duration_ms',
                    'alignment_status':'onset_status','detector_valid_nodes_0_to_5s':'valid_nodes',
                    'moving_nodes_0_to_5s':'moving_nodes'})
                assert z.recording_id.eq(k).all()
            assert z.onset_status.eq('supported').all()
        assert z.us.tolist()==[*range(19,65),79]
        assert z.duration_ms.tolist()==durations+[end],k
        assert z.valid_nodes.eq(3500).all() and z.moving_nodes.gt(0).all(),k
        sheet.loc[k,'pulse_table'] = str(p)
        sheet.loc[k,'min_moving_nodes'] = z.moving_nodes.min()
        pulse_rows.append(z[['us','duration_ms','valid_nodes','moving_nodes']].assign(fish=k))
        if sheet.at[k,'scope']!=STANDARD:
            continue
        assert sources['protocol_sources'][str(protocol)]==r.protocol_sha256
        if sheet.at[k,'earlier75']:
            key, = [p for p in obs['input_sha256'] if k in Path(p).parts and p.replace('_','-').endswith('stimulus-events.parquet')]
            path = bind(log,Path(key),obs['input_sha256'][key])
        else:
            key, = [p for p in sources['sample_sources'][k] if p.endswith('figure-inputs.json')]
            index = bind(log,pc(Path(key)),sources['sample_sources'][k][key])
            path = bind(log,index.parent/'stimulus-events.parquet',v.get(index)['candidate_trial_input_hashes']['protocol'])
        event[str(path)] = log[str(path)]
        data = pd.read_parquet(path)
        for name,kind in [('Cycle','CS'),('Reinforcer','US')]:
            t = data.loc[data.Type==name].sort_values('Beg')
            assert t.Beg.tolist()==[x[0] for x in edges[kind].values()],k
    return sheet,prior,{'input_sha256':event},pd.concat(pulse_rows,ignore_index=True)
