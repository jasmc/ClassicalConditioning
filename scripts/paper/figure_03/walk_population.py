"""Reapply the fixed Figure 3 walk screens to the full Delay review inventory."""
import argparse
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import walk_cohort as b
from scripts.paper.figure_03 import delay_score_inputs as raw

s,w,old,g,v = b.s,b.w,b.old,b.g,b.v
RUN = 'delay-walk-population-20261230-v01'
DATA,VIEW = v.db/RUN, w.VIEW.parent/RUN
TEST = v.root/'tests/test_walk_population.py'
RULES = {'Phase cautious':'Drift-Adjusted-Scan-15','Broad':'Drift-Adjusted-Scan-25',
         'Guarded':'Drift-Guarded-Continuity-15','Original':s.BASE,
         'All three':'Walk-Guarded-Scan-20','Strict late':'Drift-Adjusted-Late-15',
         'Guard + scan':'Drift-Guarded-Scan-15','Intermediate':'Drift-Adjusted-Scan-20'}
RULE = """Figure 3 · Exploratory whole-source review · 30 December 2026
Start with the complete current Delay assignments. Match each acquisition, fish key, source,
dose, schedule, QC evidence and December processing. Apply current clock, delivery and signal
checks before selecting any target or reference. All whole-fish decisions are pending.
Use the matched standard schedule only. Preserve both distinct schedules and all technical
holds in the inventory. No technical hold contributes any response data. The separate schedules
have descriptive, archived observations only. The diagnostic projection is outside population use.
Historical discard lists inform sensitivity, without selecting on behavior in the main comparison.
Keep previous D and U labels. Append the other IDs in acquisition order within arm. These IDs
are local. Use the acquisition and fish key across studies. Ignore MK-801-only decisions here.

Rebuild the original four phase walks. Keep raw singleton measurements as observations without a
fitted estimate. Use the measured Test 1 route exactly as before. No missing trial earns a hit.
Phase cautious, Broad and Guarded use the earlier choice on 34 fish. No new optimization.
Apply each rule to every eligible acquisition. Compute the 39 without historical flags and the
previous 34 separately, rebuilding all reference pools each time. The 39 include five additional
standard recordings outside the older Figure 2 benchmark. Compare the same 34 with fresh pools.
In the other-days option remove the focal day from all controls, keeping the rule fixed. A control
never enters its own reference. Day exclusion checks sensitivity to peers, not rule selection.
Scores are descriptive. No adoption, independent validation, or prevalence inference.
Use v02 thresholds. As specified in the earlier protocol, Guarded caps extrapolated calls at
Potential. Also audit where a rank alone could reach Strong in this larger reference population.
Earlier search protocol follows for the definitions only. The 240-rule search is not repeated.
"""


def mask(sheet,scope):
    ok = sheet.scope.eq(b.STANDARD)
    if scope=='Comparable':
        return ok
    if scope=='Unlisted':
        return ok & ~sheet.either
    if scope=='Retained':
        return ok & sheet.retained
    raise ValueError('Only exploratory standard-schedule review scopes are available')


class Pool:
    def __init__(self,sheet,scope):
        self.rows = sheet.loc[mask(sheet,scope),['label','condition','series','day','schedule','Fish key']].copy()
        assert self.rows.index.is_unique and self.rows['Fish key'].is_unique
        assert self.rows.schedule.eq(b.STD).all()
        self.controls = set(self.rows.index[self.rows.condition.eq('Control')])

    def require_controls(self,fish,ids):
        ids = tuple(ids)
        if fish not in self.rows.index or len(set(ids))!=len(ids) or set(ids)-self.controls or fish in ids:
            raise ValueError('Invalid target or reference')

    def check(self,rows):
        g._same_rows(rows.reset_index(),self.rows.reset_index(),['fish'])


def reconstruct(t):
    x = t.sort_values(['fish','trial']).reset_index(drop=True).copy()
    x[['lower','walk','upper']] = np.nan
    for (_,phase),d in x.groupby(['fish','phase']):
        lo,hi = b.saved.STAGES[phase]
        assert d.trial.tolist()==list(range(lo,hi+1))
        obs = d.use.notna()
        if obs.sum()<2:
            continue
        fit = b.saved.r.walk.smooth(d.use.to_numpy(),d.error.to_numpy())
        x.loc[d.index[obs],['lower','walk','upper']] = fit[obs]
    n = x.groupby(['fish','phase']).use.transform('count')
    assert x.walk.notna().equals(x.use.notna() & n.ge(2))
    x['singleton'] = x.use.notna() & n.eq(1)
    return x


def summarize(t,rows):
    # A single observation is measurable but cannot support its own phase walk.
    result = []
    for k,sub in t.groupby('fish'):
        x = sub.set_index('trial')
        r = {'fish':k}
        for phase,(lo,hi) in old.SLOTS.items():
            sl = x.loc[lo:hi].dropna(subset=['use'])
            r[phase+'N'] = len(sl)
            r[phase+'Mean'],r[phase+'Var'] = old.period(sl.use.to_numpy(),sl.error.to_numpy())
            r[phase+'Walk'] = sl.walk.mean()
            if phase=='Pre':
                r['slope'] = np.polyfit(sl.index,sl.use,1)[0] if len(sl)>1 else np.nan
                r['sd'] = sl.use.std()
        r['lastN'],r['lastMean'] = x.loc[60:64].use.count(),x.loc[60:64].use.mean()
        r['earlyN'] = x.loc[65:67].use.count()
        result.append(r)
    a = rows.join(pd.DataFrame(result).set_index('fish'),validate='one_to_one')
    a['preok'] = (a.PreN>=3)&(a.sd<=.20)&(a.slope.abs()<=.08)
    a['Training'] = (a.TrainingN>=6)&(a.lastN>=2)
    a['Test'] = (a.TestN>=3)&(a.earlyN>=2)
    a['First'] = a.FirstN.eq(1)
    a['Together'] = a.Training & a.Test
    a['Rapid'] = a.Training & a.First
    return w.pre_features(t,a)


def observations(sheet,prior,obs,log):
    pool = Pool(sheet,'Comparable')
    pool.check(pool.rows)
    x = b.saved.measurements(pool.rows,obs,log).reset_index(level='fish')
    x = x.reset_index(drop=True).merge(pool.rows.reset_index(),validate='many_to_one',on='fish')
    t = reconstruct(x)
    keys = ['fish','trial']
    keep = prior.trials().set_index(keys).sort_index()
    codes = pd.read_csv(g.AUDIT).set_index('fish',verify_integrity=True).code
    xref = keep.index.get_level_values('fish').map(codes)
    assert (xref==keep.code).all()
    keep = keep.drop(columns='code')
    clone = t[t.fish.isin(pool.rows.index.intersection(prior.roster().fish))].set_index(keys).sort_index()
    pd.testing.assert_frame_equal(clone[keep.columns],keep,check_dtype=False,check_exact=False,
                                   rtol=1e-10,atol=1e-11)
    assert len(keep)==3060
    return t


def descriptive(sheet):
    # Stored Figure 3 values for unmatched schedules only. No walk, peer fit or phase scoring.
    ids = list(sheet.index[sheet.scope==b.NONSTD])
    idx = pd.MultiIndex.from_product([ids,range(5,95)],names=['fish','trial'])
    def subset(path):
        return pd.read_parquet(path,filters=[('fish','in',ids)]).set_index(
            ['fish','trial'],verify_integrity=True).loc[idx]
    t = subset(v.o/'scheduled.parquet')
    se = subset(v.q/'trial-precision.parquet')
    np.testing.assert_allclose(se.observed.mask(t.shock_overlap_100ms),t.raw,equal_nan=True)
    y = t[['raw','cue_ms','shock_overlap_100ms']].join(se[['se','low','high']])
    y.loc[t.shock_overlap_100ms,['se','low','high']] = np.nan
    for side in ['baseline','response']:
        y[side+'_fraction'] = t[side+'_moving_nodes_100ms']/t[side+'_valid_nodes_100ms']
    y['label'] = sheet.label.reindex(y.index.get_level_values('fish')).values
    y['reason'] = 'Archived observation only'
    return y.reset_index()


def grade(row,ref,cut,cap):
    limited = cap or (ref=='Guarded' and row.get('outside',False))
    return s.phase_call(row,ref,cut,limited)


def score(sheet,t,features,scope):
    pool = Pool(sheet,scope)
    a = features.loc[pool.rows.index]
    pool.check(a)
    sub = t[t.fish.isin(a.index)]
    slots = sub.pivot(index='fish',columns='trial',values='use')
    curves = {k:x.sort_values('trial')[['use','error','walk']].values.T
              for k,x in sub[sub.phase=='Training'].groupby('fish')}
    adjusted,diag = s.drift(a,sub)
    results,ev,scans,comparisons = [],[],[],[]
    for pre in ('Fixed','Walk','Drift'):
        f = adjusted if pre=='Drift' else w.pre_table(a,pre)
        scans_pre,pairs = w.episodes(f,curves,pool,pre)
        comparisons.extend(pairs)
        scans.extend(scans_pre.values())
        for fish,case in f.iterrows():
            for omit in (False,True):
                ids = f.index[(f.condition=='Control')&(f.index!=fish)&(~f.day.eq(case.day) if omit else True)]
                pool.require_controls(fish,ids)
                hits = old.support(f,slots,fish,ids)
                rows = {k:w.phase_scores(f,fish,ids,hits,pool,omit,k) for k in w.PHASES}
                ep = scans_pre[fish,omit]
                assert set(filter(None,ep['members'].split('|'))) <= set(ids)
                cap = pre=='Drift' and diag.at[fish,'reconsider']
                for row in rows.values():
                    assert set(filter(None,row['members'].split('|'))) <= set(ids)
                    ev.append(dict(row,pre_rule=pre,slot_pool='|'.join(ids),cap=bool(cap),
                        guard_cap_effect=bool(row.get('outside') and s.phase_call(row,'Guarded',20,cap)=='Strong')))
                for label,m in RULES.items():
                    p,r,timing,cut = m.split('-')
                    if p!=pre:
                        continue
                    grades = {k:grade(row,r,int(cut),cap) for k,row in rows.items()}
                    if grades['Training']!='Strong':
                        grades['Rapid'] = 'Unknown' if grades['Training']=='Unknown' else 'Below'
                    call = s.timing_call(grades,ep,timing,case.return_pre)
                    results.append(dict(fish=fish,label=case.label,condition=case.condition,day=case.day,
                                        omit=omit,screen=label,method=m,**call))
    return {name:pd.DataFrame(items).assign(cohort=scope) for name,items in (
        ('decisions',results),('evidence',ev),('episodes',scans),('pairs',comparisons),
        ('drift',diag.reset_index()))}


def replay(d,log):
    ids = ['fish','method']
    fields = w.FIELDS+['corroborated','both_assessed','route','label']
    for omit,source in [(False,'decisions'),(True,'day_out')]:
        path = s.DATA/(source+'.csv')
        ref = pd.read_csv(b.bind(log,path,log[str(path)])).set_index(ids,verify_integrity=True)
        actual = d.loc[(d.cohort=='Retained')&(d.omit==omit)].set_index(ids,verify_integrity=True).sort_index()
        assert len(actual)==34*len(RULES)
        pd.testing.assert_frame_equal(actual[fields],ref.loc[actual.index,fields])


def complete(d,sheet):
    rows = []
    cols = ['omit','screen','method']
    for keys,part in d[d.cohort=='Comparable'].groupby(cols,sort=False):
        outside = sheet[sheet.scope!=b.STANDARD][['label','condition','day','scope']].copy()
        outside[cols] = keys
        outside[w.FIELDS] = 'Unknown'
        outside['route'] = outside.pop('scope')
        outside['corroborated'],outside['both_assessed'] = False,False
        rows.append(pd.concat([part,outside.reset_index()],ignore_index=True).assign(cohort='Inventory'))
    return pd.concat([d,*rows],ignore_index=True).sort_values(['cohort','screen','omit','label'])


def totals(d):
    rows = []
    for key,part in d.groupby(['cohort','screen','method','omit','condition'],sort=False):
        assert part.fish.is_unique
        for stage in w.FIELDS:
            pos = part[part[stage].isin(w.YES)]
            tab = part[stage].value_counts().reindex(old.TIERS,fill_value=0)
            assert tab.sum()==len(part)
            rows.append([*key,stage,len(part),*tab,len(pos),'|'.join(sorted(pos.label)),part.both_assessed.sum()])
    return pd.DataFrame(rows,columns=['cohort','screen','method','omit','condition','stage','total',
                                       *old.TIERS,'flags','ids','both_assessed'])


def transitions(d):
    identity = ['fish','screen','method','omit','label','condition']
    full = d[d.cohort=='Comparable']
    out = []
    for name in ['Retained','Unlisted']:
        x = d[d.cohort==name]
        for field in ['Overall','Training','Test','Supported']:
            left = x[identity+[field]].rename(columns={field:'before'})
            right = full[identity+[field]].rename(columns={field:'expanded'})
            pair = left.merge(right,on=identity,validate='one_to_one')
            assert len(pair)==len(x)
            out.append(pair.assign(stage=field,from_cohort=name))
    return pd.concat(out,ignore_index=True)


def publish(folder,files,meta):
    assert folder in (DATA,VIEW) and folder.name==RUN and folder.parent.resolve(strict=True)==folder.parent
    assert v.git('rev-parse','HEAD')==meta['head']
    for path,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        b.bind({},Path(path),h)
    assert max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
    folder.mkdir()
    for name,body in files.items():
        with (folder/name).open('xb') as f:
            f.write(body)
        assert (folder/name).read_bytes()==body
    meta.update(revision=RUN,status='complete',elapsed_end=b.saved.r.START(),
                files={name:v.sha(folder/name) for name in files})
    target = folder/'manifest.json'
    with target.open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    assert v.get(target)==meta
    print(target,v.sha(target),flush=True)


def main(write=False):
    assert __debug__ and Path.cwd()==v.root and (not write or not DATA.exists())
    meta = b.saved.base()
    sources = [Path(m.__file__) for m in (b,old,g,v,s,w,b.saved,b.audit,b.saved.r,b.saved.r.walk,
        w.mix,raw)]+[v.root/'uv.lock',TEST,Path(__file__)]
    log = {}
    meta.update(source_sha256={str(k):v.sha(k) for k in sources},input_sha256=log,methods=RULES,
                rule=RULE,catalog=g.CATALOG.name)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_figure3_population','tests.test_compare_retained','tests.test_walk_evidence',
         'tests.test_walk_selection','tests.test_walk_population'])
    result = unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and not result.skipped
    sheet,prior,obs,pulses = b.review(log)
    print('Eligibility and observation sources verified',flush=True)
    t = observations(sheet,prior,obs,log)
    features = summarize(t,Pool(sheet,'Comparable').rows)
    tables = []
    for scope in b.COHORTS:
        tables.append(score(sheet,t,features,scope))
        print(scope,'scored',flush=True)
    out = {k:pd.concat([x[k] for x in tables],ignore_index=True) for k in tables[0]}
    replay(out['decisions'],log)
    d = complete(out['decisions'],sheet)
    coverage = t.groupby(['condition','phase','reason']).size().rename('n').reset_index()
    sheet['used'] = t.groupby('fish').use.count()
    sheet['fitted'] = t.groupby('fish').walk.count()
    sheet['singletons'] = t.groupby('fish').singleton.sum()
    sheet['low_motion'] = t[t.use.notna()].groupby('fish').low_motion.sum().reindex(features.index,fill_value=0)
    for k,(lo,hi) in old.SLOTS.items():
        sub = t[t.trial.between(lo,hi)]
        for field in ('baseline_fraction','response_fraction'):
            sheet[k+'_'+field] = sub.groupby('fish')[field].mean()
        sheet[k+'_quiet'] = sub.response_fraction.eq(0).groupby(sub.fish).sum()
    sheet = sheet.join(features[['PreN','TrainingN','TestN','earlyN','lastN']])
    out.update(inventory=sheet.reset_index(),pulse_checks=pulses,trials=t,features=features.reset_index(),
               decisions=d,summary=totals(d),transitions=transitions(d),coverage=coverage,
               separate=descriptive(sheet))
    print(out['summary'].query("cohort=='Comparable' and stage=='Overall' and omit==False")[
        ['screen','condition','Strong','Potential','Below','Unknown','flags','ids']].to_string(index=False),flush=True)
    assert len(t)==7110 and t.use.count()==4794 and t.singleton.sum()==18
    assert len(out['separate'])==180 and len(pulses)==93*47
    assert set(sheet.index[sheet.scope==b.STANDARD])==set(t.fish)
    assert d.groupby(['cohort','screen','omit']).size().unstack().notna().all().all()
    meta.update(checks=dict(tests=result.testsRun,records=len(sheet),pulse_rows=len(pulses),
        standard=len(features),slots=len(t),measurements=int(t.use.count()),fitted=int(t.walk.count()),
        guard_cap_rows=int(out['evidence'].guard_cap_effect.sum()),
        verified_previous_slots=3060,previous_calls=2*34*len(RULES),retained='All phases and routes reproduced',
        raw_source='Read-only stimulus logs. No new raw processing or author dispositions.'))
    if write:
        files = {k+'.csv':w.csv(tab) for k,tab in out.items()}
        files.update({'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),
                      'reader.py':Path(b.__file__).read_bytes(),'population.py':Path(g.__file__).read_bytes(),
                      'rule.txt':RULE.encode()+b'\n'+(s.DATA/'rule.txt').read_bytes()})
        publish(DATA,files,meta)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    with threadpool_limits(limits=1):
        main(parser.parse_args().publish)
