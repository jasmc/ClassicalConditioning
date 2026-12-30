"""Day-held-out selection of exploratory Figure 3 walk screens, with full-coverage constraints."""
import argparse
from itertools import product
from io import BytesIO
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import walk_evidence as w

v,gate,old = w.v,w.gate,w.old
RUN = 'delay-walk-evidence-20261229-v02'
DATA,VIEW = v.db/RUN,w.VIEW.parent/RUN
PRIOR = '93d2523b2cd6d1975b4565f78da1f21637a9955a6d131938571e9ca50e0fe2d0'
TEST = v.root/'tests/test_walk_selection.py'
LEVELS = {20:.84,15:1.04,25:.674}
TIMES = ['Late','Continuity','Sweep','Scan','OneMiss']
REFS = ['Guarded','Adjusted','Series','Ranks']
PRES = ['Fixed','Walk','Open','Drift']
CONFIGS = list(product(PRES,REFS,TIMES,LEVELS))
RULES = ['-'.join(map(str,c)) for c in CONFIGS]
BASE = 'Fixed-Adjusted-Late-20'
OBJECTIVES = ['Overall','Any','Conservative']
RULE = """Exploratory optimization after examining v01. Score every fish the same way.
Use the retained phase-specific walks and observed masks without changing a single point.
V01 rules apply except the following fixed choices. This grid was designed on these data.
Three related Potential cutoffs per phase and joint comparison, tail at most .15/.20/.25 with
own decline at least 1.04/.84/.674 screening SE respectively. Retain the adjusted joint penalty.
Original Strong thresholds and measured requirements stay fixed. A newly permitted drift case
cannot be Strong. No threshold change to the 15-slot search itself.
Drift uses Walk Pre, and reconsiders slopes beyond .08 only when the approximate raw slope
range (plus or minus 1.645 propagated bout SE) overlaps [-.08,.08], with >=3 measured late and
>=2 of CS12–14. For these cases use the lowest of fitted late Pre, measured late Pre and measured
CS12–14 mean as the comparison anchor and at least the original Pre variance. This is a conservative
sensitivity to drift, not evidence that Pre is stable. Preserve the observed Pre in the display.
Apply to peers, matching the original raw-neighbor and repetition criteria. No change for sparse Pre.
Late, Scan and Continuity as v01. Sweep and OneMiss replace the episode rank cutoff by zero or one
allowed non-win for both arms. Same coverage and same-series majority. A single episode can only add
Potential overall and still requires independent early Test. Report Training alone separately.

Choose among 4 Pre × 4 references × 5 timing rules × 3 Potential cutoffs. Reject options that
assess fewer fish on Test or in both phases in either arm than the original in that training split.
Overall minimizes control flags overall, then maximizes Delay flags overall, then minimizes any
control flags across Training, Test or Overall. Any first minimizes that union of control flags,
then maximizes overall Delay flags. Conservative uses Any with a range guard or series comparison,
strict late or continuity timing, and a Potential cutoff no more lenient than .20.
Break ties by more assessable controls in both phases, then more assessable Delay fish in both,
then prefer the original threshold and stricter timing, original Pre where tied and guarded reference.
Include all pending fish in denominators. These are development targets, not known true/false labels.

Report the full-grid descriptive ranking separately. For assessment, remove an entire day from all
control pools, including raw slot medians, matching, regressions, ranks and paired episode searches.
Choose each objective on remaining days only, score only excluded-day targets with that rule.
The held-out fish and their same-day peers never enter the choice. Fixed curves, Pre diagnostics and
pairwise maxima depend only on the measured histories of the participating fish. No group predictor,
manual labels or fish-specific exceptions. Test scores use only that fish's Pre and early Test and the
corresponding observations of controls. Strategy selection uses both phases in development fish.
Outer-day results use overlapping training sets. They measure selection sensitivity, not validation.
"""


def verify_prior():
    rec = json.loads(gate._read(w.DATA/'manifest.json',PRIOR))
    assert rec['status']=='complete' and rec['revision']==w.RUN
    for p,h in {**rec['input_sha256'],**rec['source_sha256']}.items():
        gate._read(Path(p),h)
    return {name:gate._read(w.DATA/name,h) for name,h in rec['files'].items()}


def drift(a,t):
    f = w.pre_table(a,'Walk')
    records = []
    for key,x in t[t.trial.between(10,14)].groupby('fish'):
        use = x.dropna(subset=['use'])
        end = use[use.trial>=12]
        case = f.loc[key]
        se = np.nan
        if len(use)>=3:
            delta = use.trial-use.trial.mean()
            weights = delta/(delta**2).sum()
            np.testing.assert_allclose(weights@use.use,case.slope,atol=1.e-10)
            se = np.linalg.norm(weights*use.error)
        resolve = (len(use)>=3 and len(end)>=2 and abs(case.slope)>.08
                   and abs(case.slope)-1.645*se<=.08)
        if resolve:
            f.at[key,'preok'] = True
            f.at[key,'PreWalk'] = min(case.PreWalk,case.PreMean,end.use.mean())
            f.at[key,'PreVar'] = max(case.PreVar,a.at[key,'PreVar'])
        records.append(dict(fish=key,label=case.label,raw_slope=case.slope,slope_se=se,
            final_n=len(end),final_mean=end.use.mean(),reconsider=resolve,ok=f.at[key,'preok'],
            anchor=f.at[key,'PreWalk'],variance=f.at[key,'PreVar']))
    return f,pd.DataFrame(records).set_index('fish')


def phase_call(row,ref,cut,cap):
    if row['grade']=='Unknown':
        return 'Unknown'
    guarded = ref=='Guarded' and row['outside']
    if guarded and not row['series_ok']:
        return 'Below'
    value = row['rank'] if guarded or ref=='Ranks' else row['series_tail'] if ref=='Series' else row['tail']
    if not np.isfinite(value+row['z']):
        return 'Unknown'
    if not row['repeated'] or not row['below_both']:
        return 'Below'
    if value<=.05 and row['z']>=1.645 and not cap and not (ref=='Series' and row['outside']):
        return 'Strong'
    return 'Potential' if value<=cut/100 and row['z']>=LEVELS[cut] else 'Below'


def timing_call(grades,ep,timing,ending):
    episode = ep['Episode']
    if timing in ('Sweep','OneMiss') and episode!='Unknown':
        qualifies = (ep['peers']-ep['wins'] <= int(timing=='OneMiss')
                     and 2*ep['same_wins']>ep['same_n'])
        episode = 'Potential' if qualifies else 'Below'
    return w.combine(grades,episode,timing,ending)


def choices(a,t,pop):
    raw = t.pivot(index='fish',columns='trial',values='use')
    curves = {k:x.sort_values('trial')[['use','error','walk']].values.T
              for k,x in t[t.phase.eq('Training')].groupby('fish')}
    drift_f,diagnostics = drift(a,t)
    cache,episode_pairs = {},[]
    for pre in PRES:
        f = drift_f if pre=='Drift' else w.pre_table(a,pre)
        _,pairs = w.episodes(f,curves,pop,pre)
        episode_pairs.extend(pairs)
        for fish,case in f.iterrows():
            pool = f[f.condition.eq('Control') & (f.index!=fish)]
            own = [r for r in pairs if r['fish']==fish]
            pop.require_controls(fish,pool.index)
            hits = {}
            # Only the day of a retained control changes the set of references.
            for day in [0,*sorted(pool.day.unique())]:
                ids = pool.index[pool.day!=day]
                pop.require_controls(fish,ids)
                ep = w.episode_grade([r for r in own if r['day']!=day],case.series)
                pop.require_controls(fish,ep['members'].split('|') if ep['members'] else [])
                support = old.support(f,raw,fish,ids)
                rows = {phase:w.phase_scores(f,fish,ids,support,pop,day!=0,phase) for phase in w.PHASES}
                cap = pre=='Drift' and diagnostics.at[fish,'reconsider']
                grades = {}
                for ref,cut in product(REFS,LEVELS):
                    g = {k:phase_call(r,ref,cut,cap) for k,r in rows.items()}
                    if g['Training']!='Strong':
                        g['Rapid'] = 'Unknown' if g['Training']=='Unknown' else 'Below'
                    grades[ref,cut] = g
                hits[day] = (grades,ep,rows,'|'.join(ids))
            cache[fish,pre] = hits
    return cache,diagnostics,pd.DataFrame(episode_pairs)


def grid(a,cache,day=0):
    out = []
    for fish,case in a.iterrows():
        for pre in PRES:
            pool = cache[fish,pre]
            grades,ep,rows,ids = pool.get(day,pool[0])
            for ref,timing,cut in product(REFS,TIMES,LEVELS):
                result = timing_call(grades[ref,cut],ep,timing,case.return_pre)
                out.append(dict(fish=fish,label=case.label,condition=case.condition,day=case.day,
                    method=f'{pre}-{ref}-{timing}-{cut}',**result))
    return pd.DataFrame(out)


def ranking(d):
    assert not d.duplicated(['fish','method']).any()
    assert d.groupby('fish').method.nunique().eq(len(RULES)).all()
    results = pd.DataFrame(index=pd.Index(RULES,name='method'))
    for arm,prefix in [('Delay','D'),('Control','U')]:
        x = d[d.condition==arm].copy()
        flags = x[['Overall','Test','Training']].isin(w.YES)
        cols = {'n':x.fish.notna(),'overall':flags.Overall,'test':flags.Test,'training':flags.Training,
                'any':flags.any(axis=1),'test_known':x.Test.ne('Unknown'),'both':x.both_assessed,
                'strong':x.Overall.eq('Strong'),'unclassified':x.Overall.eq('Unknown'),
                'supported':x.corroborated}
        tab = pd.DataFrame(cols).groupby(x.method).sum()
        for k in cols:
            results[prefix+'_'+k] = tab[k]
    floor = ['U_test_known','U_both','D_test_known','D_both']
    results['eligible'] = results[floor].ge(results.loc[BASE,floor]).all(axis=1)
    results['conservative'] = [r in ('Guarded','Series') and t in ('Late','Continuity') and c<=20
                               for _,r,t,c in CONFIGS]
    # Prefer the original .20 then .15, strict timing, and the simpler Pre gate on ties.
    results['order'] = [list(LEVELS).index(c)*1000+TIMES.index(t)*100+PRES.index(p)*10+REFS.index(r)
                        for p,r,t,c in CONFIGS]
    results['flag_gap'] = results.D_overall/results.D_n-results.U_overall/results.U_n
    for goal in OBJECTIVES:
        allow = results.eligible & (results.conservative if goal=='Conservative' else True)
        key = ['U_overall','D_overall','U_any'] if goal=='Overall' else ['U_any','D_overall','U_overall']
        winners = results[allow].sort_values(key+['U_both','D_both','order'],
                                              ascending=[True,False,True,False,False,True])
        results[goal] = pd.Series(np.arange(1,len(winners)+1),index=winners.index)
    return results


def method_for(ranks,goal):
    rows = ranks.index[ranks[goal]==1]
    return rows[0] if len(rows) else BASE


def scope_evidence(a,cache):
    out = []
    for (fish,pre),modes in cache.items():
        for day,(_,ep,rows,ids) in modes.items():
            for k,row in rows.items():
                out.append(dict(row,pre_rule=pre,removed=day,slot_pool=ids,
                    episode=ep['Episode'],episode_members=ep['members'],episode_peers=ep['peers'],
                    episode_wins=ep['wins'],episode_same_n=ep['same_n'],episode_same_wins=ep['same_wins']))
    return pd.DataFrame(out)

def evaluate(a,cache,previous):
    all_days = grid(a,cache)
    full = ranking(all_days)
    choices_out,rankings,held,known = [],[],[],[]
    for day in sorted(a.day.unique()):
        reduced = grid(a,cache,day)
        dev = reduced[reduced.day!=day]
        ranks = ranking(dev)
        rankings.append(ranks.reset_index().assign(removed=day))
        # Lock choices before reading held-out responses.
        picks = {g:method_for(ranks,g) for g in OBJECTIVES}
        test = reduced[reduced.day==day]
        known.append(test)
        for goal,best in picks.items():
            row = ranks.loc[best]
            choices_out.append(dict(removed=day,objective=goal,selected=best,
                eligible_count=ranks[goal].count(),development='|'.join(sorted(dev.fish.unique())),
                held_out='|'.join(sorted(test.fish.unique())),**row.to_dict()))
            held.append(test[test.method==best].assign(objective=goal))
    check = pd.concat(known)
    for omit,table in [(False,all_days),(True,check)]:
        keys = ['method','fish']
        orig = previous[previous.omit==omit].copy()
        orig['method'] += '-20'
        clone = table[table.method.isin(orig.method)]
        cols = w.FIELDS+['corroborated','both_assessed']
        pd.testing.assert_frame_equal(orig.set_index(keys)[cols].sort_index(),clone.set_index(keys)[cols].sort_index())
    return dict(decisions=all_days,ranking=full.reset_index(),folds=pd.DataFrame(choices_out),
                development=pd.concat(rankings),held=pd.concat(held),day_out=check)


def publish(folder,files,meta):
    assert folder in (DATA,VIEW) and folder.name==RUN and folder.parent.resolve(strict=True)==folder.parent
    assert v.git('rev-parse','HEAD')==meta['head']
    for p,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        gate._read(Path(p),h)
    folder.mkdir()
    for k,data in files.items():
        with (folder/k).open('xb') as f:
            f.write(data)
        assert (folder/k).read_bytes()==data
    meta.update(revision=RUN,status='complete',elapsed_end=old.r.START(),
                files={k:v.sha(folder/k) for k in files})
    target = folder/'manifest.json'
    with target.open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    assert v.get(target)==meta
    print(target,v.sha(target),flush=True)


def main(write=False):
    assert __debug__ and Path.cwd()==v.root and (not write or not DATA.exists())
    meta = w.saved.base()
    files = verify_prior()
    previous = pd.read_csv(BytesIO(files['decisions.csv']))
    meta.update(source_sha256={str(p):v.sha(p) for p in (Path(__file__),Path(w.__file__),TEST,
        Path(gate.__file__),Path(old.__file__),v.root/'uv.lock')},
        input_sha256={str(w.DATA/'manifest.json'):PRIOR,**{str(k):h for k,h in w.INPUTS.items()}},
        scope=RULE,previous_scope=w.RULE+old.RULE)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_figure3_population','tests.test_compare_retained','tests.test_walk_evidence',
         'tests.test_walk_selection'])
    result = unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and result.testsRun>26
    pop,t,a,_ = w.authenticate()
    a = w.pre_features(t,a)
    assert w.csv(w.inventory(a))==files['inventory.csv']
    print('Authenticated v01 and replayed the v02 baseline',flush=True)
    cache,diagnostics,pairs = choices(a,t,pop)
    tables = evaluate(a,cache,previous)
    evidence = scope_evidence(a,cache)
    for r in evidence.itertuples():
        for col in ('slot_pool','members','episode_members'):
            members = getattr(r,col).split('|') if getattr(r,col) else []
            pop.require_controls(r.fish,members)
            assert all(a.at[i,'day']!=r.removed for i in members)
    tables.update(evidence=evidence,drift=diagnostics.reset_index(),pairs=pairs)
    ranks = tables['ranking'].set_index('method')
    assert set(ranks.index)==set(RULES)
    for goal in OBJECTIVES:
        print(goal)
        print(ranks.nsmallest(3,goal)[['D_overall','U_overall','U_any','D_both','U_both']])
        held = tables['held'].query('objective==@goal')
        assert set(held.fish)==set(a.index) and held.fish.is_unique
        print(held.groupby('method').size())
        print(held.loc[held[['Overall','Test','Training']].isin(w.YES).any(axis=1),
                       ['label','method','Overall','Training','Test']].to_string(index=False))
    if write:
        meta.update(checks=dict(tests=result.testsRun,rules=len(RULES),days=int(a.day.nunique()),
                    baseline='All v01 decisions reproduced in full and with focal day excluded',
                    roster=len(a),clocks_and_pulses='Rechecked unchanged retained inventory',
                    folds=len(tables['folds']),contributor_rows=len(evidence)))
        payload = {name+'.csv':w.csv(tab) for name,tab in tables.items()}
        payload.update({'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),
                        'rule.txt':(RULE+'\n'+w.RULE+'\n'+old.RULE).encode()})
        publish(DATA,payload,meta)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    with threadpool_limits(limits=1):
        main(parser.parse_args().publish)
