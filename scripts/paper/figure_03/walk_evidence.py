"""Compare decisions on the fixed retained Figure 3 walks. Default is read-only."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import compare_retained as old, population as gate

v, saved = old.v, old.saved
mix = saved.audit.w.f
RUN = 'delay-walk-evidence-20261229-v01'
DATA, VIEW = v.db / RUN, old.VIEW.parent / RUN
TEST = v.root / 'tests/test_walk_evidence.py'
BASE = '388518eb306553eb4ca82cc62b3146f616f667caf039b1cc83cd912f8cbcb690'
OLD_GATE = 'c8d37758230cd72ebee339a41a549ba1ee37c20100ab18ea76b982e739e73140'
PICKER = old.VIEW.parent / 'delay-random-walk-after-discards-20261229-v03'
EXPORT = PICKER / 'delay-review-2026-12-29T21-46-03-605Z.json'
INPUTS = {old.DATA/'manifest.json': BASE, gate.RUN/'manifest.json': gate.MANIFEST_SHA,
          gate.CATALOG/'manifest.json': gate.CATALOG_SHA,
          PICKER/'manifest.json': 'f5fa0234e8f8a4a22c5ac742bb80f4a300e67da8c09ba662e4cf11520274e207',
          old.VIEW/'manifest.json': 'e48c728713906374d9eae4fbbfe2a9672c4f2cac567fb0148a52bc63eddd0c67',
          EXPORT: 'b8f4a39543a20028a80d94fb3cb321f8e79bdbd6dcd2d16b4583378b4b0e632c'}
YES = old.YES
PHASES = ['Training', 'Test', 'Together', 'Rapid']
FIELDS = ['Overall','Training','Test','Supported','Together','Rapid','Late','Episode']
REFERENCES = ['Adjusted','Ranks','Series','Guarded']
PRES = ['Fixed','Open','Walk']
TIMINGS = ['Late','Scan','Continuity']
DEFAULT = 'Fixed-Adjusted-Late'
RULE = """Development comparison on retained, pending fish. Reproduce v02 before changing decisions.
Use its Walk rule below unless explicitly varied. All scores use natural logs. Negative cue minus immediate
baseline means slower swimming during movement. Unknown is displayed as Unclassified, including one-phase cases.
Each fish supplies one history. No fitting to visual judgments, group or target flag rates. No paper labels.

Pre • Fixed uses v02. Open removes only the SD veto, for both targets and peers. Preserve >=3/5 and slope.
Walk also replaces the raw Pre variance by the variance of the retained walk mean.
Use the retained Pre posterior of the mean at supported CS10–14 positions from the separate CS5–14 walk.
Integrate conditional covariance and scatter mixture variance, once even in a joint contrast. Keep v02
target-period precision, raw repetitions and raw matching. This is a screening scale. It does not propagate
uncertainty in the control regression or separate drift from noise with certainty. Show all-Pre context.

Reference • Adjusted and Ranks repeat v02. Series fits level and change separately with series intercepts
and common residual SD, predictive Student tails with n−2 df. Use the worse tail. Guarded keeps Adjusted
inside the fitted Pre range of same-series peers. Outside, replace extrapolation with the worse pooled
add-one rank of level and change and require both favorable versus same-series medians. Series and Guarded
cap extrapolated phase or joint support at Potential. Keep raw neighborhood and both-series requirements.
Account for two joint routes as in v02. Ranks alone cannot reach Strong at these sample sizes. Same-day
controls allowed. Repeat after excluding all controls from the target day at every step.

Timing • Late repeats v02. Scan adds only Potential support. Keep the strict joint and rapid paths unchanged.
For each target and eligible control separately, intersect measured Training positions. Search both fish on
the identical grid of 15-cue windows starting at 1,6,…,36, >=9 shared and >=2 in each third. Score a window
only with raw reductions below zero and own raw late Pre on >=half of shared cues and >=1 per third, and
walk decline >=0.84 combined screening SE. Include every measured reversal in the mean. Score the lesser
of depth below zero and drop below own walk Pre, floored at zero, times a weight rising from 0.5 to 1
with window end. Take the maximum per fish per pair, zero if observed but none qualify, missing if no
common window. Compare maxima by (1 + peers tying or beating target)/(1 + comparable peers), <=.20 and
favorable against a majority of same-series peers, with >=6 peers, >=2 per series, >=3 raw neighbors.
This pairwise score repeats the search, not an exact rank test. Shared scoring masks cannot equalize the
precision of walks fitted on different observations. Also require a positive maximum on the fish's own
available data to count a pairwise win, symmetrically. Show the best own window, which varies by pair.
An episode alone cannot establish Overall. With an independent Test flag it can add Potential overall.
Continuity (review sensitivity) withholds that extension after an observed return to Pre or higher
in both raw and fitted final-five means (>=3 measured). Fewer than three leaves continuity unresolved.
The episode remains visible even if interrupted. An unassessable scan does not supply negative evidence.
Supported is the Test tier if Training passes, Below if definitively outside the subset, else Unknown.
No late Test contribution. No correction across fish, rules or the union with late evidence. No validation.
Influence • For Walk + Guarded, additionally remove each available control day in turn, without replacement.
Rebuild slot medians, fits, neighbors, episode comparisons and calls. These dependent perturbations
diagnose sensitivity to shared references. They are neither independent days of validation nor probabilities.
"""
def csv(table):
    return table.to_csv(index=False, lineterminator='\n').encode()


def authenticate():
    for path, digest in INPUTS.items():
        gate._read(path, digest)
    for folder in (old.DATA, old.VIEW, PICKER):
        meta = v.get(folder/'manifest.json')
        assert meta['status']=='complete' and meta['revision']==folder.name
        assert meta['elapsed_end'] > meta['started_utc']
        for k,h in meta['files'].items():
            gate._read(folder/k,h)
    meta = v.get(old.DATA/'manifest.json')
    assert meta['input_sha256']=={str(gate.RUN/'manifest.json'):gate.MANIFEST_SHA}
    assert meta['source_sha256'][gate.__file__]==OLD_GATE
    for p,h in meta['source_sha256'].items():
        if p != gate.__file__:
            gate._read(Path(p),h)
    assert v.get(PICKER/'manifest.json')['numerical_revision']==gate.RUN.name
    assert v.get(old.VIEW/'manifest.json')['numerical_revision']==old.RUN
    pop = gate.DelayInputs(scope='exploratory')
    roster, trials = pop.roster(), pop.trials()
    pop.require_targets(roster)
    pop.require_trials(trials)
    assert v.get(PICKER/'manifest.json')['order']==roster.label.tolist()
    measured = (trials.raw.notna() & trials.se.notna() & ~trials.shock_overlap_100ms
                & (trials.baseline_tracking>=.9) & (trials.response_tracking>=.9)
                & (trials.baseline_fraction>0) & (trials.response_fraction>0)
                & ~(trials.phase.eq('Training') & (trials.lag_s<30)))
    assert measured.equals(trials.use.notna()) and measured.equals(trials.walk.notna())
    t,f = old.summarize(trials)
    a = roster.set_index('fish').join(f,validate='one_to_one')
    ev,d = old.compare(pop,a,t)
    for key,table in dict(trials=t.drop(columns=['Fish key']),features=a.reset_index(),
                          evidence=ev,decisions=d,summary=old.counts(d)).items():
        assert csv(table)==gate._read(old.DATA/(key+'.csv'),meta['files'][key+'.csv']), key
    assert old.RULE.encode()==(old.DATA/'rule.txt').read_bytes()
    return pop,t,a,d[d.method.eq('Walk')]


def inventory(a):
    parent = v.get(gate.RUN/'manifest.json')['input_sha256']
    def read(path):
        return gate._read(path,parent[str(path)])
    inv = pd.read_csv(BytesIO(read(v.o/'inventory.csv')), keep_default_na=False).set_index(
        'fish',verify_integrity=True)
    audit = pd.read_csv(BytesIO(read(gate.AUDIT)),keep_default_na=False).set_index('fish')
    assert set(inv.index[inv.primary])==set(audit.index) and set(a.index)==set(audit.index[~audit.either])
    assert inv.loc[audit.index,'condition'].equals(audit.condition)
    tables = gate._catalog(parent)
    def catalog(name):
        x = pd.read_csv(BytesIO(tables[name]),sep='\t',keep_default_na=False)
        return x[x['Fish ID'].isin(inv.index)].set_index('Fish ID',verify_integrity=True)
    keys = catalog('fish-catalogue.tsv').loc[inv.index,'Fish key']
    review = catalog('fish-review.tsv')
    assert set(inv.index[inv.broad])<=set(review.index)
    assert review['Fish key'].equals(keys.loc[review.index]) and keys.loc[a.index].equals(a['Fish key'])
    review = review.reindex(inv.index).assign(**{'Fish key':keys})
    for fish,rec in audit.loc[a.index].iterrows():
        run = json.loads(read(Path(rec.execution)))
        assert run['status']=='complete' and not run['stage_errors'] and run['active_recording_ids']==[fish]
        assert run['behavior_clock']=='native-capture-clock-v1' and run['behavior_grid']=='common-700hz-v1'
        assert run['assessment_status']['mode']=='observation_only'
        files = {}
        path,terminal,minimum = saved.audit.pulse_info(inv.loc[fish],files)
        assert files[path]==parent[path] and (path,terminal,minimum)==(
            rec.pulse_table,rec.terminal_ms,rec.min_moving_nodes)
    use = inv[['condition','series','source_experiment','resolved_dose','schedule','primary','broad',
               'current_rule_reasons','current_rule_advisories']].join(review[
               ['Fish key','Review topic','Review note','Processing evidence','Final release']])
    use = use.join(audit[['list22','list25','reason25','Discard reason / scope','Whole fish review',
                           'execution','pulse_table']]).join(a.label)
    use['scope'] = np.select([~use.broad,~use.primary,use.label.isna()],
        ['Outside broad observation pool','Outside 75-fish source roster','On historical list(s)'],
        default='Retained, pending')
    return use.reset_index()


def pre_features(t,a):
    rows = []
    for fish,g in t[t.trial<=14].groupby('fish'):
        x = g.sort_values('trial')
        y,se = x.use.to_numpy(),x.error.to_numpy()
        obs = x.dropna(subset=['use'])
        late = x[x.trial>=10].dropna(subset=['use'])
        row = dict(fish=fish,all_pre_n=len(obs),all_pre_mean=obs.use.mean(),
                   early_pre=obs.use[obs.trial<10].mean(),low_pre=late.low_motion.sum(),
                   all_slope=np.polyfit(obs.trial,obs.use,1)[0] if len(obs)>=2 else np.nan,
                   bout_rms=np.sqrt((late.error**2).mean()))
        if len(late)>=3:
            w,m,var = mix.posterior(y,se,np.arange(5,10),144)
            mean = w@m
            np.testing.assert_allclose(mean,a.at[fish,'PreWalk'],rtol=0,atol=2e-8)
            ci = mix.summarize((w,m,var))
            row.update(walk_var=w@(var+(m-mean)**2),lo=ci['low'],hi=ci['high'],
                       scatter_rms=np.sqrt(w@((stats_nodes(144))**2)))
        rows.append(row)
    x = a.join(pd.DataFrame(rows).set_index('fish'))
    x['lastWalk'] = t[t.trial.between(60,64)].groupby('fish').walk.mean()
    x['return_pre'] = np.select([x.lastN<3,(x.lastWalk>=x.PreWalk)&(x.lastMean>=x.PreMean)],
                                ['Sparse','Returned'],default='No clear return')
    return x


def stats_nodes(n):
    from scipy.special import roots_legendre
    return (roots_legendre(n)[0]+1)*.25


def pre_table(a,mode):
    f = a.copy()
    if mode in ('Open','Walk'):
        f['preok'] = (a.PreN>=3) & (a.slope.abs()<=.08)
    if mode=='Walk':
        f['PreVar'] = a.walk_var
    return f


def windows(shared):
    out=[]
    for start in range(0,36,5):
        use = np.flatnonzero(shared[start:start+15])
        if len(use)>=9 and (np.bincount(use//5,minlength=3)>=2).all():
            out.append((start,start+use))
    return out


def peak(curves,case,opportunities):
    """Use only the supplied measured slots. All ties include ordinary observed histories."""
    raw,err,walk = curves
    best = None
    for start,ix in opportunities:
        y = raw[ix]
        good = y < min(0.,case.PreMean)
        level = walk[ix].mean()
        drop = case.PreWalk-level
        z = drop / np.sqrt(case.PreVar+old.period(y,err[ix])[1])
        repeated = good.sum()*2>=len(ix) and len(set((ix[good]-start)//5))==3
        score = max(0.,min(-level,drop))*(.5+.5*start/35) if repeated and z>=.84 else 0.
        if best is None or score>best['score']:
            best = dict(start=start+1,end=start+15,score=score,level=level,drop=drop,z=z,
                        n=len(ix),hits=int(good.sum()),slots='|'.join(map(str,ix+1)))
    return best


def episodes(a,curves,pop,pre):
    pairs,episodes = [],{}
    peaks = {k:peak(curves[k],r,windows(np.isfinite(curves[k][0])))
             for k,r in a.iterrows() if r.preok}
    for fish,case in a.iterrows():
        raw = curves[fish][0]
        full = windows(np.isfinite(raw))
        best = peaks.get(fish)
        peers = a.loc[a.condition.eq('Control') & (a.index!=fish) & a.preok]
        pop.require_controls(fish,peers.index)
        records = []
        if best:
            for peer,other in peers.iterrows():
                choices = windows(np.isfinite(raw) & np.isfinite(curves[peer][0]))
                if not choices:
                    continue
                focal = peak(curves[fish],case,choices)
                ctrl = peak(curves[peer],other,choices)
                rec = dict(fish=fish,pre=pre,peer=peer,series=other.series,day=other.day,
                           near=abs(case.PreMean-other.PreMean)<=.15,windows=len(choices),
                           wins=pair_win(focal,ctrl,best,peaks[peer]),
                           full_target=best['score'],full_peer=peaks[peer]['score'],
                           **{'target_'+k:v for k,v in focal.items()},
                           **{'peer_'+k:v for k,v in ctrl.items()})
                records.append(rec)
                pairs.append(rec)
        for omit in (False,True):
            subset = [r for r in records if not omit or r['day']!=case.day]
            ids = [r['peer'] for r in subset]
            pop.require_controls(fish,ids)
            episodes[fish,omit] = dict(fish=fish,label=case.label,pre=pre,omit=omit,
                opportunities=len(full),**episode_grade(subset,case.series),**(best or {}))
    return episodes,pairs


def episode_grade(subset,series):
    n = len(subset)
    wins = sum(r['wins'] for r in subset)
    same = [r for r in subset if r['series']==series]
    rank = (1+n-wins)/(n+1) if n else np.nan
    near = sum(r['near'] for r in subset)
    ok = n>=6 and min(len(same),n-len(same))>=2 and near>=3
    same_wins = sum(r['wins'] for r in same)
    flag = rank<=.20 and 2*same_wins>len(same)
    return dict(peers=n,members='|'.join(r['peer'] for r in subset),wins=wins,rank=rank,
                same_n=len(same),same_wins=same_wins,neighbors=near,
                Episode=('Potential' if flag else 'Below') if ok else 'Unknown')


def pair_win(focal,ctrl,own,other):
    return own['score']>0 and focal['score']>(ctrl['score'] if other['score']>0 else 0.)


def phase_scores(a,fish,ids,hits,pop,omit,phase):
    row = old.assess(a,fish,ids,'Walk',phase,hits,pop,omit)
    case = a.loc[fish]
    if row['grade']=='Unknown':
        if not case.preok:
            row['reason'] = ('Sparse late Pre' if case.PreN<3 else 'Late Pre drift'
                             if abs(case.slope)>.08 else 'Late Pre SD veto')
        return row
    ref = a.loc[row['members'].split('|')]
    cols = {'Together':['TrainingWalk','TestWalk'],'Rapid':['TrainingWalk','FirstMean']}.get(
        phase,[phase+'Walk'])
    y = ref[cols].mean(axis=1).to_numpy()
    level,drop = row['level'],row['drop']
    changes = ref.PreWalk.to_numpy()-y
    same = ref.series.eq(case.series).to_numpy()
    lo,hi = ref.PreWalk[same].min(),ref.PreWalk[same].max()
    outside = not (lo<=case.PreWalk<=hi)
    design = np.column_stack((np.ones(len(y)),ref.series==2024))
    point = np.array([1.,case.series==2024])
    def tail(values,value):
        pred,sd,_ = old.predict(design,values,point)
        return stats.t.cdf((value-pred)/sd,len(y)-2) if sd>1e-10 else np.nan
    ltail,dtail = tail(y,level),tail(-changes,-drop)
    penalty = 2 if phase in ('Together','Rapid') else 1
    row.update(same_min=lo,same_max=hi,same_n=int(same.sum()),outside=outside,
               pool_min=ref.PreWalk.min(),pool_max=ref.PreWalk.max(),
               level_rank=(1+sum(y<=level))/(len(y)+1),
               drop_rank=(1+sum(changes>=drop))/(len(y)+1),
               series_ok=bool(level<np.median(y[same]) and drop>np.median(changes[same])),
               series_level=ltail,series_drop=dtail,series_tail=np.minimum(1,penalty*np.maximum(ltail,dtail)))
    return row


def decision(row,method):
    if row['grade']=='Unknown':
        return 'Unknown',row['reason']
    if method=='Adjusted' or (method=='Guarded' and not row['outside']):
        return row['grade'],row['reason']
    is_rank = method!='Series'
    tail = row['rank' if is_rank else 'series_tail']
    direction = row['repeated'] and row['below_both']
    if direction and method=='Guarded' and not row['series_ok']:
        return 'Below','Outside Pre range and weak within series'
    tier = old.grade(tail,row['z'],direction)
    if tier=='Strong' and row['outside']:
        return 'Potential','Outside series Pre range, capped'
    if tier in YES:
        return tier,('Outside series Pre range, ranks' if method=='Guarded' else 'Supported')
    reason = ('Control ranks or own drop' if is_rank else 'Series tails or own drop')
    return tier,reason if direction else row['reason']


def combine(grades,episode,timing,ending):
    test,late,joint,rapid = (grades[k] for k in ['Test','Training','Together','Rapid'])
    overall = old.overall(test,late,joint,rapid)
    train = late
    if timing!='Late' and late not in YES and episode in YES:
        train = 'Potential'
        if timing=='Continuity' and ending!='No clear return':
            train = late if ending=='Returned' else 'Unknown'
        if test in YES and train in YES and overall not in YES:
            overall = 'Potential'
        elif overall=='Below' and train!='Below':
            overall = 'Unknown'
    if timing!='Late' and late=='Below' and episode=='Unknown':
        train = 'Unknown'
        if overall=='Below':
            overall = 'Unknown'
    both = test in YES and train in YES
    support = test if both else 'Below' if 'Below' in (test,train) else 'Unknown'
    routes = []
    if both:
        routes.append('Test + late' if late in YES else 'Test + episode')
    if joint in YES:
        routes.append('Joint periods')
    if rapid in YES:
        routes.append('Late + Test 1')
    if timing=='Continuity' and episode in YES and late not in YES and train not in YES:
        routes.append(('Test alone · ' if test in YES else '')+
                      ('Interrupted episode' if ending=='Returned' else 'Late unresolved'))
    if not routes:
        routes = ['Test alone' if test in YES else ('Late alone' if late in YES else 'Episode alone')
                  if train in YES else 'Below both' if overall=='Below' else 'Insufficient evidence']
    return dict(Overall=overall,Training=train,Test=test,Supported=support,Together=joint,Rapid=rapid,
                Late=late,Episode=episode,route=' / '.join(routes),corroborated=both,
                both_assessed='Unknown' not in (train,test))


def compare(pop,t,a):
    raw = t.pivot(index='fish',columns='trial',values='use')
    curves = {k:x.sort_values('trial')[['use','error','walk']].values.T
              for k,x in t[t.phase.eq('Training')].groupby('fish')}
    details, decisions, searches, pairs = [],[],[],[]
    for pre in PRES:
        f = pre_table(a,pre)
        ep,pr = episodes(f,curves,pop,pre)
        pairs.extend(pr)
        searches.extend(ep.values())
        for omit in (False,True):
            for fish,case in f.iterrows():
                ids = f.index[f.condition.eq('Control') & (f.index!=fish) &
                              (f.day.ne(case.day) if omit else True)]
                pop.require_controls(fish,ids)
                hits = old.support(f,raw,fish,ids)
                rows = {k:phase_scores(f,fish,ids,hits,pop,omit,k) for k in PHASES}
                for ref in REFERENCES:
                    grades = {}
                    for phase,row in rows.items():
                        grade,why = decision(row,ref)
                        if phase=='Rapid' and grades['Training']!='Strong':
                            grade = 'Unknown' if grades['Training']=='Unknown' else 'Below'
                            why = 'Requires Strong late Training'
                        grades[phase] = grade
                        row[ref] = grade
                        row[ref+'_reason'] = why
                    for timing in TIMINGS:
                        result = combine(grades,ep[fish,omit]['Episode'],timing,case.return_pre)
                        decisions.append(dict(fish=fish,label=case.label,condition=case.condition,
                            pre=pre,reference=ref,timing=timing,omit=omit,
                            method='-'.join((pre,ref,timing)),ending=case.return_pre,**result))
                details.extend([dict(row,pre_rule=pre,slot_pool='|'.join(ids)) for row in rows.values()])
    return tuple(map(pd.DataFrame,(decisions,details,searches,pairs)))


def influence(pop,t,a,pairs,d):
    raw = t.pivot(index='fish',columns='trial',values='use')
    f = pre_table(a,'Walk')
    by_day = []
    for fish,case in f.iterrows():
        pool = f[f.condition.eq('Control') & (f.index!=fish)]
        comparisons = pairs[(pairs.pre=='Walk') & (pairs.fish==fish)]
        for day in sorted(pool.day.unique()):
            ids = pool.index[pool.day!=day]
            pop.require_controls(fish,ids)
            ep = episode_grade(comparisons[comparisons.day!=day].to_dict('records'),case.series)
            pop.require_controls(fish,ep['members'].split('|') if ep['members'] else [])
            hits = old.support(f,raw,fish,ids)
            grades,counts = {},{}
            for phase in PHASES:
                row = phase_scores(f,fish,ids,hits,pop,True,phase)
                grades[phase] = decision(row,'Guarded')[0]
                counts[phase+'_n'] = row['peers']
            if grades['Training']!='Strong':
                grades['Rapid'] = 'Unknown' if grades['Training']=='Unknown' else 'Below'
            for timing in TIMINGS:
                result = combine(grades,ep['Episode'],timing,case.return_pre)
                if day==case.day:
                    check = d[(d.fish==fish)&d.omit&(d.method=='Walk-Guarded-'+timing)].iloc[0]
                    assert all(check[k]==result[k] for k in FIELDS)
                by_day.append(dict(fish=fish,label=case.label,drop_day=day,timing=timing,
                    dropped='|'.join(pool.label[pool.day==day]),members='|'.join(ids),
                    episode_rank=ep['rank'],**counts,**result))
    return pd.DataFrame(by_day)


def check_replay(d,baseline):
    for ref,omit,scenario in [('Adjusted',False,'Main'),('Adjusted',True,'Day out'),('Ranks',False,'Ranks')]:
        cols = ['label','condition','Overall','Training','Test','Together','Rapid','corroborated','both_assessed']
        x = d[(d.method=='Fixed-'+ref+'-Late') & (d.omit==omit)]
        y = baseline[baseline.scenario.eq(scenario)]
        pd.testing.assert_frame_equal(x.set_index('fish')[cols].sort_index(),
                                      y.set_index('fish')[cols].sort_index())
    assert len(d)==34*2*len(PRES)*len(REFERENCES)*len(TIMINGS)
    assert d.groupby(['fish','pre','reference','omit']).Test.nunique().max()==1


def summarize(d):
    rows,changes = [],[]
    base = d[d.method.eq(DEFAULT)&~d.omit].set_index('fish',verify_integrity=True)
    for (method,omit,arm),x in d.groupby(['method','omit','condition'],sort=False):
        assert x.fish.is_unique and set(x.fish)==set(base.index[base.condition==arm])
        for stage in FIELDS:
            y = x.set_index('fish')[stage]
            orig = base.loc[y.index,stage]
            known = (orig!='Unknown') & (y!='Unknown')
            meta = dict(method=method,omit=omit,condition=arm,stage=stage)
            counts = {tier:int((y==tier).sum()) for tier in old.TIERS}
            assert sum(counts.values())==len(y)
            rows.append(dict(**meta,total=len(y),**counts,
                ids='|'.join(sorted(x.loc[x[stage].isin(YES),'label'])),common=int(known.sum()),
                common_before=int((orig.isin(YES)&known).sum()),common_after=int((y.isin(YES)&known).sum()),
                changed=int((y!=orig).sum()),both_assessed=int(x.both_assessed.sum())))
            for (before,after),group in x.assign(before=orig.to_numpy()).groupby(['before',stage]):
                changes.append(dict(**meta,before=before,after=after,n=len(group),
                                    labels='|'.join(sorted(group.label))))
    return pd.DataFrame(rows),pd.DataFrame(changes)


def publish(folder,files,meta):
    assert folder in (DATA,VIEW) and folder.name==RUN and folder.parent.resolve(strict=True)==folder.parent
    assert v.git('rev-parse','HEAD')==meta['head']
    for path,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        assert v.sha(path)==h,path
    folder.mkdir()
    for name,payload in files.items():
        with (folder/name).open('xb') as f:
            f.write(payload)
        assert (folder/name).read_bytes()==payload
    path = folder/'manifest.json'
    meta.update(files={name:v.sha(folder/name) for name in files},elapsed_end=old.r.START(),
                status='complete',revision=RUN)
    with path.open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    assert v.get(path)==meta
    print(folder,v.sha(path),flush=True)


def main(write=False):
    assert __debug__ and Path.cwd()==v.root and (not write or not DATA.exists())
    meta = saved.base()
    sources = [Path(m.__file__) for m in (old,gate,saved,saved.audit,v,mix,old.r)]
    sources += [v.root/'uv.lock',Path(__file__),TEST,v.root/'tests/test_figure3_population.py',
                v.root/'tests/test_compare_retained.py']
    meta.update(input_sha256={str(k):h for k,h in INPUTS.items()},
                source_sha256={str(p):v.sha(p) for p in sources},
                scope=RULE,previous_reader=OLD_GATE,previous_rule=old.RULE,
                lineage=f'Reverified original inputs and {gate.CATALOG.name} extension of v01. Same masks and walks.')
    pop,t,a,baseline = authenticate()
    inv = inventory(a)
    a = pre_features(t,a)
    d,e,s,pairs = compare(pop,t,a)
    check_replay(d,baseline)
    counts,changes = summarize(d)
    checks = influence(pop,t,a,pairs,d)
    review = v.get(EXPORT)
    assert review['source']==gate.MANIFEST_SHA and review['version']==PICKER.name
    ratings = {k:x['rating'] for k,x in review['reviews'].items() if x['rating']!='new'}
    assert set(ratings)==set(a.label[a.condition.eq('Delay')])
    fish = a.assign(original_rating=a.label.map(ratings)).reset_index()
    files = {name+'.csv':csv(table) for name,table in dict(decisions=d,evidence=e,features=fish,
             summary=counts,transitions=changes,episodes=s,comparisons=pairs,inventory=inv,influence=checks,
             coverage=t.groupby(['condition','phase','reason']).size().reset_index(name='slots')).items()}
    print(counts.query("not omit and stage=='Overall' and method=='Walk-Guarded-Scan'").to_string(index=False))
    print(checks.query("timing=='Scan'").groupby(['label','Overall']).size().unstack(fill_value=0))
    if write:
        suite = unittest.defaultTestLoader.loadTestsFromNames(
            ['tests.test_figure3_population','tests.test_compare_retained','tests.test_walk_evidence'])
        results = unittest.TextTestRunner().run(suite)
        assert results.wasSuccessful() and results.testsRun>16
        meta.update(checks=dict(tests=results.testsRun,roster=len(a),recordings=len(inv),trials=len(t),
                    baseline='All five v02 CSVs identical byte for byte and fixed Walk phases reproduced',
                    decisions=len(d),periods=len(e),paired_searches=len(pairs),historical_lists='Both verified'))
        files.update({'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),
                      'population.py':Path(gate.__file__).read_bytes(),'rule.txt':(RULE+'\n'+old.RULE).encode()})
        publish(DATA,files,meta)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    with threadpool_limits(limits=1):
        main(parser.parse_args().publish)
