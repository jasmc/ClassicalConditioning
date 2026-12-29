"""Fixed decision comparison on checked Figure 3 exploratory Delay histories."""
from pathlib import Path
import json
import os
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import population as gate, retained_walk as saved

v, r = saved.v, saved.r
RUN = 'delay-vigor-methods-20261229-v02'
DATA, VIEW = v.db / RUN, saved.VIEW.parent / RUN
TEST = v.root / 'tests/test_compare_retained.py'
METHODS = ['Mean', 'Walk', 'Median', 'Rolling']
TIERS = ['Strong', 'Potential', 'Below', 'Unknown']
YES = TIERS[:2]
SLOTS = {'Pre':(10,14), 'Training':(55,64), 'Test':(65,69), 'First':(65,65)}
RULE = """Exploratory Delay vigor comparison. No primary cohort, method selection, inference of learning or paper labels.
Before scoring, keep the checked provisional fish absent from both historical lists, including unclassified cases.
Use the retained study's use/error slots. Cue minus immediate baseline median ln positive angular speed during movement.
100 ms margins, >=90% valid tracking per side, movement on both sides, paired bout SE, no unrelated overlap.
Training only: prior US onset to CS >=30 s. <10% swimming on either side is a warning. A missing slot earns no support.
Pre, Training, Tests 1-5 and Tests 6-30 are separate. Compare the observed mean, observed median,
mean retained individual walk on measured slots and mean rolling median on those same slots.
Rolling uses +/-2 scheduled slots within segment, measured center only, original point if <3 valid in window.
Use all Pre visually, anchor CS10-14 (>=3 measured, raw SD<=.20, |slope|<=.08 log units/cue).
Training last 10 CS55-64 (>=6 including >=2 final five). Test CS65-69 (>=3 including >=2 first three).
Identical fixed measured-direction checks. Require >=2 initial three Test reductions or >=3 in final ten
Training including >=2 final five and a net measured drop in the last five. A reduction is below both raw own late
Pre mean and same-slot median of >=3 other measured unpaired controls in the pool. Reversals stay in period estimates.
Estimate a new control period value from eligible control fish with stable Pre and window coverage, one row per fish,
OLS with intercept, own method's late Pre and series indicator. Require >=6 peers, >=2 per series,
>=3 within .15 ln of focal raw late Pre. Same days allowed, repeat excluding the whole day.
Never use a focal control itself. Individual Student lower tail with residual SD * sqrt(1+leverage), n-3 df.
Check level below unadjusted control median and own Pre, repeated observations, predictive tail <=.05 and
drop >=1.645 raw SE units for Strong, <=.20 and >=.84 for Potential. Otherwise Below or, if missing support, Unknown.
Shared raw precision penalty uses max(sample variance, mean squared bout SE)/n per period, sum across periods.
This is a screening scale for all representations, not an estimator-specific SE, significance or a calibrated probability.
Rank sensitivity replaces predictive tail with (1+# peers as low or lower)/(1+n) on level and change, taking the larger.
Test alone never accesses Training. Corroborated = Test Strong/Potential plus late Training Strong/Potential.
Overall includes corroborated and two additional joint routes. For concordant evidence use the average of late Training
and early Test summaries. For rapid fading use late Training and measured Test 1 with equal weights, requiring
Strong Training and an observed Test 1 drop of >=1 raw SE below own Pre and also below controls. Each component
must decline vs own Pre and be below the peer median. Joint control predictions use the same pairs of periods in
each reference fish. Shared Pre variance enters once. Double each joint tail for the two opportunities.
Overall Strong if Strong Test corroborated or a Strong joint route. Potential if weaker corroboration or joint.
Below only for adequately measured negatives in both phases with no unresolved eligible joint comparison.
Other one-phase or insufficient histories remain Unknown. These are development labels with no multiplicity
control over methods or fish. No claim of extinction. Held-out days and ranks are checks, not independent validation.
"""


def roll(y):
    val = pd.Series(y)
    median = val.rolling(5, center=True, min_periods=3).median()
    return median.fillna(val).where(val.notna()).to_numpy()


def period(y, err):
    ok = np.isfinite(y)
    n = ok.sum()
    if not n:
        return np.nan, np.nan
    var = np.var(y[ok], ddof=1) if n > 1 else 0.
    return y[ok].mean(), max(var, np.mean(err[ok]**2)) / n


def summarize(t):
    t = t.sort_values(['label', 'trial']).copy()
    t['rolling'] = t.groupby(['fish','phase']).use.transform(roll)
    assert t['rolling'].notna().equals(t.use.notna()) and t.walk.notna().equals(t.use.notna())
    summary = []
    for fish, a in t.groupby('fish'):
        x = a.set_index('trial')
        s = dict(fish=fish)
        for k, (lo, hi) in SLOTS.items():
            w = x.loc[lo:hi].dropna(subset=['use'])
            s[k+'N'] = len(w)
            s[k+'Mean'], s[k+'Var'] = period(w.use.values, w.error.values)
            s[k+'Median'] = w.use.median()
            s[k+'Walk'] = w.walk.mean()
            s[k+'Rolling'] = w['rolling'].mean()
            if k == 'Pre':
                s['slope'] = np.polyfit(w.index, w.use, 1)[0] if len(w)>1 else np.nan
                s['sd'] = w.use.std()
        s['lastN'] = x.loc[60:64].use.count()
        s['lastMean'] = x.loc[60:64].use.mean()
        s['earlyN'] = x.loc[65:67].use.count()
        summary.append(s)
    f = pd.DataFrame(summary).set_index('fish')
    f['preok'] = (f.PreN>=3) & (f.sd<=.20) & (f.slope.abs()<=.08)
    f['Training'] = (f.TrainingN>=6) & (f.lastN>=2)
    f['Test'] = (f.TestN>=3) & (f.earlyN>=2)
    f['First'] = f.FirstN.eq(1)
    f['Together'] = f.Training & f.Test
    f['Rapid'] = f.Training & f.First
    return t, f


def predict(x, y, focal):
    """OLS control prediction for one new individual. No response-group predictor."""
    if len(y)<=x.shape[1] or np.linalg.matrix_rank(x)<x.shape[1]:
        return np.nan, np.nan, np.nan
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    h = focal @ np.linalg.solve(x.T @ x, focal)
    sd = np.sqrt(((y-x@beta)**2).sum()/(len(y)-len(beta)) * (1+h))
    return float(focal @ beta), float(sd), float(h)


def grade(tail, z, direction):
    if not np.isfinite(tail+z):
        return 'Unknown'
    if direction and tail<=.05 and z>=1.645:
        return 'Strong'
    if direction and tail<=.20 and z>=.84:
        return 'Potential'
    return 'Below'


def overall(test, train, joint, rapid):
    both = test in YES and train in YES
    if (both and test=='Strong') or 'Strong' in (joint,rapid):
        return 'Strong'
    if both or joint in YES or rapid in YES:
        return 'Potential'
    if test==train=='Below' and 'Unknown' not in (joint,rapid):
        return 'Below'
    return 'Unknown'


def support(a, raw, fish, ids):
    base = a.at[fish,'PreMean']
    controls = raw.loc[ids]
    center = controls.median().where(controls.count()>=3)
    good = raw.loc[fish].lt(base) & raw.loc[fish].lt(center)
    return dict(test_hits=int(good.loc[65:67].sum()), train_hits=int(good.loc[55:64].sum()),
                end_hits=int(good.loc[60:64].sum()), first_hit=bool(good.loc[65]),
                test_comparable=int((center.notna() & raw.loc[fish].notna()).loc[65:67].sum()),
                train_comparable=int((center.notna() & raw.loc[fish].notna()).loc[55:64].sum()),
                end_comparable=int((center.notna() & raw.loc[fish].notna()).loc[60:64].sum()),
                first_comparable=bool(np.isfinite(center.at[65])))


def assess(a, fish, ids, method, phase, hits, gatekeeper, day_out):
    case = a.loc[fish]
    pool = a.loc[ids]
    ref = pool.loc[pool.preok & pool[phase]]
    gatekeeper.require_controls(fish,ref.index)
    rec = dict(fish=fish,label=case.label,condition=case.condition,phase=phase,method=method,
               day_out=day_out,peers=len(ref),members='|'.join(ref.index),
               neighbors=int(ref.PreMean.sub(case.PreMean).abs().le(.15).sum()),
               grade='Unknown',rank_grade='Unknown',reason='',**hits)
    def fail(reason):
        rec['reason'] = reason
        return rec
    if not case.preok:
        return fail('Sparse late Pre' if case.PreN<3 else 'Variable or drifting late Pre')
    if not case[phase]:
        return fail('Too few measured cues')
    if len(ref)<6 or ref.series.value_counts().reindex([2022,2024],fill_value=0).min()<2:
        return fail('Too few reference controls')
    if rec['neighbors']<3:
        return fail('Too few similar Pre responses')
    together = phase in ('Together','Rapid')
    periods = {'Together':['Training','Test'], 'Rapid':['Training','First']}.get(phase,[phase])
    if 'Training' in periods and (hits['train_comparable']<3 or hits['end_comparable']<2):
        return fail('Insufficient late control slots')
    if 'Test' in periods and hits['test_comparable']<2:
        return fail('Insufficient early control slots')
    if 'First' in periods and not hits['first_comparable']:
        return fail('Test 1 lacks reference')
    pre = 'Pre'+method
    cols = [k+method if k!='First' else 'FirstMean' for k in periods]
    y = ref[cols].mean(axis=1).values
    focal = float(case[cols].mean())
    variance = case.PreVar + sum(case[k+'Var'] for k in periods)/len(cols)**2
    own = case[pre]-focal
    z = own/np.sqrt(variance)
    design = np.column_stack((np.ones(len(ref)),ref[pre],ref.series==2024))
    point = np.array([1.,case[pre],case.series==2024],float)
    predicted, sd, leverage = predict(design,y,point)
    if not np.isfinite(sd) or sd<1.e-10:
        return fail('Unresolved control fit')
    tail = stats.t.cdf((focal-predicted)/sd,len(ref)-3)
    rank = max(1+sum(y<=focal),1+sum((ref[pre].values-y)>=own))/(len(y)+1)
    if together:
        tail, rank = min(1.,2*tail),min(1.,2*rank)
    repeated = True
    if 'Training' in periods:
        repeated &= hits['train_hits']>=3 and hits['end_hits']>=2 and case.lastMean<case.PreMean
    if 'Test' in periods:
        repeated &= hits['test_hits']>=2
    if 'First' in periods:
        repeated &= hits['first_hit'] and (case.PreMean-case.FirstMean)>=np.sqrt(case.PreVar+case.FirstVar)
    decline = all(case[c]<case[pre] and case[c]<ref[c].median() for c in cols)
    direction = repeated and decline
    tier = grade(tail,z,direction)
    reason = ('Insufficient measured persistence' if not repeated else
              'Not below both comparisons' if not decline else
              'Control tail or own drop below criterion' if tier=='Below' else 'Supported')
    rec.update(grade=tier,rank_grade=grade(rank,z,direction),reason=reason,
               pre=case[pre],level=focal,drop=own,control_median=float(np.median(y)),
               prediction=predicted,prediction_sd=sd,leverage=leverage,tail=tail,rank=rank,
               z=z,repeated=bool(repeated),below_both=bool(decline))
    return rec


def compare(pop, a, t):
    raw = t.pivot(index='fish',columns='trial',values='use')
    details, decisions = [], []
    for day_out in (False,True):
        for fish,case in a.iterrows():
            ids = a.index[a.condition.eq('Control') & (a.index!=fish) &
                          (~a.day.eq(case.day) if day_out else True)]
            pop.require_controls(fish,ids)
            hits = support(a,raw,fish,ids)
            for method in METHODS:
                rows = {k:assess(a,fish,ids,method,k,hits,pop,day_out)
                        for k in ('Test','Training','Together','Rapid')}
                for field in ('grade','rank_grade'):
                    if rows['Training'][field]!='Strong':
                        rows['Rapid'][field] = 'Unknown' if rows['Training'][field]=='Unknown' else 'Below'
                        if field=='grade':
                            rows['Rapid']['reason']='Requires strong late Training'
                details.extend(rows.values())
                for field in ('grade','rank_grade'):
                    if day_out and field=='rank_grade':
                        continue
                    test,train,joint,rapid = (item[field] for item in rows.values())
                    paired = test in YES and train in YES
                    status = overall(test,train,joint,rapid)
                    how = []
                    if paired:
                        how.append('Test + Training')
                    if joint in YES:
                        how.append('Joint periods')
                    if rapid in YES:
                        how.append('Training + Test 1')
                    if not how:
                        if test in YES or train in YES:
                            how.append('Test only' if test in YES else 'Training only')
                        elif status=='Below':
                            how.append('Below both rules')
                        else:
                            how.append(next((row['reason'] for row in rows.values()
                                             if row[field]=='Unknown'),'Insufficient support'))
                    decisions.append(dict(fish=fish,label=case.label,code=case.code,condition=case.condition,
                        method=method,scenario='Day out' if day_out else 'Ranks' if field=='rank_grade' else 'Main',
                        Test=test,Training=train,Together=joint,Rapid=rapid,Overall=status,
                        corroborated=paired,route=' / '.join(how),
                        both_assessed='Unknown' not in (test,train)))
    return pd.DataFrame(details),pd.DataFrame(decisions)


def counts(d):
    records=[]
    for (scenario,method,arm),x in d.groupby(['scenario','method','condition'],sort=False):
        assert x.fish.is_unique and len(x)==(19 if arm=='Delay' else 15)
        row = dict(scenario=scenario,method=method,condition=arm,total=len(x),
                   corroborated=x.corroborated.sum(),both_assessed=x.both_assessed.sum())
        for field in ['Overall','Test','Training','Together','Rapid']:
            for k in TIERS:
                row[field+'_'+k]=x[field].eq(k).sum()
            assert sum(row[field+'_'+k] for k in TIERS)==len(x)
        row['strong_ids']='|'.join(sorted(x.label[x.Overall.eq('Strong')]))
        row['potential_ids']='|'.join(sorted(x.label[x.Overall.eq('Potential')]))
        records.append(row)
    return pd.DataFrame(records)


def publish(folder, files, metadata):
    """Derive identity from this comparison, never the upstream walk version."""
    assert folder.name == RUN and folder.parent.resolve(strict=True)==folder.parent
    folder.mkdir()
    for name,payload in files.items():
        with (folder/name).open('xb') as f:
            f.write(payload)
        assert (folder/name).read_bytes()==payload
    path = folder/'manifest.json'
    record = dict(metadata, files={name:v.sha(folder/name) for name in files},
                  elapsed_end=r.START(), status='complete', revision=folder.name)
    with path.open('x',encoding='utf8') as f:
        json.dump(record,f,indent=2)
    assert v.get(path)==record and v.get(path)['revision']==RUN
    print(folder,v.sha(path),flush=True)


def main():
    assert Path.cwd()==v.root and __debug__ and not DATA.exists()
    assert DATA.parent.resolve(strict=True)==DATA.parent
    meta = saved.base()
    sources = [Path(__file__),TEST,Path(gate.__file__),Path(saved.__file__),v.root/'uv.lock']
    meta.update(source_sha256={str(p):v.sha(p) for p in sources},
                input_sha256={str(gate.RUN/'manifest.json'):gate.MANIFEST_SHA},scope=RULE,
                uncertainty='Development screens only. Prediction ignores day clustering in the main estimate. '
                'Measurement precision uses observed windows. Correlated fitted slots never count as repetitions.',
                command=sys.orig_argv)
    suite = unittest.defaultTestLoader.discover(str(TEST.parent),pattern=TEST.name)
    results = unittest.TextTestRunner().run(suite)
    assert results.wasSuccessful() and results.testsRun>0
    pop = gate.DelayInputs(scope='exploratory')
    roster, trials = pop.roster(),pop.trials()
    pop.require_targets(roster)
    pop.require_trials(trials)
    t, feat = summarize(trials)
    a = roster.set_index('fish').join(feat,validate='one_to_one')
    stats_table, decisions = compare(pop,a,t)
    summary = counts(decisions)
    assert len(decisions)==len(a)*len(METHODS)*3 and len(stats_table)==len(a)*len(METHODS)*8
    for row in stats_table.itertuples():
        pop.require_controls(row.fish,row.members.split('|') if row.members else [])
    meta.update(checks=dict(tests=results.testsRun,roster=len(roster),trials=len(t),
                            decisions=len(decisions),period_records=len(stats_table)))
    files = {k+'.csv':x.to_csv(index=False,lineterminator='\n').encode() for k,x in {
        'summary':summary,'decisions':decisions,'evidence':stats_table,'features':a.reset_index(),
        'trials':t.drop(columns=['Fish key'])}.items()}
    files.update({'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),
                  'rule.txt':RULE.encode()})
    for path,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        assert v.sha(path)==h
    assert v.git('rev-parse','HEAD')==meta['head']
    prior = DATA.with_name(RUN.removesuffix('02')+'01')
    prior_sha = '3d6c56d6c5ee56ae92f1a045eda63a3d678ea52fc2de578561030d363ef06995'
    assert v.sha(prior/'manifest.json') == prior_sha
    for key in files:
        if key.endswith('.csv') or key=='rule.txt':
            assert files[key]==(prior/key).read_bytes(),key
    meta.update(supersedes=dict(folder=prior.name,manifest_sha256=prior_sha,
                reason='The earlier manifest named the walk input as revision. All numeric tables and rule identical.'))
    publish(DATA,files,meta)
    print(summary.query('scenario=="Main"').iloc[:,:10].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
