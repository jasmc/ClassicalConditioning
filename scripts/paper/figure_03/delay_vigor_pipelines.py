"""Figure 3. Fixed-period comparison using authenticated, per-fish fitted curves."""
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from scripts.paper.figure_03 import vigor_reconstruction as r
from scripts.paper.figure_03.delay_dynamics import calibration as cal

p = r.v
RUN = 'delay-vigor-pipelines-20261229-v01'
DATA, VIEW = p.db / RUN, p.study.parent / RUN
TEST = p.root / 'tests/test_delay_vigor_pipelines.py'
CAL = p.src / 'calibration'
METHODS = r.METHODS
SCENARIOS = {  # saved curves, statistical check, remove target day from empirical reference
    'Primary': ('Main', 'Pooled', False),
    'Day out': ('Main', 'Day out', True),
    'Equal Test weights': ('Main', 'Equal weight', False),
    'Single bouts': ('Single', 'Include single bouts', False),
    '10% for curves': ('10 percent', 'Pooled', False),
    'Overlap only': ('Overlap only', 'Pooled', False),
    '45 s': ('45 s', 'Pooled', False),
    'Common slots': ('Main', 'Pooled', False),
}
RULE = """Development screen for clear expression. No model selection, true labels or publication inference.
Use the 24 December provisional Delay roster in the reconstruction and pooled Test runs.
One set of rules for both groups. Keep schedule exception in denominator. Positive log
angular speed medians within bouts pooled over time, cue minus immediate baseline.
100 ms margins, at least 90% tracking, exclude unrelated US overlaps. No vigor from silence.
Main curves require finite whole-bout SE. Training only, use the saved exploratory
30 s from prior US onset to CS. Low swimming time below 10% is a warning, no veto.
Four independent curve segments. Fixed late Pre CS10-14, late Training CS60-64,
early Test CS65-67. Test curves can use Tests 1-5. A block for Tests 1-5 is constant.
Use only curve positions with an eligible measured contrast. A mean of fitted logs in
each fixed period requires at least 3, 3 and 2 positions respectively. No scan.
For each endpoint separately require measured Pre support (at least 3, SD <= .20 and
absolute slope <= .08), standard schedule and >=5 similar unpaired peers with the
same support and adequate observations for that method. Omit focal fish throughout.
Align 2022 and 2024 to the target series with the difference of medians of eligible
unpaired fish's raw window means per period (at least 3 fish in each series, otherwise
same series only). Match raw late Pre means within .10 log units. Same day allowed.
Both the fitted endpoint level and endpoint minus fitted late Pre must rank in the
lowest fifth of comparable peers. (1 + number as low or lower)/(1 + N) for each.
Ties count against. Require a fitted drop and at least two observed responses below
both raw own Pre and the aligned raw median of at least three eligible peers at that slot.
These are descriptive screens, not calibrated p-values. Gaps may differ across fish.
Check early evidence against the saved pooled fixed Test 1-3 screen, which uses
partial records and an individual prediction conditional on late Pre. Strong requires
its upper tier (repetition, supported Pre, tail <= .05 and drop >= 1.645 SE) and the
curve screen. Additional needs both curve and lower pooled tier including its exception.
Unclassified if either part cannot assess. Other cases miss this deliberately strict
rule. Priority = strong Test plus separate late Training support. Never promote Test
using Training. Show the separate historical-style joint scan and broader Training
search as secondary screens, not routes into the priority count. Same data throughout.
Sensitivity repeats with existing alternatives. Single-bout SE .35 is a stress test.
10% changes curve inputs only. Equal weights affect the pooled statistical check only.
Common slots keeps fitted estimates only on positions available to all six methods.
Refit no curves here. Intervals for zero control flags only illustrate independent
binomial uncertainty and omit shared references, day clustering and method selection.
"""
BIND = {
    r.DATA: 'b0a2b5c86c3de2fdfcd6c84b2c9a01f0d3fb1d9794f5a66381a79f491a335689',
    r.pooled.DATA: 'fe9892150f9f08a00ab4cf1c89088a166b39d407cd67afd3d301d4a11cde39b9',
    CAL: '72130dcc7d5109220c45e81bdc3df5092dba546a74f3e7f73a1917a0d368eb79',
}


def verified():
    assert Path.cwd() == p.root == p.root.resolve() and __debug__
    files, meta = {}, {}
    for folder, digest in BIND.items():
        path = folder / 'manifest.json'
        assert p.sha(path) == digest
        files[str(path)] = digest
        m = meta[folder] = p.get(path)
        if folder != CAL:
            assert m['status'] == 'complete' and m['completed_utc'] and m['revision'] == folder.name
        else:
            assert m['elapsed_s'] > 0 and m['stage'] == 'calibration'
        for name, value in m['files'].items():
            f = folder / name
            if f.parent == folder and 'private' not in f.name and f.suffix in ('.csv', '.py', '.txt', '.json'):
                if f.name == 'review.csv':
                    continue
                assert p.sha(f) == value, f
                files[str(f)] = value
    parent = meta[r.DATA]
    assert p.sha(r.__file__) == p.sha(r.DATA/'producer.py')
    for f, h in parent['source_sha256'].items():
        assert p.sha(f) == h, f
    for f, h in parent['input_sha256'].items():
        assert p.sha(f) == h, f
    for f in (p.q/'manifest.json', p.o/'manifest.json'):
        assert meta[CAL]['bindings'][str(f)] == parent['input_sha256'][str(f)]
    for name in ('calibration.py', 'support.py', 'common.py'):
        f = Path(cal.__file__).parent / name
        assert p.sha(f) == p.sha(CAL/'sources'/name) == meta[CAL]['files']['sources/'+name]
        files[str(f)] = p.sha(f)
    inv = pd.read_csv(p.o/'inventory.csv').query('primary').set_index('fish', verify_integrity=True)
    assert inv.condition.value_counts().to_dict() == {'Delay': 40, 'Control': 35}
    assert inv.current_rule_eligible.all() and inv.loc[inv.condition.eq('Control'),'schedule'].eq(r.pooled.STD).all()
    tr = pd.read_csv(r.DATA/'trials.csv').set_index(['scenario','fish','trial'],verify_integrity=True)
    dec = pd.read_csv(r.pooled.DATA/'decisions.csv')
    fits = pd.read_csv(r.pooled.DATA/'fits.csv').set_index('fit')
    for a in dec.itertuples():
        fit = fits.loc[a.fit]
        refs = set(fit.contributors.split('|'))
        assert a.fish not in refs and inv.loc[list(refs),'condition'].eq('Control').all()
        assert a.group == inv.at[a.fish,'condition'] and json.loads(fit.attempts)[-1][1] < .002
        if a.scenario == 'Day out':
            assert not inv.loc[list(refs),'day'].eq(a.day).any()
        if a.category == p.CATS[0]:
            bound = .025 if a.scenario == 'Upper .025' else .05
            assert a.pre_ok and a.neighbors >= 3 and a.repeats >= 2 and a.drop_z >= 1.645 and a.tail <= bound
    a = dec[dec['tail'].notna()]
    np.testing.assert_allclose(a['tail'],stats.t.cdf((a.test-a.predicted)/a.pred_sd,a.df),atol=1.e-12)
    np.testing.assert_allclose(a.drop_z,(a.pre-a.test)/np.hypot(a.pre_se,a.test_se),atol=1.e-10)
    read = pd.read_csv(r.DATA/'corroboration.csv')
    old = read.loc[read.scenario.eq('Main') & read.reference.eq('Pooled')].set_index(['fish','method'],verify_integrity=True)
    assert len(old) == 75*6
    ix = pd.MultiIndex.from_product([inv.index,range(5,95)], names=['fish','trial'])
    base = tr.loc['Main'].loc[ix]
    sched = pd.read_parquet(p.o/'scheduled.parquet').set_index(['fish','trial']).loc[ix]
    se = pd.read_parquet(p.q/'trial-precision.parquet').set_index(['fish','trial']).loc[ix]
    np.testing.assert_allclose(base.raw, sched.raw, equal_nan=True)
    np.testing.assert_allclose(base.se, se.se.mask(sched.shock_overlap_100ms.astype(bool)),equal_nan=True)
    np.testing.assert_array_equal(base.condition, np.repeat(inv.condition.to_numpy(),90))
    for k in ('baseline','response'):
        np.testing.assert_allclose(base[k+'_fraction'],sched[k+'_moving_nodes_100ms']/sched[k+'_valid_nodes_100ms'])
    for sc, opts in [('Main',{}),('Single',dict(single=True)),('10 percent',dict(floor=True)),
                     ('Overlap only',dict(lag=0)),('45 s',dict(lag=45))]:
        frame = tr.loc[sc].loc[ix]
        y, err = r.mask(base,**opts)
        np.testing.assert_allclose(frame.Observed, y, equal_nan=True)
        np.testing.assert_allclose(frame.error, err, equal_nan=True)
        assert not frame.loc[y.isna(),METHODS].notna().any().any()
    return inv, tr, dec, old, files


def average(values, n):
    count = np.isfinite(values).sum(axis=-1)
    return np.where(count >= n, np.nansum(values,axis=-1)/count.clip(min=1), np.nan)


def rank(x, others):
    return (1 + np.count_nonzero(others <= x+1.e-12))/(1 + len(others))


def align(target, pool, series, means):
    own = series == series[target]
    a, b = [means[pool & part & np.isfinite(means)] for part in (own, ~own)]
    offset = np.median(a)-np.median(b) if min(len(a),len(b))>=3 else np.nan
    return np.where(own, 0., offset)


def period(inv, y, se, curves, late, drop_day):
    # y is raw eligible vigor. Missing estimates never provide repetition.
    lo, hi, need = (55,60,3) if late else (60,63,2)
    rawpre, _, _, _, _, ok = r.precheck(y,se)
    end = y[:,lo:hi]
    rawend = average(end,need)
    fpre = average(curves[:,:,5:10],3)
    fend = average(curves[:,:,lo:hi],need)
    valid = np.isfinite(fpre) & np.isfinite(fend)
    results = []
    series, days = inv.series.to_numpy(), inv.day.to_numpy()
    for i, fish in enumerate(inv.index):
        pool = inv.condition.eq('Control').to_numpy()
        pool[i] = False
        if drop_day:
            pool &= days != days[i]
        ps = align(i,pool,series,rawpre)
        es = align(i,pool,series,rawend)
        eligible = pool & ok & (np.abs(rawpre+ps-rawpre[i])<=.10) & np.isfinite(es)
        for j, method in enumerate(METHODS):
            peers = eligible & valid[:,j]
            n = int(peers.sum())
            assert not peers[i]
            rec = dict(fish=fish,method=method,pre=fpre[i,j],level=fend[i,j],peers=n,
                       peers_list='|'.join(inv.index[peers]),eligible=False,flag=False,
                       n=int(np.sum(np.isfinite(curves[i,j,lo:hi]))))
            results.append(rec)
            if inv.schedule.iloc[i] != r.pooled.STD:
                rec.update(reason='schedule')
            elif not ok[i]:
                rec.update(reason='Pre support')
            elif not valid[i,j]:
                rec.update(reason='few curve positions')
            elif n<5:
                rec.update(reason='few peers')
            else:
                matched = end[peers] + es[peers,None]
                ref = r.center(matched)
                ref[np.isfinite(matched).sum(0)<3] = np.nan
                take = np.isfinite(curves[i,j,lo:hi]) & np.isfinite(ref)
                if take.sum()<2:
                    rec.update(reason='few reference positions')
                    continue
                repeats = int((take & (end[i]<rawpre[i]) & (end[i]<ref)).sum())
                controls = fend[peers,j] + es[peers]
                diff = controls - fpre[peers,j] - ps[peers]
                delta = fend[i,j] - fpre[i,j]
                low, change = rank(fend[i,j],controls), rank(delta,diff)
                flag = delta<0 and repeats>=2 and max(low,change)<=.20
                rec.update(eligible=True,flag=bool(flag),repeated=repeats,
                           level_rank=low,change_rank=change,change=delta,
                           reason='pass' if flag else 'repetition' if repeats<2 else
                                  'no fitted decline' if delta>=0 else 'inside reference')
    return pd.DataFrame(results).set_index(['fish','method'],verify_integrity=True)


def combine(gate, early, late):
    outcome = np.select(
        [gate.eq(p.CATS[3]) | ~early.eligible, early.flag & gate.eq(p.CATS[0]),
         early.flag & gate.eq(p.CATS[1])],
        ['Unclassified','Strong','Additional'], default='Below rule')
    return pd.DataFrame(dict(result=outcome,priority=(outcome=='Strong') & late.flag,
                             both_eligible=(outcome!='Unclassified') & late.eligible,
                             additional_supported=(outcome=='Additional') & late.flag),index=gate.index)


def run(inv, tr, dec, old):
    output = []
    ix = pd.MultiIndex.from_product([inv.index,range(5,95)], names=['fish','trial'])
    for label, (scenario, anchor, remove_day) in SCENARIOS.items():
        tab = tr.loc[scenario].loc[ix]
        y = tab.Observed.to_numpy().reshape(len(inv),90)
        se = tab.error.to_numpy().reshape(len(inv),90)
        curves = tab[METHODS].to_numpy().reshape(len(inv),90,6).transpose(0,2,1)
        if label == 'Common slots':
            curves = np.where(np.isfinite(curves).all(1)[:,None,:], curves, np.nan)
        early, late = [period(inv,y,se,curves,end,remove_day) for end in (False,True)]
        gate = dec[dec.scenario.eq(anchor)].set_index('fish',verify_integrity=True)
        a = early.index.get_level_values('fish')
        g = gate.loc[a,['group','series','day','category','reason','tail','drop_z','repeats']].copy()
        g.index = early.index
        g = g.rename(columns={'category':'gate','reason':'gate_reason'})
        result = combine(g.gate,early,late)
        q = pd.concat([g, result, early.add_prefix('test_'),late.add_prefix('late_')],axis=1)
        q = q.join(old[['Training','Joint','Training_flag','Joint_flag']].add_prefix('prior_'))
        q['scenario'] = label
        output.append(q.reset_index())
    a = pd.concat(output,ignore_index=True)
    primary = a[a.scenario.eq('Primary')].set_index(['method','fish'])
    for option in ('Overlap only','45 s'):
        other = a[a.scenario.eq(option)].set_index(['method','fish'])
        pd.testing.assert_frame_equal(primary.filter(regex='^(test_|result$|gate)'),other.filter(regex='^(test_|result$|gate)'))
    assert not (a.priority & ~a.both_eligible).any()
    assert not (a.priority & ~a.gate.eq(p.CATS[0])).any()
    # Independent codes for this review. No crosswalk to earlier masked examples.
    ordering = primary.loc['Walk'].copy()
    ordering['level'] = ordering.result.map({'Strong':0,'Additional':1,'Below rule':2,'Unclassified':3})
    ordering = ordering.reset_index().sort_values(['group','level','priority','tail','fish'],ascending=[True,True,False,True,True])
    codes = {fish: '%s%02d' % (prefix,k+1) for group,prefix in [('Control','U'),('Delay','P')]
             for k,fish in enumerate(ordering.loc[ordering.group.eq(group),'fish'])}
    a.insert(0,'code',a.fish.map(codes))
    # Keep one private numerical identity table, separate from the public review codes.
    return a, codes


def counts(a):
    rows = []
    for (scenario, group), h in a.groupby(['scenario','group'],sort=False):
        shared = h.groupby('fish').both_eligible.all()
        shared_test = h.result.ne('Unclassified').groupby(h.fish).all()
        base = h[h.method.eq('Observed')].set_index('fish')
        for method, v in h.groupby('method',sort=False):
            v = v.set_index('fish').loc[base.index]
            common = base.both_eligible & v.both_eligible
            strict = v.result.eq('Strong')
            cnt = v.result.value_counts()
            n = int(v.both_eligible.sum())
            rows.append(dict(scenario=scenario,group=group,method=method,total=len(v),
                  gate_assessed=v.gate.ne(p.CATS[3]).sum(),gate_strong=v.gate.eq(p.CATS[0]).sum(),
                  gate_additional=v.gate.eq(p.CATS[1]).sum(),
                  curve_assessed=v.test_eligible.sum(),curve_pass=v.test_flag.sum(),
                  curve_late_assessed=v.late_eligible.sum(),curve_late_pass=v.late_flag.sum(),
                  assessed=v.result.ne('Unclassified').sum(),strong=strict.sum(),
                  additional=cnt.get('Additional',0),below=cnt.get('Below rule',0),unclassified=cnt.get('Unclassified',0),
                  assessed_both=n,priority=v.priority.sum(),additional_supported=v.additional_supported.sum(),
                  strong_late_unknown=(strict & ~v.late_eligible).sum(),
                  strong_late_below=(strict & v.late_eligible & ~v.late_flag).sum(),
                  training_only=(v.late_flag & v.result.eq('Below rule')).sum(),
                  training_test_unresolved=(v.late_flag & v.result.eq('Unclassified')).sum(),
                  shared_test_n=shared_test.sum(),shared_strong=(strict & shared_test).sum(),
                  shared_both_n=shared.sum(),shared_priority=(v.priority & shared).sum(),
                  paired_n=common.sum(),switches=((base.priority != v.priority)&common).sum(),
                  joint_prior_eligible=v.prior_Joint.ne(p.CATS[3]).sum(),joint_prior_flags=v.prior_Joint_flag.sum(),
                  days_assessed=v.loc[v.both_eligible,'day'].nunique(),
                  illustrative_upper95_if_zero=1-.05**(1/n) if n and not v.priority.any() else np.nan,
                  shortlist=' '.join(sorted(v.loc[v.priority,'code']))))
    s = pd.DataFrame(rows)
    assert (s.strong+s.additional+s.below+s.unclassified==s.total).all()
    assert (s.priority+s.strong_late_unknown+s.strong_late_below==s.strong).all()
    return s


def measurement_check(inv, tr, files):
    # Recheck the published held-day summaries on exactly the primary roster.
    sub = p.q / 'disjoint.parquet'
    files[str(sub)] = p.sha(sub)
    assert files[str(sub)] == p.get(p.q/'manifest.json')['files'][sub.name]
    src = pd.read_parquet(sub)
    base = tr.loc['Main']
    good = base.index[base.raw.notna()]
    src = src[pd.MultiIndex.from_frame(src[['fish','trial']]).isin(good)]
    windows = pd.read_parquet(p.q/'windows.parquet')
    saved = pd.read_csv(CAL/'calibration.csv')
    saved = saved[saved.cohort.eq('primary')].reset_index(drop=True)
    check,_ = cal.calibration(src, windows[windows.fish.isin(inv.index)].copy(),inv,'primary')
    keys = ['period','model','window','size','series']
    select = ['mae','coverage90','loss90','fish']
    def ordered(f):
        return f.assign(period=f.period.astype(str)).sort_values(keys)[select].to_numpy()
    np.testing.assert_allclose(ordered(saved),ordered(check),atol=1.e-10,equal_nan=True)
    return saved[saved.period.eq('All') | (saved.period.eq('Test1–5') & saved.window.eq('response') &
                                          saved['size'].eq(1))].copy()


def main():
    start, head = r.START(), p.git('rev-parse','HEAD')
    assert not DATA.exists() and DATA.parent.resolve(strict=True)==DATA.parent
    inv, tr, dec, old, files = verified()
    print('Lineage and observed masks checked',flush=True)
    source = {str(f):p.sha(f) for f in [Path(__file__), TEST, p.root/'uv.lock']}
    calibration = measurement_check(inv,tr,files)
    print('Held-day calibration verified',flush=True)
    a, codes = run(inv,tr,dec,old)
    s = counts(a)
    codes_table = pd.DataFrame({'fish':list(codes),'code':list(codes.values())})
    view = a.loc[a.scenario.eq('Primary') & a.method.eq('Walk')].sort_values('code')
    view = view[['code','group','gate','result','late_eligible','late_flag','priority','test_reason',
                 'late_reason','prior_Training_flag','prior_Joint_flag','test_peers','late_peers']].copy()
    for method in METHODS:
        v = a.loc[a.scenario.eq('Primary') & a.method.eq(method)].set_index('code')
        view[method] = view.code.map(v.result.mask(v.priority,'Priority'))
    for setting in list(SCENARIOS)[1:]:
        v = a[a.scenario.eq(setting) & a.method.eq('Walk')].set_index('code')
        view['Walk / '+setting] = view.code.map(v.result.mask(v.priority,'Priority'))
    tables = {'decisions':a,'review':view,'summary':s,'calibration':calibration,'roster':codes_table}
    bundle = {k+'.csv':x.to_csv(index=False).encode() for k,x in tables.items()}
    bundle.update({'producer.py':Path(__file__).read_bytes(),'rule.txt':RULE.encode(),'checks.py':TEST.read_bytes()})
    assert all(p.sha(f)==h for f,h in {**files,**source}.items()) and p.git('rev-parse','HEAD')==head
    meta = dict(revision=RUN, chat=os.environ['CODEX_THREAD_ID'], head=head, command=sys.orig_argv,
                started_utc=start,input_sha256=files,source_sha256=source,
                versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
                scope='New fixed-period comparison of saved estimates. No cohort, weight or label adoption.',
                checks='Verified original reconstruction inputs, pooled contributor exclusions and fit gradients, matched all scheduled rows and trial errors, recalculated primary held-day calibration. No curve or learner model refits.')
    DATA.mkdir()
    for name,payload in bundle.items():
        with (DATA/name).open('xb') as f:
            f.write(payload)
        assert (DATA/name).read_bytes()==payload
    meta.update(completed_utc=r.START(),status='complete',files={name:p.sha(DATA/name) for name in bundle})
    with (DATA/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=1,allow_nan=False)
    assert p.get(DATA/'manifest.json')==meta
    print(RUN,p.sha(DATA/'manifest.json'))
    print(s.loc[s.scenario.eq('Primary'),['group','method','curve_assessed','curve_pass','assessed',
           'strong','additional','unclassified','assessed_both','priority','shared_both_n','shared_priority','shortlist']].to_string(index=False))


if __name__ == '__main__':
    main()
