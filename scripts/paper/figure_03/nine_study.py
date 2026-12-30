"""Versioned exploratory Figure 3 comparison. Run as a module, in stage order."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import nine_simple as simple, nine_rules as rules, nine_mixed as mixed

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT.parent
RUN = 'delay-trace-nine-methods-20261230-v01'
DB = HOME / 'Processed Data/paper-behavioral-reanalysis'
DATA = DB / RUN
STUDY = HOME / 'Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning-performance' / RUN
STAGES = ['delay-input', 'development', 'trace-input', 'transfer']
CHAT = '01a2add7-4278-7222-973d-8102d509a62b'
METHODS = rules.METHODS
START = time.monotonic()


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def encode(x):
    return json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False, default=str).encode()


def save(path, body):
    with path.open('xb') as f:
        f.write(body)
    assert path.read_bytes() == body


def csv(df):
    return df.to_csv(index=False, lineterminator='\n').encode()


def check(manifest):
    obj = json.loads(manifest.read_bytes())
    assert obj['status'] == 'complete'
    for k, v in obj['files'].items():
        assert digest(manifest.parent/k) == v, k
    return obj


def publish(stage, files, meta):
    if stage == 'delay-input':
        DATA.mkdir(exist_ok=False)
    for k, v in files.items():
        save(DATA/k, v)
    manifest = DATA / (stage+'.json')
    save(manifest, encode(dict(meta, status='complete', stage=stage, run=RUN,
         chat=CHAT, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
         scipy=scipy.__version__, environment_sha256=digest(ROOT/'uv.lock'),
         git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         command=[sys.executable, '-B', '-X', 'utf8', '-m', 'scripts.paper.figure_03.nine_study', stage],
         files={k:digest(DATA/k) for k in files}, elapsed_seconds=time.monotonic()-START,
         finished_utc=datetime.now(timezone.utc).isoformat())))
    check(manifest)
    print('Verified', manifest, digest(manifest), flush=True)


def intake(assay):
    from scripts.paper.figure_03 import nine_inputs
    if assay == 'trace':
        locked()
    inventory, slots, audit = nine_inputs.load(assay)
    print(assay, audit['scope_counts'], len(slots), flush=True)
    if assay == 'trace':
        delay = pd.read_csv(DATA/'delay-inventory.csv')
        shared = inventory[inventory.fish.isin(delay.fish)].merge(
            delay[['fish','eligible','condition','Fish key']], on='fish', suffixes=('', '_delay'))
        assert shared.condition.eq('Control').all() and shared.condition_delay.eq('Control').all()
        assert shared['Fish key'].eq(shared['Fish key_delay']).all()
        audit['shared_eligible'] = shared.loc[shared.eligible & shared.eligible_delay, 'fish'].tolist()
        audit['shared_inventory'] = shared.fish.tolist()
    publish(assay+'-input', {assay+'-inventory.csv':csv(inventory), assay+'-trials.csv':csv(slots),
        assay+'-inputs.py':Path(nine_inputs.__file__).read_bytes()}, audit)


def read(assay):
    meta = check(DATA/(assay+'-input.json'))
    inv = pd.read_csv(DATA/(assay+'-inventory.csv'))
    obs = pd.read_csv(DATA/(assay+'-trials.csv'), float_precision='round_trip')
    a = inv[inv.eligible].sort_values('fish').reset_index(drop=True)
    assert np.array_equal(obs.fish, np.repeat(a.fish.to_numpy(), 90))
    assert np.array_equal(obs.trial, np.tile(np.arange(5,95), len(a)))
    return meta, inv, a, obs


def shifted(y, series, focal):
    """Adapt each peer to focal year by phase. Equal-fish offsets shrink by 5 pseudo-fish."""
    out = y.copy()
    for i, j in simple.PARTS:
        v = y[:, i:j]
        n = np.isfinite(v).sum(axis=1)
        vals = np.nansum(v, axis=1)/n.clip(1)
        if not (n > 0).any():
            continue
        mu = vals[n > 0].mean()
        def delta(year):
            keep = (series == year) & (n > 0)
            return (vals[keep]-mu).sum()/(keep.sum()+5)
        for year in np.unique(series):
            out[series == year, i:j] += delta(focal) - delta(year)
    return out


def base(a, obs):
    return rules.Sample(*(obs[k].to_numpy(dtype=float).reshape(-1,90) for k in ('use','error')),
                        a.series.to_numpy())


def validate_benchmarks(a, s, fitted):
    from scripts.paper.figure_03.compare_retained import roll
    original = pd.read_csv(DB/'delay-walk-population-20261230-v01/trials.csv')
    saved = original.pivot(index='fish', columns='trial', values='walk').loc[a.fish].to_numpy()
    np.testing.assert_allclose(np.stack([v['walk'][0] for v in fitted]), saved, rtol=0, atol=2e-9)
    for y, model in zip(s.y, fitted):
        for i,j in simple.PARTS:
            np.testing.assert_allclose(roll(y[i:j]), model['rolling'][0][i:j])
        for k in range(0,90,5):
            x = y[k:k+5]
            if np.isfinite(x).any():
                np.testing.assert_allclose(np.nanmedian(x), np.nanmean(model['fixed'][0][k:k+5]))
    return dict(walk_checked=int(np.isfinite(saved).sum()), rolling_slots=int(saved.size),
                scheduled_blocks=int(saved.size//5))


def single(s, i, ids, ordinary, less=None):
    assert i not in ids
    peers = shifted(s.y[ids], s.series[ids], s.series[i])
    q = rules.quantiles(s.y[ids])
    primary = {**ordinary, **mixed.fit(s.y[i], s.se[i], peers, s.se[ids])}
    assert tuple(primary) == METHODS
    for v, sd in primary.values():
        assert not np.isfinite(v[~np.isfinite(s.y[i])]).any()
        assert np.isfinite(v).tolist() == np.isfinite(sd).tolist()
        assert (sd[np.isfinite(sd)] >= 0).all()
    result = {'main':rules.assess(s, i, ids, primary, q=q)}
    if less is not None:
        result['six'] = rules.assess(s, i, ids, primary, six=True, q=q)
        result['strict'] = rules.assess(s, i, ids, primary, strict=True, q=q)
        result['smoothing'] = rules.assess(s, i, ids, {k:less[k] for k in ('walk','jump')}, q=q)
        alt = mixed.fit(s.y[i], s.se[i], peers, s.se[ids], shrink=.5)
        result['pull'] = rules.assess(s, i, ids, alt, q=q)
    return result, primary, q


def evaluate(a, s, ordinary, less=None, omit=None):
    pool = (a.condition == 'Control').to_numpy()
    if omit is not None:
        pool &= a.day.to_numpy() != omit
    rows, curves, members = [], [], []
    for i, case in enumerate(a.itertuples()):
        ids = np.flatnonzero(pool & (np.arange(len(a)) != i))
        if omit is not None:
            assert not a.day.iloc[ids].eq(omit).any()
        result, primary, q = single(s, i, ids, ordinary[i], None if less is None else less[i])
        fields = dict(fish=case.fish, label=case.label, condition=case.condition, series=case.series,
                      day=case.day, omitted=omit or 0)
        members.append(dict(**fields, controls='|'.join(a.fish.iloc[ids])))
        for setting, models in result.items():
            for key, r in models.items():
                rows.append(dict(**fields, setting=setting, **r))
        if omit is None:
            for key, (v, sd) in primary.items():
                curves.append(pd.DataFrame(dict(fish=case.fish, method=key, trial=np.arange(5,95),
                    fitted=v, sd=sd, ctrl=q[1], clo=q[0], chi=q[2])))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True) if curves else None, pd.DataFrame(members)


def counts(d, keys=('setting','method','condition')):
    out = []
    for group, x in d.groupby(list(keys), sort=False):
        r = dict(zip(keys,group))
        assert x.fish.is_unique
        for col in ('joint','training','test'):
            r.update({col+'_'+k: int((x[col] == k).sum()) for k in (*rules.POS,'Below','Unknown')})
        r.update(n=len(x), assessed=int(x.joint.ne('Unknown').sum()),
                 positive=int(x.joint.isin(rules.POS).sum()), supported=int(x.corroborated.sum()))
        out.append(r)
    return pd.DataFrame(out)


def rank(d):
    """Select a main method. Sensitivities remain sensitivities. No Trace inputs."""
    x = counts(d[d.setting == 'main']).set_index(['condition','method'])
    assert set(x.index.get_level_values(0)) == {'Delay','Control'}
    t = x.loc['Delay'].add_prefix('paired_').join(x.loc['Control'].add_prefix('control_'))
    t['priority'] = [METHODS.index(k) for k in t.index]
    # Do not reward abstention. Protect control coverage relative to the median benchmark.
    t['coverage_loss'] = ((t.control_assessed < t.loc['fixed','control_assessed']) |
                          (t.paired_assessed < t.loc['fixed','paired_assessed']))
    return t.sort_values(['coverage_loss','control_joint_Convincing','control_positive',
                          'paired_joint_Convincing','paired_positive','priority'],
                         ascending=[True,True,True,False,False,True]).reset_index()


def held_days(a, s, ordinary, less):
    trials, choices, rosters, summaries = [], [], [], []
    for day in sorted(a.day.unique()):
        print('Holding out', day, flush=True)
        d, _, refs = evaluate(a, s, ordinary, less, day)
        train = d[~d.day.eq(day)]
        pick = rank(train).iloc[0].method
        table = counts(train)
        table['omitted'] = day
        table['picked'] = table.method.eq(pick) & table.setting.eq('main')
        summaries.append(table)
        ev = d[d.day.eq(day)].copy()
        ev['selected'] = ev.method.eq(pick) & ev.setting.eq('main')
        tuned = tune(train)
        ev['tuned'] = ev.method.eq(tuned.method) & ev.setting.eq(tuned.setting)
        trials.append(ev)
        choices.append(dict(day=day, method=pick, secondary=tuned.method, setting=tuned.setting,
                            n_train=train.fish.nunique(), n_eval=ev.fish.nunique()))
        rosters.append(refs)
    return pd.concat(trials), pd.DataFrame(choices), pd.concat(rosters), pd.concat(summaries)


def modified(s, i, mask, extra=None):
    y, e = s.y.copy(), s.se.copy()
    y[i, ~mask] = e[i, ~mask] = np.nan
    if extra is not None:
        y[i] += extra
    refit = rules.Sample(y, e, s.series)
    return refit, simple.fit(y[i], e[i])


def gap_check(a, s, obs):
    """Match actual opportunities by intersection before refitting both fish.

    Pair each Delay fish to a same-year control independently of outcomes. Include
    every control for D41. Neither the paired case nor its matched control is used
    to construct either reference. No outcome is transferred across the pair.
    """
    control = a.condition.eq('Control').to_numpy()
    screened = obs.screened.to_numpy(bool).reshape(len(a), 90)
    pairs = []
    rng = np.random.default_rng(411)
    for i in np.flatnonzero(~control):
        same = np.flatnonzero(control & (s.series == s.series[i]))
        target = np.flatnonzero(control) if a.label[i] == 'D41' else rng.choice(same, 1)
        for j in target:
            shared = np.isfinite(s.y[[i,j]]).all(axis=0)
            ids = np.flatnonzero(control & (np.arange(len(a)) != j))
            for k in (i, j):
                # Apply the intersection across all 90 opportunities to each fish.
                h, ordinary = modified(s, k, shared)
                result = single(h, k, ids, ordinary)[0]['main']
                for r in result.values():
                    pairs.append(dict(target=a.label[i], partner=a.label[j], fish=a.fish[k],
                        label=a.label[k], condition=a.condition[k], retained=int(shared.sum()),
                        screened_control=int(screened[j,50:60].sum()), **r))
    return pd.DataFrame(pairs)


def planted(a, s):
    """A stress check, not a population power calculation. Same control error/gap histories."""
    control = a.condition.eq('Control').to_numpy()
    patterns = {}
    for name in ['no change','sustained','rapid','short','reversal','late only']:
        x = np.zeros(90)
        if name != 'no change':
            x[50:60] = -.28
            if name == 'sustained':
                x[60:65] = -.28
            elif name == 'rapid':
                x[60] = -.38
            elif name == 'short':
                x[60:62] = -.32
            elif name == 'reversal':
                x[60:65] = .28
            else:
                x[65:70] = -.28
        patterns[name] = x
    cases = []
    for i in np.flatnonzero(control):
        ids = np.flatnonzero(control & (np.arange(len(a)) != i))
        for name, shift in patterns.items():
            copy, ordinary = modified(s, i, np.isfinite(s.y[i]), shift)
            result = single(copy, i, ids, ordinary)[0]['main']
            for r in result.values():
                cases.append(dict(fish=a.fish[i], label=a.label[i], condition='Control', pattern=name, **r))
    return pd.DataFrame(cases)


def compare_tuning(table):
    x = table.pivot(index=['setting','method'], columns='condition',
        values=['joint_Convincing','positive','assessed'])
    x.columns = ['_'.join(key) for key in x.columns]
    x = x.reset_index()
    f = x[x.setting == 'main'].set_index('method')
    for col in f.columns.drop('setting'):
        x['delta_'+col] = x[col] - x.method.map(f[col])
    return x


def tune(d):
    """Secondary parameter competition. Within-day selection uses training data only."""
    t = compare_tuning(counts(d))
    anchor = t[(t.method=='fixed') & (t.setting=='main')].iloc[0]
    t['loss'] = (t.assessed_Delay < anchor.assessed_Delay) | (t.assessed_Control < anchor.assessed_Control)
    t['preference'] = t.method.map(METHODS.index) + 10*(t.setting!='main')
    return t.sort_values(['loss','joint_Convincing_Control','positive_Control',
                 'joint_Convincing_Delay','positive_Delay','preference'],
                 ascending=[True,True,True,False,False,True]).iloc[0]


def uncertainty(d):
    """Descriptive Wilson intervals plus resampling entire recording days of frozen calls."""
    rng = np.random.default_rng(20261230)
    days = np.sort(d.day.unique())
    # Same draw for both arms and all methods.
    w = rng.multinomial(len(days), np.full(len(days),1/len(days)), size=5000)
    out = []
    for (m,group), part in d.groupby(['method','condition']):
        for scope in ['eligible','assessed']:
            a = part if scope == 'eligible' else part[part.joint.ne('Unknown')]
            for tier in ['convincing','either']:
                hit = a.joint.eq('Convincing') if tier=='convincing' else a.joint.isin(rules.POS)
                n, k = len(a), int(hit.sum())
                if not n:
                    continue
                z = ndtri(.975)
                mid = (k+z*z/2)/(n+z*z)
                width = z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
                denom = w @ a.day.value_counts().reindex(days,fill_value=0).to_numpy()
                num = w @ a[hit].day.value_counts().reindex(days,fill_value=0).to_numpy()
                boot = num[denom>0]/denom[denom>0]
                out.append(dict(method=m,condition=group,scope=scope,tier=tier,n=n,k=k,
                    fraction=k/n, wilson_low=max(0.,mid-width), wilson_high=min(1.,mid+width),
                    day_low=np.quantile(boot,.025),day_high=np.quantile(boot,.975)))
    return pd.DataFrame(out)


def sources():
    files = [Path(__file__), Path(rules.__file__), Path(simple.__file__), Path(mixed.__file__),
             Path(simple.__file__).parent/'delay_dynamics/models.py']
    return {p.name:p.read_bytes() for p in files}


def locked():
    d = check(DATA/'development.json')
    assert all(sha256(body).hexdigest()==d['files'][k] for k, body in sources().items())
    assert d['environment_sha256'] == digest(ROOT/'uv.lock')
    return json.loads((DATA/'delay-lock.json').read_bytes())


def execute(assay):
    dev = assay == 'delay'
    if not dev:
        lock = locked()
    files = sources() if dev else {}
    m, inventory, a, obs = read(assay)
    print('Verified input', assay, len(a), flush=True)
    s = base(a,obs)
    ordinary = [simple.fit(y,e) for y,e in zip(s.y,s.se)]
    less = [simple.fit(y,e,step=.065) for y,e in zip(s.y,s.se)] if dev else None
    tests = validate_benchmarks(a,s,ordinary) if dev else {}
    print('Benchmark checks', tests, flush=True)
    d, curves, members = evaluate(a, s, ordinary, less)
    primary = d[d.setting == 'main']
    table = counts(d)
    print(table[table.setting=='main'].iloc[:, :7].to_string(index=False),flush=True)
    supported = primary.groupby('fish').joint.transform(lambda x:x.ne('Unknown').all())
    df = dict(decisions=d, summary=table, fits=curves, references=members,
              common=counts(primary[supported]), uncertainty=uncertainty(primary))
    if dev:
        df['sensitivity'] = compare_tuning(table)
        ranking = rank(d)
        df['ranking'] = ranking
        print('Holding out each acquisition day',flush=True)
        hd, picks, ref, training = held_days(a,s,ordinary,less)
        selected = hd[hd.selected]
        df.update(held=hd, choices=picks, folds=training, pools=ref, held_summary=counts(hd),
                  selected=counts(selected, ('condition',)), tuned=counts(hd[hd.tuned], ('condition',)))
        print('Refitting matched gaps and positive/negative checks',flush=True)
        df['masks'] = gap_check(a,s,obs)
        df['planted'] = planted(a,s)
        df['stress'] = counts(df['planted'], ('pattern','method'))
        lock = dict(preferred=ranking.iloc[0].method, setting='main', methods=METHODS,
            source_hashes={k:sha256(body).hexdigest() for k,body in files.items()},
            cutoffs=rules.CUTS['main'], measured_late=5, late=[55,64], early=[65,69],
            rule=RULE, selection=SELECTION, transfer=TRANSFER, saved_utc=datetime.now(timezone.utc).isoformat())
        files['delay-lock.json'] = encode(lock)
        files['rule.txt'] = (RULE+'\n\n'+SELECTION+'\n\n'+TRANSFER).encode()
    else:
        overlap = set(m['shared_eligible'])
        df['overlap'] = counts(d.assign(shared_delay=d.fish.isin(overlap)),
                               ('method','condition','shared_delay'))
        # No re-tuning. Remove shared controls entirely as a transport sensitivity.
        if overlap:
            take = ~a.fish.isin(overlap).to_numpy()
            sub = a[take].reset_index(drop=True)
            red = rules.Sample(s.y[take], s.se[take], s.series[take])
            standalone, _, pools = evaluate(sub, red, [x for x,b in zip(ordinary,take) if b])
            df.update(unshared=standalone, unshared_summary=counts(standalone), unshared_refs=pools)
        files['transfer-lock.json'] = encode(lock)
    for name, frame in df.items():
        files[assay+'-'+name.replace('_','-')+'.csv'] = csv(frame)
    assert not dev or sources().items() <= files.items()
    publish('development' if dev else 'transfer', files, dict(assay=assay, preferred=lock['preferred'],
            input_sha256=digest(DATA/(assay+'-input.json')), checked=tests,
            lock_sha256=sha256(encode(lock)).hexdigest(), eligible=len(a), total=len(inventory),
            comparisons=len(primary), fits=len(curves), input_manifest=m['source_manifest_sha256']))


RULE = """Exploratory screen. Fish is the unit. Classify technical holds and unmatched schedules separately.
Use authenticated 100 ms margin measurements under the inherited tracking, movement, timing, bootstrap
and provisional 30 s Training screen. Median ln speed while moving, cue window minus immediate baseline.
Preserve the protocol-specific response window. A gap cannot contribute a reduction or a fitted score.
Use Pre CS5–14, Training 15–64, early Test 65–69 and later Test 70–94 as separate segments.
Each phase fit uses only its own segment, except legacy changes anchored on late Pre. No Test-only
decision uses Training or later Test. Compare identical measured slots and display 100 expm1(log).
Anchor all comparisons to measured late Pre (CS10–14) mean, at least three, SD <= .20 and absolute
slope <= .08. With >=3 earlier Pre responses, abstain if early-to-late drift exceeds both .20 and
1.645 raw error units. At least three stable control peers within .15 log and two from the target
year among at least six stable control fish supporting that contrast. Fit their observed period
means on own late Pre and year indicators. Student lower-tail predictive index for one new fish,
residual SD times sqrt(1+leverage), residual degrees of freedom >=3 and leverage <=1.
Same-day controls allowed, always exclude the focal control. Individual methods use the same raw
control yardstick, not method-matched null distributions. For mixed fits only, shift peers toward
target year using equal-fish phase averages shrunk by five pseudo-fish. No assigned-group pull.
Training needs five of ten (CS55–64), two of last five, 60% below own Pre, 40% below both own Pre
and the cue median of >=3 other controls, one such hit at the end (last five), net final-five drop.
Early Test needs three of five, two measured and two hits in first three. Compare the average fitted
level on all measured slots against own Pre, peer median and predicted control. For paired evidence
both phases need these directions and measured repetitions. Compare their equal-weight mean with
the same two-window mean in controls. Alternatively convincing Training and measured Test 1 below
both references and >=1 raw error unit below Pre may qualify even if later trials are unknown.
Double both joint predictive tails to screen two routes. Report the stronger qualifying route.
Convincing requires index <=.05 and drop >=1.645 raw error units. Potential requires <=.20 and >=.84.
Raw period variance = max(sample variance, mean squared observation SE)/n. Count Pre once and add a
quarter of each period variance for the joint index. The displayed pointwise model bands never earn hits.
A single positive phase with no positive joint route stays unresolved. Missing support stays unresolved.
No required recovery. These thresholds are working choices, not calibrated p values, learner probabilities
or multiple-testing control across fish or methods. Report both component labels and their intersection."""
SELECTION = """Preserve all nine main settings. Prefer methods maintaining both groups' assessed counts
relative to the five-slot median, then fewer convincing control calls, fewer total control calls,
more convincing Delay and more total Delay, then simpler listed order. Secondary diagnostics vary one
thing at a time: six late measurements, stricter .025/.10 indices, walk step .065 vs .04 or half pull.
Repeat method selection and secondary tuning with each day absent throughout fitting and selection.
The fixed primary settings are kept for transfer. Candidate comparisons use shared data and are exploratory.
Match missing opportunities by intersection before refitting each Delay with one control, and D41 with
every eligible control. Run positive and negative stress patterns on actual control error/gap histories.
These checks neither create observations nor establish sensitivity to actual learning."""
TRANSFER = """Transfer once to verified fully reinforced fixed 3 s Trace and eligible unpaired controls,
with protocol window and same reference estimation, all primary settings fixed. No partial reinforcement.
Compare convincing fractions among all eligible and assessed, unresolved coverage, both tiers, effect sizes
and control flags. Wilson limits are independent-fish descriptions. Day bootstrap resamples already fixed
labels and ignores reference fitting. Neither accounts fully for common controls. Report shared controls
and a refit excluding Delay overlap. Prior Trace study results are not an independent replication."""


if __name__ == '__main__':
    assert __debug__ and Path.cwd().resolve() == ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    arg = p.parse_args().stage
    with threadpool_limits(1):
        if arg.endswith('input'):
            intake(arg.split('-')[0])
        else:
            execute('delay' if arg == 'development' else 'trace')

