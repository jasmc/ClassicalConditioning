"""One prospective exploratory screen for all nine estimators. All inputs are log ratios."""
from dataclasses import dataclass
import numpy as np
from scipy.special import stdtr

METHODS = ('fixed', 'rolling', 'walk', 'jump', 'legacy', 'epoch', 'spline', 'gamm', 'state')
POS = ('Convincing', 'Potential')
CUTS = {'main': (.05, .20), 'strict': (.025, .10), 'six': (.05, .20),
        'smoothing': (.05, .20), 'pull': (.05, .20)}
PRE, LATE, EARLY = slice(5, 10), slice(50, 60), slice(60, 65)
SEGMENTS = [PRE, LATE, EARLY, slice(60, 61)]


def moments(y, se, a):
    x = y[:, a]
    ok = np.isfinite(x)
    n = ok.sum(axis=1)
    d = n.clip(1)
    avg = np.nansum(x, axis=1) / d
    ss = np.nansum((x-avg[:, None])**2, axis=1) / (n-1).clip(1)
    v = np.maximum(ss, np.where(ok, se[:, a]**2, 0).sum(axis=1)/d) / d
    return n, np.where(n, avg, np.nan), np.where(n, v, np.nan)


@dataclass
class Reference:
    center: float
    scale: float
    df: int
    median: float
    n: int
    close: int

    def tail(self, value):
        return stdtr(self.df, (value-self.center)/self.scale)


class Sample:
    def __init__(self, y, se, series):
        self.y, self.se, self.series = y, se, series
        self.n, self.x, self.v = np.array([moments(y, se, s) for s in SEGMENTS]).transpose(1, 0, 2)
        self.n = self.n.astype(int)
        yy = y[:, PRE]
        j = np.arange(5.)
        mask = np.isfinite(yy)
        time = j - (mask @ j / self.n[0].clip(1))[:, None]
        self.slope = np.nansum(yy * time, axis=1) / (mask*time**2).sum(axis=1).clip(.1)
        self.sd = np.sqrt(np.nansum((yy-self.x[0, :, None])**2, axis=1)/(self.n[0]-1).clip(1))
        first_n, first, fv = moments(y, se, slice(0, 5))
        self.drift = self.x[0]-first
        self.unstable = ((first_n >= 3) & (np.abs(self.drift) > .20)
                         & (np.abs(self.drift) > 1.645*np.sqrt(fv+self.v[0])))
        self.stable = ((self.n[0] >= 3) & (self.sd <= .20)
                       & (np.abs(self.slope) <= .08) & ~self.unstable)
        self.end = np.isfinite(y[:, 55:60]).sum(1)
        self.start = np.isfinite(y[:, 60:63]).sum(1)


def reference(s, i, ids, period, minimum):
    """OLS for one new individual. Natural (unfitted) control summaries are the
    same yardstick for every smoother, even when the target itself is a control.
    This avoids leaking a target through BLUPs of other controls. It does NOT
    calibrate a p value for a fitted curve. Inspect the held-out control calls.
    """
    ok = s.stable[ids].copy()
    if period in ('train', 'joint', 'rapid'):
        ok &= (s.n[1, ids] >= minimum) & (s.end[ids] >= 2)
    if period in ('test', 'joint'):
        ok &= (s.n[2, ids] >= 3) & (s.start[ids] >= 2)
    if period == 'rapid':
        ok &= s.n[3, ids] == 1
    k = ids[ok]
    near = int((np.abs(s.x[0, k]-s.x[0, i]) <= .15).sum())
    if near < 3 or len(k) < 6 or (s.series[k] == s.series[i]).sum() < 2:
        return None
    cols = [np.ones(len(k)), s.x[0, k]-s.x[0, i]]
    for val in np.unique(s.series[k]):
        if val != s.series[i]:
            cols.append((s.series[k] == val).astype(float))
    a = np.column_stack(cols)
    df = len(k)-len(cols)
    if df < 3 or np.linalg.matrix_rank(a) < len(cols):
        return None
    t, e, one = s.x[1:, k]
    response = {'train': t, 'test': e, 'joint': (t+e)/2, 'rapid': (t+one)/2}[period]
    inv = np.linalg.inv(a.T @ a)
    beta = inv @ (a.T @ response)
    scale = np.linalg.norm(response-a@beta) * np.sqrt((1+inv[0, 0])/df)
    if not np.isfinite(scale) or scale < 1.e-7 or inv[0, 0] > 1.:
        return None
    return Reference(beta[0], scale, df, np.median(response), len(k), near)


def quantiles(y):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanquantile(y, [.1, .5, .9], axis=0)
    q[:, np.isfinite(y).sum(axis=0) < 3] = np.nan
    return q


def assess(s, i, ids, fits, *, six=False, strict=False, q=None):
    """Return all method calls for one individual with externally computed reference IDs."""
    assert i not in ids and len(set(ids)) == len(ids)
    if q is None:
        q = quantiles(s.y[ids])
    y = s.y[i]
    n, pre, vv = s.n[:, i], s.x[0, i], s.v[:, i]
    m = 6 if six else 5
    common = dict(pre=pre, pre_n=n[0], pre_sd=s.sd[i], slope=s.slope[i],
                  drift=s.drift[i], train_n=n[1], end_n=s.end[i], test_n=n[2], initial_n=s.start[i])
    hit = (y < pre) & (y < q[1])
    own = y < pre
    last = y[55:60]
    end_mean = np.nanmean(last) if s.end[i] else np.nan
    ht, he = int(hit[LATE].sum()), int(hit[60:63].sum())
    common.update(train_hits=ht, end_hits=int(hit[55:60].sum()), initial_hits=he,
                  train_own=int(own[LATE].sum()), first=y[60])
    measured = s.stable[i]
    refs = {p: reference(s, i, ids, p, m) if measured else None
            for p in ('train', 'test', 'joint', 'rapid')}
    for p, r in refs.items():
        common[p+'_peers'] = r.n if r else 0
        common[p+'_expected'] = r.center if r else np.nan
        common[p+'_scale'] = r.scale if r else np.nan
    train_ok = (measured and n[1] >= m and s.end[i] >= 2 and refs['train'] is not None
                and np.isfinite(q[1, LATE][np.isfinite(y[LATE])]).all())
    test_ok = (measured and n[2] >= 3 and s.start[i] >= 2 and refs['test'] is not None
               and np.isfinite(q[1, 60:63][np.isfinite(y[60:63])]).all())
    train_rep = (ht >= max(2, int(np.ceil(.4*n[1]))) and hit[55:60].sum() >= 1
                 and own[LATE].sum() >= np.ceil(.6*n[1]) and end_mean < pre)
    test_rep = he >= 2
    raw_one = hit[60] and pre-y[60] >= np.sqrt(vv[0]+vv[3])
    strong, weak = CUTS['strict' if strict else 'main']

    def rank(ok, gate, val, name, var, doubled=False):
        r = refs[name]
        if not ok or not r or not np.isfinite(val):
            return 'Unknown', np.nan, np.nan
        tail = min(1., (2 if doubled else 1)*float(r.tail(val)))
        ratio = (pre-val) / max(np.sqrt(var), 1.e-8)
        if gate and val < min(pre, r.median, r.center):
            if tail <= strong and ratio >= 1.645:
                return POS[0], tail, ratio
            if tail <= weak and ratio >= .84:
                return POS[1], tail, ratio
        return 'Below', tail, ratio

    out = {}
    for key, (a, sd) in fits.items():
        def level(z):
            use = np.isfinite(y[z])
            vals = a[z][use]
            return vals.mean() if len(vals) and np.isfinite(vals).all() else np.nan

        tr, te = level(LATE), level(EARLY)
        t, pt, zt = rank(train_ok, train_rep, tr, 'train', vv[0]+vv[1])
        e, pe, ze = rank(test_ok, test_rep, te, 'test', vv[0]+vv[2])
        both = t != 'Unknown' and e != 'Unknown'
        lower = t != 'Unknown' and tr < min(pre, refs['train'].median, refs['train'].center)
        concord = (both and train_rep and test_rep and lower
                   and te < min(pre, refs['test'].median, refs['test'].center))
        j, pj, zj = rank(both, concord, (tr+te)/2, 'joint', vv[0]+(vv[1]+vv[2])/4, True)
        f, pf, zf = rank(t != 'Unknown' and n[3] == 1, raw_one and t == POS[0],
                         (tr+y[60])/2, 'rapid', vv[0]+(vv[1]+vv[3])/4, True)
        routes = [(j, 'Both periods', pj), (f, 'Test 1 + strong Training', pf)]
        pos = [r for r in routes if r[0] in POS]
        if pos:
            joint, route, score = min(pos, key=lambda x: (POS.index(x[0]), x[2]))
        else:
            score = pj
            joint, route = 'Unknown', 'Insufficient evidence'
            if not measured:
                route = 'Sparse late Pre' if n[0] < 3 else 'Variable or drifting Pre'
            elif n[1] < m or s.end[i] < 2:
                route = 'Sparse late Training'
            elif n[2] < 3 or s.start[i] < 2:
                route = 'Sparse early Test'
            elif not both:
                route = 'Limited control or fitted support'
            elif t in POS or e in POS:
                route = 'Phase evidence only'
            elif (j == 'Unknown' and concord) or (raw_one and t == POS[0] and f == 'Unknown'):
                route = 'Limited joint reference'
            else:
                joint, route = 'Below', ('Insufficient repetition' if not (train_rep and test_rep)
                                         else 'Weak or inconsistent change')
        out[key] = dict(common, method=key, training=t, test=e, joint=joint, route=route,
                        train=tr, early=te, score=score, train_tail=pt, test_tail=pe,
                        joint_tail=pj, rapid_tail=pf, train_z=zt, test_z=ze, joint_z=zj,
                        rapid_z=zf, repeated_train=bool(train_rep), repeated_test=bool(test_rep),
                        paired=j, rapid=f, corroborated=(t in POS and e in POS))
    return out

