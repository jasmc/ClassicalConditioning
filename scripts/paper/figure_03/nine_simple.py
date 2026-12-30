"""Within-fish reconstruction. The independent walk reproduces p01_vigor_dynamics.smooth."""
import numpy as np
from scipy.special import roots_legendre, softmax
from scripts.paper.figure_03.delay_dynamics.models import rts

PARTS = ((0, 10), (10, 60), (60, 65), (65, 90))
NODES, WEIGHTS = roots_legendre(96)
SCATTER = .25 * (NODES + 1)


def walk(y, se, step=.04, jumps=False):
    """Same scatter quadrature and initial prior. Return marginal mean and moment SD.

    In the jump version only the transition variance changes. Four passes of a
    t-like increment reweighting, with nominal variance as floor. Conditional on
    these plug-in multipliers the scatter is integrated again. No observation
    receives lower measurement error. This is not a full Bayesian jump posterior.
    """
    ok = np.isfinite(y) & np.isfinite(se)
    if ok.sum() < 2:
        return np.full((2, len(y)), np.nan)
    r = np.where(ok, se, 0.)[None, :] ** 2 + SCATTER[:, None] ** 2
    q = np.full(len(y), step**2)
    for it in range(5 if jumps else 1):
        m, s = np.zeros(len(NODES)), np.full(len(NODES), 1.7**2)
        logw = np.log(WEIGHTS) - .5 * (SCATTER / .05)**2
        for j in range(len(y)):
            s += q[j]
            if ok[j]:
                v = s + r[:, j]
                logw -= .5 * (np.log(v) + (y[j] - m)**2 / v)
                m += (y[j] - m) * s / v
                s *= r[:, j] / v
        w = softmax(logw)
        mu, var = rts(np.broadcast_to(y, r.shape), r, np.broadcast_to(q, r.shape), 1.7)
        a = w @ mu
        if jumps and it < 4:
            q[1:] = step**2 + np.minimum(np.diff(a)**2 / 2, .30**2)
    sd = np.sqrt(w @ (var + (mu - a)**2))
    return np.where(ok, [a, sd], np.nan)


def median_curve(y, se, rolling=False):
    out = np.full((2, len(y)), np.nan)
    for j in np.flatnonzero(np.isfinite(y)):
        a, b = (max(0, j-2), j+3) if rolling else (j//5*5, j//5*5+5)
        good = np.isfinite(y[a:b])
        x, e = y[a:b][good], se[a:b][good]
        if rolling and len(x) < 3:
            out[:, j] = y[j], se[j]
        else:
            # Descriptive normal large-sample median scale. A singleton has
            # measurement error only. Repeated windows do not earn extra hits.
            sd = e[0] if len(x) == 1 else np.sqrt(
                np.pi / 2 * max(np.var(x, ddof=1), np.mean(e**2)) / len(x))
            out[:, j] = np.median(x), sd
    return out


def fit(y, se, step=.04, check=False):
    assert y.shape == se.shape == (90,)
    assert np.isfinite(se[np.isfinite(y)]).all()
    result = {}
    for key in ('fixed', 'rolling', 'walk', 'jump'):
        blocks = []
        for i, j in PARTS:
            a, b = y[i:j], se[i:j]
            if key in ('fixed', 'rolling'):
                block = median_curve(a, b, key == 'rolling')
            else:
                block = walk(a, b, step, key == 'jump')
            if check and key == 'walk':
                from scripts.paper.figure_03.p01_vigor_dynamics import smooth
                expected = smooth(a, b, step=step, interval=False)[:, 1]
                np.testing.assert_allclose(block[0], np.where(np.isfinite(a), expected, np.nan),
                                           atol=2e-9, rtol=0)
            blocks.append(block)
        result[key] = np.hstack(blocks)
    return result

