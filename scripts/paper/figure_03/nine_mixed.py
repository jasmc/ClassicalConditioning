"""Five exploratory control-referenced reconstructions of the same log vigor contrast.

The caller supplies eligible *unpaired* peers in the focal series' units, excluding
the target (and any held-out days) from all upstream estimates. This module has no
label, group, outcome-based selection, classification threshold or I/O. It uses
scheduled positions, retaining estimates only at measured positions. An absent
estimate is never a measured zero. Pre, Training, early Test and later Test are
separate. Only the legacy changes also require the fish's measured late Pre.

Working SDs are prespecified on the natural log scale, not fitted to group counts.
Model SDs describe uncertainty in the latent level at one measured position,
not variation of a new bout, a simultaneous band or an individual significance
threshold. They include reference estimation error under the stated covariance
and are conditional on the supplied peers, their series adjustment and the model.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline


METHODS = ("legacy", "epoch", "spline", "gamm", "state")
PHASES = ((0, 10), (10, 60), (60, 65), (65, 90))
MIN_PEERS = 3
EXTRA_SD = 0.05  # additional trial scatter, as in the earlier spline comparison
LEVEL_SD = 0.12
DEPARTURE_SD = 0.10
CHANGE_SD = 0.15
EPOCH_RHO = 0.50
BEND_SD = (0.0, 0.04, 0.12, 0.30)
PERSISTENCE = (0.10, 0.50, 0.80, 0.95)


def _legacy(y, var, out, shrink):
    """Two stages on the original Script 6 LogMedian scale, with no second log.

    Weighted block estimates use CS10-14 as a measured, unshrunk anchor. Fit
    control changes from their own anchor using only paired observations.
    Shrink the *change*, including measurement error from both its ends.
    For plotting on the original scale add back the same measured Pre level.
    The resulting predictor of the block level is g*y + (1-g)*(pre+ref).
    Its prediction error variance includes Pre once, weighted by (1-g)^2.
    Different blocks share Pre, so their SDs cannot be treated as independent.
    """
    precision = (1 / var).reshape(len(y), 18, 5)
    total = precision.sum(axis=2)
    values = (precision * y.reshape(len(y), 18, 5)).sum(axis=2)
    means = values / np.where(total > 0, total, 1)
    errors = 1 / np.where(total > 0, total, np.inf)
    anchor = (precision[:, 1] > 0).sum(axis=1) >= 2
    paired = (total[1:] > 0) & anchor[1:, None]
    weights = paired / (errors[1:] + errors[1:, 1:2] + CHANGE_SD**2)
    den = weights.sum(axis=0)
    ctrl_var = 1 / np.where(den > 0, den, np.inf)
    change = (weights * (means[1:] - means[1:, 1:2])).sum(axis=0) * ctrl_var
    prior = means[0, 1] + change
    prior_var = ctrl_var + CHANGE_SD**2 / shrink
    gain = prior_var / (prior_var + errors[0, 1] + errors[0])
    fitted = prior + gain * (means[0] - prior)
    variance = gain**2 * errors[0] + (1 - gain)**2 * (errors[0, 1] + prior_var)
    supported = (paired.sum(axis=0) >= MIN_PEERS) & anchor[0]
    # Display both observed Pre blocks directly. Post-Pre data never inform them.
    supported[:2] = True
    fitted[:2] = means[0, :2]
    variance[:2] = errors[0, :2]
    supported &= total[0] > 0
    out[0][:] = np.repeat(np.where(supported, fitted, np.nan), 5)
    out[1][:] = np.repeat(np.where(supported, np.sqrt(variance), np.nan), 5)


@lru_cache(maxsize=4)
def _designs(n):
    """Deterministic phase designs. No observed values or fitted peers are cached."""
    t = np.linspace(0, 1, n)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    # Ten-cue Training periods, five-cue periods elsewhere.
    epoch = np.arange(n) // (10 if n == 50 else 5)
    step = np.eye(epoch[-1] + 1)[epoch]
    level = LEVEL_SD**2
    scale = DEPARTURE_SD**2
    epoch_k = level + scale * EPOCH_RHO ** np.abs(np.subtract.outer(epoch, epoch))

    # Linear Pre, quadratic early Test, cubic Training with one central knot,
    # cubic late Test. This fixed basis also estimates the common control curve.
    degree = {10: 1, 50: 3, 5: 2, 25: 3}[n]
    knots = [0] * (degree + 1) + ([0.5] if n == 50 else []) + [1] * (degree + 1)
    basis = BSpline.design_matrix(t, knots, degree).toarray()
    bbt = basis @ basis.T
    fixed = level + scale * bbt / np.diag(bbt).mean()

    # Gaussian additive mixed model. A random line and an independent natural
    # cubic smooth. Project integrated Wiener covariance off the line on the
    # *scheduled* grid and normalize the mean marginal variance of the bend.
    x = 2 * t - 1
    line = level + scale * np.outer(x, x)
    projection = np.eye(n) - np.ones((n, n)) / n - np.outer(x, x) / (x @ x)
    a = np.minimum.outer(t, t)
    raw = a**2 * (3 * np.maximum.outer(t, t) - a) / 6
    bend = projection @ raw @ projection.T
    bend = (bend + bend.T) / (2 * np.diag(bend).mean())
    adaptive = line + np.square(BEND_SD)[:, None, None] * bend
    # Exact marginal covariance of a stationary Gaussian AR(1) departure.
    # Gaps of m cues retain rho**m, not the correlation of adjacent trials.
    ar = CHANGE_SD**2 * np.asarray(PERSISTENCE)[:, None, None] ** lag
    # One common within-control working covariance for the three smooth models.
    ctrl = level + scale * 0.75**lag
    return step, epoch_k, basis, ctrl, fixed, adaptive, ar


def _reference(y, var, basis, covariance):
    """Control-only marginal WLS curve and model-based clustered covariance.

    For fish i with diagonal weights Wi and fixed design B the coefficient
    estimator is A sum_i Wi yi, A = (B' sum_i Wi B)^(-1) B'. Its covariance
    includes all within-fish terms Wi (K + Ri) Wi. Repeated trials never count
    as independent estimates of the control mean. No unanchored fallback.
    """
    w = 1 / (var + np.diag(covariance))
    normal = basis.T @ (w.sum(axis=0)[:, None] * basis)
    if np.linalg.matrix_rank(normal) < len(normal):
        return None
    operator = basis @ np.linalg.solve(normal, basis.T)
    mean = operator @ (w * y).sum(axis=0)
    cluster = (w.T @ w) * covariance
    cluster.flat[::len(cluster) + 1] += (w**2 * np.where(w > 0, var, 0)).sum(axis=0)
    error = operator @ cluster @ operator.T
    return mean, (error + error.T) * 0.5


def _posterior(y, var, center, kernels):
    """Gaussian latent-level update, optionally averaged over a variance grid.

    Each candidate has equal prior mass. Weights are proportional to its
    Gaussian marginal likelihood for this fish in this phase. Mixture SDs
    incorporate within-candidate and between-candidate uncertainty.
    """
    diff = y - center
    obs_cov = kernels + np.diag(var)
    solved = np.linalg.solve(obs_cov, kernels)
    mean = center + diff @ solved
    variance = var * solved.diagonal(axis1=-2, axis2=-1)
    if kernels.ndim == 2:
        return mean, np.sqrt(np.maximum(0, variance))
    # (I - K V^-1) diff = R V^-1 diff, with R the measurement variance.
    quadratic = ((y - mean) / var) @ diff
    log_weight = -0.5 * (np.linalg.slogdet(obs_cov)[1] + quadratic)
    weights = np.exp(log_weight - log_weight.max())
    weights /= weights.sum()
    pooled = weights @ mean
    total = weights @ (variance + (mean - pooled)**2)
    return pooled, np.sqrt(np.maximum(0, total))


def _predict(y, var, ref, index, kernels, shrink, out):
    """Condition at measured positions only, integrating control-curve error."""
    m, c = ref
    ix = np.ix_(index, index)
    k = kernels[..., ix[0], ix[1]] / shrink + c[ix]
    mean, sd = _posterior(y[index], var[index], m[index], k)
    out[0][index], out[1][index] = mean, sd


def _phase(y, var, outputs, shrink):
    step, epoch_k, basis, ctrl, fixed, adaptive, ar = _designs(y.shape[1])
    peer_ok = np.isfinite(var[1:])
    observed = np.isfinite(var[0])
    if peer_ok.any(axis=1).sum() < MIN_PEERS:
        return
    # Each epoch needs a control anchor. Removing an unsupported column here
    # does not close gaps in the random-effects covariance.
    columns = ((peer_ok @ step) > 0).sum(axis=0) >= MIN_PEERS
    positions = np.flatnonzero(observed & step[:, columns].any(axis=1))
    if positions.size:
        ref = _reference(y[1:], var[1:], step[:, columns], epoch_k)
        if ref is not None:
            _predict(y[0], var[0], ref, positions, epoch_k, shrink, outputs["epoch"])

    # Do not project beyond the span of measured peer observations.
    support = np.flatnonzero(peer_ok.any(axis=0))
    positions = np.flatnonzero(observed)
    positions = positions[(positions >= support[0]) & (positions <= support[-1])]
    if positions.size < 2:
        return
    ref = _reference(y[1:], var[1:], basis, ctrl)
    if ref is None:
        return
    if positions.size < 3:
        adaptive = adaptive[:1]  # only the line is supported with two measurements
    for name, kernels in (("spline", fixed), ("gamm", adaptive), ("state", ar)):
        _predict(y[0], var[0], ref, positions, kernels, shrink, outputs[name])


def fit(y, se, peers, peer_se, shrink=1.0):
    """Return {method: (mean, SD)} for one 90-position log-response history.

    y, se each have shape (90,). peers, peer_se have shape (n_controls, 90).
    A measurement requires a finite response and finite nonnegative SE.
    Missing observations and whole phases with fewer than two measurements
    remain NaN. shrink is the relative prior precision of fish deviations:
    1 is the working model, 0.5 doubles random-effect variances (weaker pull).
    Control centers, their uncertainty and observed errors stay fixed.
    """
    y, se, peers, peer_se = (np.asarray(a, dtype=float) for a in (y, se, peers, peer_se))
    if y.shape != (90,) or se.shape != y.shape:
        raise ValueError("Expected 90 scheduled focal responses and 90 SEs")
    if peers.ndim != 2 or peers.shape[1] != 90 or peer_se.shape != peers.shape:
        raise ValueError("Expected paired n by 90 control arrays")
    if not np.isfinite(shrink) or shrink <= 0:
        raise ValueError("shrink must be positive and finite")
    if (se < 0).any() or (peer_se < 0).any():
        raise ValueError("Measurement SE cannot be negative")
    raw = np.vstack((y, peers))
    errors = np.vstack((se, peer_se))
    ok = np.isfinite(raw) & np.isfinite(errors)
    values = np.where(ok, raw, 0.0)
    var = np.where(ok, errors**2 + EXTRA_SD**2, np.inf)
    out = {k: (np.full(90, np.nan), np.full(90, np.nan)) for k in METHODS}
    if len(peers) < MIN_PEERS:
        return out
    _legacy(values, var, out["legacy"], shrink)
    for start, end in PHASES:
        segment = slice(start, end)
        if ok[0, segment].sum() < 2:
            for a in out["legacy"]:
                a[segment] = np.nan
            continue
        members = {k: (m[segment], s[segment]) for k, (m, s) in out.items()}
        _phase(values[:, segment], var[:, segment], members, shrink)
    for m, s in out.values():
        m[~ok[0]] = s[~ok[0]] = np.nan
    return out
