"""PMT dark intervals and relative clock checks for acquisition review."""

import numpy as np


def dark_intervals(maxima, first_page, period_ms, *, threshold=200,
                   bridge_ms=50, minimum_ms=800):
    """Return one-based fractional [start, stop) pages and completeness.

    Assume acquisition rows are uniform over a period. This interpolation
    is a timing approximation. Edge-clipped runs remain visible for QC.
    """
    values = np.asarray(maxima)
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or first_page < 1 or period_ms <= 0 or minimum_ms <= 0 or bridge_ms < 0
            or not np.isfinite([period_ms, minimum_ms, bridge_ms, threshold]).all()):
        raise ValueError("Invalid raster window or timing")
    h = values.shape[1]
    dark = (values < threshold).ravel()
    changes = np.diff(np.r_[False, dark, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if not len(starts):
        return []
    separate = (starts[1:] - ends[:-1]) * period_ms / h > bridge_ms
    return [(first_page + a / h, first_page + b / h, bool(a and b < dark.size))
            for a, b in zip(starts[np.r_[True, separate]], ends[np.r_[separate, True]])
            if (b - a) * period_ms / h >= minimum_ms]


def edge_offsets(intervals, return_ms, first_return_page, pulse_ms):
    """Subtract corresponding logged pulse edges. Do not extrapolate."""
    t = np.asarray(return_ms, dtype=float)
    edges = np.asarray(intervals, dtype=float)
    pulses = np.asarray(pulse_ms, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or edges.ndim != 2 or edges.shape[1] != 2 or pulses.shape != edges.shape
            or np.any(np.diff(pulses, axis=1) <= 0) or np.any(np.diff(edges, axis=1) <= 0)
            or not np.isfinite(edges).all() or not np.isfinite(pulses).all()):
        raise ValueError("Expected increasing timestamps and paired edge times")
    imaging = np.interp(edges - first_return_page, np.arange(len(t)), t,
                        left=np.nan, right=np.nan)
    return imaging - pulses


def check_rate(elapsed_h, offsets_ms, *, reference_ms_h):
    """Fit the joint offset and predict later events from early events only."""
    x = np.asarray(elapsed_h, dtype=float)
    offsets = np.asarray(offsets_ms, dtype=float)
    if (x.ndim != 1 or len(x) < 6 or offsets.shape != (len(x), 2)
            or not np.isfinite(x).all() or not np.isfinite(offsets).all()
            or np.any(np.diff(x) <= 0) or not np.isfinite(reference_ms_h)):
        raise ValueError("Need at least six ordered, complete landmark pairs")
    y = offsets.mean(axis=1)
    rate, intercept = np.polyfit(x, y, 1)
    split = len(y) // 2
    early = np.polyfit(x[:split], y[:split], 1)
    later = x[split:]
    fixed = reference_ms_h * later + np.mean(y[:split] - reference_ms_h * x[:split])
    return dict(rate_ms_h=rate, intercept_ms=intercept,
                edge_rates_ms_h=np.polyfit(x, offsets, 1)[0],
                residual_ms=y - intercept - rate * x,
                early_rate_ms_h=early[0], split=split,
                linear_errors_ms=y[split:] - np.polyval(early, later),
                constant_errors_ms=y[split:] - y[:split].mean(),
                reference_errors_ms=y[split:] - fixed)
