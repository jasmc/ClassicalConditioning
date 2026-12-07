"""Author-selected row-wise median/MAD normalization for CS heatmaps."""

import numpy as np


RECIPE = "baseline-mad-robust-z-v1"
NORMAL_MAD = 0.6744897501960817


def normalize_baseline_rows(values: np.ndarray, times_s: np.ndarray):
    """Return unclipped scores, finite baseline counts, centers and scales."""
    values = np.ma.masked_invalid(np.asarray(values, dtype=float))
    baseline = values[:, (times_s >= -15.0) & (times_s < 0.0)]
    counts = baseline.count(axis=1)
    center = np.ma.median(baseline, axis=1).filled(np.nan)
    scale = np.ma.median(np.ma.abs(baseline - center[:, None]), axis=1).filled(np.nan) / NORMAL_MAD
    divisor = np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)
    normalized = (values.filled(np.nan) - center[:, None]) / divisor[:, None]
    return normalized, counts, center, scale
