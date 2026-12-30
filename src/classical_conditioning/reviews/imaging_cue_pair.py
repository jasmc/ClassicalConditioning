"""Descriptive comparisons between two cue visits. All page IDs are one-based."""
import numpy as np


def before(ids, start, stop, cutoff):
    """Select complete pages in [0, cutoff) from unmasked IDs. Times in ms."""
    ids = np.asarray(ids)
    if (ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu" or
            min(ids) < 1 or max(ids) > len(start) or len(start) != len(stop) or
            (np.diff(ids.astype(int)) <= 0).any() or not 0 < cutoff < np.inf):
        raise ValueError("Invalid page selection")
    a, b = start[ids-1], stop[ids-1]
    if not np.all(np.isfinite(a) & np.isfinite(b) & (b > a)):
        raise ValueError("Invalid page time")
    return ids[(a >= 0) & (b <= cutoff)].tolist()


def shared_interval(spans):
    """Intersect continuous time spans, never summing across missing pages."""
    arr = np.asarray(spans)
    if arr.ndim != 2 or not len(arr) or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError("Missing or invalid times")
    lo, hi = arr[:, 0].max(), arr[:, 1].min()
    if hi <= lo:
        raise ValueError("No common coverage")
    return [float(lo), float(hi)]


def binned(frames):
    """Historical visit survey, two 3-page means on the 3 x 3 grid."""
    y = np.asarray(frames)
    if y.shape != (6, 398, 625):
        raise ValueError("Need the original six-page visit")
    return np.rint(bin3(y.reshape(2, 3, 398, 625).mean(1))*4).clip(0, 65535).astype("u2")


def bin3(images):
    a = np.asarray(images)
    return a[..., :396, :624].reshape(*a.shape[:-2], 132, 3, 208, 3).mean((-3, -1))


def capped(images):
    cap = np.percentile(images, 99.5, axis=(-2, -1), keepdims=True)
    return np.minimum(images, cap)
