"""Frozen offline detector and within-bout angular vigor selected on 4 December 2026.

Call detect_bouts on a full consecutive 700 Hz recording grid, before cropping
to trials or excerpts. Input is the legacy spatial distal angle in radians.
Unsupported tracking nodes must be NaN. Each nonfinite node terminates a run.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


GRID_HZ = 700
DT_MS = 1000 / GRID_HZ
SG_WEIGHTS = np.array([-2, 3, 6, 7, 6, 3, -2]) / 21


@dataclass(frozen=True)
class BoutResult:
    grid: np.ndarray
    detector_angle_deg: np.ndarray
    detector_speed_deg_per_ms: np.ndarray
    envelope_deg_per_ms: np.ndarray
    detector_valid: np.ndarray
    bout_id: np.ndarray
    intervals: np.ndarray
    sg_vigor_rad_per_ms: np.ndarray


def _runs(mask):
    """Return pairs of local indices [start, stop)."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _accepted_runs(angle, envelope):
    """Legacy thresholds within one finite envelope span; return local pairs."""
    crossings = envelope >= 2.0
    # The numbered detector deliberately leaves both boundary nodes inactive.
    crossings[[0, -1]] = False
    parts = _runs(crossings)
    if not len(parts):
        return []
    start, stop = parts[0]
    joined = []
    for next_start, next_stop in parts[1:]:
        if next_start - (stop - 1) < 20:
            stop = next_stop
        else:
            joined.append((start, stop))
            start, stop = next_start, next_stop
    joined.append((start, stop))
    accepted = []
    for start, stop in joined:
        if (stop - 1) - start >= 40:
            peak = np.max(np.abs(np.diff(angle[start:stop]))) * (GRID_HZ / 1000)
            if peak >= 1.0:
                accepted.append((start, stop))
    return accepted


def detect_bouts(grid, spatial_angle_rad):
    """Return block-local positive bout IDs and absolute [start, stop) grid intervals.

    ID zero includes quiet and unsupported nodes. detector_valid identifies
    observable envelope nodes. Vigor is defined only when the two neighboring
    SG windows (eight input nodes) fit entirely inside the same accepted bout.
    """
    grid = np.asarray(grid)
    spatial = np.asarray(spatial_angle_rad, dtype=np.float64)
    if grid.ndim != 1 or grid.dtype.kind not in 'iu':
        raise ValueError('grid must be a one-dimensional array of integer node IDs')
    if spatial.shape != grid.shape or not np.all(np.diff(grid) == 1):
        raise ValueError('angle must have one value for each consecutive grid node')

    angle = np.full(spatial.shape, np.nan)
    speed = np.full(spatial.shape, np.nan, dtype=np.float32)
    envelope = np.full_like(speed, np.nan)
    ids = np.zeros(spatial.shape, dtype=np.int32)
    vigor = np.full(spatial.shape, np.nan)
    intervals = []

    # Prewarp a 40 Hz two-pass half-power point to the one-pass critical frequency.
    w = np.tan(np.pi * 40 / GRID_HZ) / (np.sqrt(2) - 1) ** (1 / 6)
    one_pass_hz = GRID_HZ / np.pi * np.arctan(w)
    sections = butter(3, one_pass_hz, fs=GRID_HZ, output='sos')
    for first, stop in _runs(np.isfinite(spatial)):
        if stop - first <= 13:
            continue
        # The selected 40 Hz test filtered degrees, then rounded to float32 before differencing.
        angle[first:stop] = sosfiltfilt(sections, np.rad2deg(spatial[first:stop]),
                                        padtype='odd', padlen=12)
        local = angle[first:stop].astype(np.float32)
        speed[first:stop] = np.abs(np.diff(local, prepend=local[0])) * (GRID_HZ / 1000)
        if len(local) < 20:
            continue
        # The 20 samples at node i cover i-10 through i+9, inclusive.
        start_env, end_env = first + 10, stop - 9
        windows = np.lib.stride_tricks.sliding_window_view(speed[first:stop], 20)
        envelope[start_env:end_env] = np.max(windows, axis=1)
        for a, b in _accepted_runs(local[10:len(local)-9], envelope[start_env:end_env]):
            a, b = start_env + a, start_env + b
            ids[a:b] = len(intervals) + 1
            intervals.append((int(grid[a]), int(grid[b-1]) + 1))
            # First fit is centered on a+3. Assign the succeeding difference to a+4.
            filtered = np.convolve(spatial[a:b], SG_WEIGHTS, mode='valid')
            delta = (np.diff(filtered) + np.pi) % (2 * np.pi) - np.pi
            vigor[a+4:b-3] = np.abs(delta) / DT_MS

    return BoutResult(grid, angle, speed, envelope, np.isfinite(envelope), ids,
                      np.asarray(intervals, dtype=np.int64).reshape(-1, 2), vigor)
