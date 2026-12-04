"""Resample tracker geometry onto the grid anchored at the fitted capture reference.

FrameID on this lattice is a grid index. The source identifiers and interpolation
weight travel with the geometry so an analyst can recover the measured endpoints.
"""
from dataclasses import dataclass

import numpy as np

from classical_conditioning.preprocessing.candidate_metric_kernel import _tail_point_weights

RATE_HZ = 700
INTERVAL_MS = 1000.0 / RATE_HZ


@dataclass
class GridChunk:
    indices: np.ndarray
    left_id: np.ndarray
    right_id: np.ndarray
    weight: np.ndarray
    x: np.ndarray
    y: np.ndarray
    angles: np.ndarray
    segment: np.ndarray


def _ceil_grid(offset: float) -> int:
    # Search in exactly the same floating-point lattice used to generate times.
    i = int(np.floor(offset / INTERVAL_MS))
    return i if i * INTERVAL_MS >= offset else i + 1


def _continuous_angles(angles: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Unwrap individual local bends only within their consecutive finite runs."""
    result = angles.copy()
    for col in range(angles.shape[1]):
        values = angles[:, col]
        finite = np.isfinite(values)
        adjacent = finite[1:] & finite[:-1] & (np.diff(ids) == 1)
        # The common case needs no transformation; preserve observed values exactly.
        jumps = adjacent & (np.abs(np.diff(values)) > np.pi)
        if jumps.any():
            breaks = np.flatnonzero(~adjacent) + 1
            for block in np.split(np.arange(len(ids)), breaks):
                if len(block) > 1 and jumps[block[0]:block[-1]].any():
                    result[block, col] = np.unwrap(values[block])
    return result


class UniformTrackingGrid:
    """Stream [first matched time, last matched time) with a single recording-wide phase."""

    def __init__(self, clock, minimum_valid_point_fraction: float):
        self.clock = clock
        self.minimum_valid_point_fraction = minimum_valid_point_fraction
        self.carry = None
        self.last_segment = 0

    def append(self, ids, x, y, angles) -> GridChunk:
        if self.carry is not None:
            ids, x, y, angles = (np.concatenate((prior, batch), axis=0)
                                 for prior, batch in zip(self.carry, (ids, x, y, angles), strict=True))
        times = self.clock.offsets(ids)
        angles = _continuous_angles(angles, ids)
        self.carry = tuple(array[-1:].copy() for array in (ids, x, y, angles))

        # Keep unsupported landmarks missing on both axes. Individually weak rows
        # also split derivative support if a downsampled step skips across them.
        xy_ok = np.isfinite(x) & np.isfinite(y)
        frame_ok = xy_ok.mean(axis=1) >= self.minimum_valid_point_fraction
        # Match the detector's length-weighted heading support on the observed
        # edge before resampling. A collapsed landmark or invalid local bend can
        # otherwise disappear between adjacent grid samples.
        segment_lengths = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))
        headings_ok = np.isfinite(segment_lengths) & (segment_lengths > 0)
        if headings_ok.all():
            angular_edge_ok = np.ones(len(ids) - 1, dtype=bool)
        else:
            _, reference_lengths = _tail_point_weights(x, y)
            pair_ok = headings_ok[:-1] & headings_ok[1:]
            total = np.nansum(reference_lengths[1:], axis=1)
            covered = np.nansum(np.where(pair_ok, reference_lengths[1:], 0), axis=1)
            angular_edge_ok = (total > 0) & (covered >= self.minimum_valid_point_fraction * total)
        tail_ok = np.isfinite(angles).all(axis=1)
        breaks = ((np.diff(ids) != 1) | ~frame_ok[:-1] | ~frame_ok[1:]
                  | ~tail_ok[:-1] | ~tail_ok[1:] | ~angular_edge_ok)
        segment = self.last_segment + np.r_[0, np.cumsum(breaks, dtype=np.int64)]
        self.last_segment = int(segment[-1])
        indices = np.arange(_ceil_grid(times[0]), _ceil_grid(times[-1]), dtype=np.int64)
        offsets = indices * INTERVAL_MS
        right = np.searchsorted(times, offsets, side="left")
        exact = times[right] == offsets
        left = right - (~exact).astype(np.int64)
        supported = exact | (ids[right] - ids[left] == 1)
        indices, offsets, exact = indices[supported], offsets[supported], exact[supported]
        left, right = left[supported], right[supported]
        w = (offsets - times[left]) / self.clock.cadence.interval_ms

        def interpolate(values):
            # Coincident source nodes must survive even beside a missing neighbor.
            out = values[left].copy()
            interior = ~exact
            lo, hi = values[left[interior]], values[right[interior]]
            out[interior] = lo + w[interior, None] * (hi - lo)
            return out

        supported_xy = xy_ok[left] & xy_ok[right]
        xx, yy = interpolate(x), interpolate(y)
        xx[~supported_xy] = np.nan
        yy[~supported_xy] = np.nan
        local_angles = interpolate(angles)
        # Native points on either side of an unsupported edge can still be
        # observed. Interpolated angle samples inside that edge have no support.
        local_angles[(~exact) & (segment[left] != segment[right])] = np.nan
        return GridChunk(indices, ids[left], ids[right], w, xx, yy, local_angles, segment[right])
