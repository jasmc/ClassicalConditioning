"""Exploratory one-based page numbering from LabVIEW galvo feedback.

Select a continuous train separately (see imaging_feedback.regular_blocks).
This is a candidate for comparison with storage and independent PMT evidence.
It neither timestamps early pages nor certifies the first pixel or a trial.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class PageCandidate:
    segment_start_sample: int
    peak_sample: int
    peak_ms: float
    peak_prominence: float
    first_return_ms: float
    first_return_page: int
    period_ms: float
    projected_first_ms: float
    peak_minus_projection_ms: float


def propose_page(
    sample_ms, galvo, first_sample, regular_ms, *, prominence=0.05, height=0.5,
    sample_interval_ms=1.0, sample_tolerance_ms=0.001, period_tolerance_ms=3.0,
):
    """Match the first qualifying local maximum to a regular sweep train.

    Inputs include the raw startup prefix and enough subsequent data to see
    a peak fall. Sample indices are zero-based. regular_ms is the full selected
    train, in the same time coordinates as the prefix. A timestamp discontinuity
    separates attempts. Do not mix scan attempts within a continuous segment.
    The caller must check for that ambiguity and independently validate the
    proposed integer shift, including when the marker is close to a half cycle.
    """
    t, y, train = (np.asarray(x, dtype=float) for x in (sample_ms, galvo, regular_ms))
    params = [prominence, height, sample_interval_ms, sample_tolerance_ms, period_tolerance_ms]
    if (t.ndim != 1 or t.shape != y.shape or train.ndim != 1 or len(train) < 3
            or not isinstance(first_sample, (int, np.integer))
            or not 0 <= first_sample < len(t) or not np.isfinite(params).all()
            or prominence < 0 or sample_interval_ms <= 0
            or not 0 <= sample_tolerance_ms < sample_interval_ms or period_tolerance_ms < 0
            or any(not np.isfinite(x).all() for x in (t, y, train))):
        raise ValueError("Invalid signal or return train")
    intervals = np.diff(train)
    period = float(intervals.mean())
    if (np.any(intervals <= 0) or np.any(abs(intervals - period) > period_tolerance_ms)
            or abs(t[first_sample] - train[0]) > sample_tolerance_ms):
        raise ValueError("Irregular or incorrectly aligned return train")
    cuts = np.flatnonzero(abs(np.diff(t) - sample_interval_ms) > sample_tolerance_ms) + 1
    before, after = cuts[cuts <= first_sample], cuts[cuts > first_sample]
    left = int(before[-1]) if before.size else 0
    right = int(after[0]) if after.size else len(t)
    if t[right - 1] < train[1] - sample_tolerance_ms:
        raise ValueError("Insufficient continuous signal at first return")
    signal = y[left:right]
    # Keep the first sample in each run, as in the early legacy search.
    kept = np.flatnonzero(np.r_[True, np.diff(signal) != 0])
    peaks, properties = find_peaks(signal[kept], height=height, prominence=prominence)
    if not len(peaks):
        raise ValueError("No startup peak in the selected segment")
    index = left + int(kept[peaks[0]])
    delta = (train[0] - t[index]) / period
    if delta <= -0.5 or np.isclose(delta - np.floor(delta), .5, rtol=0, atol=1e-10):
        raise ValueError("No unique startup page before or at the first return")
    preceding = round(float(delta))
    projected = float(train[0] - preceding * period)
    return PageCandidate(left, index, float(t[index]), float(properties["prominences"][0]),
                         float(train[0]), preceding + 1, period, projected,
                         float(t[index] - projected))


def propose_from_returns(sample_ms, galvo, return_samples, return_ms, *, prominence=0.05):
    """Check all strong crossings before proposing a page for 1 ms feedback.

    Pass an untrimmed startup prefix and the complete read_returns arrays.
    Fail closed on resets in the return clock, a tied longest train, or two
    or more earlier crossings in its continuous prefix. A single isolated
    crossing also occurs during startup in the top recordings. Attempts
    leaving no such evidence cannot be ruled out by the feedback alone.
    """
    from scripts.reviews.imaging_feedback import regular_blocks

    samples = np.asarray(return_samples)
    times = np.asarray(return_ms, dtype=float)
    if (times.ndim != 1 or len(times) < 3 or samples.shape != times.shape
            or samples.dtype.kind not in "iu" or samples[0] < 0
            or np.any(samples[1:] <= samples[:-1]) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid or reset return clock")
    blocks = regular_blocks(times, np.median(np.diff(times)))
    best = max(blocks, key=len)
    if len(best) < 3 or sum(len(b) == len(best) for b in blocks) != 1:
        raise ValueError("No unique dominant return train")
    if np.any(abs(np.diff(samples[best]) - np.diff(times[best])) > .001):
        raise ValueError("Clock discontinuity in return train")
    first = best[0]
    result = propose_page(sample_ms, galvo, int(samples[first]), times[best],
                          prominence=prominence)
    left = result.segment_start_sample
    if np.count_nonzero(samples[:first] >= left) >= 2:
        raise ValueError("Possible earlier scan attempt in the same segment")
    prefix = samples < len(sample_ms)
    if np.any(abs(np.asarray(sample_ms)[samples[prefix]] - times[prefix]) > .001):
        raise ValueError("Return times disagree with raw prefix")
    return result
