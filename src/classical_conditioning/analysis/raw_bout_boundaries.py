"""Associate smoothed-angle movement confirmations with unsmoothed angle excursions."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import ndimage


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open row intervals of contiguous true samples."""
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return starts, ends


def raw_groups(deviation, supported, time, interval_ms, noise):
    """Four valid same-sided samples beyond three noise scales establish a bend."""
    segments = []
    for sign in (-1, 1):
        starts, ends = runs(supported & (sign * deviation > 3 * noise))
        sustained = ends - starts >= 4
        segments.extend(zip(starts[sustained], ends[sustained], strict=True))
    groups = []
    for start, end in sorted(segments):
        if groups:
            previous_end = groups[-1][1]
            gap_ms = time[start] - (time[previous_end - 1] + interval_ms)
            if gap_ms < 20 and supported[previous_end:start].all():
                groups[-1] = (groups[-1][0], end)
                continue
        groups.append((start, end))
    return groups


def resolve_raw_bouts(angle, time, interval_ms, raw_valid, confirmation_valid,
                      envelope, confirmation_ids, *, audit=None):
    """Count connected supported raw excursions once, regardless of confirming peaks."""
    starts, ends = runs(confirmation_ids > 0)
    quiet = confirmation_valid & (envelope < np.deg2rad(1)) & (confirmation_ids == 0)
    moving = np.zeros(len(time), dtype=bool)
    unknown = np.zeros_like(moving)
    reasons = Counter()
    margin = int(np.ceil(20 / interval_ms))
    for start, end in zip(starts, ends, strict=True):
        lo, hi = np.searchsorted(time, time[start] + np.array([-5000., 5000.]))
        rest = angle[lo:hi][quiet[lo:hi]]
        if rest.size <= 500:
            unknown[start:end] = True
            reasons["insufficient_quiet"] += 1
            if audit is not None:
                audit.append((start, end, None, None, "insufficient_quiet"))
            continue
        center = np.median(rest)
        noise = 1.4826 * np.median(np.abs(rest - center))
        if not np.isfinite(noise) or noise <= 0:
            unknown[start:end] = True
            reasons["undefined_noise"] += 1
            if audit is not None:
                audit.append((start, end, None, None, "undefined_noise"))
            continue
        groups = raw_groups(angle[lo:hi] - center, raw_valid[lo:hi],
                            time[lo:hi], interval_ms, noise)
        matches = [(lo + a, lo + b) for a, b in groups
                   if lo + a < end and lo + b > start]
        if not matches:
            unknown[start:end] = True
            reasons["no_raw_match"] += 1
            if audit is not None:
                audit.append((start, end, None, None, "no_raw_match"))
            continue
        for a, b in matches:
            if (a - lo < margin or hi - b < margin or end > hi
                    or not raw_valid[a - margin:b + margin].all()
                    or not confirmation_valid[a:b].all()):
                unknown[min(a, start):max(b, end)] = True
                reasons["censored_interval"] += 1
                status = "censored_interval"
            else:
                moving[a:b] = True
                status = "resolved"
            if audit is not None:
                audit.append((start, end, a, b, status))

    # Resolve the union first. An incomplete local estimate cannot erase a
    # supported raw interval supplied by another confirmation of the same swim.
    valid = confirmation_valid & raw_valid & (~unknown | moving)
    bout_ids, _ = ndimage.label(moving)
    return valid, moving, bout_ids.astype(np.int32), dict(reasons)
