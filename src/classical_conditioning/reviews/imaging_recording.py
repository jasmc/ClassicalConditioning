"""Recording-wide checks. One-based physical pages, zero-based stack, milliseconds."""
import numpy as np

from classical_conditioning.reviews.imaging_cue_trace import page_time


def schedule(lines):
    """Expand signed Z increments without interpreting movement direction anatomically."""
    result = []
    z = elapsed = 0
    for line, text in enumerate(lines[2:], 3):
        if not text.strip():
            continue
        trial, kind, side, duration, power, delay, repetitions, isi = map(int, text.split())
        if trial < 0:
            z += kind
        else:
            if kind not in (0, 1, 2) or repetitions != 1 or not trial:
                raise ValueError("Unsupported stimulus")
            result.append(dict(template_line=line, trial=trial, planned_um=z, kind=kind,
                               nominal_elapsed_ms=elapsed, nominal_US_ms=duration,
                               delay_ms=delay, power=power, side=side))
        elapsed += isi
    return result


def pulse_span(start, stop, gate, onset, offset):
    """Keep every physical page touched by a logged pulse, including split pulses."""
    if not gate[2] or not gate[1] > gate[0] or not offset > onset:
        raise ValueError("Incomplete gate or pulse")
    pages = np.flatnonzero((start < offset) & (stop > onset))
    if (not pages.size or (np.diff(pages) != 1).any() or start[pages[0]] > onset
            or stop[pages[-1]] < offset or not np.array_equal(stop[pages[:-1]], start[pages[1:]])):
        raise ValueError("Pulse outside complete scans")
    lead = onset - page_time(gate[0], start, stop)
    lag = page_time(gate[1], start, stop) - offset
    return dict(first=int(pages[0])+1, last=int(pages[-1])+1, lead_ms=lead, lag_ms=lag,
                enclosed=min(lead, lag) >= 0)


def rank_profile(scores, shifts, radius):
    values = np.asarray(scores)
    shifts = np.asarray(shifts)
    if (values.ndim != 1 or values.size < 2 or not np.isfinite(values).all()
            or shifts.shape != (values.size, 2) or not np.isfinite(shifts).all()
            or np.abs(shifts).max() > radius):
        raise ValueError("Invalid stack profile")
    first, second = np.argsort(-values, kind="stable")[:2]
    dy, dx = shifts[first]
    return dict(z=int(first), second=int(second), peak=values[first], gap=values[first]-values[second],
                dy=dy, dx=dx, edge=first in (0, len(values)-1), limit=max(abs(dy), abs(dx)) == radius)


def slot_keys(trials):
    """Require the archive to identify every position in each repeated group."""
    if trials.duplicated(["plane", "local_trial"]).any() or trials.target_CS.duplicated().any():
        raise ValueError("Ambiguous trial assignment")
    groups = {}
    for plane, group in trials.groupby("plane"):
        order = group.sort_values("local_trial")
        if order.local_trial.tolist() != [0, 1, 2, 3]:
            raise ValueError("Missing or unexpected local trial")
        groups[int(plane)+1] = tuple(map(int, order.target_CS))
    return groups
