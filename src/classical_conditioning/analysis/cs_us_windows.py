"""Event windows for the December CS/baseline vigor decision on the 700 Hz grid."""

import json
from functools import lru_cache
from importlib.resources import files

import numpy as np
from classical_conditioning.config.protocols import SESSION, VERIFICATION_POLICY
from classical_conditioning.preprocessing.bout_detector import DETECTOR_SETTINGS


POLICY = "logged-paired-us-matched-unpaired-100ms-and-0ms-v1"


@lru_cache(maxsize=1)
def _reviewed_maps():
    maps = files("classical_conditioning.config").joinpath("reviewed_cs_us_pairs.json")
    return json.loads(maps.read_bytes())["recordings"]


def reviewed_pair_map(recording_id):
    return _reviewed_maps().get(recording_id)


def resolve_pairs(recording_id, conditioned, protocol_sha256, n_cs, n_us):
    """Resolve the authenticated nonstandard map or the complete standard schedule."""
    reviewed = reviewed_pair_map(recording_id)
    if reviewed:
        if (protocol_sha256, n_cs, n_us) != (reviewed["protocol_sha256"], reviewed["cs"], reviewed["us"]):
            raise ValueError(f"{recording_id}: protocol or event counts differ from the reviewed pair map")
        return dict(reviewed["pairs"]) if conditioned else {}
    if not conditioned:
        return {}
    if (n_cs, n_us) != (SESSION.cs_count, SESSION.complete_us_count):
        return None
    first = 1 + sum(p.cs_count for p in SESSION.phases[:2])
    all_train = range(first, first + SESSION.phases[2].cs_count)
    return dict(zip((cs for cs in all_train if cs not in SESSION.training_catch_cs),
                    range(SESSION.first_training_us, SESSION.first_training_us + SESSION.paired_count), strict=True))


def resolve_endpoint(cue_ms, cue_end_ms, nominal_ms, paired_onset_ms=None):
    """Validate actual paired latency against the assay gap from the logged CS offset."""
    if paired_onset_ms is None:
        return int(cue_ms + nominal_ms)
    expected_gap = nominal_ms - int(1000 * SESSION.cs_duration_s)
    if (paired_onset_ms <= cue_ms + 200 or
            abs(paired_onset_ms - cue_end_ms - expected_gap) > VERIFICATION_POLICY.timing_tolerance_ms):
        raise ValueError("unresolved_paired_us_gap")
    return int(paired_onset_ms)


def overlap_ids(intervals, bounds, paired_us=None):
    lo, hi = bounds
    return [ordinal for ordinal, (start, stop) in enumerate(intervals, 1)
            if ordinal != paired_us and start < hi and stop > lo]


def event_windows(cue_ms, endpoint_ms, margin_ms):
    """Return left-closed, right-open bounds in absolute integer milliseconds."""
    if margin_ms not in (0, 100) or endpoint_ms - cue_ms <= 2 * margin_ms:
        raise ValueError("Invalid CS–US endpoint or timing margin")
    return ((cue_ms - 15000, cue_ms - margin_ms),
            (cue_ms + margin_ms, endpoint_ms - margin_ms))


def grid_edges(epoch_ms, bounds):
    return [-((-(int(edge) - int(epoch_ms)) * 7) // 10) for edge in bounds]


def grid_slice(frame_ids, epoch_ms, bounds):
    """Find both cuts by exact integer ceiling before searching the saved grid."""
    return slice(*np.searchsorted(frame_ids, grid_edges(epoch_ms, bounds)))


def finite_support(bouts):
    """Finite SG speed support from the locked detector's inclusive bout edges."""
    starts = bouts.first_grid_id.to_numpy()
    ends = bouts.last_grid_id.to_numpy()
    if np.any(ends < starts) or np.any(starts[1:] <= ends[:-1]):
        raise ValueError("Detector bouts must be ordered disjoint grid intervals")
    left, right = DETECTOR_SETTINGS["sg_vigor_support_relative_to_node_inclusive"]
    support = bouts.assign(first_grid_id=starts - left, last_grid_id=ends - right)
    return support.loc[support.first_grid_id <= support.last_grid_id]


def counts_in_runs(runs, bounds, epoch):
    first, last = grid_edges(epoch, bounds)
    starts = np.maximum(runs.first_grid_id.to_numpy(), first)
    ends = np.minimum(runs.last_grid_id.to_numpy() + 1, last)
    return int(np.maximum(ends - starts, 0).sum())


def validate_finite_support(recording_id, ids, bouts, *, require_full):
    support = finite_support(bouts)
    first, last = support.first_grid_id.to_numpy(), support.last_grid_id.to_numpy()
    membership = np.searchsorted(first, ids, side="right") - 1
    if (np.any(np.diff(ids) <= 0) or np.any(membership < 0) or
            np.any(ids > last[membership]) or
            (require_full and len(ids) != np.sum(last - first + 1))):
        raise ValueError(f"{recording_id}: saved finite vigor disagrees with locked SG support")


def pulse_bounds(pulses):
    """Conservative interval bounds from source-order neighbors for rounded edges."""
    starts = [p.Beg if getattr(p, "GridStartStatus", getattr(p, "GridOnsetStatus", "")) != "coarse_timestamp" else None
              for p in pulses]
    ends = [p.End if getattr(p, "GridEndStatus", "") != "coarse_timestamp" else None
            for p in pulses]
    return [(lo if lo is not None else max((t for t in starts[:i] if t is not None), default=-np.inf),
             hi if hi is not None else min((t for t in ends[i+1:] if t is not None), default=np.inf))
            for i, (lo, hi) in enumerate(zip(starts, ends))]


def summarize_vigor(baseline, response):
    """Compare arithmetic moving-sample means and positive-sample log medians."""
    means = []
    medians = []
    result = {}
    for label, data in (("baseline", baseline), ("response", response)):
        data = np.asarray(data, dtype=float)
        finite = data[np.isfinite(data)]
        if np.any(finite < 0):
            raise ValueError("Angular speed cannot be negative")
        positive = finite[finite > 0]
        means.append(finite.mean() if finite.size else np.nan)
        medians.append(np.median(np.log(positive)) if positive.size else np.nan)
        result.update({label + "_mean": means[-1], label + "_log_median": medians[-1],
                       label + "_finite_samples": finite.size, label + "_positive_samples": positive.size})
    result.update(arithmetic_ratio=means[1] / means[0] if means[0] > 0 else np.nan,
                  log_median_difference=medians[1] - medians[0])
    return result


def evaluate_margin(frame_ids, vigor, epoch_ms, cue_ms, endpoint_ms, margin_ms, intervals,
                    paired_us=None, *, eligible=None, finite_count=None):
    """Evaluate one margin on a dense grid or authenticated sparse bout samples.

    A positive-only archive must supply the number of finite SG samples in each
    window, recovered from its authenticated bout boundaries or full grid.
    """
    bounds = event_windows(cue_ms, endpoint_ms, margin_ms)
    slices = tuple(grid_slice(frame_ids, epoch_ms, interval) for interval in bounds)
    samples = []
    for interval, portion in zip(bounds, slices):
        values = vigor[portion]
        if eligible is not None:
            values = values[eligible[portion]]
        if finite_count is not None:
            missing_zeros = finite_count(interval) - len(values)
            if missing_zeros < 0 or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError("Positive-only samples conflict with finite bout support")
            values = np.pad(values, (0, missing_zeros))
        samples.append(values)
    return (bounds, slices, tuple(overlap_ids(intervals, window, paired_us) for window in bounds),
            summarize_vigor(*samples))


def ratio_comparison(rows):
    """Describe the two margins using the same recording and CS observations."""
    primary = rows["arithmetic_ratio"]
    zero = rows["arithmetic_ratio_zero_margin"]
    common = primary.notna() & zero.notna()
    delta = (primary - zero)[common]
    return {
        "trials": len(rows),
        "defined_100ms": int(primary.count()), "defined_0ms": int(zero.count()),
        "common_defined": int(common.sum()),
        "median_primary_minus_zero_on_common": float(delta.median()) if len(delta) else None,
        "crossed_one_on_common": int(((primary[common] - 1) * (zero[common] - 1) < 0).sum()),
        "overlap_trials_100ms": int((rows.baseline_us_overlap.gt(0) | rows.response_us_overlap.gt(0)).sum()),
        "overlap_trials_0ms": int((rows.baseline_us_overlap_zero_margin.gt(0) |
                                   rows.response_us_overlap_zero_margin.gt(0)).sum()),
        "overlap_unknown_trials": int(rows.baseline_us_overlap.isna().sum()),
    }
