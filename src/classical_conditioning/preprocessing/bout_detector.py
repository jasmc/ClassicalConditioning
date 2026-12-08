"""Recording-wide implementation of the frozen 4 December 2026 bout detector."""

from contextlib import contextmanager
import mmap
import tempfile

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


TRACKING_SUPPORT_VERSION = "grid700-bw40-max20-thr2-gap20-dur40-sg7-v1"
DETECTOR_VALID_COLUMN = "bout_detector_valid"
BOUT_ID_COLUMN = "bout_detector_id"
ENVELOPE_COLUMN = "bout_detector_envelope_deg_per_ms"
SELECTED_SPEED_COLUMN = "legacy_distal_angular_speed_rad_per_ms"
RAW_DISTAL_SPEED_COLUMN = "raw_distal_angular_speed_rad_per_ms"
RESULT_DTYPE = np.dtype([
    (DETECTOR_VALID_COLUMN, "?"), (BOUT_ID_COLUMN, "<i4"),
    (ENVELOPE_COLUMN, "<f4"), (SELECTED_SPEED_COLUMN, "<f8"),
])
_FS = 700
_DT = 1000 / _FS
_ORDER, _CUTOFF, _PAD = 3, 40, 12
_LEFT, _RIGHT = 10, 9
_WIDTH = _LEFT + _RIGHT + 1
_SG_NUMERATOR = [-2, 3, 6, 7, 6, 3, -2]
_SG_DIVISOR = 21
_SG = np.array(_SG_NUMERATOR) / _SG_DIVISOR
_SG_LEFT, _SG_RIGHT = len(_SG) // 2 + 1, len(_SG) // 2
_HALF_POWER_WARP = np.tan(np.pi * _CUTOFF / _FS) / (np.sqrt(2) - 1)**(1 / (2 * _ORDER))
_ONE_PASS_HZ = float(_FS / np.pi * np.arctan(_HALF_POWER_WARP))
DETECTOR_SETTINGS = {
    "id": TRACKING_SUPPORT_VERSION,
    "freeze_id": "shared-routine-swim-bouts-40hz-20261204",
    "sampling_hz": _FS,
    "spatial_angle_rad": "(H15 + mean(H13,H14,H15)) / 2; Hk = sum(angle0,...,anglek)",
    "spatial_heading_indices_zero_based": [13, 14, 15],
    "spatial_heading_weights": [1/6, 1/6, 2/3],
    "butterworth_order_per_pass": _ORDER,
    "effective_cutoff_hz": _CUTOFF,
    "one_pass_cutoff_hz": _ONE_PASS_HZ,
    "padding": "odd reflection, forward and reverse on each supported span",
    "padding_nodes": _PAD,
    "detector_speed": "absolute adjacent difference of float32 filtered degrees times 0.7; first speed zero",
    "minimum_filterable_run_nodes": 14,
    "envelope_max_window_frames": _WIDTH,
    "envelope_support_relative_to_node_inclusive": [-_LEFT, _RIGHT],
    "baseline_subtraction": False,
    "envelope_threshold_deg_per_ms": 2.0,
    "first_and_last_eligible_nodes_inactive": True,
    "threshold_operator": ">=",
    "min_peak_deg_per_ms": 1.0,
    "min_duration_intervals": 40,
    "merge_gap_intervals_exclusive": 20,
    "merge_distance": "next first active index minus previous last active index within one supported span",
    "boundary_rule": "first and last active nodes after merging, subject to duration and internal peak",
    "within_bout_vigor": "7-node cubic SG, wrapped first difference, rad/ms, full footprint inside bout",
    "sg_smoothing_numerator": _SG_NUMERATOR,
    "sg_smoothing_denominator": _SG_DIVISOR,
    "sg_vigor_support_relative_to_node_inclusive": [-_SG_LEFT, _SG_RIGHT],
}


def spatial_distal_angle(local_angles, supported):
    """Reproduce the legacy sequential spatial endpoint update on the logged 16 local angles."""
    headings = np.cumsum(local_angles, axis=1, dtype=np.float64)
    distal = (headings[:, -1] + headings[:, -3:].mean(axis=1)) / 2
    return np.where(supported, distal, np.nan)


@contextmanager
def temporary_array(workspace, length, dtype):
    """An on-disk numerical work array with a bounded lifetime, also on Windows."""
    if not length:
        yield np.empty(0, dtype=dtype)
        return
    with tempfile.TemporaryFile(dir=workspace) as file:
        file.truncate(length * np.dtype(dtype).itemsize)
        with mmap.mmap(file.fileno(), 0) as backing:
            yield np.ndarray(length, dtype=dtype, buffer=backing)


def _runs(values, start, stop, predicate, chunk_size):
    """Yield contiguous true ranges without splitting a run at a storage boundary."""
    first = None
    for lo in range(start, stop, chunk_size):
        on = predicate(values[lo:min(stop, lo + chunk_size)])
        transitions = np.flatnonzero(np.diff(on, prepend=first is not None))
        for node in transitions + lo:
            if first is None:
                first = int(node)
            else:
                yield first, int(node)
                first = None
    if first is not None:
        yield first, stop


def _filter_span(spatial, filtered, sections, zi, first, stop, chunk_size):
    """Carry SOS state across batches, exactly as sosfiltfilt(odd, padlen=12) on the full run."""
    left = np.rad2deg(spatial[first:first+_PAD+1])
    right = np.rad2deg(spatial[stop-_PAD-1:stop])
    left_pad = 2 * left[0] - left[1:][::-1]
    right_pad = 2 * right[-1] - right[:-1][::-1]
    _, state = sosfilt(sections, left_pad, zi=zi * left_pad[0])
    for lo in range(first, stop, chunk_size):
        hi = min(stop, lo + chunk_size)
        filtered[lo:hi], state = sosfilt(sections, np.rad2deg(spatial[lo:hi]), zi=state)
    tail, _ = sosfilt(sections, right_pad, zi=state)
    _, state = sosfilt(sections, tail[::-1], zi=zi * tail[-1])
    for hi in range(stop, first, -chunk_size):
        lo = max(first, hi - chunk_size)
        backwards, state = sosfilt(sections, filtered[lo:hi][::-1], zi=state)
        filtered[lo:hi] = backwards[::-1]


def _joined(crossings):
    current = None
    for start, stop in crossings:
        if current is None:
            current = (start, stop)
        elif start - (current[1] - 1) < DETECTOR_SETTINGS["merge_gap_intervals_exclusive"]:
            current = (current[0], stop)
        else:
            yield current
            current = (start, stop)
    if current is not None:
        yield current


def _has_peak(angle, first, stop, chunk_size):
    for lo in range(first + 1, stop, chunk_size):
        hi = min(stop, lo + chunk_size)
        delta = np.diff(angle[lo-1:hi].astype(np.float32))
        if np.max(np.abs(delta)) * (_FS / 1000) >= DETECTOR_SETTINGS["min_peak_deg_per_ms"]:
            return True
    return False


def score_recording(spatial_rad, output, workspace, *, chunk_size=250_000):
    """Write supported envelope, recording-global IDs and selected vigor in acquisition order.

    The producer puts NaN on every unsupported or nonadjacent first observation.
    No dense allocation proportional to missing grid time is necessary. Scratch
    resides on disk; filter state crosses every batch boundary within a valid run.
    """
    if chunk_size < 1 or output.dtype != RESULT_DTYPE or output.shape != spatial_rad.shape:
        raise ValueError("Expected matching spatial and result arrays and a positive chunk size.")
    output[DETECTOR_VALID_COLUMN] = False
    output[BOUT_ID_COLUMN] = 0
    output[ENVELOPE_COLUMN] = np.nan
    output[SELECTED_SPEED_COLUMN] = np.nan
    sections = butter(_ORDER, _ONE_PASS_HZ, fs=_FS, output="sos")
    zi = sosfilt_zi(sections)
    envelope = output[ENVELOPE_COLUMN]
    event_id = 0
    with temporary_array(workspace, len(output), np.float64) as filtered:
        for first, stop in _runs(spatial_rad, 0, len(output), np.isfinite, chunk_size):
            if stop - first < _WIDTH:
                # Shorter spans cannot supply a full centered maximum.
                continue
            _filter_span(spatial_rad, filtered, sections, zi, first, stop, chunk_size)
            begin, end = first + _LEFT, stop - _RIGHT
            for lo in range(begin, end, chunk_size):
                hi = min(end, lo + chunk_size)
                left = lo - _LEFT
                angles = filtered[left:hi+_RIGHT].astype(np.float32)
                previous = np.float32(filtered[max(first, left - 1)])
                speed = np.abs(np.diff(angles, prepend=previous)) * (_FS / 1000)
                windows = np.lib.stride_tricks.sliding_window_view(speed, _WIDTH)
                envelope[lo:hi] = np.max(windows, axis=1)
            output[DETECTOR_VALID_COLUMN][begin:end] = True
            # The numbered detector suppresses first and last eligible nodes.
            crossings = _runs(envelope, begin + 1, end - 1,
                              lambda v: v >= DETECTOR_SETTINGS["envelope_threshold_deg_per_ms"], chunk_size)
            for a, b in _joined(crossings):
                if b - 1 - a < DETECTOR_SETTINGS["min_duration_intervals"] or not _has_peak(filtered, a, b, chunk_size):
                    continue
                event_id += 1
                output[BOUT_ID_COLUMN][a:b] = event_id
                for lo in range(a + _SG_LEFT, b - _SG_RIGHT, chunk_size):
                    hi = min(b - _SG_RIGHT, lo + chunk_size)
                    sg = np.convolve(spatial_rad[lo-_SG_LEFT:hi+_SG_RIGHT], _SG, mode="valid")
                    delta = (np.diff(sg) + np.pi) % (2 * np.pi) - np.pi
                    output[SELECTED_SPEED_COLUMN][lo:hi] = np.abs(delta) / _DT
