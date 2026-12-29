"""Audit one continuous LabVIEW recording against existing behavior timing.

These are comparison routines. The camera fit and the grid own all behavior
identities. No imaging time is fed back to them. Require checks enabled.
"""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from classical_conditioning.intake import _read_chunks, _schema_for
from classical_conditioning.preprocessing.candidate_metric_kernel import _extract_arrays
from classical_conditioning.preprocessing.corrected_frame_preprocessing import CorrectedPreprocessConfig
from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_RECIPE, event_alignment, fit_native_capture_clock, stimulus_event_precision,
)
from classical_conditioning.preprocessing.uniform_tracking_grid import INTERVAL_MS, UniformTrackingGrid


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batches(path, kind):
    with path.open(encoding="utf-8-sig") as f:
        fields = f.readline().split()
    return _read_chunks(path, kind, _schema_for(kind, fields), 250000, fields)


def save(path, frame):
    frame.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(path), frame, check_dtype=False, atol=1e-7, rtol=0)


def behavior(out, old, paths, prior):
    """Repeat the production clock and both alignments, before opening image timing."""
    proto = pd.concat(batches(paths["protocol"], "protocol"), ignore_index=True)
    precision = stimulus_event_precision(paths["protocol"], proto)
    camera = pd.concat(batches(paths["camera"], "camera"), ignore_index=True)
    clock = fit_native_capture_clock(camera)
    first, last = clock.reference_row, int(clock.last_supported_frame_id)
    cid = camera.FrameID.to_numpy(dtype=np.int64)
    wall, elapsed = camera.AbsoluteTime.to_numpy(), camera.ElapsedTime.to_numpy()
    assert (np.diff(cid) == 1).all() and not clock.epoch_issues
    cfg = CorrectedPreprocessConfig()
    grid = UniformTrackingGrid(clock, cfg.minimum_valid_point_fraction)
    total = 0
    pieces = []
    for batch in batches(paths["tracking"], "tracking"):
        ids = batch.FrameID.to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(ids, cid[total:total+len(ids)])
        total += len(ids)
        keep = (ids >= cid[first]) & (ids <= last)
        if not keep.any():
            continue
        x, y, angles = _extract_arrays(batch.loc[keep].reset_index(drop=True), cfg.point_count)
        chunk = grid.append(ids[keep], x, y, angles)
        assert np.isfinite(chunk.angles).all()
        assert ((np.isfinite(chunk.x) & np.isfinite(chunk.y)).mean(axis=1)
                >= cfg.minimum_valid_point_fraction).all()
        np.testing.assert_allclose(clock.offsets(chunk.left_id) + chunk.weight*clock.cadence.interval_ms,
                                   chunk.indices*INTERVAL_MS, atol=1e-6, rtol=0)
        pieces.append(chunk.indices)
    assert total == len(cid)
    native = cid[first:np.searchsorted(cid, last, side="right")]
    lattice = np.concatenate(pieces)
    np.testing.assert_array_equal(lattice, np.arange(len(lattice)))

    def align(ids, times):
        return event_alignment(proto, ids, times, clock.epoch_ms, cs_baseline_start_ms=-15000,
                               cs_response_end_ms=None, alignment_issues=clock.epoch_issues,
                               event_precision=precision)

    offsets = clock.offsets(native)
    edges = align(native, offsets).rename(columns={"status": "tracking_clock_status",
                                                 "native_capture_first_after_ms": "capture_after_ms"})
    uniform = align(lattice, lattice*INTERVAL_MS)
    key = ["type", "event", "source_row", "edge", "logged_event_absolute_ms"]
    pd.testing.assert_frame_equal(edges[key], uniform[key])
    assert len(edges) == 2*len(proto) and not edges.duplicated(key).any()
    assert edges.tracking_clock_status.eq("supported").all() and uniform.status.eq("supported").all()
    edges["source_line"] = edges.source_row + 2
    edges["grid_id"] = uniform.capture_first_id
    edges["grid_status"] = uniform.status
    edges["grid_after_ms"] = uniform.native_capture_first_after_ms
    edges["relative_ms"] = edges.logged_event_absolute_ms - clock.epoch_ms
    pos = np.searchsorted(cid, edges.capture_first_id.to_numpy(dtype=np.int64))
    # Receipt times have independent jitter. Never use them to change a capture ID.
    residual = (wall - clock.epoch_ms) - (elapsed - elapsed[first])
    edges["receipt_delay_ms"] = (elapsed[pos] - elapsed[first]) - clock.offsets(cid[pos])
    edges["wall_minus_elapsed_ms"] = residual[pos]
    np.testing.assert_array_equal(np.sort(edges.logged_event_absolute_ms),
                                  np.sort(proto[["Beg","End"]].to_numpy().ravel()))
    prev = pd.read_csv(prior/"behavior-edges.csv")
    assert not prev.grid_geometry_weak.any()
    pd.testing.assert_frame_equal(edges, prev[edges.columns], check_dtype=False, atol=1e-6, rtol=0)
    reference = json.loads((prior/"behavior.json").read_bytes())
    summary = dict(recipe=CAPTURE_RECIPE, camera_rows=len(cid), tracking_rows=total,
                   first_id=int(cid[0]), last_id=int(cid[-1]), reference_id=int(cid[first]),
                   first_receipt_ms=int(wall[0]), tracking_matched_supported=len(native),
                   first_native=int(native[0]), last_native=int(native[-1]), grid_rows=len(lattice),
                   fps=float(clock.cadence.framerate), trailing_unsupported=int(cid[-1]-last),
                   cs_count=int((proto.Type=="Cycle").sum()), us_count=int((proto.Type=="Reinforcer").sum()),
                   elapsed_wall_outliers=int((abs(residual[first:first+len(native)]) > 2).sum()))
    assert all(reference[k] == v for k,v in summary.items())
    assert clock.epoch_ms == reference["clock"]["epoch_ms"] and first == reference["clock"]["reference_row"]
    for k in ("camera", "tracking", "protocol"):
        assert digest(paths[k]) == old["inputs"][str(paths[k])]
    save(out/"edges.csv", edges)
    return dict(**summary, epoch_ms=int(clock.epoch_ms), reference_row=int(first),
                interval_ms=float(clock.cadence.interval_ms), edge_count=len(edges),
                peak_bracket_wall_delta_ms=float(abs(residual[np.r_[pos-1,pos]]).max()),
                comparison="Same logged times, source rows, supported native and grid edges",
                edge_digest=digest(out/"edges.csv"))


def read_trace(path, n):
    """Validate every timestamp and both voltages before using sample indices as ms."""
    voltage = np.empty(n)
    second = np.empty(n)
    offset = 0
    for part in pd.read_csv(path, sep="\t", decimal=",", header=None, chunksize=400000):
        part = part.dropna(how="all")
        if part.empty:
            continue
        if part.shape[1] != 3 or part.isna().any().any():
            raise ValueError("Malformed feedback")
        stamps = pd.to_datetime(part[0], format="%d/%m/%Y  %H:%M:%S,%f").dt.as_unit("ns")
        ns = stamps.astype("int64").to_numpy()
        if offset == 0:
            start = int(ns[0])
        stop = offset+len(ns)
        if stop > n or not np.array_equal(ns, start + 1000000*np.arange(offset, stop, dtype=np.int64)):
            raise ValueError("Feedback length or sampling interval changed")
        voltage[offset:stop], second[offset:stop] = part[1], part[2]
        offset = stop
    if n < 1 or offset != n or not (np.isfinite(voltage) & np.isfinite(second)).all():
        raise ValueError("Incomplete feedback")
    return start, voltage, second


def returns(y, flank=3):
    neg = np.signbit(y)
    j = np.flatnonzero(neg[:-1] & ~neg[1:]) + 1
    j = j[(j >= flank) & (j+flank < len(y))]
    return j[(y[j-flank] < -.5) & (y[j+flank] > .5)]


def legacy_peaks(y):
    retained = np.flatnonzero(np.r_[True, np.diff(y)!=0])
    signal = y[retained]
    quick = find_peaks(signal[:10000], height=.5, prominence=.05)[0]
    start = quick[0]+1000
    strict = find_peaks(signal[start:], height=[.5,5], distance=100, prominence=[.5,5], width=20)[0]
    return int(retained[quick[0]]), int(retained[start]), retained[start+strict]


def replay(strict, marker, start_ns=None):
    """Preserve the exact-equality operation and floating epoch of the legacy branch."""
    if start_ns is None:
        zero, mark, times = 0, marker, strict
    else:
        zero = start_ns/1e6 - 3600000
        mark = (start_ns+1000000*marker)/1e6 - 3600000
        times = (start_ns+1000000*strict)/1e6 - 3600000
    intervals = np.diff(times)
    step = np.median(intervals)
    hits = np.flatnonzero(intervals == step)
    if not len(hits):
        raise ValueError("No exact median interval")
    ref = hits[0]
    count = round((times[ref]-mark)/step)
    lead = np.arange(times[ref]-count*step, times[ref], step)
    return np.r_[lead,times[ref:]]-zero, len(lead)


def supported_id(relative, clock):
    """Diagnostic first native capture at/after a candidate. Only for proven contiguous IDs."""
    times = np.asarray(relative, dtype=float)
    step = clock["interval_ms"]
    count = clock["last_native"] - clock["first_native"] + 1
    if not np.isfinite(step) or step <= 0 or count <= 0:
        raise ValueError("Invalid native clock")
    # Search the actual offsets. Dividing by the period and taking a ceiling
    # can advance an exact boundary by one frame through floating rounding.
    offsets = np.arange(count, dtype=np.int64)*step
    index = np.searchsorted(offsets, times, side="left")
    return np.where((times >= 0) & (index < count), clock["first_native"]+index, np.nan)


def gate_check(edges, pulses, ret, first):
    """Compare ordered complete PMT intervals and logged pulses without fitting the phase."""
    if (edges.shape != pulses.shape or len(edges) < 4 or
            any(not (np.diff(x.ravel()) > 0).all() for x in (edges, pulses))):
        raise ValueError("Unpaired or unordered landmarks")
    est = np.interp(edges-first, np.arange(len(ret)), ret, left=np.nan, right=np.nan)
    if not np.isfinite(est).all():
        raise ValueError("Landmark outside measured returns")
    delta = est-pulses
    hours = (pulses[:,0]-pulses[0,0])/3600000
    mid = delta.mean(axis=1)
    slope, intercept = np.polyfit(hours, mid, 1)
    half = len(mid)//2
    line = np.polyfit(hours[:half], mid[:half], 1)
    predicted = np.polyval(line, hours[half:])
    bracket = (delta[:,0]<0) & (delta[:,1]>0)
    frame = pd.DataFrame(dict(first_return_page=first, US=np.arange(1,len(mid)+1),
                              hours=hours, bracketed_raw=bracket, mid_ms=mid,
                              raw_start_delta_ms=delta[:,0], raw_stop_delta_ms=delta[:,1]))
    return frame, dict(bracketed=int(bracket.sum()), count=len(mid), span_h=float(hours[-1]),
                       slope_ms_h=float(slope), intercept_ms=float(intercept),
                       train_count=half, test_count=len(mid)-half,
                       prediction_mae_ms=float(abs(mid[half:]-predicted).mean()),
                       constant_mae_ms=float(abs(mid[half:]-mid[:half].mean()).mean()))


def page_candidates(n, ret, first, marker=None):
    """Attach observed transitions only. Never fill gaps using an average interval."""
    if first < 1 or first > n or len(ret) == 0 or np.any(np.diff(ret) <= 0):
        raise ValueError("Invalid origin or returns")
    values = np.full(n, np.nan)
    values[first-1:] = np.pad(ret.astype(float), (0,max(0,n-first+1-len(ret))),
                              constant_values=np.nan)[:n-first+1]
    if marker is not None:
        if first == 1 or marker >= ret[0]:
            raise ValueError("Startup marker out of order")
        values[0] = marker
    return values


def compare(out, old, paths, prior, info, clock):
    previous = json.loads((prior/"galvo.json").read_bytes())
    n, pages = previous["samples"], info["pages"]
    start, y, aux = read_trace(paths["feedback"], n)
    assert digest(paths["feedback"]) == old["inputs"][str(paths["feedback"])]
    assert pd.Timestamp(start, unit="ns") == pd.Timestamp(previous["first_local"])
    marker, skip, strict = legacy_peaks(y)
    ret = returns(y)
    before = pd.read_csv(prior/"returns-and-peaks.csv")
    np.testing.assert_array_equal(ret, before.return_ms)
    np.testing.assert_array_equal(strict, before.legacy_strict_peak_ms.iloc[1:])
    legacy, lead = replay(strict, marker, start)
    integer, count = replay(strict, marker)
    for values, k, case in ((legacy,lead,"absolute_ms_replay"),(integer,count,"integer_ms_replay")):
        ref = previous[case]
        assert len(values) == pages and k == ref["leading_count"]
        np.testing.assert_array_equal(values[:k], ref["reconstructed_ms"])
        assert values[k] == ref["peak_reference_ms"]
    period = float(np.diff(ret).mean())
    assert period == info["period_for_gate_detection_ms"]
    aligned = int(pages-len(ret)+1)
    assert aligned == 1+round((ret[0]-marker)/period) == 4
    change = int(np.diff(y[700:1200]).argmax()+701)
    # This historic offset is a diagnostic convention, never an adopted UTC calibration.
    relative_us = start//1000 - 3600000000 - clock["epoch_ms"]*1000
    candidate = page_candidates(pages, ret, aligned, marker)
    alt = page_candidates(pages, ret, aligned+1)
    ms = relative_us/1000 + candidate
    ids = supported_id(ms, clock)
    assert np.isnan(ids[:3]).all()
    page = np.arange(1,pages+1)
    table = pd.DataFrame(dict(page=page, legacy_ms=legacy,
        legacy_source=np.where(page<=lead,"backfill","peak"), integer_replay_ms=integer,
        candidate=np.select([page==1,page>=aligned],["transient","crossing"],default="unknown"),
        feedback_ms=candidate, conditional_capture_ms=ms,
        support=np.select([np.isnan(ms),ms<0,np.isnan(ids)],
                          ["unknown","before","after"],default="within"),
        conditional_first_native_id=ids, alternative_feedback_ms=alt))
    sample = np.arange(3500)
    startup = pd.DataFrame(dict(ms=sample, voltage=y[:3500], channel2=aux[:3500],
                                crossing=np.isin(sample,ret), strict=np.isin(sample,strict)))
    maximum = y[ret[0]:ret[0]+30]
    ties = (np.flatnonzero(maximum==maximum.max())+ret[0]).tolist()

    # Retain every physical page, but use complete dark runs only for midpoint checks.
    gates = pd.read_csv(out/"dark-intervals.csv")
    assert gates.complete.iloc[:-1].all() and not gates.complete.iloc[-1]
    boundaries = gates.loc[gates.complete, ["start_page","stop_page"]].to_numpy()
    protocol = pd.concat(batches(paths["protocol"], "protocol"), ignore_index=True)
    pulses = protocol.loc[protocol.Type=="Reinforcer", ["Beg","End"]].to_numpy()
    assert digest(paths["protocol"]) == old["inputs"][str(paths["protocol"])]
    pulses = (pulses - clock["epoch_ms"]) - relative_us/1000
    summaries, pairs = {}, []
    for first in range(2,7):
        pair, summary = gate_check(boundaries, pulses, ret, first)
        pairs.append(pair)
        origin = float(ret[0] - (first-1)*period)
        summaries[str(first)] = dict(**summary, projected_page1_ms=origin,
            row33_34_ms=[origin+period*(1+r/info["height"]) for r in (33,34)],
            returns_beyond_tiff=max(0,first+len(ret)-1-pages))
    pair = pd.concat(pairs, ignore_index=True)
    saved = pd.read_csv(prior/"pmt-comparison.csv")
    for col in saved.columns.intersection(pair.columns):
        np.testing.assert_allclose(pair[col], saved[col], atol=.001, rtol=0)
    assert digest(out/"edges.csv") == clock["edge_digest"]
    edges, control = pd.read_csv(out/"edges.csv"), pd.read_csv(prior/"behavior-edges.csv")
    pd.testing.assert_frame_equal(edges, control[edges.columns], check_dtype=False, atol=1e-6, rtol=0)
    save(out/"startup.csv", startup)
    save(out/"pages.csv", table)
    save(out/"pmt.csv", pair)
    return dict(local_start=previous["first_local"], samples=n, marker_ms=marker, skipped_to_ms=skip,
                largest_early_ms=int(y[:900].argmax()), change_ms=change, first_return_ms=int(ret[0]),
                first_return_local_max_ms=ties, first_strict_ms=int(strict[0]), strict_count=len(strict),
                backfilled=lead, integer_backfilled=count, return_count=len(ret), mean_period_ms=period,
                first_by_count=aligned, tail_ms=int(n-1-ret[-1]), timing_checks="unchanged",
                after_first_receipt_ms=(relative_us+1000*(clock["epoch_ms"]-clock["first_receipt_ms"]))/1000+marker,
                conditional_capture_ms=float(ms[0]), first_page_with_conditional_id=int(page[np.isfinite(ids)][0]),
                support=table.support.value_counts().to_dict(), alternatives=summaries)
