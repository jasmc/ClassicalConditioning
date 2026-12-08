"""Native capture clock fields and stimulus alignment for behavior artifacts."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.exceptions import ArtifactIntegrityError, ScientificValidationError
from classical_conditioning.preprocessing.acquisition_timing import (
    CameraCadence,
    estimate_camera_cadence,
)

CAPTURE_RECIPE = "native-capture-clock-v1"
CAPTURE_STARTUP_ROWS = 13_999
MAX_TRAILING_EXTRAPOLATION_FRAMES = 700
CAPTURE_TIME = "CaptureTimeMs"
CAPTURE_EPOCH = "CaptureEpochMs"
CAPTURE_COLUMNS = (CAPTURE_TIME, CAPTURE_EPOCH)
RAW_TAIL_ANGLE = "raw_tail_angle_rad"
METRIC_RECIPE = "tail-candidate-grid700"


class CaptureClockUnavailable(ScientificValidationError, ValueError):
    """The recording cannot support the reconstructed behavioral timebase."""


class CaptureAlignmentUnavailable(ScientificValidationError, ValueError):
    """Relative capture timing exists but events cannot be aligned to it."""


@dataclass(frozen=True)
class NativeCaptureClock:
    cadence: CameraCadence
    epoch_ms: int
    reference_row: int
    reference_arrival_elapsed_ms: float
    last_supported_frame_id: int
    checkpoints: tuple[dict, ...]
    epoch_issues: tuple[str, ...]

    def offsets(self, frame_ids: np.ndarray) -> np.ndarray:
        return (frame_ids - self.cadence.reference_frame_id) * self.cadence.interval_ms


def fit_native_capture_clock(camera: pd.DataFrame) -> NativeCaptureClock:
    """Fit the legacy-derived clock under the production startup and loss rules."""
    ids = camera["FrameID"].to_numpy(dtype=np.int64)
    elapsed = camera["ElapsedTime"].to_numpy(dtype=float)
    epoch = camera["AbsoluteTime"].to_numpy(dtype=np.int64)
    if len(camera) <= CAPTURE_STARTUP_ROWS + 6:
        raise CaptureClockUnavailable("Insufficient camera rows after the 13,999-row startup skip.")
    if np.any(np.diff(ids) != 1):
        raise CaptureClockUnavailable("Camera FrameIDs are discontinuous or unordered.")
    if not np.isfinite(elapsed).all() or np.any(np.diff(elapsed) <= 0):
        raise CaptureClockUnavailable("Camera elapsed arrival time must be finite and increasing.")
    epoch_issues = []
    if np.any(np.diff(epoch) < 0):
        epoch_issues.append("camera_absolute_epoch_reversal")
    try:
        cadence = estimate_camera_cadence(camera.iloc[CAPTURE_STARTUP_ROWS:])
    except ValueError as error:
        raise CaptureClockUnavailable(str(error)) from error
    if cadence.end_position - cadence.reference_position < 6:
        raise CaptureClockUnavailable("Two separated stable cadence anchors are required.")
    if cadence.has_frame_loss_evidence:
        raise CaptureClockUnavailable("Camera frame-loss or buffer-capacity evidence invalidates the capture fit.")
    row = CAPTURE_STARTUP_ROWS + cadence.reference_position
    end = CAPTURE_STARTUP_ROWS + cadence.end_position
    intervals = np.diff(elapsed[CAPTURE_STARTUP_ROWS:])
    near = np.abs(intervals - np.median(intervals)) <= .005
    stable = np.flatnonzero(near[:-2] & near[1:-1] & near[2:]) + CAPTURE_STARTUP_ROWS
    checkpoints = []
    block_edges = np.linspace(row, end, 13)
    for lo, hi in zip(block_edges[:-1], block_edges[1:], strict=True):
        middle = (lo + hi) / 2
        eligible = stable[np.searchsorted(stable, lo + 1):np.searchsorted(stable, hi - 3)]
        if not len(eligible):
            raise CaptureClockUnavailable("Capture fit lacks an independent stable triplet in one of 12 recording blocks.")
        at = int(eligible[np.argmin(np.abs(eligible - middle))])
        elapsed_delta = elapsed[at] - elapsed[row]
        capture_delta = (ids[at] - ids[row]) * cadence.interval_ms
        elapsed_residual = float(elapsed_delta - capture_delta)
        epoch_residual = float((epoch[at] - epoch[row]) - elapsed_delta)
        if abs(elapsed_residual) > cadence.interval_ms:
            raise CaptureClockUnavailable("Held-out stable cadence residual exceeds one fitted frame interval.")
        checkpoints.append({"frame_id": int(ids[at]), "elapsed_residual_ms": elapsed_residual,
                            "epoch_residual_ms": epoch_residual})
    if any(abs(point["epoch_residual_ms"]) > 2.0 for point in checkpoints):
        epoch_issues.append("camera_absolute_elapsed_disagreement_at_stable_checkpoint")
    supported_end = min(int(ids[-1]), int(ids[end]) + MAX_TRAILING_EXTRAPOLATION_FRAMES)
    return NativeCaptureClock(
        cadence, int(epoch[row]), row, float(elapsed[row]), supported_end,
        tuple(checkpoints), tuple(epoch_issues),
    )


def stimulus_timestamp_resolution(path: Path) -> dict[str, int | float]:
    """Measure timestamp quantum from the original protocol log lexemes."""
    resolution: dict[str, int | float] = {"Beg": 0, "End": 0}
    with path.open(encoding="utf-8-sig") as stream:
        header = next(stream).split()
        columns = {name: header.index(name) for name in ("Type", "Beg", "End")}
        for line in stream:
            fields = line.split()
            if not fields or fields[columns["Type"]] not in {"Cycle", "Reinforcer"}:
                continue
            for name in resolution:
                token = Decimal(fields[columns[name]])
                exponent = token.as_tuple().exponent
                if not token.is_finite() or not isinstance(exponent, int):
                    raise ValueError(f"Invalid event time token {fields[columns[name]]!r}.")
                resolution[name] = max(resolution[name], 10 ** exponent)
    return resolution



def stimulus_event_precision(path: Path, protocol: pd.DataFrame) -> list[dict[str, int | float]]:
    """Authenticate source-order event identities and precision against intake rows.

    Callers must authenticate the source bytes separately.  Do not guess identity
    by a coarse timestamp: bind each exact parsed row to its original position.
    """
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        header = next(stream).split()
        columns = {name: header.index(name) for name in ("Type", "Beg", "End")}
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            row = {"Type": fields[columns["Type"]]}
            for name in ("Beg", "End"):
                value = Decimal(fields[columns[name]])
                exponent = value.as_tuple().exponent
                if not value.is_finite() or not isinstance(exponent, int) or value != value.to_integral_value():
                    raise ValueError("Invalid source event timestamp.")
                row[name] = int(value)
                row[name + "Quantum"] = 10 ** exponent
            records.append(row)
    if len(records) != len(protocol):
        raise ValueError("Source event count differs from intake.")
    for row, event in zip(records, protocol.itertuples(index=False), strict=True):
        if (row["Type"], row["Beg"], row["End"]) != (str(event.Type), int(event.Beg), int(event.End)):
            raise ValueError("Source event order or values differ from intake.")
    # A coarse beginning is not usable to reorder events. Require all precise
    # starts within each event type to agree with the source order.
    for kind in ("Cycle", "Reinforcer"):
        starts = [r["Beg"] for r in records if r["Type"] == kind and 0 < r["BegQuantum"] <= 1]
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError("Source event order is ambiguous among precise starts.")
    return records

def frame_time_columns(metric_recipe: str) -> tuple[str, ...]:
    """Select clock columns for an explicitly identified source recipe."""
    return CAPTURE_COLUMNS if metric_recipe == METRIC_RECIPE else ("AbsoluteTime",)


def frame_clock(frame: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Return coordinates and integer event origin, including for historical inputs."""
    if set(CAPTURE_COLUMNS).intersection(frame.columns):
        if not set(CAPTURE_COLUMNS).issubset(frame.columns):
            raise ArtifactIntegrityError("Incomplete native capture clock columns.")
        anchor = frame[CAPTURE_EPOCH].to_numpy(dtype=np.int64)
        if len(anchor) and np.any(anchor != anchor[0]):
            raise ArtifactIntegrityError("Native capture epoch varies within a recording.")
        times = frame[CAPTURE_TIME].to_numpy(dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ArtifactIntegrityError("Native capture offsets must be finite and strictly increasing.")
        return times, int(anchor[0]) if len(anchor) else 0
    return frame["AbsoluteTime"].to_numpy(), 0


def verify_frame_identity(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Require the same ordered native IDs and the same clock kind, origin and offsets."""
    left_capture = bool(set(CAPTURE_COLUMNS).intersection(left.columns))
    right_capture = bool(set(CAPTURE_COLUMNS).intersection(right.columns))
    left_time, left_epoch = frame_clock(left)
    right_time, right_epoch = frame_clock(right)
    left_has_ids, right_has_ids = "FrameID" in left, "FrameID" in right
    ids_match = False
    if left_has_ids and right_has_ids:
        ids = left["FrameID"].to_numpy(dtype=np.int64)
        ids_match = np.array_equal(ids, right["FrameID"]) and (
            not left_capture or np.all(np.diff(ids) > 0)
        )
    elif not left_capture and not right_capture and not left_has_ids and not right_has_ids:
        # Legacy in-memory analysis helpers accepted paired timestamp arrays.
        ids_match = True
    if (left_capture != right_capture or left_epoch != right_epoch
            or not ids_match or not np.array_equal(left_time, right_time)):
        raise ArtifactIntegrityError("Frame IDs and analysis clocks do not align.")


def event_edge_status(ids: np.ndarray, offsets: np.ndarray, offset_ms: int) -> tuple[str, int]:
    index = int(np.searchsorted(offsets, offset_ms, side="left"))
    if offset_ms < offsets[0]:
        return "before_support", index
    if index == len(offsets):
        return "after_support", index
    if index and ids[index] - ids[index - 1] > 1 and offsets[index] != offset_ms:
        return "tracking_gap", index
    return "supported", index


def event_alignment(
    protocol: pd.DataFrame, ids: np.ndarray, offsets: np.ndarray, epoch_ms: int,
    *, cs_baseline_start_ms: int, cs_response_end_ms: int | None,
    alignment_issues: tuple[str, ...] = (),
    event_precision: list[dict[str, int | float]] | None = None,
) -> pd.DataFrame:
    """Locate stimulus edges on native frames and retain unsupported edges explicitly."""
    relevant = protocol.loc[protocol["Type"].isin(("Cycle", "Reinforcer"))].copy()
    if event_precision is None:
        relevant = relevant.sort_values("Beg", kind="stable")
    else:
        relevant["SourceRow"] = np.flatnonzero(protocol["Type"].isin(("Cycle", "Reinforcer")))
    numbers = {"Cycle": 0, "Reinforcer": 0}
    rows = []
    for event in relevant.itertuples(index=False):
        numbers[event.Type] += 1
        edges = [("onset", event.Beg), ("end", event.End)]
        if event.Type == "Cycle" and cs_response_end_ms is not None:
            edges.extend((("baseline_start", event.Beg + cs_baseline_start_ms),
                          ("response_end", event.Beg + cs_response_end_ms)))
        for label, stamp in edges:
            relative = int(stamp) - epoch_ms
            status, index = event_edge_status(ids, offsets, relative)
            precision = event_precision[event.SourceRow] if event_precision is not None else None
            edge_quantum = (precision["EndQuantum"] if label == "end" else precision["BegQuantum"]) if precision else 1
            if alignment_issues:
                status = "alignment_unavailable"
            elif not 0 < edge_quantum <= 1:
                status = "coarse_timestamp"
            elif (precision is None or (0 < precision["BegQuantum"] <= 1 and 0 < precision["EndQuantum"] <= 1)) and event.Beg >= event.End:
                status = "invalid_logged_event_interval"
            supported = status == "supported"
            rows.append({
                "type": event.Type, "event": numbers[event.Type], "edge": label,
                "logged_event_absolute_ms": int(stamp), "status": status,
                "capture_first_id": int(ids[index]) if supported else None,
                "native_capture_first_after_ms": float(offsets[index] - relative) if supported else None,
                **({"source_row": int(event.SourceRow)} if event_precision is not None else {}),
            })
    result = pd.DataFrame(rows, columns=[
        "type", "event", "edge", "logged_event_absolute_ms", "status",
        "capture_first_id", "native_capture_first_after_ms",
        *(["source_row"] if event_precision is not None else []),
    ])
    result["capture_first_id"] = pd.array(result["capture_first_id"], dtype="Int64")
    result["native_capture_first_after_ms"] = result["native_capture_first_after_ms"].astype(float)
    return result


def attach_grid_onset_status(protocol: pd.DataFrame, alignment: Path, expected_sha256: str) -> pd.DataFrame:
    """Bind event identity and support on both original and grid brackets to each onset."""
    payload = alignment.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ArtifactIntegrityError("Grid alignment changed before reading protocol onsets.")
    ledger = pd.read_parquet(BytesIO(payload))
    data = protocol.copy()
    if "source_row" in ledger:
        relevant = np.flatnonzero(data.Type.isin(["Cycle", "Reinforcer"]))
        onsets = ledger.loc[ledger.edge.eq("onset")].set_index("source_row")
        ends = ledger.loc[ledger.edge.eq("end")].set_index("source_row")
        if not onsets.index.is_unique or not ends.index.is_unique or set(onsets.index) != set(relevant) or set(ends.index) != set(relevant):
            raise ArtifactIntegrityError("Grid alignment source row identities differ from protocol.")
        onset = onsets.reindex(relevant); end = ends.reindex(relevant)
        rows = data.iloc[relevant]
        if (not np.array_equal(onset.logged_event_absolute_ms, rows.Beg)
                or not np.array_equal(end.logged_event_absolute_ms, rows.End)
                or not np.array_equal(onset.type, rows.Type)
                or not np.array_equal(end.type, rows.Type)):
            raise ArtifactIntegrityError("Grid alignment source rows differ from protocol.")
        status = onset.status.to_numpy(dtype=object).copy()
        status[end.status.eq("coarse_timestamp").to_numpy()] = "event_precision_unavailable"
        data["GridOnsetStatus"] = pd.Series(index=data.index, dtype="object")
        data.iloc[relevant, data.columns.get_loc("GridOnsetStatus")] = status
        # Preserve the precision of each pulse edge for shock-overlap checks.
        data.loc[data.index[relevant], "GridStartStatus"] = onset.status.to_numpy()
        data.loc[data.index[relevant], "GridEndStatus"] = end.status.to_numpy()
        data["SourceOrder"] = np.arange(len(data))
        return data
    onsets = ledger.loc[ledger.edge.eq("onset")].set_index(["type", "event"])
    rows = data.loc[data.Type.isin(["Cycle", "Reinforcer"])].sort_values("Beg", kind="stable")
    expected = pd.MultiIndex.from_arrays([rows.Type, rows.groupby("Type").cumcount() + 1])
    if not onsets.index.is_unique or len(expected) != len(onsets) or not expected.isin(onsets.index).all():
        raise ArtifactIntegrityError("Grid alignment onset identities differ from the protocol.")
    ordered = onsets.reindex(expected)
    if not np.array_equal(ordered.logged_event_absolute_ms, rows.Beg) or ordered.status.isna().any():
        raise ArtifactIntegrityError("Grid alignment event times or support do not match the protocol.")
    data["GridOnsetStatus"] = pd.Series(index=data.index, dtype="object")
    data.loc[rows.index, "GridOnsetStatus"] = ordered.status.to_numpy()
    data.loc[rows.index, "GridStartStatus"] = ordered.status.to_numpy()
    ends = ledger.loc[ledger.edge.eq("end")].set_index(["type", "event"])
    if not ends.empty:
        aligned_ends = ends.reindex(expected)
        if (not ends.index.is_unique or aligned_ends.status.isna().any() or
                not np.array_equal(aligned_ends.logged_event_absolute_ms, rows.End)):
            raise ArtifactIntegrityError("Legacy grid alignment end edges differ from the protocol.")
        data.loc[rows.index, "GridEndStatus"] = aligned_ends.status.to_numpy()
    return data
