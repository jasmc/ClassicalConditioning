"""Balanced local trace windows for human movement-detector review.

Review note: this creates balanced review samples and visual context for human
inspection. It does not alter movement-state artifacts or replace validation
criteria with an unrecorded reviewer judgment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.preprocessing.bout_detector import ENVELOPE_COLUMN
from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_COLUMNS, CAPTURE_TIME, CAPTURE_EPOCH, RAW_TAIL_ANGLE, METRIC_RECIPE as CAPTURE_METRIC_RECIPE,
    frame_clock, frame_time_columns, verify_frame_identity,
)

from classical_conditioning.artifacts import (
    artifact_staging,
    load_and_verify_source_manifest,
    publish_transaction,
    sha256_file,
    write_json_atomic,
)
from classical_conditioning.analysis.movement_state import (
    DETECTOR_COLUMNS,
    DETECTOR_COVERAGE_COLUMN,
    MovementCalibrationConfig,
    confirmation_speed,
    supported_detector_speed,
    METRIC_IDS,
    resolve_candidate_metric_source,
    smooth_contiguous_median,
)
from classical_conditioning.config.domain import Alignment
from classical_conditioning.figures.theme import (
    SINGLE_COLUMN_MM,
    add_stimulus_window,
    apply_theme,
    qualitative_color,
    stacked_subplots,
    style_axes,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import CANDIDATE_COLUMNS


# Collect the trace sample, annotations, and rendered review outputs.
@dataclass(frozen=True)
class TraceReviewResult:
    recording_id: str
    traces_path: Path
    manifest_path: Path
    annotation_path: Path
    static_figure_path: Path
    interactive_figure_path: Path
    window_count: int


def _verify_review_frame_identity(frames: pd.DataFrame, movement: pd.DataFrame) -> None:
    if set(CAPTURE_COLUMNS).intersection(frames.columns) or set(CAPTURE_COLUMNS).intersection(movement.columns) or "AbsoluteTime" in movement:
        verify_frame_identity(frames, movement)
    elif not np.array_equal(frames["FrameID"], movement["FrameID"]):
        raise ValueError("Historical trace frames and movement IDs do not align.")


def select_review_windows(
    frames: pd.DataFrame,
    movement: pd.DataFrame,
    protocol: pd.DataFrame,
    *,
    half_window_ms: float = 2_000.0,
) -> pd.DataFrame:
    """Select deterministic quiet, strong, disagreement, and US windows."""
    _verify_review_frame_identity(frames, movement)
    absolute, epoch_ms = frame_clock(frames)
    elapsed = absolute if CAPTURE_TIME in frames else frames["ElapsedTime"].to_numpy(dtype=float)
    xy_mean = frames[
        "whole_tail_xy_mean_speed_tail_lengths_per_ms"
    ].to_numpy(dtype=float)
    second = np.floor((elapsed - elapsed[0]) / 1_000).astype(np.int64)
    full_window = (
        (absolute >= absolute[0] + half_window_ms)
        & (absolute <= absolute[-1] - half_window_ms)
    )
    detector_valid = movement["valid"].to_numpy(dtype=bool)
    jointly_valid = detector_valid & full_window
    xy_valid = detector_valid & np.isfinite(xy_mean) & full_window

    quiet_median = (
        pd.DataFrame(
            {
                "second": second[xy_valid],
                "value": xy_mean[xy_valid],
            }
        )
        .groupby("second", sort=True)["value"]
        .median()
    )
    valid_positions = np.flatnonzero(jointly_valid)
    quiet_candidates = []
    for quiet_second in quiet_median.sort_values(kind="stable").index:
        lo, hi = np.searchsorted(second, [quiet_second, quiet_second + 1])
        a, b = np.searchsorted(valid_positions, [lo, hi])
        if b > a:
            quiet_candidates.append(int(valid_positions[(a + b) // 2]))

    strong_valid_indices = np.flatnonzero(xy_valid)
    top_count = min(1_000, len(strong_valid_indices))
    if top_count:
        top_local = np.argpartition(
            -xy_mean[strong_valid_indices],
            top_count - 1,
        )[:top_count]
        strong_candidates = strong_valid_indices[
            top_local[np.argsort(-xy_mean[strong_valid_indices][top_local])]
        ].tolist()
    else:
        strong_candidates = []

    # One shared detector cannot disagree with itself, so the ambiguous
    # windows worth human review are the bout boundaries: the frames where the
    # detector switches state and where mislabeling is most likely.
    moving = movement["moving"].to_numpy(dtype=bool)
    transition = np.concatenate([[False], moving[1:] != moving[:-1]])
    transition_count = (
        pd.DataFrame(
            {
                "second": second[jointly_valid],
                "value": transition[jointly_valid].astype(float),
            }
        )
        .groupby("second", sort=True)["value"]
        .sum()
    )
    boundary_candidates: list[int] = []
    transitions = np.flatnonzero(jointly_valid & transition)
    for boundary_second in transition_count.sort_values(
        ascending=False,
        kind="stable",
    ).index:
        lo, hi = np.searchsorted(second, [boundary_second, boundary_second + 1])
        a, b = np.searchsorted(transitions, [lo, hi])
        candidates = transitions[a:b]
        # Offer every transition in the interval, so a boundary window can
        # still be placed when the first choice sits too close to a US window.
        boundary_candidates.extend(int(index) for index in candidates)

    requests: list[tuple[str, str, list[int], int]] = []
    us_mask = protocol["Type"].astype(str) == "Reinforcer"
    if "GridOnsetStatus" in protocol:
        us_mask &= protocol.GridOnsetStatus.eq("supported") & protocol.End.gt(protocol.Beg)
    us_events = (
        protocol.loc[us_mask, "Beg"]
        .sort_values(kind="stable")
        .to_numpy(dtype=np.int64)
    )
    if us_events.size:
        us_events = us_events - epoch_ms
        eligible_events = us_events[
            (us_events >= absolute[0] + half_window_ms)
            & (us_events <= absolute[-1] - half_window_ms)
        ]
        if eligible_events.size:
            for order, (label, event_index) in enumerate(
                (
                    ("us-early", 0),
                    ("us-middle", len(eligible_events) // 2),
                    ("us-late", len(eligible_events) - 1),
                ),
                start=3,
            ):
                center = int(eligible_events[event_index])
                frame_index = int(np.searchsorted(absolute, center))
                if jointly_valid[frame_index]:
                    requests.append(
                        (
                            label,
                            f"US event at {center + epoch_ms}",
                            [frame_index],
                            order,
                        )
                    )

    requests.extend(
        [
            (
                "quiet",
                "lowest eligible 1 s whole-tail XY RMS median",
                quiet_candidates,
                0,
            ),
            (
                "strong",
                "highest eligible whole-tail XY RMS frame",
                strong_candidates,
                1,
            ),
            (
                "boundary",
                "eligible 1 s interval with most bout-boundary transitions",
                boundary_candidates,
                2,
            ),
        ]
    )

    rows: list[dict[str, Any]] = []
    used_centers: list[int] = []
    minimum_center_distance = 2 * half_window_ms
    for label, reason, frame_indices, order in sorted(
        requests,
        key=lambda item: (item[0] not in {"us-early", "us-middle", "us-late"}, item[3]),
    ):
        selected_index = next(
            (
                index
                for index in frame_indices
                if all(
                    abs(absolute[index] - used) >= minimum_center_distance
                    for used in used_centers
                )
            ),
            None,
        )
        if selected_index is None:
            continue
        frame_index = int(selected_index)
        center = absolute[frame_index]
        used_centers.append(center)
        rows.append(
            {
                "Window ID": label,
                "Selection reason": reason,
                "Center frame ID": int(frames["FrameID"].iloc[frame_index]),
                "Center absolute time (ms)": center if CAPTURE_TIME not in frames else center + epoch_ms,
                "Display order": order,
                **({CAPTURE_EPOCH: epoch_ms, CAPTURE_TIME: center} if CAPTURE_TIME in frames else {}),
            }
        )
    return pd.DataFrame(rows).sort_values("Display order").reset_index(drop=True)


def extract_review_traces(
    frames: pd.DataFrame,
    movement: pd.DataFrame,
    windows: pd.DataFrame,
    calibration: dict[str, Any],
    *,
    half_window_ms: float = 2_000.0,
    smoothing_window_samples: int = 7,
) -> pd.DataFrame:
    """Extract long-form normalized traces around selected review centers."""
    _verify_review_frame_identity(frames, movement)
    absolute, epoch_ms = frame_clock(frames)
    if calibration.get("source_column") == ENVELOPE_COLUMN:
        shared_detector_input = np.deg2rad(frames[ENVELOPE_COLUMN].to_numpy(dtype=float))
        high = np.deg2rad(calibration["envelope_threshold_deg_per_ms"])
        # The internal step-speed gate applies to another signal.
        low = np.nan
    else:
        speed_for_review = (
            confirmation_speed if calibration.get("source_column") == RAW_TAIL_ANGLE
            else supported_detector_speed
        )
        shared_detector_input = smooth_contiguous_median(
            speed_for_review(frames, calibration.get(
                "minimum_valid_tail_fraction", MovementCalibrationConfig().minimum_valid_tail_fraction)),
            frames["FrameStep"].to_numpy(dtype=np.int64),
            window_samples=smoothing_window_samples,
        )
        high = float(calibration["envelope_threshold_rad_per_ms"])
        low = float(calibration["bout_amplitude_threshold_rad_per_ms"])
    pieces: list[pd.DataFrame] = []
    for _, window in windows.iterrows():
        center = window[CAPTURE_TIME] if CAPTURE_TIME in frames else window["Center absolute time (ms)"]
        start = int(np.searchsorted(absolute, center - half_window_ms, side="left"))
        end = int(np.searchsorted(absolute, center + half_window_ms, side="left"))
        for source_column, metric_id in METRIC_IDS.items():
            values = frames[source_column].iloc[start:end].to_numpy(dtype=float)
            detector_input = shared_detector_input[start:end]
            pieces.append(
                pd.DataFrame(
                    {
                        "Window ID": window["Window ID"],
                        "Selection reason": window["Selection reason"],
                        "Center absolute time (ms)": window["Center absolute time (ms)"],
                        **({CAPTURE_EPOCH: epoch_ms, CAPTURE_TIME: absolute[start:end]} if CAPTURE_TIME in frames else {}),
                        "FrameID": frames["FrameID"].iloc[start:end].to_numpy(
                            dtype=np.int64
                        ),
                        "Relative time (ms)": (
                            absolute[start:end] - center
                        ),
                        "Metric ID": metric_id,
                        "Value": values,
                        "Detector input": detector_input,
                        "Detector input / high threshold": detector_input / high,
                        "Low / high threshold": low / high,
                        "Low threshold": low,
                        "High threshold": high,
                        "Valid": movement["valid"]
                        .iloc[start:end]
                        .to_numpy(dtype=bool),
                        "Moving": movement["moving"]
                        .iloc[start:end]
                        .to_numpy(dtype=bool),
                        "Bout ID": movement["bout_id"]
                        .iloc[start:end]
                        .to_numpy(dtype=np.int32),
                    }
                )
            )
    return pd.concat(pieces, ignore_index=True)


def _static_figure(traces: pd.DataFrame, windows: pd.DataFrame) -> plt.Figure:
    # Build the non-interactive trace plate used for portable review artifacts.
    theme = apply_theme()
    metric_ids = list(METRIC_IDS.values())
    colors = {
        metric_id: qualitative_color(index, theme)
        for index, metric_id in enumerate(metric_ids)
    }
    figure, axes = stacked_subplots(
        len(windows),
        width_mm=SINGLE_COLUMN_MM * 1.6,
        row_height_mm=32.0,
        sharex=True,
        theme=theme,
    )
    for axis, window in zip(axes, windows.itertuples(index=False)):
        window_id = str(getattr(window, "_0"))
        selected = traces[traces["Window ID"] == window_id]
        for metric_id, group in selected.groupby("Metric ID", observed=True):
            axis.plot(
                group["Relative time (ms)"] / 1_000,
                group["Detector input / high threshold"],
                color=colors[str(metric_id)],
                linewidth=theme.lines_linewidth,
                label=str(metric_id),
            )
            low_ratio = float(group["Low / high threshold"].iloc[0])
            if np.isfinite(low_ratio):
                axis.axhline(
                    low_ratio,
                    color=colors[str(metric_id)],
                    linestyle=":",
                    linewidth=theme.lines_linewidth,
                    alpha=0.5,
                )
            moving = group["Moving"].to_numpy(dtype=bool)
            axis.fill_between(
                group["Relative time (ms)"] / 1_000,
                0,
                1,
                where=moving,
                transform=axis.get_xaxis_transform(),
                color=colors[str(metric_id)],
                alpha=0.08,
            )
        axis.axhline(
            1,
            color=theme.baseline_color,
            linestyle="--",
            linewidth=theme.lines_linewidth,
            alpha=0.5,
        )
        if window_id.startswith("us-"):
            add_stimulus_window(
                axis,
                Alignment.US,
                onset_s=0.0,
                theme=theme,
            )
        else:
            axis.axvline(
                0,
                color=theme.baseline_color,
                linewidth=theme.lines_linewidth,
                alpha=0.7,
            )
        is_last = axis is axes[-1]
        style_axes(
            axis,
            theme=theme,
            show_xticks=is_last,
            show_yticks=True,
            xlabel="Time from selected center (s)",
            ylabel="Detector input / threshold",
        )
        axis.set_title(
            f"{window_id}: {getattr(window, '_1')}",
            loc="left",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(
        unique.values(),
        unique.keys(),
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        fontsize=theme.legend_fontsize,
        frameon=False,
    )
    return figure


def _interactive_figure(traces: pd.DataFrame, windows: pd.DataFrame):
    # Build the corresponding Plotly view for exploratory inspection in a browser.
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(
        rows=len(windows),
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            f"{getattr(window, '_0')}: {getattr(window, '_1')}"
            for window in windows.itertuples(index=False)
        ],
    )
    for row, window in enumerate(windows.itertuples(index=False), start=1):
        window_id = getattr(window, "_0")
        selected = traces[traces["Window ID"] == window_id]
        for metric_id, group in selected.groupby("Metric ID", observed=True):
            figure.add_trace(
                go.Scattergl(
                    x=group["Relative time (ms)"] / 1_000,
                    y=group["Detector input / high threshold"],
                    customdata=np.column_stack(
                        [
                            group["Moving"],
                            group["Valid"],
                            group["Bout ID"],
                            group["Value"],
                        ]
                    ),
                    hovertemplate=(
                        "t=%{x:.3f}s<br>detector/high=%{y:.3f}"
                        "<br>moving=%{customdata[0]}"
                        "<br>valid=%{customdata[1]}"
                        "<br>bout=%{customdata[2]}"
                        "<br>raw=%{customdata[3]:.5g}<extra>%{fullData.name}</extra>"
                    ),
                    mode="lines",
                    name=str(metric_id),
                    legendgroup=str(metric_id),
                    showlegend=row == 1,
                ),
                row=row,
                col=1,
            )
        figure.add_hline(y=1, line_dash="dash", row=row, col=1)
        figure.add_vline(x=0, line_color="#FF3C00", row=row, col=1)
    figure.update_layout(
        height=max(500, len(windows) * 280),
        title="Candidate movement-detector trace review",
    )
    return figure


def build_trace_review(
    project_dir: Path,
    recording_id: str,
    *,
    metric_recipe: str = CAPTURE_METRIC_RECIPE,
    overwrite: bool = False,
) -> TraceReviewResult:
    """Build local review data, figures, and an annotation template."""
    project_dir = project_dir.resolve()
    route = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    source_dir = project_dir / "Processed data" / recording_id
    metric_path = source_dir / route.metrics_name
    movement_path = source_dir / route.movement_artifact_name
    protocol_path = source_dir / "stimulus_events.parquet"
    movement_summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / route.movement_summary_name
    )
    metric_marker = json.loads(
        (
            project_dir
            / "Metadata"
        / f"{recording_id}_{route.metric_marker_suffix}"
        ).read_text(encoding="utf-8")
    )
    movement_marker = json.loads(
        (
            project_dir
            / "Metadata"
        / f"{recording_id}_{route.movement_marker_suffix}"
        ).read_text(encoding="utf-8")
    )
    if sha256_file(metric_path) != metric_marker["metrics_sha256"]:
        raise ValueError("Candidate metric hash differs from its marker.")
    if sha256_file(movement_path) != movement_marker["movement_sha256"]:
        raise ValueError("Movement-state hash differs from its marker.")
    if sha256_file(movement_summary_path) != movement_marker["summary_sha256"]:
        raise ValueError("Movement-state summary hash differs from its marker.")
    movement_summary = json.loads(
        movement_summary_path.read_text(encoding="utf-8")
    )
    metric_summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / route.metric_summary_name
    )
    metric_summary = json.loads(metric_summary_path.read_text(encoding="utf-8"))
    if (
        metric_marker.get("status") != "complete"
        or metric_marker.get("recipe") != route.metric_recipe
        or metric_marker.get("recording_id") != recording_id
        or sha256_file(metric_summary_path) != metric_marker.get("summary_sha256")
    ):
        raise ValueError("Candidate metric marker or summary is invalid.")
    if (
        movement_marker.get("status") != "complete"
        or movement_marker.get("recipe") != route.movement_recipe
        or movement_marker.get("recording_id") != recording_id
        or movement_summary.get("recipe") != route.movement_recipe
        or movement_summary.get("recording_id") != recording_id
        or movement_summary["inputs"]["candidate_metrics"]["sha256"]
        != metric_marker["metrics_sha256"]
    ):
        raise ValueError("Movement-state lineage is invalid.")
    _, intake_artifacts, input_state = load_and_verify_source_manifest(
        project_dir,
        recording_id,
    )
    capture_clock = None
    if route.metric_recipe == CAPTURE_METRIC_RECIPE:
        from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import verify_capture_metric_clock

        capture_clock = verify_capture_metric_clock(project_dir, recording_id, metric_summary, movement_summary=movement_summary)
        if movement_summary.get("capture_clock") != capture_clock:
            raise ValueError("Trace review inputs have different capture clocks.")
    elif route.requires_corrected_preprocess:
        corrected = project_dir / "Processed data" / recording_id / "frame_preprocessed_corrected.parquet"
        if metric_summary["input_artifacts"]["corrected_preprocess"]["sha256"] != sha256_file(corrected):
            raise ValueError("Candidate metrics were built from stale corrected frames.")
    else:
        for kind, record in intake_artifacts.items():
            if metric_summary["input_artifacts"][kind]["sha256"] != record["sha256"]:
                raise ValueError(
                    f"Candidate metrics were built from a different {kind} artifact."
                )
    if sha256_file(protocol_path) != intake_artifacts["protocol"]["sha256"]:
        raise ValueError("Protocol artifact differs from the source manifest.")

    output_dir = (
        project_dir / "Quality checks" / recording_id
        / ("700 Hz trace review" if route.metric_recipe == CAPTURE_METRIC_RECIPE else "Trace review")
    )
    traces_path = output_dir / "trace_review_windows.parquet"
    manifest_path = output_dir / "trace_review_manifest.json"
    annotation_path = output_dir / "trace_review_annotations.csv"
    static_path = output_dir / "trace_review.png"
    interactive_path = output_dir / "trace_review.html"
    outputs = (
        traces_path,
        manifest_path,
        annotation_path,
        static_path,
        interactive_path,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Trace review outputs already exist: {existing}")
    # Human annotations are never overwritten by automatic rerendering.
    annotation_exists = annotation_path.exists()

    clock_columns = frame_time_columns(route.metric_recipe)
    frame_columns = [
        "FrameID",
        "ElapsedTime",
        *clock_columns,
        "FrameStep",
        *CANDIDATE_COLUMNS,
        "valid_derivative",
        DETECTOR_COVERAGE_COLUMN,
    ]
    if route.metric_recipe == CAPTURE_METRIC_RECIPE:
        frame_columns.append(ENVELOPE_COLUMN)
    frames = pq.read_table(metric_path, columns=frame_columns).to_pandas()
    movement_columns = ["FrameID", *clock_columns, *DETECTOR_COLUMNS]
    movement = pq.read_table(movement_path, columns=movement_columns).to_pandas()
    protocol = pq.read_table(protocol_path).to_pandas()
    metric_state = (metric_path.stat().st_size, metric_path.stat().st_mtime_ns)
    movement_state = (
        movement_path.stat().st_size,
        movement_path.stat().st_mtime_ns,
    )
    alignment_unavailable = capture_clock is not None and capture_clock["alignment"]["status"] not in {"available", "partial"}
    if alignment_unavailable:
        protocol = protocol.iloc[:0]
    elif capture_clock is not None:
        from classical_conditioning.preprocessing.corrected_frame_preprocessing import ALIGNMENT_NAME
        from classical_conditioning.preprocessing.frame_clock import attach_grid_onset_status
        protocol = attach_grid_onset_status(
            protocol, protocol_path.with_name(ALIGNMENT_NAME), capture_clock["alignment"]["sha256"])
    windows = select_review_windows(frames, movement, protocol)
    if alignment_unavailable:
        windows["Center absolute time (ms)"] = np.nan
    traces = extract_review_traces(
        frames,
        movement,
        windows,
        movement_summary["detector"],
        **({"smoothing_window_samples": int(movement_summary["resolved_smoothing_window_samples"])}
           if capture_clock is None else {}),
    )
    annotations = windows.copy()
    annotations["Reviewer"] = ""
    annotations["Movement/rest"] = ""
    annotations["Bout boundaries acceptable"] = ""
    annotations["Relative strength"] = ""
    annotations["Coordinated/irregular"] = ""
    annotations["Tracking usable"] = ""
    annotations["Notes"] = ""

    output_dir.mkdir(parents=True, exist_ok=True)
    with artifact_staging(
        output_dir,
        prefix=f".{recording_id}-trace-review-",
    ) as staging_root:
        staged_traces = staging_root / traces_path.name
        staged_manifest = staging_root / manifest_path.name
        staged_annotations = staging_root / annotation_path.name
        staged_static = staging_root / static_path.name
        staged_interactive = staging_root / interactive_path.name
        pq.write_table(
            pa.Table.from_pandas(traces, preserve_index=False),
            staged_traces,
            compression="zstd",
            write_statistics=True,
        )
        annotations.to_csv(staged_annotations, index=False)
        figure = _static_figure(traces, windows)
        try:
            figure.savefig(staged_static, dpi=200)
        finally:
            plt.close(figure)
        interactive = _interactive_figure(traces, windows)
        interactive.write_html(
            staged_interactive,
            include_plotlyjs=True,
            full_html=True,
            auto_open=False,
            config={"displaylogo": False},
        )
        manifest = {
            "recipe": "trace-review-grid700" if capture_clock is not None else "trace-review",
            "scientific_status": route.scientific_status,
            "recording_id": recording_id,
            "window_count": len(windows),
            "windows": windows.to_dict(orient="records"),
            "annotation_status": "existing_review_requires_recheck" if annotation_exists else "unreviewed",
            "inputs": {
                "candidate_metrics": {
                    "path": str(metric_path),
                    "sha256": metric_marker["metrics_sha256"],
                },
                "movement_state": {
                    "path": str(movement_path),
                    "sha256": movement_marker["movement_sha256"],
                },
                "metric_summary": {
                    "path": str(metric_summary_path),
                    "sha256": metric_marker["summary_sha256"],
                },
                "movement_summary": {
                    "path": str(movement_summary_path),
                    "sha256": movement_marker["summary_sha256"],
                },
                "protocol": intake_artifacts["protocol"],
                **({"capture_alignment": capture_clock["alignment"]} if capture_clock is not None else {}),
            },
            "outputs": {
                "traces": {
                    "path": str(traces_path),
                    "sha256": sha256_file(staged_traces),
                },
                "annotations": {"path": str(annotation_path)},
                "static": {
                    "path": str(static_path),
                    "sha256": sha256_file(staged_static),
                },
                "interactive": {
                    "path": str(interactive_path),
                    "sha256": sha256_file(staged_interactive),
                },
            },
        }
        write_json_atomic(staged_manifest, manifest)
        if (
            metric_state
            != (metric_path.stat().st_size, metric_path.stat().st_mtime_ns)
            or movement_state
            != (movement_path.stat().st_size, movement_path.stat().st_mtime_ns)
            or sha256_file(metric_path) != metric_marker["metrics_sha256"]
            or sha256_file(movement_path) != movement_marker["movement_sha256"]
        ):
            raise RuntimeError("Trace-review inputs changed during generation.")
        protocol_stat = protocol_path.stat()
        if (
            input_state["protocol"]
            != (protocol_stat.st_size, protocol_stat.st_mtime_ns)
            or sha256_file(protocol_path) != intake_artifacts["protocol"]["sha256"]
        ):
            raise RuntimeError("Protocol changed during trace-review generation.")

        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_created = False
        try:
            if not annotation_exists:
                with annotation_path.open("x", encoding="utf-8", newline="") as stream:
                    stream.write(staged_annotations.read_text(encoding="utf-8"))
                annotation_created = True
            publish_transaction(
                (
                    (staged_traces, traces_path),
                    (staged_manifest, manifest_path),
                    (staged_static, static_path),
                    (staged_interactive, interactive_path),
                ),
                staging_root,
                overwrite=overwrite,
            )
        except Exception:
            if annotation_created and annotation_path.exists():
                annotation_path.unlink()
            raise
    return TraceReviewResult(
        recording_id=recording_id,
        traces_path=traces_path,
        manifest_path=manifest_path,
        annotation_path=annotation_path,
        static_figure_path=static_path,
        interactive_figure_path=interactive_path,
        window_count=len(windows),
    )
