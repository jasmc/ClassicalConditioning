"""Selected-fish tail-angle and vigor traces for manuscript Figure 1 D/E.

The two columns share one fish, the same acquisition event numbers, and the
same measured-time frame selection. This is a display of a chosen candidate
metric; selecting it here does not approve that metric for population analysis.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import shlex
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_TIME, event_edge_status, frame_clock, frame_time_columns, verify_frame_identity,
)
from classical_conditioning.analysis.bout_vigor import mask_bout_vigor, VIGOR_SAMPLE_POLICY

from classical_conditioning.analysis.candidate_runner import (
    _verify_corrected_preprocess,
    _verify_metrics,
    _verify_movement,
)
from classical_conditioning.analysis.movement_state import resolve_candidate_metric_source
from classical_conditioning.artifacts import load_and_verify_source_manifest, sha256_file
from classical_conditioning.config.experiments import get_experiment_spec
from classical_conditioning.exceptions import ArtifactIntegrityError, ConfigurationError
from classical_conditioning.figures.export import (
    FigureExportResult,
    FigureMode,
    FigureProvenance,
    export_matplotlib_figure,
)
from classical_conditioning.figures.temporal_profiles import METRIC_UNITS
from classical_conditioning.figures.theme import (
    DOUBLE_COLUMN_MM,
    apply_theme,
    mm_to_in,
    style_axes,
)

from classical_conditioning.analysis.movement_state import METRIC_COLUMNS
METRIC_DISPLAY_NAMES = {
    "tail_length_weighted_angular_l1": "tail length weighted angular L1",
    "whole_tail_xy_mean_speed_normalized": "whole tail XY speed",
    "legacy_distal_angular_speed": "tail bend angular speed",
}

EVENT_TYPES = {"CS": "Cycle", "US": "Reinforcer"}


def _trace_fields(alignment: str) -> tuple[str, str]:
    if alignment not in EVENT_TYPES:
        raise ConfigurationError("Trace alignment must be CS or US.")
    identity = "Trial number" if alignment == "CS" else "US event number"
    return identity, f"Time relative to {alignment} onset (s)"


def _ordered_events(protocol: pd.DataFrame, event_type: str) -> pd.DataFrame:
    return protocol.loc[protocol["Type"].astype(str).eq(event_type)].sort_values(
        "Beg", kind="stable"
    ).reset_index(drop=True)


def verified_movement_path(project_dir: Path, recording_id: str) -> Path:
    for suffix in ("-v2", ""):
        path = project_dir / "Processed data" / recording_id / f"movement_state_candidates-corrected{suffix}.parquet"
        marker_path = project_dir / "Metadata" / f"{recording_id}_movement-candidate-corrected{suffix}_complete.json"
        if path.exists() and marker_path.exists():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("status") != "complete" or marker.get("recording_id") != recording_id or sha256_file(path) != marker["movement_sha256"]:
                raise ConfigurationError(f"Unauthenticated movement state: {path}")
            return path
    raise ConfigurationError(f"No authenticated shared movement state for {recording_id}")


def prepare_example_trace_data(
    corrected: pd.DataFrame,
    metrics: pd.DataFrame,
    protocol: pd.DataFrame,
    *,
    trial_numbers: Sequence[int],
    metric_id: str,
    tail_point: int = 15,
    window_s: tuple[float, float] = (-20.0, 20.0),
    cs_duration_s: float = 10.0,
    movement_state: pd.DataFrame | None = None,
    alignment: str = "CS",
    us_end_status: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair distal tail angle and one vigor metric on identical measured frames.

    The builder supplies authenticated grid end statuses for US traces. An
    in-memory caller without the saved ledger can check the provided clock only.
    """
    identity_field, time_field = _trace_fields(alignment)
    event_name = "CS trial" if alignment == "CS" else "US event"
    if metric_id not in METRIC_COLUMNS:
        raise ConfigurationError(f"Unknown vigor metric: {metric_id!r}.")
    if tail_point < 0:
        raise ConfigurationError("Tail point must be non-negative.")
    trials = tuple(int(number) for number in trial_numbers)
    if not trials or any(number < 1 for number in trials) or len(trials) != len(set(trials)):
        raise ConfigurationError(f"Select one or more distinct positive {event_name} numbers.")
    if not np.isfinite(window_s).all() or not window_s[0] < 0 < window_s[1]:
        raise ConfigurationError(f"Trace window must extend before and after {alignment} onset.")
    if alignment == "CS" and (cs_duration_s <= 0 or window_s[1] <= cs_duration_s):
        raise ConfigurationError("Trace window must include the complete CS.")
    if alignment == "US" and (CAPTURE_TIME not in corrected or corrected.empty):
        raise ConfigurationError("US traces require measured capture frames.")
    angle_columns = [f"angle{index}" for index in range(tail_point + 1)]
    required_corrected = {"FrameID", *angle_columns}
    required_metrics = {"FrameID", METRIC_COLUMNS[metric_id]}
    required_protocol = {"Type", "Beg", "End"}
    for name, data, required in (
        ("Corrected frames", corrected, required_corrected),
        ("Candidate metrics", metrics, required_metrics),
        ("Protocol", protocol, required_protocol),
    ):
        absent = required.difference(data.columns)
        if absent:
            raise ConfigurationError(f"{name} lack columns: {sorted(absent)}.")
    verify_frame_identity(corrected, metrics)
    absolute, epoch_ms = frame_clock(corrected)
    frame_ids = corrected["FrameID"].to_numpy()
    # The camera can record multiple frames within one millisecond; the intake
    # clock stores integer milliseconds, so equal adjacent timestamps are valid.
    if np.any(np.diff(absolute) < 0):
        raise ConfigurationError("Corrected frame times must be chronological.")
    angles = corrected[angle_columns].to_numpy(dtype=float)
    angle_supported = np.isfinite(angles).all(axis=1)
    if alignment == "US" and "frame_valid" in corrected:
        angle_supported &= corrected["frame_valid"].to_numpy(dtype=bool, na_value=False)
    distal_angle = np.where(angle_supported, angles.sum(axis=1), np.nan)
    vigor = pd.to_numeric(metrics[METRIC_COLUMNS[metric_id]], errors="coerce").to_numpy(dtype=float)
    if movement_state is None:
        raise ConfigurationError("Bout-only vigor traces require shared movement state")
    verify_frame_identity(metrics, movement_state)
    vigor = mask_bout_vigor(vigor, movement_state["valid"], movement_state["moving"])
    selected_type = EVENT_TYPES[alignment]
    stimulus_events = _ordered_events(protocol, selected_type)
    if not stimulus_events["Beg"].is_monotonic_increasing:
        raise ConfigurationError(f"{alignment} onsets are not chronological.")
    if any(number > len(stimulus_events) for number in trials):
        raise ConfigurationError(
            f"Requested {event_name} outside the recording's {len(stimulus_events)} {selected_type} events."
        )
    us_events = protocol.loc[protocol["Type"].astype(str).eq("Reinforcer")]
    frames: list[pd.DataFrame] = []
    events: list[dict[str, float | int | str]] = []
    for trial in trials:
        event = stimulus_events.iloc[trial - 1]
        onset_ms = int(event["Beg"]) - epoch_ms
        if CAPTURE_TIME in corrected:
            status, _ = event_edge_status(frame_ids, absolute, onset_ms)
            if int(event["End"]) <= int(event["Beg"]):
                status = "invalid_logged_event_interval"
            if status != "supported":
                raise ConfigurationError(f"{event_name} {trial} has no supported stimulus onset ({status}).")
        start = int(np.searchsorted(absolute, onset_ms + window_s[0] * 1000, side="left"))
        stop = int(np.searchsorted(absolute, onset_ms + window_s[1] * 1000, side="right"))
        if stop <= start:
            raise ConfigurationError(f"{event_name} {trial} has no frames in the selected window.")
        time_s = (absolute[start:stop] - onset_ms) / 1000.0
        angle = distal_angle[start:stop].copy()
        baseline = angle[(time_s < 0) & np.isfinite(angle)]
        if baseline.size:
            angle -= float(np.median(baseline))
        elif alignment == "US":
            angle[:] = np.nan
        frames.append(pd.DataFrame({
            identity_field: trial,
            "FrameID": frame_ids[start:stop],
            time_field: time_s,
            "Tail angle (rad)": angle,
            "Vigor": vigor[start:stop],
            "Vigor sample policy": VIGOR_SAMPLE_POLICY,
        }))
        if alignment == "US":
            events.append({identity_field: trial, "Event": "actual US onset", "Time (s)": 0.0})
            end_ms = int(event["End"]) - epoch_ms
            end_s = (end_ms - onset_ms) / 1000.0
            status, _ = event_edge_status(frame_ids, absolute, end_ms)
            if us_end_status is not None:
                status = us_end_status.get(trial, "missing_end") if status == "supported" else status
            if status == "supported" and end_s <= window_s[1]:
                events.append({identity_field: trial, "Event": "actual US offset", "Time (s)": end_s})
            continue
        events.extend((
            {"Trial number": trial, "Event": "CS onset", "Time (s)": 0.0},
            {"Trial number": trial, "Event": "CS offset", "Time (s)": cs_duration_s},
        ))
        for us in us_events.itertuples(index=False):
            relative = (int(us.Beg) - epoch_ms - onset_ms) / 1000.0
            if window_s[0] <= relative <= window_s[1]:
                events.append({
                    "Trial number": trial, "Event": "actual US onset",
                    "Time (s)": relative,
                })
    return pd.concat(frames, ignore_index=True), pd.DataFrame(events)


def render_example_trace_figure(
    frames: pd.DataFrame,
    events: pd.DataFrame,
    *,
    trial_numbers: Sequence[int],
    metric_id: str,
    window_s: tuple[float, float],
    trial_labels: Sequence[str] | None = None,
    alignment: str = "CS",
) -> tuple[plt.Figure, list[str], dict[str, dict[str, str]]]:
    """Render two trace columns with matched stimulus-event rows."""
    identity_field, time_field = _trace_fields(alignment)
    theme = apply_theme()
    trials = tuple(trial_numbers)
    if trial_labels is not None and len(trial_labels) != len(trials):
        raise ConfigurationError("Trial labels must match the number of trials.")
    figure, axes = plt.subplots(
        len(trials), 2,
        figsize=mm_to_in(DOUBLE_COLUMN_MM, max(45.0, 22.0 * len(trials))),
        squeeze=False, sharex=True, sharey="col", constrained_layout=True,
    )
    panel_ids: list[str] = []
    mappings: dict[str, dict[str, str]] = {}
    for index, trial in enumerate(trials):
        subset = frames.loc[frames[identity_field].eq(trial)]
        trial_events = events.loc[events[identity_field].eq(trial)]
        row_id = f"trial_{trial}" if alignment == "CS" else f"us_{trial}"
        row_label = f"Trial {trial}" if alignment == "CS" else f"US {trial}"
        row_mapping = (
            {"trial_number": str(trial)} if alignment == "CS"
            else {"event_number": str(trial), "alignment": alignment}
        )
        time_s = subset[time_field].to_numpy(dtype=float)
        gaps = np.flatnonzero(np.diff(subset["FrameID"]) > 1) + 1 if alignment == "US" else []
        for column, (value_column, title, units) in enumerate((
            ("Tail angle (rad)", "Tail angle", "rad"),
            ("Vigor", "Vigor", METRIC_UNITS[metric_id]),
        )):
            axis = axes[index, column]
            panel = f"{'C' if column == 0 else 'D'}_{row_id}"
            panel_ids.append(panel)
            values = subset[value_column].to_numpy(dtype=float)
            line, = axis.plot(
                np.insert(time_s, gaps, np.nan) if len(gaps) else time_s,
                np.insert(values, gaps, np.nan) if len(gaps) else values,
                color="black", linewidth=0.45, rasterized=True,
            )
            line_id = f"trace__{panel.lower()}"
            line.set_gid(line_id)
            mappings[line_id] = {
                "x_field": time_field,
                "y_field": value_column,
                **row_mapping,
                "metric_id": metric_id if column else "distal_cumulative_tail_angle",
                "units": units,
                "baseline_centering": (
                    ("pre-CS median per trial" if alignment == "CS" else "pre-US median per event")
                    if column == 0 else "none"
                ),
            }
            for event_index, event in enumerate(trial_events.itertuples(index=False)):
                kind = str(event.Event)
                color = theme.us_color if kind.startswith("actual US ") else theme.cs_color
                linestyle = "--" if kind.endswith("offset") else "-"
                marker = axis.axvline(
                    float(event[2]), color=color, linestyle=linestyle, linewidth=0.7
                )
                marker_id = f"stimulus__{panel.lower()}__{event_index}"
                marker.set_gid(marker_id)
                mappings[marker_id] = {
                    "source": "experiment definition" if kind == "CS offset" else "authenticated protocol",
                    "event": kind,
                    "time_s": str(float(event[2])),
                    **row_mapping,
                }
            axis.set_xlim(*window_s)
            if column == 1:
                axis.set_ylim(bottom=0)
            style_axes(
                axis, theme=theme, show_xticks=index == len(trials) - 1,
                xlabel=time_field if index == len(trials) - 1 else None,
                ylabel=(trial_labels[index] if trial_labels is not None else row_label)
                if column == 0 else None,
            )
            if index == 0:
                display_title = (
                    title if column == 0 else f"Vigor: {METRIC_DISPLAY_NAMES[metric_id]}"
                )
                axis.set_title(f"{display_title} ({units})")
    return figure, panel_ids, mappings


def build_example_trace_figure(
    project_dir: Path,
    recording_id: str,
    *,
    trial_numbers: Sequence[int],
    metric_id: str,
    experiment: str,
    mode: FigureMode = FigureMode.STATIC,
    tail_point: int = 15,
    window_s: tuple[float, float] = (-20.0, 20.0),
    overwrite: bool = False,
    alignment: str = "CS",
) -> FigureExportResult:
    """Read authenticated corrected artifacts and export paired C/D traces."""
    identity_field, time_field = _trace_fields(alignment)
    trial_numbers = tuple(int(number) for number in trial_numbers)
    if mode == FigureMode.INTERACTIVE:
        raise ConfigurationError("Example traces support static or publication mode.")
    experiment_spec = get_experiment_spec(experiment)
    if metric_id not in METRIC_COLUMNS:
        raise ConfigurationError(f"Unknown vigor metric: {metric_id!r}.")
    if tail_point < 0 or tail_point > 15:
        raise ConfigurationError("Tail point must be between 0 and 15.")
    project_dir = project_dir.resolve()
    source = resolve_candidate_metric_source(metric_recipe="tail-candidate-grid700")
    _verify_corrected_preprocess(project_dir, recording_id)
    _verify_metrics(project_dir, recording_id, source)
    _, intake, _ = load_and_verify_source_manifest(project_dir, recording_id)
    root = project_dir / "Processed data" / recording_id
    corrected_path = root / "frame_preprocessed_grid700.parquet"
    metrics_path = root / source.metrics_name
    protocol_path = root / "stimulus_events.parquet"
    if sha256_file(protocol_path) != intake["protocol"]["sha256"]:
        raise ConfigurationError("Protocol differs from the authenticated intake.")
    angle_columns = [f"angle{index}" for index in range(tail_point + 1)]
    if alignment == "US":
        angle_columns.append("frame_valid")
    clock_columns = frame_time_columns(source.metric_recipe)
    corrected = pq.read_table(
        corrected_path, columns=["FrameID", *clock_columns, *angle_columns]
    ).to_pandas()
    metrics = pq.read_table(
        metrics_path, columns=["FrameID", *clock_columns, METRIC_COLUMNS[metric_id]]
    ).to_pandas()
    protocol = pq.read_table(protocol_path).to_pandas()
    _verify_movement(project_dir, recording_id, source)
    movement_path = root / source.movement_artifact_name
    from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import verify_capture_metric_clock

    metric_summary = json.loads((project_dir / "Quality checks" / recording_id / source.metric_summary_name).read_text(encoding="utf-8"))
    clock = verify_capture_metric_clock(project_dir, recording_id, metric_summary, require_alignment=True)
    alignment_source = clock["alignment"]
    ledger_payload = Path(alignment_source["path"]).read_bytes()
    if sha256(ledger_payload).hexdigest() != alignment_source["sha256"]:
        raise ArtifactIntegrityError("Grid alignment changed before reading selected event edges.")
    ledger = pd.read_parquet(BytesIO(ledger_payload))
    selected_type = EVENT_TYPES[alignment]
    stimulus_edges = ledger.loc[ledger["type"].eq(selected_type)]
    if stimulus_edges.duplicated(["event", "edge"]).any():
        raise ArtifactIntegrityError(f"Grid alignment contains duplicate {alignment} event edges.")
    onsets = stimulus_edges.loc[stimulus_edges["edge"].eq("onset")].set_index("event")
    for number in trial_numbers:
        status = onsets["status"].get(number, "missing_onset")
        if status != "supported":
            raise ConfigurationError(f"{recording_id}: {alignment} {number} capture alignment unavailable ({status}).")
    end_status = None
    event_records = []
    if alignment == "US":
        protocol_events = _ordered_events(protocol, selected_type)
        ends = stimulus_edges.loc[stimulus_edges["edge"].eq("end")].set_index("event")
        end_status = ends["status"]
        for number in trial_numbers:
            if not 1 <= number <= len(protocol_events):
                raise ArtifactIntegrityError(f"Grid alignment event US {number} is absent from the protocol.")
            event = protocol_events.iloc[number - 1]
            onset_ms, end_ms = int(event["Beg"]), int(event["End"])
            if (
                onsets.at[number, "logged_event_absolute_ms"] != onset_ms
                or (number in end_status and ends.at[number, "logged_event_absolute_ms"] != end_ms)
            ):
                raise ArtifactIntegrityError(f"Grid alignment times differ from the protocol for US {number}.")
            event_records.append({
                "event_number": number,
                "logged_onset_ms": onset_ms,
                "logged_end_ms": end_ms,
                "onset_status": "supported",
                "offset_status": end_status.get(number, "missing_end"),
            })
    movement = pq.read_table(movement_path, columns=["FrameID", *clock_columns, "valid", "moving"]).to_pandas()
    frames, events = prepare_example_trace_data(
        corrected, metrics, protocol, trial_numbers=trial_numbers,
        metric_id=metric_id, tail_point=tail_point, window_s=window_s,
        cs_duration_s=experiment_spec.cs_duration_s,
        movement_state=movement, alignment=alignment, us_end_status=end_status,
    )
    inputs = tuple({
        "path": str(path), "sha256": sha256_file(path)
    } for path in (corrected_path, metrics_path, protocol_path, movement_path))
    inputs += ({"path": str(alignment_source["path"]), "sha256": alignment_source["sha256"]},)
    source_file = Path(__file__).resolve()
    source_hash = sha256_file(source_file)
    figure_id = "example-traces-grid700"
    event_slug = "-".join(map(str, trial_numbers))
    output_name = f"{figure_id}_{metric_id}_{event_slug}"
    analysis_identity = {}
    if alignment == "US":
        rendered_offsets = set(events.loc[events["Event"].eq("actual US offset"), identity_field])
        for record in event_records:
            number = record["event_number"]
            trace = frames.loc[frames[identity_field].eq(number)]
            frame_ids = trace["FrameID"].to_numpy()
            time_s = trace[time_field].to_numpy()
            gaps = np.flatnonzero(np.diff(frame_ids) > 1)
            record.update({
                "offset_rendered": number in rendered_offsets,
                "frame_count": len(trace),
                "first_frame_id": int(frame_ids[0]),
                "last_frame_id": int(frame_ids[-1]),
                "first_sample_time_s": float(time_s[0]),
                "last_sample_time_s": float(time_s[-1]),
                "finite_pre_onset_angle_samples": int(np.count_nonzero(
                    (time_s < 0) & np.isfinite(trace["Tail angle (rad)"])
                )),
                "missing_frame_id_ranges": [
                    [int(frame_ids[gap]) + 1, int(frame_ids[gap + 1]) - 1] for gap in gaps
                ],
            })
        analysis_identity = {
            "recording_id": recording_id,
            "alignment": alignment,
            "event_numbers": list(trial_numbers),
            "window_s": list(window_s),
            "metric_id": metric_id,
            "tail_point": tail_point,
            "experiment": experiment,
            "events": event_records,
        }
        identity = {
            **analysis_identity,
            "input_hashes": [item["sha256"] for item in inputs],
            "source_hash": source_hash,
        }
        identity_hash = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        if len(event_slug) > 48:
            first_events = "-".join(map(str, trial_numbers[:3]))
            event_slug = f"{first_events}-plus-{len(trial_numbers) - 3}"
        figure_id = f"{figure_id}-us"
        output_name = f"example-traces-grid700_us_{metric_id}_{event_slug}_{identity_hash}"
    output_base = (
        project_dir / "Figures"
        / ("Publication" if mode == FigureMode.PUBLICATION else "PNG")
        / recording_id / output_name
    )
    figure, panel_ids, mappings = render_example_trace_figure(
        frames, events, trial_numbers=trial_numbers,
        metric_id=metric_id, window_s=window_s, alignment=alignment,
    )
    try:
        return export_matplotlib_figure(
            figure, output_base,
            FigureProvenance(
                figure_id=figure_id,
                analysis_recipe=source.metric_recipe,
                source_file=str(source_file),
                source_symbol="build_example_trace_figure",
                source_hash=source_hash,
                reproduction_snippet=(
                    "classical-conditioning figure-example-traces "
                    f"--project-dir {shlex.quote(str(project_dir))} --recording-id {shlex.quote(recording_id)} "
                    f"--experiment {experiment} --metric {metric_id} "
                    + ("--alignment US " if alignment == "US" else "")
                    + " ".join(f"--trial {number}" for number in trial_numbers)
                    + f" --tail-point {tail_point} --window-start {window_s[0]} "
                    f"--window-end {window_s[1]} --mode {mode.value}"
                ),
                input_artifacts=inputs,
                artist_mappings=mappings,
                analysis_identity=analysis_identity,
            ),
            mode=mode, panel_ids=panel_ids, overwrite=overwrite,
        )
    finally:
        plt.close(figure)
