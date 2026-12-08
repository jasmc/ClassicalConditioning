"""Candidate activity metrics sourced from corrected-preprocess frames.

Distinct from ``tail-candidate-development``, which still reads intake
camera/tracking Parquet directly. This recipe requires the corrected
measured-time artifact and intersects metric derivatives with its validity
masks (including long-interval invalidation).

Review note: this is the routine candidate metric writer. It authenticates its
corrected-frame source, delegates formulae to the shared kernel, and transfers
the corrected derivative-validity policy to every metric value.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.artifacts import (
    artifact_staging,
    load_and_verify_source_manifest as _load_and_verify_source_manifest,
    publish_transaction as _publish_transaction,
    sha256_file as _sha256_file,
    write_json_atomic as _write_json_atomic,
)
from classical_conditioning.exceptions import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
)
from classical_conditioning.preprocessing.bout_detector import (
    BOUT_ID_COLUMN,
    DETECTOR_SETTINGS,
    DETECTOR_VALID_COLUMN,
    ENVELOPE_COLUMN,
    RAW_DISTAL_SPEED_COLUMN,
    RESULT_DTYPE,
    SELECTED_SPEED_COLUMN,
    TRACKING_SUPPORT_VERSION,
    score_recording,
    spatial_distal_angle,
    temporary_array,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import (
    CANDIDATE_COLUMNS,
    METRIC_DEFINITIONS,
    CandidateMetricConfig,
    CandidateMetricResult,
    _extract_arrays,
    _geometry_agreement,
    _tracking_columns,
    _validate_frame_order,
    calculate_candidate_metrics,
    reference_tail_length_from_parquet,
)
from classical_conditioning.preprocessing.corrected_frame_preprocessing import (
    ALIGNMENT_NAME,
    ARTIFACT_NAME as CORRECTED_ARTIFACT_NAME,
    MARKER_SUFFIX as CORRECTED_MARKER_SUFFIX,
    RECIPE_ID as CORRECTED_RECIPE_ID,
    SUMMARY_NAME as CORRECTED_SUMMARY_NAME,
)
from classical_conditioning.preprocessing.frame_clock import RAW_TAIL_ANGLE
from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_COLUMNS, CAPTURE_EPOCH, CAPTURE_RECIPE, CAPTURE_TIME, CaptureAlignmentUnavailable,
)

# Versioned output identity and canonical filenames for corrected-route metrics.
RECIPE_ID = "tail-candidate-grid700"
SCIENTIFIC_STATUS = "candidate_development"
METRICS_NAME = "frame_activity_candidates-grid700.parquet"
SUMMARY_NAME = "candidate-grid700_activity_summary.json"
MARKER_SUFFIX = "candidate-grid700_complete.json"


def verify_corrected_preprocess_source(
    project_dir: Path,
    recording_id: str,
) -> dict[str, Any]:
    """Verify corrected-preprocess lineage for one recording."""
    # Reconstruct canonical upstream paths rather than accepting caller redirects.
    source_dir = project_dir / "Processed data" / recording_id
    frames_path = source_dir / CORRECTED_ARTIFACT_NAME
    summary_path = (
        project_dir / "Quality checks" / recording_id / CORRECTED_SUMMARY_NAME
    )
    marker_path = (
        project_dir / "Metadata" / f"{recording_id}_{CORRECTED_MARKER_SUFFIX}"
    )
    alignment_path = source_dir / ALIGNMENT_NAME
    missing = [
        path for path in (frames_path, alignment_path, summary_path, marker_path)
        if not path.is_file()
    ]
    if missing:
        raise ArtifactNotFoundError(
            f"Missing corrected-preprocess artifacts: {missing}"
        )
    # Authenticate parsed marker/summary recipe, identity, and byte hashes.
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ArtifactIntegrityError(
            f"Corrected preprocess metadata is invalid JSON: {error}"
        ) from error
    if not isinstance(marker, dict) or not isinstance(summary, dict):
        raise ArtifactIntegrityError(
            "Corrected preprocess metadata must be JSON objects."
        )

    frames_hash = _sha256_file(frames_path)
    if (
        marker.get("status") != "complete"
        or marker.get("recipe") != CORRECTED_RECIPE_ID
        or marker.get("recording_id") != recording_id
        or summary.get("recipe") != CORRECTED_RECIPE_ID
        or summary.get("recording_id") != recording_id
        or marker.get("frames_sha256") != frames_hash
        or marker.get("summary_sha256") != _sha256_file(summary_path)
        or summary.get("artifact", {}).get("sha256") != frames_hash
        or summary.get("source_manifest_sha256") != _sha256_file(
            project_dir / "Metadata" / f"{recording_id}_source_manifest.json"
        )
        or marker.get("clock_recipe") != CAPTURE_RECIPE
        or summary.get("capture_clock", {}).get("recipe") != CAPTURE_RECIPE
        or summary.get("capture_clock", {}).get("grid", {}).get("rate_hz") != 700
        or summary.get("capture_clock", {}).get("grid", {}).get("interval_ms") != 1000 / 700
        or summary.get("capture_clock", {}).get("alignment", {}).get("status")
        not in {"available", "partial", "unavailable"}
        or summary.get("capture_clock", {}).get("last_supported_frame_id") is None
        or marker.get("alignment_sha256") != _sha256_file(alignment_path)
        or summary.get("capture_clock", {}).get("alignment", {}).get("sha256")
        != marker.get("alignment_sha256")
    ):
        raise ArtifactIntegrityError(
            f"Completed {CORRECTED_RECIPE_ID} lineage is invalid for {recording_id}."
        )
    return {
        "frames_path": frames_path,
        "summary_path": summary_path,
        "marker_path": marker_path,
        "summary": summary,
        "frames_sha256": frames_hash,
    }


def verify_capture_metric_clock(
    project_dir: Path, recording_id: str, metric_summary: dict[str, Any],
    *, require_alignment: bool = False, movement_summary: dict[str, Any] | None = None,
    allow_partial_observation: bool = False,
) -> dict[str, Any]:
    """Bind the metric clock to the authenticated capture generation."""
    if metric_summary.get("tracking_support_version") != TRACKING_SUPPORT_VERSION:
        raise ArtifactIntegrityError("Stale tracking support: regenerate candidate metrics and dependent outputs.")
    if movement_summary is not None and (
        movement_summary.get("tracking_support_version") != TRACKING_SUPPORT_VERSION
        or movement_summary.get("detector", {}).get("id") != TRACKING_SUPPORT_VERSION
    ):
        raise ArtifactIntegrityError("Stale movement support: regenerate movement and dependent outputs.")
    capture = verify_corrected_preprocess_source(project_dir, recording_id)
    clock = capture["summary"]["capture_clock"]
    if (metric_summary.get("capture_clock") != clock
            or metric_summary.get("input_artifacts", {}).get("corrected_preprocess", {})
            .get("sha256") != capture["frames_sha256"]):
        raise ArtifactIntegrityError("Candidate metrics use a stale or incompatible capture fit.")
    if require_alignment and (clock["alignment"]["status"] != "available"
                              and not (allow_partial_observation and clock["alignment"]["status"] == "partial")):
        raise CaptureAlignmentUnavailable(
            f"{recording_id}: stimulus alignment unavailable: {', '.join(clock['alignment']['issues'])}."
        )
    return clock


def apply_corrected_validity_mask(
    metrics: pd.DataFrame,
    *,
    corrected_derivative_valid: np.ndarray,
    corrected_frame_step: np.ndarray,
    corrected_delta_time_ms: np.ndarray,
) -> pd.DataFrame:
    """Intersect candidate derivatives with corrected preprocess masks."""
    # One metric row must correspond to exactly one corrected-frame validity row.
    if len(metrics) != len(corrected_derivative_valid):
        raise ValueError("Corrected validity length does not match metrics rows.")
    out = metrics.copy()
    combined = (
        out["valid_derivative"].to_numpy(dtype=bool)
        & np.asarray(corrected_derivative_valid, dtype=bool)
    )
    out["valid_derivative"] = combined
    out["FrameStep"] = np.asarray(corrected_frame_step, dtype=np.int64)
    out["DeltaTimeMs"] = np.asarray(corrected_delta_time_ms, dtype=np.float64)
    # Retain frame evidence while marking only invalid metric values as missing.
    for column in CANDIDATE_COLUMNS:
        values = out[column].to_numpy(dtype=np.float64, copy=True)
        values[~combined] = np.nan
        out[column] = values
    return out


def _score_corrected_frames(path, workspace, scratch, *, batch_size, point_count):
    """Reduce only the supported scalar angle in a first pass; join by source row in the writer."""
    angle_columns = [f"angle{index}" for index in range(point_count)]
    columns = ["FrameID", "FrameStep", "frame_valid", "derivative_valid", *angle_columns]
    with pq.ParquetFile(path) as source:
        rows = source.metadata.num_rows
        result = scratch.enter_context(temporary_array(workspace, rows, RESULT_DTYPE))
        with temporary_array(workspace, rows, np.float64) as spatial:
            offset = 0
            previous = None
            for batch in source.iter_batches(batch_size=batch_size, columns=columns):
                frame = batch.to_pandas()
                ids = frame["FrameID"].to_numpy(dtype=np.int64)
                previous_id = previous
                previous = _validate_frame_order(ids, previous)
                adjacent = np.diff(ids, prepend=ids[0] if previous_id is None else previous_id) == 1
                support = (frame["frame_valid"].to_numpy(dtype=bool)
                           & frame["derivative_valid"].to_numpy(dtype=bool)
                           & frame["FrameStep"].eq(1).to_numpy() & adjacent)
                spatial[offset:offset+len(frame)] = spatial_distal_angle(
                    frame[angle_columns].to_numpy(dtype=np.float64), support)
                offset += len(frame)
            if offset != rows:
                raise ArtifactIntegrityError("Corrected angle pass returned an unexpected row count.")
            score_recording(spatial, result, workspace, chunk_size=batch_size)
    return result


def build_candidate_activity_metrics_from_corrected(
    project_dir: Path,
    recording_id: str,
    *,
    config: CandidateMetricConfig | None = None,
    batch_size: int = 250_000,
    overwrite: bool = False,
) -> CandidateMetricResult:
    """Build candidate metrics from corrected-preprocess frames."""
    config = config or CandidateMetricConfig()
    # Enforce frozen formula settings and positive streaming batch size.
    if config != CandidateMetricConfig():
        raise ValueError(
            f"{RECIPE_ID} uses a frozen configuration. "
            "Parameter changes require a different recipe identity."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    project_dir = project_dir.resolve()
    source_dir = project_dir / "Processed data" / recording_id
    recording_name, input_artifacts, _input_state = _load_and_verify_source_manifest(
        project_dir,
        recording_id,
    )
    corrected = verify_corrected_preprocess_source(project_dir, recording_id)
    for kind, artifact in input_artifacts.items():
        if corrected["summary"]["input_artifacts"][kind]["sha256"] != artifact["sha256"]:
            raise ArtifactIntegrityError(f"Capture preprocessing uses stale {kind} input.")
    clock = corrected["summary"]["capture_clock"]
    grid_interval_ms = float(clock["grid"]["interval_ms"])
    frames_path = Path(corrected["frames_path"])

    metrics_path = source_dir / METRICS_NAME
    summary_path = (
        project_dir / "Quality checks" / recording_id / SUMMARY_NAME
    )
    marker_path = project_dir / "Metadata" / f"{recording_id}_{MARKER_SUFFIX}"
    existing = [
        path for path in (metrics_path, summary_path, marker_path) if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"Corrected-source candidate outputs already exist: {existing}"
        )

    point_count = config.point_count
    columns = [
        "FrameID",
        "ElapsedTime",
        "AbsoluteTime",
        *CAPTURE_COLUMNS,
        "FrameStep",
        "DeltaTimeMs",
        "derivative_valid",
        "frame_valid",
        *_tracking_columns(point_count)[1:],
    ]
    with pq.ParquetFile(frames_path) as frames_file:
        reference_tail_length = reference_tail_length_from_parquet(
            frames_file,
            point_count=point_count,
            batch_size=batch_size,
            minimum_valid_tail_fraction=config.minimum_valid_tail_fraction,
        )
    state: dict[str, np.ndarray | float | int] | None = None
    previous_frame_id: int | None = None
    row_count = 0
    valid_derivative_count = 0
    invalid_gap_count = 0
    corrected_mask_extra_invalid = 0
    metric_minima = {column: np.inf for column in CANDIDATE_COLUMNS}
    metric_maxima = {column: -np.inf for column in CANDIDATE_COLUMNS}
    geometry_error_sum = 0.0
    geometry_error_count = 0
    geometry_total_count = 0
    terminal_angle_nonzero_count = 0

    # Stage output, QC summary, and marker after verified corrected input.
    with artifact_staging(
        project_dir,
        prefix=f".{recording_id}-candidate-corrected-",
    ) as staging_root, ExitStack() as scratch:
        staged_metrics = staging_root / METRICS_NAME
        staged_summary = staging_root / SUMMARY_NAME
        staged_marker = staging_root / MARKER_SUFFIX
        detector = _score_corrected_frames(
            frames_path, staging_root, scratch, batch_size=batch_size, point_count=point_count)
        writer: pq.ParquetWriter | None = None
        frames_file = pq.ParquetFile(frames_path)
        try:
            for batch in frames_file.iter_batches(
                batch_size=batch_size,
                columns=columns,
            ):
                frames = batch.to_pandas()
                frame_ids = frames["FrameID"].to_numpy(dtype=np.int64)
                previous_frame_id = _validate_frame_order(
                    frame_ids,
                    previous_frame_id,
                )
                elapsed = frames["ElapsedTime"].to_numpy(dtype=np.float64)
                absolute = frames["AbsoluteTime"].to_numpy(dtype=np.int64)
                offsets = frames[CAPTURE_TIME].to_numpy(dtype=float)
                if (not frames[CAPTURE_EPOCH].eq(clock["epoch_ms"]).all()
                        or not np.array_equal(
                            offsets, frame_ids * grid_interval_ms)):
                    raise ArtifactIntegrityError("Grid sample epoch or offsets do not match the 700 Hz lattice.")
                corrected_valid = frames["derivative_valid"].to_numpy(dtype=bool)
                corrected_step = frames["FrameStep"].to_numpy(dtype=np.int64)
                corrected_delta = frames["DeltaTimeMs"].to_numpy(dtype=np.float64)
                x, y, angles = _extract_arrays(frames, point_count)

                error_sum, error_count, total_count = _geometry_agreement(
                    x, y, angles
                )
                geometry_error_sum += error_sum
                geometry_error_count += error_count
                geometry_total_count += total_count
                terminal_angle_nonzero_count += int(
                    np.count_nonzero(np.abs(angles[:, -1]) > 1e-12)
                )

                metrics, state = calculate_candidate_metrics(
                    frame_ids,
                    offsets,
                    x,
                    y,
                    angles,
                    config=config,
                    reference_tail_length=reference_tail_length,
                    previous=state,
                    capture_interval_ms=grid_interval_ms,
                )
                before_valid = metrics["valid_derivative"].to_numpy(dtype=bool)
                metrics = apply_corrected_validity_mask(
                    metrics,
                    corrected_derivative_valid=corrected_valid,
                    corrected_frame_step=corrected_step,
                    corrected_delta_time_ms=corrected_delta,
                )
                after_valid = metrics["valid_derivative"].to_numpy(dtype=bool)
                corrected_mask_extra_invalid += int(
                    np.count_nonzero(before_valid & ~after_valid)
                )
                metrics.insert(2, "AbsoluteTime", absolute)
                metrics[RAW_TAIL_ANGLE] = np.where(frames["frame_valid"], angles.sum(axis=1), np.nan)
                metrics[RAW_DISTAL_SPEED_COLUMN] = metrics[SELECTED_SPEED_COLUMN]
                scored = detector[row_count:row_count+len(metrics)]
                for column in (SELECTED_SPEED_COLUMN, DETECTOR_VALID_COLUMN, BOUT_ID_COLUMN, ENVELOPE_COLUMN):
                    metrics[column] = scored[column]
                metrics["ElapsedTime"] = elapsed
                metrics[list(CAPTURE_COLUMNS)] = frames[list(CAPTURE_COLUMNS)]

                if writer is None:
                    schema = pa.Table.from_pandas(
                        metrics,
                        preserve_index=False,
                    ).schema.with_metadata(
                        {
                            b"recipe": RECIPE_ID.encode("ascii"),
                            b"scientific_status": SCIENTIFIC_STATUS.encode("ascii"),
                            b"recording_id": recording_id.encode("utf-8"),
                            b"tracking_support_version": TRACKING_SUPPORT_VERSION.encode("ascii"),
                            b"clock_recipe": CAPTURE_RECIPE.encode("ascii"),
                            b"source_corrected_sha256": str(
                                corrected["frames_sha256"]
                            ).encode("ascii"),
                            b"source_tracking_sha256": input_artifacts["tracking"][
                                "sha256"
                            ].encode("ascii"),
                        }
                    )
                    writer = pq.ParquetWriter(
                        staged_metrics,
                        schema,
                        compression="zstd",
                        write_statistics=True,
                    )
                table = pa.Table.from_pandas(
                    metrics,
                    schema=writer.schema,
                    preserve_index=False,
                    safe=True,
                )
                writer.write_table(table, row_group_size=len(metrics))
                row_count += len(metrics)
                valid_derivative_count += int(after_valid.sum())
                invalid_gap_count += int(
                    (
                        metrics["FrameStep"].ne(1)
                        & metrics["FrameStep"].ne(0)
                    ).sum()
                )
                for column in CANDIDATE_COLUMNS:
                    values = metrics[column].to_numpy(dtype=float)
                    finite = values[np.isfinite(values)]
                    if finite.size:
                        metric_minima[column] = min(
                            metric_minima[column], float(np.min(finite))
                        )
                        metric_maxima[column] = max(
                            metric_maxima[column], float(np.max(finite))
                        )
        finally:
            frames_file.close()
            if writer is not None:
                writer.close()

        if writer is None or row_count == 0:
            raise ValueError("No corrected-preprocess frames were available.")
        if config.terminal_angle_is_placeholder and terminal_angle_nonzero_count:
            raise ValueError(
                "Terminal angle was configured as a placeholder but contains "
                f"{terminal_angle_nonzero_count} non-zero values."
            )
        mean_geometry_error = (
            geometry_error_sum / geometry_error_count
            if geometry_error_count
            else None
        )
        geometry_coverage = (
            geometry_error_count / geometry_total_count
            if geometry_total_count
            else 0.0
        )
        if (
            mean_geometry_error is None
            or mean_geometry_error
            > config.maximum_mean_local_bend_geometry_error_rad
            or geometry_coverage < config.minimum_geometry_validation_fraction
        ):
            raise ValueError(
                "Corrected-frame angle semantics do not meet the frozen "
                f"measured-geometry criteria: mean_error={mean_geometry_error}, "
                f"coverage={geometry_coverage}."
            )

        if _sha256_file(frames_path) != corrected["frames_sha256"]:
            raise RuntimeError(
                "Corrected preprocess artifact hash changed during metric build."
            )

        metric_hash = _sha256_file(staged_metrics)
        summary: dict[str, Any] = {
            "recipe": RECIPE_ID,
            "scientific_status": SCIENTIFIC_STATUS,
            "paper_approved": False,
            "recording_id": recording_id,
            "recording_name": recording_name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config),
            "source_recipe": CORRECTED_RECIPE_ID,
            "capture_clock": clock,
            "tracking_support_version": TRACKING_SUPPORT_VERSION,
            "detector": DETECTOR_SETTINGS,
            "row_count": row_count,
            "valid_derivative_count": valid_derivative_count,
            "invalid_derivative_count": row_count - valid_derivative_count,
            "invalid_gap_count": invalid_gap_count,
            "corrected_mask_extra_invalid_count": corrected_mask_extra_invalid,
            "reference_tail_length_px": reference_tail_length,
            "active_metric_columns": list(CANDIDATE_COLUMNS),
            "metric_definitions": {
                **METRIC_DEFINITIONS,
                RAW_DISTAL_SPEED_COLUMN: METRIC_DEFINITIONS[SELECTED_SPEED_COLUMN],
                SELECTED_SPEED_COLUMN: DETECTOR_SETTINGS["within_bout_vigor"],
            },
            "metric_ranges": {
                column: {
                    "minimum": (
                        metric_minima[column]
                        if np.isfinite(metric_minima[column])
                        else None
                    ),
                    "maximum": (
                        metric_maxima[column]
                        if np.isfinite(metric_maxima[column])
                        else None
                    ),
                }
                for column in CANDIDATE_COLUMNS
            },
            "tracking_semantics": {
                "mean_absolute_local_bend_geometry_error_rad": mean_geometry_error,
                "maximum_accepted_mean_error_rad": (
                    config.maximum_mean_local_bend_geometry_error_rad
                ),
                "semantics_validated": True,
                "geometry_comparison_count": geometry_error_count,
                "geometry_potential_count": geometry_total_count,
                "geometry_validation_fraction": geometry_coverage,
                "minimum_geometry_validation_fraction": (
                    config.minimum_geometry_validation_fraction
                ),
                "terminal_angle_nonzero_count": terminal_angle_nonzero_count,
                "interpretation": (
                    "Metrics are calculated from tracked angles and body-translated XY on "
                    "the common 700 Hz capture-time grid. Derivatives require two "
                    "adjacent supported grid samples."
                ),
            },
            "known_limitations": [
                "The bout detector and within-bout SG vigor are frozen; other candidate metrics remain exploratory.",
                "Interpolated positions and angles can change derivatives and bout boundaries.",
                "Does not replace tail-candidate-development intake-sourced outputs.",
                "Downstream grid700 stages use this grid and its source tracking support.",
            ],
            "input_artifacts": {
                "corrected_preprocess": {
                    "path": str(frames_path),
                    "sha256": corrected["frames_sha256"],
                    "recipe": CORRECTED_RECIPE_ID,
                },
                "camera": input_artifacts["camera"],
                "tracking": input_artifacts["tracking"],
                "protocol": input_artifacts["protocol"],
            },
            "artifact": {
                "path": str(metrics_path.resolve()),
                "sha256": metric_hash,
                "rows": row_count,
                "compression": "zstd",
                "compression_lossless": True,
            },
        }
        _write_json_atomic(staged_summary, summary)
        summary_hash = _sha256_file(staged_summary)
        _write_json_atomic(
            staged_marker,
            {
                "status": "complete",
                "recipe": RECIPE_ID,
                "recording_id": recording_id,
                "clock_recipe": CAPTURE_RECIPE,
                "tracking_support_version": TRACKING_SUPPORT_VERSION,
                "metrics_sha256": metric_hash,
                "summary_sha256": summary_hash,
            },
        )
        _publish_transaction(
            (
                (staged_metrics, metrics_path),
                (staged_summary, summary_path),
                (staged_marker, marker_path),
            ),
            staging_root,
            overwrite=overwrite,
        )

    return CandidateMetricResult(
        recording_id=recording_id,
        metrics_path=metrics_path,
        summary_path=summary_path,
        completion_marker_path=marker_path,
        row_count=row_count,
        valid_derivative_count=valid_derivative_count,
    )
