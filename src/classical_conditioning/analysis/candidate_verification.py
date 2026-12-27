"""Authenticate shared candidate artifacts without importing the pipeline runner."""

from __future__ import annotations

import json
from pathlib import Path

from classical_conditioning.analysis.movement_state import CandidateMetricSource
from classical_conditioning.artifacts import sha256_file
from classical_conditioning.config.trial_map import require_current_trial_map
from classical_conditioning.exceptions import ArtifactIntegrityError
from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import (
    TRACKING_SUPPORT_VERSION,
    verify_capture_metric_clock,
)
from classical_conditioning.preprocessing.frame_clock import METRIC_RECIPE as METRIC_RECIPE_ID


def _verify_single_artifact(
    *,
    # Shared verifier used before reusing a stage's data, QC summary, and marker.
    data_path: Path,
    summary_path: Path,
    marker_path: Path,
    recipe: str,
    recording_id: str,
    marker_hash_key: str,
    experiment_name: str | None = None,
) -> str:
    # Require data, summary, and completion marker to agree before a reusable
    # stage can be treated as complete.
    missing = [
        path
        for path in (data_path, summary_path, marker_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing completed {recipe} artifacts: {missing}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ArtifactIntegrityError(
            f"Completed {recipe} metadata is invalid JSON: {error}"
        ) from error
    digest = sha256_file(data_path)
    if (
        summary.get("recipe") != recipe
        or summary.get("recording_id") != recording_id
        or summary.get("artifact", {}).get("sha256") != digest
        or marker.get("status") != "complete"
        or marker.get("recipe") != recipe
        or marker.get("recording_id") != recording_id
        or marker.get(marker_hash_key) != digest
        or marker.get("summary_sha256") != sha256_file(summary_path)
    ):
        raise ArtifactIntegrityError(
            f"Completed {recipe} lineage is invalid for {recording_id}."
        )
    if experiment_name is not None and summary.get("experiment") != experiment_name:
        raise ArtifactIntegrityError(
            f"Completed {recipe} experiment differs from the requested experiment."
        )
    return sha256_file(marker_path)


def _verify_temporal(
    # Verify aligned temporal profiles against movement and metric provenance.
    project_dir: Path,
    recording_id: str,
    experiment_name: str,
    source: CandidateMetricSource,
    *, allow_partial_observation: bool = False,
) -> str:
    # Verify aligned profiles before figures or comparisons assume they are valid.
    marker_digest = _verify_single_artifact(
        data_path=project_dir
        / "Processed data"
        / recording_id
        / source.temporal_artifact_name,
        summary_path=project_dir
        / "Quality checks"
        / recording_id
        / source.temporal_summary_name,
        marker_path=project_dir
        / "Metadata"
        / f"{recording_id}_{source.temporal_marker_suffix}",
        recipe=source.temporal_recipe,
        recording_id=recording_id,
        marker_hash_key="profiles_sha256",
        experiment_name=experiment_name,
    )
    candidate_marker = json.loads(
        (
            project_dir
            / "Metadata"
            / f"{recording_id}_{source.metric_marker_suffix}"
        ).read_text(encoding="utf-8")
    )
    movement_marker = json.loads(
        (
            project_dir
            / "Metadata"
            / f"{recording_id}_{source.movement_marker_suffix}"
        ).read_text(encoding="utf-8")
    )
    summary = json.loads(
        (
            project_dir
            / "Quality checks"
            / recording_id
            / source.temporal_summary_name
        ).read_text(encoding="utf-8")
    )
    if (
        summary.get("inputs", {}).get("candidate_frames", {}).get("sha256")
        != candidate_marker.get("metrics_sha256")
        or summary.get("inputs", {}).get("movement_state", {}).get("sha256")
        != movement_marker.get("movement_sha256")
    ):
        raise ArtifactIntegrityError(
            f"Temporal outcomes use stale candidate inputs for {recording_id}."
        )
    if source.metric_recipe == METRIC_RECIPE_ID:
        if summary.get("tracking_support_version") != TRACKING_SUPPORT_VERSION:
            raise ArtifactIntegrityError("Temporal outcomes use a superseded detector or vigor definition.")
        qc_dir = project_dir / "Quality checks" / recording_id
        for filename, marker in (
            (source.metric_summary_name, candidate_marker),
            (source.movement_summary_name, movement_marker),
        ):
            if marker.get("summary_sha256") != sha256_file(qc_dir / filename):
                raise ArtifactIntegrityError("Temporal outcomes depend on a changed input summary.")
        metric_summary = json.loads((qc_dir / source.metric_summary_name).read_text(encoding="utf-8"))
        movement_summary = json.loads((qc_dir / source.movement_summary_name).read_text(encoding="utf-8"))
        clock = verify_capture_metric_clock(
            project_dir, recording_id, metric_summary,
            require_alignment=True, movement_summary=movement_summary,
            allow_partial_observation=allow_partial_observation,
        )
        if summary.get("inputs", {}).get("capture_alignment") != clock["alignment"]["sha256"]:
            raise ArtifactIntegrityError("Temporal outcomes use stale capture alignment.")
        data_dir = project_dir / "Processed data" / recording_id
        for filename, marker, key in (
            (source.metrics_name, candidate_marker, "metrics_sha256"),
            (source.movement_artifact_name, movement_marker, "movement_sha256"),
        ):
            if marker.get(key) != sha256_file(data_dir / filename):
                raise ArtifactIntegrityError("Temporal outcomes depend on a changed frame artifact.")
    require_current_trial_map(summary, experiment_name)
    return marker_digest
