"""Authenticated orchestration for non-approved candidate-development routes.

Review note: the runner sequences an internally compatible recipe family per
recording, verifies stages before reuse, and builds a cohort comparison from
only recordings that completed every required stage.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from classical_conditioning.analysis.metric_comparison import (
    build_candidate_metric_comparison,
)
from classical_conditioning.analysis.movement_state import (
    CandidateMetricSource,
    resolve_candidate_metric_source,
    build_candidate_movement_state,
)
from classical_conditioning.analysis.temporal_profiles import (
    build_candidate_temporal_profiles,
)
from classical_conditioning.analysis.trial_outcomes import (
    build_candidate_trial_outcomes,
    verify_candidate_trial_outcomes,
)
from classical_conditioning.artifacts import (
    load_and_verify_source_manifest,
    sha256_file,
    verify_completed_analysis_parquet_set,
    write_json_atomic,
)
from classical_conditioning.exceptions import (
    ArtifactIntegrityError,
    ConfigurationError,
)
from classical_conditioning.config.trial_map import require_current_trial_map
from classical_conditioning.ingestion.protocol_verification import verify_recording_protocol, REPORT_NAME
from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import (
    TRACKING_SUPPORT_VERSION,
    build_candidate_activity_metrics_from_corrected,
    verify_capture_metric_clock,
    verify_corrected_preprocess_source,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import (
    CANDIDATE_COLUMNS,
)
from classical_conditioning.preprocessing.corrected_frame_preprocessing import (
    build_corrected_preprocessing,
    MARKER_SUFFIX as CAPTURE_MARKER_SUFFIX,
)

RUNNER_RECIPE_ID = "candidate-grid700-runner"
CORRECTED_RUNNER_RECIPE_ID = "candidate-grid700-runner"
METRIC_RECIPE_ID = "tail-candidate-grid700"
MOVEMENT_RECIPE_ID = "movement-candidate-grid700"
TEMPORAL_RECIPE_ID = "candidate-temporal-outcomes-grid700"


# Report the candidate manifest and status of each requested recording step.
@dataclass(frozen=True)
class CandidateRunnerResult:
    analysis_id: str
    recording_ids: tuple[str, ...]
    manifest_path: Path
    step_status: dict[str, dict[str, str]]


# Restrict IDs to characters safe for artifact names across platforms.
def _validate_analysis_id(analysis_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", analysis_id):
        raise ConfigurationError(
            "Analysis ID must use only letters, numbers, dot, underscore, or hyphen."
        )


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


def _verify_corrected_preprocess(
    project_dir: Path, recording_id: str, experiment_name: str | None = None,
) -> str:
    verified = verify_corrected_preprocess_source(project_dir, recording_id)
    if experiment_name is not None and verified["summary"]["experiment"] != experiment_name:
        raise ArtifactIntegrityError("Capture preprocessing uses a different experiment.")
    _, source_artifacts, _ = load_and_verify_source_manifest(project_dir, recording_id)
    if any(verified["summary"]["input_artifacts"][kind]["sha256"] != artifact["sha256"]
           for kind, artifact in source_artifacts.items()):
        raise ArtifactIntegrityError(f"Capture preprocessing uses stale intake for {recording_id}.")
    return sha256_file(verified["marker_path"])


def _verify_metrics(
    # Verify metric lineage and the route-specific source/column invariants.
    project_dir: Path,
    recording_id: str,
    source: CandidateMetricSource,
) -> str:
    # Verify route-specific metric evidence before downstream stages consume it.
    marker_digest = _verify_single_artifact(
        data_path=project_dir
        / "Processed data"
        / recording_id
        / source.metrics_name,
        summary_path=project_dir
        / "Quality checks"
        / recording_id
        / source.metric_summary_name,
        marker_path=project_dir
        / "Metadata"
        / f"{recording_id}_{source.metric_marker_suffix}",
        recipe=source.metric_recipe,
        recording_id=recording_id,
        marker_hash_key="metrics_sha256",
    )
    summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / source.metric_summary_name
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("active_metric_columns") != list(CANDIDATE_COLUMNS):
        raise ArtifactIntegrityError(
            "Candidate metric artifact uses the superseded metric set for "
            f"{recording_id}; rebuild it with overwrite enabled."
        )
    if source.metric_recipe == METRIC_RECIPE_ID:
        verify_capture_metric_clock(project_dir, recording_id, summary)
        return marker_digest
    if source.requires_corrected_preprocess:
        corrected_marker = json.loads(
            (
                project_dir
                / "Metadata"
                / f"{recording_id}_corrected-preprocess_complete.json"
            ).read_text(encoding="utf-8")
        )
        if (
            summary.get("input_artifacts", {})
            .get("corrected_preprocess", {})
            .get("sha256")
            != corrected_marker.get("frames_sha256")
        ):
            raise ArtifactIntegrityError(
                f"Candidate metrics use stale corrected preprocess for {recording_id}."
            )
        return marker_digest

    _, source_artifacts, _ = load_and_verify_source_manifest(
        project_dir,
        recording_id,
    )
    if any(
        summary.get("input_artifacts", {}).get(kind, {}).get("sha256")
        != artifact["sha256"]
        for kind, artifact in source_artifacts.items()
    ):
        raise ArtifactIntegrityError(
            f"Candidate metrics use stale intake lineage for {recording_id}."
        )
    return marker_digest


def _verify_movement(
    # Verify the shared detector output against the exact metric family input.
    project_dir: Path,
    recording_id: str,
    source: CandidateMetricSource | None = None,
) -> str:
    # Verify detector output against the selected metric source and its lineage.
    route = source or resolve_candidate_metric_source()
    marker_digest = _verify_single_artifact(
        data_path=project_dir
        / "Processed data"
        / recording_id
        / route.movement_artifact_name,
        summary_path=project_dir
        / "Quality checks"
        / recording_id
        / route.movement_summary_name,
        marker_path=project_dir
        / "Metadata"
        / f"{recording_id}_{route.movement_marker_suffix}",
        recipe=route.movement_recipe,
        recording_id=recording_id,
        marker_hash_key="movement_sha256",
    )
    candidate_marker = json.loads(
        (
            project_dir
            / "Metadata"
            / f"{recording_id}_{route.metric_marker_suffix}"
        ).read_text(encoding="utf-8")
    )
    summary = json.loads(
        (
            project_dir
            / "Quality checks"
            / recording_id
            / route.movement_summary_name
        ).read_text(encoding="utf-8")
    )
    if (
        summary.get("inputs", {})
        .get("candidate_metrics", {})
        .get("sha256")
        != candidate_marker.get("metrics_sha256")
    ):
        raise ArtifactIntegrityError(
            f"Movement state uses stale candidate metrics for {recording_id}."
        )
    if route.metric_recipe == METRIC_RECIPE_ID:
        metric_summary_path = project_dir / "Quality checks" / recording_id / route.metric_summary_name
        if sha256_file(metric_summary_path) != candidate_marker.get("summary_sha256"):
            raise ArtifactIntegrityError("Movement state depends on a changed metric summary.")
        metric_summary = json.loads(metric_summary_path.read_text(encoding="utf-8"))
        verify_capture_metric_clock(project_dir, recording_id, metric_summary, movement_summary=summary)
        if (metric_summary["capture_clock"]["alignment"]["status"] in {"available", "partial"}
                and "unsupported_event_count" not in summary.get("detector", {}).get("positive_control", {})):
            raise ArtifactIntegrityError("Movement QC lacks per-event onset support.")
        if summary.get("capture_clock") != metric_summary.get("capture_clock"):
            raise ArtifactIntegrityError("Movement state uses a different capture clock.")
    return marker_digest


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


def _verify_comparison(
    # Verify cohort comparison identity and its ordered contributing recordings.
    project_dir: Path,
    analysis_id: str,
    recording_ids: tuple[str, ...],
    source: CandidateMetricSource,
) -> str:
    # Verify the cohort artifact identity and all contributing recording inputs.
    output_dir = project_dir / "Processed data" / "Analyses" / analysis_id
    marker_path = (
        project_dir
        / "Metadata"
        / f"{analysis_id}_{source.comparison_recipe}_complete.json"
    )
    verified = verify_completed_analysis_parquet_set(
        {
            "recording_summary": (
                output_dir / f"{source.comparison_recipe}_recording_summary.parquet"
            ),
            "cohort_summary": (
                output_dir / f"{source.comparison_recipe}_cohort_summary.parquet"
            ),
        },
        project_dir
        / "Quality checks"
        / "Analyses"
        / analysis_id
        / f"{source.comparison_recipe}_summary.json",
        marker_path,
        recipe=source.comparison_recipe,
        analysis_id=analysis_id,
        recording_ids=recording_ids,
    )
    if (source.metric_recipe == METRIC_RECIPE_ID
            and verified.summary.get("tracking_support_version") != TRACKING_SUPPORT_VERSION):
        raise ArtifactIntegrityError("Comparison uses stale tracking support; regenerate the analysis.")
    for recording_id in recording_ids:
        temporal_path = (
            project_dir
            / "Processed data"
            / recording_id
            / source.temporal_artifact_name
        )
        source_meta = verified.summary.get("inputs", {}).get(recording_id, {})
        if source.metric_recipe == METRIC_RECIPE_ID:
            from classical_conditioning.analysis.cs_us_windows import POLICY
            trial_path = temporal_path.with_name(source.trial_outcomes_name)
            if (verified.summary.get("cs_us_window_policy") != POLICY or
                    verified.summary.get("cs_trial_outcomes_sha256", {}).get(recording_id) != sha256_file(trial_path)):
                raise ArtifactIntegrityError(f"Comparison uses stale CS trial outcomes for {recording_id}.")
        if (
            source_meta.get("recipe") != source.temporal_recipe
            or source_meta.get("sha256") != sha256_file(temporal_path)
        ):
            raise ArtifactIntegrityError(
                "Five-metric comparison uses stale temporal outcomes for "
                f"{recording_id}."
            )
    return sha256_file(marker_path)


def _verify_trial_outcomes(
    # Verify per-trial outcome artifact before allowing downstream cohort use.
    project_dir: Path,
    recording_id: str,
    source: CandidateMetricSource,
    *, allow_partial_observation: bool = False,
) -> str:
    verified = verify_candidate_trial_outcomes(
        project_dir,
        recording_id,
        metric_recipe=source.metric_recipe,
        allow_partial_observation=allow_partial_observation,
    )
    return sha256_file(verified.marker_path)


def _run_recording_candidate_stages(
    # Execute or verify every per-recording stage in frozen dependency order.
    project_dir: Path,
    recording_id: str,
    *,
    experiment_name: str,
    batch_size: int,
    overwrite: bool,
    route: CandidateMetricSource,
    steps: dict[str, dict[str, str]],
    lineage: dict[str, str],
    on_stage_ready: Callable[[str, str], None] | None = None,
    progress: "PipelineProgress | None" = None,
    allow_partial_observation: bool = False,
) -> None:
    # Execute stages in dependency order, reusing only artifacts verified above.
    from classical_conditioning.progress import default_progress

    progress = progress or default_progress(enabled=False)
    audit = verify_recording_protocol(project_dir, recording_id, experiment_name=experiment_name)
    progress.step("protocol-verification", status=audit["status"])
    if "count_checks" in audit:
        progress.info("Protocol totals: " + "; ".join(
            f"{kind} {check['observed']}/{check['expected']}"
            for kind, check in audit["count_checks"].items()))
    steps[recording_id]["protocol-verification"] = audit["status"]
    lineage[f"{recording_id}:protocol-verification"] = sha256_file(
        project_dir / "Quality checks" / recording_id / REPORT_NAME)
    changed = overwrite

    def reusable(marker: Path, verify: Callable[[], str]) -> bool:
        # A marker alone is never a cache hit: downstream lineage and data
        # hashes must still authenticate against the current upstream inputs.
        if changed or not marker.is_file():
            return False
        try:
            verify()
            return True
        except (FileNotFoundError, ArtifactIntegrityError, ValueError, KeyError, OSError):
            return False

    if route.requires_corrected_preprocess:
        preprocess_marker = (
            project_dir
            / "Metadata"
            / f"{recording_id}_{CAPTURE_MARKER_SUFFIX}"
        )
        if reusable(
            preprocess_marker,
            lambda: _verify_corrected_preprocess(project_dir, recording_id, experiment_name),
        ):
            progress.step("grid700-preprocess", status="existing")
            state = "existing"
        else:
            with progress.step_timer("grid700-preprocess"):
                build_corrected_preprocessing(
                    project_dir,
                    recording_id,
                    batch_size=batch_size,
                    experiment_name=experiment_name,
                    overwrite=True,
                )
            state = "completed"
            changed = True
        lineage[f"{recording_id}:corrected-preprocess"] = (
            _verify_corrected_preprocess(project_dir, recording_id, experiment_name)
        )
        steps[recording_id]["grid700-preprocess"] = state

    metric_marker = (
        project_dir / "Metadata" / f"{recording_id}_{route.metric_marker_suffix}"
    )
    if reusable(metric_marker, lambda: _verify_metrics(project_dir, recording_id, route)):
        progress.step("activity-metrics", status="existing")
        state = "existing"
    else:
        with progress.step_timer("activity-metrics"):
            build_candidate_activity_metrics_from_corrected(
                project_dir, recording_id, batch_size=batch_size, overwrite=True,
            )
        state = "completed"
        changed = True
    lineage[f"{recording_id}:activity-metrics"] = _verify_metrics(
        project_dir,
        recording_id,
        route,
    )
    steps[recording_id]["activity-metrics"] = state

    movement_marker = (
        project_dir / "Metadata" / f"{recording_id}_{route.movement_marker_suffix}"
    )
    if reusable(movement_marker, lambda: _verify_movement(project_dir, recording_id, route)):
        progress.step("movement-state", status="existing")
        state = "existing"
    else:
        with progress.step_timer("movement-state"):
            build_candidate_movement_state(
                project_dir,
                recording_id,
                metric_recipe=route.metric_recipe,
                overwrite=True,
            )
        state = "completed"
        changed = True
    lineage[f"{recording_id}:movement-state"] = _verify_movement(
        project_dir,
        recording_id,
        route,
    )
    steps[recording_id]["movement-state"] = state
    if on_stage_ready is not None:
        on_stage_ready(recording_id, "movement-state")

    temporal_marker = (
        project_dir / "Metadata" / f"{recording_id}_{route.temporal_marker_suffix}"
    )
    if reusable(
        temporal_marker,
        lambda: _verify_temporal(project_dir, recording_id, experiment_name, route, allow_partial_observation=allow_partial_observation),
    ):
        progress.step("temporal-profiles", status="existing")
        state = "existing"
    else:
        with progress.step_timer("temporal-profiles"):
            build_candidate_temporal_profiles(
                project_dir,
                recording_id,
                experiment_name=experiment_name,
                metric_recipe=route.metric_recipe,
                overwrite=True,
                allow_partial_observation=allow_partial_observation,
            )
        state = "completed"
        changed = True
    lineage[f"{recording_id}:temporal-profiles"] = _verify_temporal(
        project_dir,
        recording_id,
        experiment_name,
        route,
        allow_partial_observation=allow_partial_observation,
    )
    steps[recording_id]["temporal-profiles"] = state
    if on_stage_ready is not None:
        on_stage_ready(recording_id, "temporal-profiles")

    trial_marker = (
        project_dir / "Metadata" / f"{recording_id}_{route.trial_marker_suffix}"
    )
    if reusable(trial_marker, lambda: _verify_trial_outcomes(project_dir, recording_id, route, allow_partial_observation=allow_partial_observation)):
        progress.step("trial-outcomes", status="existing")
        state = "existing"
    else:
        with progress.step_timer("trial-outcomes"):
            build_candidate_trial_outcomes(
                project_dir,
                recording_id,
                experiment_name=experiment_name,
                metric_recipe=route.metric_recipe,
                overwrite=True,
                allow_partial_observation=allow_partial_observation,
            )
        state = "completed"
        changed = True
    lineage[f"{recording_id}:trial-outcomes"] = _verify_trial_outcomes(
        project_dir,
        recording_id,
        route,
        allow_partial_observation=allow_partial_observation,
    )
    steps[recording_id]["trial-outcomes"] = state


def run_candidate_development_pipeline(
    project_dir: Path,
    recording_ids: Iterable[str],
    *,
    analysis_id: str,
    experiment_name: str = "allDelay",
    batch_size: int = 250_000,
    overwrite: bool = False,
    metric_recipe: str | None = None,
    runner_recipe: str | None = None,
    continue_on_error: bool = False,
    on_stage_ready: Callable[[str, str], None] | None = None,
    before_comparison: Callable[[tuple[str, ...], dict[str, dict[str, str]]], None] | None = None,
    progress: "PipelineProgress | None" = None,
    allow_partial_observation: bool = False,
) -> CandidateRunnerResult:
    """Run candidate metrics through identical non-approved outcomes."""
    from classical_conditioning.progress import default_progress

    progress = progress or default_progress(enabled=False)
    _validate_analysis_id(analysis_id)
    if batch_size <= 0:
        raise ConfigurationError("Candidate metric batch size must be positive.")
    recording_ids = tuple(dict.fromkeys(recording_ids))
    if not recording_ids:
        raise ConfigurationError("At least one recording ID is required.")
    route = resolve_candidate_metric_source(
        metric_recipe=metric_recipe,
        runner_recipe=runner_recipe,
    )
    if route.metric_recipe != METRIC_RECIPE_ID:
        raise ConfigurationError("New candidate runs require the 700 Hz capture-time recipe. Use the producing revision to replay an older method.")
    project_dir = project_dir.resolve()
    manifest_path = (
        project_dir
        / "Metadata"
        / f"{analysis_id}_{route.runner_recipe}_manifest.json"
    )
    # Run manifests are invocation records. Unlike reviewed cohorts, they are
    # replaced at one stable path whenever membership or lineage changes.

    steps: dict[str, dict[str, str]] = {}
    lineage: dict[str, str] = {}
    successful: list[str] = []
    total = len(recording_ids)
    for index, recording_id in enumerate(
        progress.iter_items(recording_ids, description="candidate recordings"),
        start=1,
    ):
        steps[recording_id] = {}
        progress.info(f"recording {recording_id} [{index}/{total}]")
        try:
            _run_recording_candidate_stages(
                project_dir,
                recording_id,
                experiment_name=experiment_name,
                batch_size=batch_size,
                overwrite=overwrite,
                route=route,
                steps=steps,
                lineage=lineage,
                on_stage_ready=on_stage_ready,
                progress=progress,
                allow_partial_observation=allow_partial_observation,
            )
            successful.append(recording_id)
            progress.item_done(
                index, total, recording_id, status="completed"
            )
        except Exception as error:
            progress.item_done(
                index, total, recording_id, status=f"failed: {error}"
            )
            if not continue_on_error:
                raise
            steps[recording_id]["failed"] = str(error)
            steps[recording_id]["failure_type"] = type(error).__name__

    # The discarding assessment runs here, once per invocation, after all
    # per-recording outcomes and before any cohort comparison is built.
    if before_comparison is not None:
        before_comparison(tuple(successful), steps)

    if not successful:
        raise ConfigurationError(
            "No recordings completed candidate stages; cohort comparison was skipped. "
            f"Recording failures: {[(name, state.get('failed')) for name, state in steps.items()]}"
        )

    partial = []
    if allow_partial_observation:
        partial = [name for name in successful if json.loads(
            (project_dir / "Quality checks" / name / "grid700_preprocessing_summary.json").read_text(encoding="utf-8")
        )["capture_clock"]["alignment"]["status"] == "partial"]
    if partial:
        steps["observation"] = {"status": "partial_alignment",
                                "cohort_comparison": "skipped", "recording_ids": partial}
        write_json_atomic(manifest_path, {
            "recipe": route.runner_recipe, "scientific_status": route.scientific_status,
            "paper_approved": False, "analysis_id": analysis_id,
            "experiment_name": experiment_name, "recording_ids": list(recording_ids),
            "metric_recipe": route.metric_recipe, "tracking_support_version": TRACKING_SUPPORT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete_observation_partial", "steps": steps,
            "completion_marker_sha256": lineage,
            "blocked_next_steps": ["cohort comparison", "publication", "approved primary cohort"],
        })
        return CandidateRunnerResult(analysis_id=analysis_id, recording_ids=recording_ids,
                                     manifest_path=manifest_path, step_status=steps)

    comparison_marker = (
        project_dir
        / "Metadata"
        / f"{analysis_id}_{route.comparison_recipe}_complete.json"
    )
    comparison_current = False
    if not overwrite and comparison_marker.is_file():
        try:
            _verify_comparison(project_dir, analysis_id, tuple(successful), route)
            comparison_current = True
        except (FileNotFoundError, ArtifactIntegrityError, ValueError, KeyError, OSError):
            pass
    if comparison_current:
        progress.step("cohort metric comparison", status="existing")
        state = "existing"
    else:
        with progress.step_timer("cohort metric comparison"):
            build_candidate_metric_comparison(
                project_dir,
                successful,
                analysis_id=analysis_id,
                experiment_name=experiment_name,
                metric_recipe=route.metric_recipe,
                overwrite=True,
            )
        state = "completed"
    lineage["cohort:three-metric-comparison"] = _verify_comparison(
        project_dir,
        analysis_id,
        tuple(successful),
        route,
    )
    steps["cohort"] = {"three-metric-comparison": state}

    write_json_atomic(
        manifest_path,
        {
            "recipe": route.runner_recipe,
            "scientific_status": route.scientific_status,
            "paper_approved": False,
            "analysis_id": analysis_id,
            "experiment_name": experiment_name,
            "recording_ids": list(recording_ids),
            "metric_recipe": route.metric_recipe,
            "tracking_support_version": TRACKING_SUPPORT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "steps": steps,
            "completion_marker_sha256": lineage,
            "blocked_next_steps": [
                "reviewed trace annotations",
                "prespecified metric scorecard",
                "independent validation partition",
                "approved primary cohort",
                "approved confirmatory statistical model",
            ],
        },
    )
    return CandidateRunnerResult(
        analysis_id=analysis_id,
        recording_ids=recording_ids,
        manifest_path=manifest_path,
        step_status=steps,
    )
