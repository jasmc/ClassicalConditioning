"""Deterministic batch work manifests for multi-recording corrected/development runs.

Review note: batch manifests describe local stage state for safe resumption; they
do not replace artifact-lineage verification performed by the candidate runner.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.analysis.movement_state import (
    CandidateMetricSource,
    resolve_candidate_metric_source,
)
from classical_conditioning.artifacts import (
    artifact_staging,
    publish_transaction,
    sha256_file,
    write_json_atomic,
)
from classical_conditioning.exceptions import ClassicalConditioningError, ConfigurationError

# Versioned manifest identity and permitted work-selection filters.
RECIPE_ID = "batch-work-manifest"
SelectionMode = Literal["all", "pending", "failed"]

# Fixed ordered table contract for a row per recording/stage work item.
BATCH_COLUMNS = (
    "recording_id",
    "stage",
    "recipe",
    "expected_output",
    "status",
    "attempt",
    "failure_reason",
    "disposition",
)


# One stage's expected recipe, output file, and completion marker identity.
@dataclass(frozen=True)
class BatchStage:
    stage: str
    recipe: str
    expected_output: str
    marker_suffix: str


# Paths and coverage counts returned after publishing a work manifest.
@dataclass(frozen=True)
class BatchWorkManifestResult:
    batch_id: str
    manifest_path: Path
    summary_path: Path
    completion_marker_path: Path
    row_count: int
    pending_count: int
    complete_count: int


def _validate_identifier(value: str, label: str) -> None:
    # IDs become filenames/directories and must be safe, non-empty path components.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ConfigurationError(
            f"{label} must use only letters, numbers, dot, underscore, or hyphen."
        )


def corrected_or_development_stages(
    source: CandidateMetricSource,
) -> tuple[BatchStage, ...]:
    """Return the ordered per-recording stages for one frozen candidate route."""
    # Corrected routes start with frame correction; development routes do not.
    stages: list[BatchStage] = []
    if source.requires_corrected_preprocess:
        stages.append(
            BatchStage(
                stage="grid700-preprocess",
                recipe="grid700-preprocess",
                expected_output="frame_preprocessed_grid700.parquet",
                marker_suffix="grid700-preprocess_complete.json",
            )
        )
    # The remaining stages always follow this frozen metric-to-outcome order.
    stages.extend(
        [
            BatchStage(
                stage="activity-metrics",
                recipe=source.metric_recipe,
                expected_output=source.metrics_name,
                marker_suffix=source.metric_marker_suffix,
            ),
            BatchStage(
                stage="movement-state",
                recipe=source.movement_recipe,
                expected_output=source.movement_artifact_name,
                marker_suffix=source.movement_marker_suffix,
            ),
            BatchStage(
                stage="temporal-profiles",
                recipe=source.temporal_recipe,
                expected_output=source.temporal_artifact_name,
                marker_suffix=source.temporal_marker_suffix,
            ),
            BatchStage(
                stage="trial-outcomes",
                recipe=source.trial_recipe,
                expected_output=source.trial_outcomes_name,
                marker_suffix=source.trial_marker_suffix,
            ),
        ]
    )
    return tuple(stages)


def _marker_status(
    project_dir: Path, recording_id: str, stage: BatchStage, source: CandidateMetricSource,
    experiment_name: str | None,
) -> str:
    # A stage is complete only when marker and expected output agree on identity.
    marker = project_dir / "Metadata" / f"{recording_id}_{stage.marker_suffix}"
    output = (
        project_dir / "Processed data" / recording_id / stage.expected_output
    )
    # Parse a present pair; malformed or mismatched metadata means failed, not pending.
    if marker.is_file() and output.is_file():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return "failed"
        if (
            payload.get("status") == "complete"
            and payload.get("recipe") == stage.recipe
            and payload.get("recording_id") == recording_id
        ):
            if source.metric_recipe == "tail-candidate-grid700":
                from classical_conditioning.analysis.candidate_runner import (
                    _verify_corrected_preprocess, _verify_metrics, _verify_movement, _verify_temporal,
                )
                from classical_conditioning.analysis.trial_outcomes import verify_candidate_trial_outcomes

                try:
                    if experiment_name and stage.stage in {"grid700-preprocess", "temporal-profiles", "trial-outcomes"}:
                        name = {"grid700-preprocess": "grid700_preprocessing_summary.json",
                                "temporal-profiles": source.temporal_summary_name,
                                "trial-outcomes": source.trial_summary_name}[stage.stage]
                        receipt = project_dir / "Quality checks" / recording_id / name
                        if json.loads(receipt.read_bytes()).get("experiment") != experiment_name:
                            return "pending"
                    if stage.stage == "grid700-preprocess":
                        _verify_corrected_preprocess(project_dir, recording_id, experiment_name)
                    elif stage.stage == "activity-metrics":
                        _verify_metrics(project_dir, recording_id, source)
                    elif stage.stage == "movement-state":
                        _verify_movement(project_dir, recording_id, source)
                    elif stage.stage == "temporal-profiles":
                        summary_path = project_dir / "Quality checks" / recording_id / source.temporal_summary_name
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                        _verify_temporal(project_dir, recording_id, experiment_name or summary["experiment"], source)
                    else:
                        verified = verify_candidate_trial_outcomes(project_dir, recording_id, metric_recipe=source.metric_recipe)
                        if experiment_name and verified.summary["experiment"] != experiment_name:
                            return "failed"
                except (ClassicalConditioningError, KeyError, OSError, ValueError):
                    return "failed"
            return "complete"
        return "failed"
    # A lone marker/output indicates interrupted or inconsistent prior work.
    if marker.exists() or output.exists():
        return "failed"
    return "pending"


def plan_batch_work(
    project_dir: Path,
    recording_ids: Iterable[str],
    *,
    metric_recipe: str = "tail-candidate-grid700",
    experiment_name: str | None = None,
    selection: SelectionMode = "all",
) -> pd.DataFrame:
    """Build a deterministic work table from frozen route stages and local markers."""
    # Validate request identity/filter before inspecting local stage evidence.
    if selection not in ("all", "pending", "failed"):
        raise ConfigurationError(
            "Batch selection must be one of: all, pending, failed."
        )
    recording_ids = tuple(dict.fromkeys(recording_ids))
    if not recording_ids:
        raise ConfigurationError("At least one recording ID is required.")
    for recording_id in recording_ids:
        _validate_identifier(recording_id, "Recording ID")
    project_dir = project_dir.resolve()
    # Resolve the compatible route family and enumerate each requested work item.
    source = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    stages = corrected_or_development_stages(source)
    rows: list[dict[str, object]] = []
    # Status comes from locally expected output/marker pairs, not inferred execution.
    for recording_id in recording_ids:
        for stage in stages:
            status = _marker_status(project_dir, recording_id, stage, source, experiment_name)
            rows.append(
                {
                    "recording_id": recording_id,
                    "stage": stage.stage,
                    "recipe": stage.recipe,
                    "expected_output": stage.expected_output,
                    "status": status,
                    "attempt": 0,
                    "failure_reason": (
                        "incomplete or invalid stage artifacts"
                        if status == "failed"
                        else ""
                    ),
                    "disposition": "",
                }
            )
    frame = pd.DataFrame(rows, columns=list(BATCH_COLUMNS))
    # Return either all rows or the requested resumable problem subset.
    if selection == "pending":
        frame = frame.loc[frame["status"] == "pending"].reset_index(drop=True)
    elif selection == "failed":
        frame = frame.loc[frame["status"] == "failed"].reset_index(drop=True)
    return frame


def write_batch_work_manifest(
    project_dir: Path,
    recording_ids: Iterable[str],
    *,
    batch_id: str,
    metric_recipe: str = "tail-candidate-grid700",
    experiment_name: str | None = None,
    selection: SelectionMode = "all",
    overwrite: bool = False,
) -> BatchWorkManifestResult:
    """Publish a batch work manifest plus summary for coverage accounting."""
    # Plan work first, then define the mutually authenticated output artifact family.
    _validate_identifier(batch_id, "Batch ID")
    project_dir = project_dir.resolve()
    source = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    work = plan_batch_work(
        project_dir,
        recording_ids,
        metric_recipe=metric_recipe,
        experiment_name=experiment_name,
        selection=selection,
    )
    output_dir = project_dir / "Processed data" / "Batches" / batch_id
    manifest_path = output_dir / f"{RECIPE_ID}.parquet"
    summary_path = (
        project_dir
        / "Quality checks"
        / "Batches"
        / batch_id
        / f"{RECIPE_ID}_summary.json"
    )
    marker_path = project_dir / "Metadata" / f"{batch_id}_{RECIPE_ID}_complete.json"
    existing = [
        path for path in (manifest_path, summary_path, marker_path) if path.exists()
    ]
    # Preserve a prior manifest unless the caller explicitly requests a refresh.
    if existing and not overwrite:
        raise FileExistsError(f"{RECIPE_ID} outputs already exist: {existing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # Write Parquet manifest, QC summary, and marker atomically from staging.
    with artifact_staging(
        project_dir,
        prefix=f".{batch_id}-{RECIPE_ID}-",
    ) as staging_root:
        staged_manifest = staging_root / manifest_path.name
        staged_summary = staging_root / summary_path.name
        staged_marker = staging_root / marker_path.name
        table = pa.Table.from_pandas(work, preserve_index=False, safe=True)
        pq.write_table(
            table,
            staged_manifest,
            compression="zstd",
            write_statistics=True,
        )
        digest = sha256_file(staged_manifest)
        # Summarize route identity, selection basis, coverage, and artifact digest.
        summary = {
            "recipe": RECIPE_ID,
            "scientific_status": source.scientific_status,
            "paper_approved": False,
            "batch_id": batch_id,
            "metric_recipe": source.metric_recipe,
            "runner_recipe": source.runner_recipe,
            "experiment": experiment_name,
            "selection": selection,
            "recording_ids": list(dict.fromkeys(recording_ids)),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": int(len(work)),
            "status_counts": {
                str(status): int(count)
                for status, count in work["status"].value_counts().items()
            },
            "artifact": {
                "path": str(manifest_path),
                "sha256": digest,
                "rows": int(len(work)),
                "compression": "zstd",
                "compression_lossless": True,
            },
        }
        write_json_atomic(staged_summary, summary)
        write_json_atomic(
            staged_marker,
            {
                "status": "complete",
                "recipe": RECIPE_ID,
                "batch_id": batch_id,
                "manifest_sha256": digest,
                "summary_sha256": sha256_file(staged_summary),
            },
        )
        # Publish all three parts together so status never points to partial evidence.
        publish_transaction(
            (
                (staged_manifest, manifest_path),
                (staged_summary, summary_path),
                (staged_marker, marker_path),
            ),
            staging_root,
            overwrite=overwrite,
        )

    status_counts = work["status"].value_counts()
    return BatchWorkManifestResult(
        batch_id=batch_id,
        manifest_path=manifest_path,
        summary_path=summary_path,
        completion_marker_path=marker_path,
        row_count=int(len(work)),
        pending_count=int(status_counts.get("pending", 0)),
        complete_count=int(status_counts.get("complete", 0)),
    )


# Batch execution result compares before/after local work coverage and runner output.
@dataclass(frozen=True)
class BatchExecuteResult:
    # Summarize a batch invocation with enough identity and path information to
    # resume, review, or trace every recording-level outcome.
    batch_id: str
    metric_recipe: str
    selection: SelectionMode
    recording_ids: tuple[str, ...]
    analysis_id: str | None
    runner_manifest_path: Path | None
    before_pending_count: int
    before_failed_count: int
    after_pending_count: int
    after_failed_count: int
    after_complete_count: int
    refreshed_manifest_path: Path


def execute_batch_work(
    project_dir: Path,
    recording_ids: Iterable[str],
    *,
    batch_id: str,
    metric_recipe: str = "tail-candidate-grid700",
    selection: SelectionMode = "pending",
    analysis_id: str | None = None,
    experiment_name: str = "allDelay",
    batch_size: int = 250_000,
    overwrite_failed: bool = True,
    progress: "PipelineProgress | None" = None,
) -> BatchExecuteResult:
    """Execute pending or failed per-recording stages, then refresh the work manifest.

    Pending stages resume without overwrite. Failed stages rebuild the affected
    recordings when ``overwrite_failed`` is true. Cohort comparison is always
    refreshed through the candidate runner for the selected recordings.
    """
    # Lazy progress import keeps manifest planning usable in non-interactive code.
    from classical_conditioning.progress import default_progress

    # Validate selection/IDs, then resolve one compatible candidate route family.
    progress = progress or default_progress(enabled=False)
    if selection not in ("pending", "failed", "all"):
        raise ConfigurationError(
            "Batch execute selection must be one of: pending, failed, all."
        )
    _validate_identifier(batch_id, "Batch ID")
    recording_ids = tuple(dict.fromkeys(recording_ids))
    if not recording_ids:
        raise ConfigurationError("At least one recording ID is required.")
    for recording_id in recording_ids:
        _validate_identifier(recording_id, "Recording ID")
    project_dir = project_dir.resolve()
    source = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    # Snapshot local stage state before deciding which recording IDs need execution.
    before = plan_batch_work(
        project_dir,
        recording_ids,
        metric_recipe=metric_recipe,
        experiment_name=experiment_name,
        selection="all",
    )
    before_pending = int((before["status"] == "pending").sum())
    before_failed = int((before["status"] == "failed").sum())

    # Pending resumes without overwrite; failed rows optionally rebuild with overwrite.
    if selection == "all":
        target_ids = recording_ids
        overwrite = False
    elif selection == "pending":
        target_ids = tuple(
            before.loc[before["status"] == "pending", "recording_id"]
            .astype(str)
            .unique()
            .tolist()
        )
        overwrite = False
    else:
        target_ids = tuple(
            before.loc[before["status"] == "failed", "recording_id"]
            .astype(str)
            .unique()
            .tolist()
        )
        overwrite = bool(overwrite_failed)

    runner_manifest: Path | None = None
    resolved_analysis_id = analysis_id
    # Delegate selected recordings to the runner, which performs real lineage checks.
    if target_ids:
        from classical_conditioning.analysis.candidate_runner import (
            run_candidate_development_pipeline,
        )

        if resolved_analysis_id is None:
            resolved_analysis_id = f"{batch_id}-run"
        _validate_identifier(resolved_analysis_id, "Analysis ID")
        with progress.stage_timer(
            "Batch candidate runner",
            detail=f"{len(target_ids)} recording(s), selection={selection}",
        ):
            runner = run_candidate_development_pipeline(
                project_dir,
                target_ids,
                analysis_id=resolved_analysis_id,
                experiment_name=experiment_name,
                batch_size=batch_size,
                overwrite=overwrite,
                metric_recipe=source.metric_recipe,
                runner_recipe=source.runner_recipe,
                continue_on_error=True,
                progress=progress,
            )
        runner_manifest = runner.manifest_path
    else:
        progress.info(f"no recordings matched selection={selection}")

    # Always regenerate coverage evidence after an attempt, including no-op selections.
    with progress.stage_timer("Refreshing batch work manifest"):
        refreshed = write_batch_work_manifest(
            project_dir,
            recording_ids,
            batch_id=batch_id,
            metric_recipe=metric_recipe,
            experiment_name=experiment_name,
            selection="all",
            overwrite=True,
        )
    # Reinspect local marker/output state to return before/after counts to caller.
    after = plan_batch_work(
        project_dir,
        recording_ids,
        metric_recipe=metric_recipe,
        experiment_name=experiment_name,
        selection="all",
    )
    return BatchExecuteResult(
        batch_id=batch_id,
        metric_recipe=metric_recipe,
        selection=selection,
        recording_ids=recording_ids,
        analysis_id=resolved_analysis_id,
        runner_manifest_path=runner_manifest,
        before_pending_count=before_pending,
        before_failed_count=before_failed,
        after_pending_count=int((after["status"] == "pending").sum()),
        after_failed_count=int((after["status"] == "failed").sum()),
        after_complete_count=int((after["status"] == "complete").sum()),
        refreshed_manifest_path=refreshed.manifest_path,
    )
