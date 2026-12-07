"""Strict JSON settings for the routine corrected analysis run."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from classical_conditioning.config.experiments import get_experiment_spec, resolve_condition
from classical_conditioning.analysis.movement_state import METRIC_IDS
from classical_conditioning.exceptions import ConfigurationError
from classical_conditioning.intake import SOURCE_SUFFIXES
from classical_conditioning.paths import assert_project_dir_allowed
from classical_conditioning.metric_policy import PAPER_METRIC_ID


_FIELDS = frozenset({
    "raw_dir", "save_dir", "experiment", "analysis_id", "keep_conditions",
    "recording_ids", "overwrite", "continue_on_error", "batch_size",
    "figure_mode", "show_progress", "cohort_id", "metric",
    "learner_representation_id",
    "assessment_metric", "technical_policy", "disabled_discard_checks",
    "assessment_enabled", "observation_only", "expected_recording_ids",
    "protocol_timing_config", "expected_source_sha256",
})
_OBSOLETE = frozenset({
    "routes", "candidate_runner_recipe", "candidate_analysis_id",
    "run_inventory", "run_intake", "run_figures", "figure_outcomes",
    "legacy_alignment", "legacy_run_statistics", "legacy_analysis_id",
})


# Keep user-supplied IDs safe for artifact paths and free of embedded versions.
def _identifier(value: Any, field: str) -> str:
    identifier = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", identifier):
        raise ConfigurationError(
            f"{field} must use only letters, numbers, dot, underscore, or hyphen."
        )
    if re.search(r"[-_]v\d+(?:$|[-_.])", identifier, re.IGNORECASE):
        raise ConfigurationError(f"{field} must not contain a version suffix.")
    return identifier


# Normalize optional selection lists while retaining their first-seen order.
def _optional_list(value: Any, field: str, *, lower: bool = False) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigurationError(f"{field} must be a non-empty list of strings or null.")
    values = (item.strip().lower() if lower else item.strip() for item in value)
    return tuple(dict.fromkeys(values))


def _optional_identifier(value: Any, field: str) -> str | None:
    """Accept either null or a path-safe, non-empty JSON identifier."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{field} must be a non-empty string or null.")
    return _identifier(value, field)


def _expected_source_sha256(value: Any, recording_ids: tuple[str, ...] | None) -> dict[str, dict[str, str]]:
    if value is None or value == {}:
        return {}
    if not isinstance(value, dict) or set(value) != set(recording_ids or ()):
        raise ConfigurationError("expected_source_sha256 must bind exactly the explicit recording_ids.")
    hashes = {}
    for recording_id, components in value.items():
        if not isinstance(components, dict) or set(components) != set(SOURCE_SUFFIXES) or any(
            not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
            for digest in components.values()
        ):
            raise ConfigurationError(f"{recording_id}: expected valid SHA-256 for camera, tracking and protocol.")
        hashes[recording_id] = {kind: digest.lower() for kind, digest in components.items()}
    return hashes


@dataclass(frozen=True)
class PipelineRunConfig:
    raw_dir: Path
    save_dir: Path
    experiment: str
    analysis_id: str
    keep_conditions: tuple[str, ...] | None = None
    recording_ids: tuple[str, ...] | None = None
    overwrite: bool = False
    continue_on_error: bool = True
    batch_size: int = 250_000
    figure_mode: str = "static"
    show_progress: bool = True
    cohort_id: str | None = None
    metric: str | None = PAPER_METRIC_ID
    learner_representation_id: str | None = None
    assessment_metric: str | None = PAPER_METRIC_ID
    technical_policy: Path | None = None
    disabled_discard_checks: tuple[str, ...] = ()
    assessment_enabled: bool = True
    observation_only: bool = True
    expected_recording_ids: tuple[str, ...] = ()
    protocol_timing_config: Path | None = None
    expected_source_sha256: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.assessment_enabled:
            raise ConfigurationError("Routine processing requires discarding assessment.")
        object.__setattr__(self, "expected_source_sha256",
                           _expected_source_sha256(self.expected_source_sha256, self.recording_ids))

    # Expose the current raw directory under the older input-dir API name.
    @property
    def input_dir(self) -> Path:
        return self.raw_dir

    # Expose the output root under the project-dir API name used by callers.
    @property
    def project_dir(self) -> Path:
        return self.save_dir

    def resolved_candidate_analysis_id(self) -> str:
        # The routine has one analysis identity shared by results and figures.
        return self.analysis_id


def load_pipeline_run_config(path: Path) -> PipelineRunConfig:
    """Load strict JSON and reject obsolete switches before any work begins."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ConfigurationError("Pipeline config must be a JSON object.")
    obsolete = sorted(set(payload) & _OBSOLETE)
    if obsolete:
        raise ConfigurationError(
            f"Obsolete pipeline settings: {obsolete}. The corrected candidate "
            "route always inventories, intakes, and renders available figures."
        )
    unknown = sorted(set(payload) - _FIELDS)
    if unknown:
        raise ConfigurationError(f"Unknown pipeline settings: {unknown}.")
    for field in ("raw_dir", "save_dir", "experiment", "analysis_id"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise ConfigurationError(f"{field} is required as a non-empty string.")
    experiment = payload["experiment"].strip()
    get_experiment_spec(experiment)
    figure_mode = str(payload.get("figure_mode", "static")).strip().lower()
    if figure_mode not in {"static", "publication"}:
        raise ConfigurationError("figure_mode must be static or publication.")
    batch_size = payload.get("batch_size", 250_000)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ConfigurationError("batch_size must be a positive integer.")
    for field in ("overwrite", "continue_on_error", "show_progress", "assessment_enabled", "observation_only"):
        if field in payload and not isinstance(payload[field], bool):
            raise ConfigurationError(f"{field} must be a boolean.")
    if payload.get("observation_only", True) is not True:
        raise ConfigurationError("Only observation_only=true is supported; exclusions cannot be activated.")
    for field in ("technical_policy", "protocol_timing_config"):
        if field in payload and payload[field] is not None and (
            not isinstance(payload[field], str) or not payload[field].strip()
        ):
            raise ConfigurationError(f"{field} must be a non-empty path or null.")
    config = PipelineRunConfig(
        raw_dir=Path(payload["raw_dir"]).expanduser().resolve(),
        save_dir=Path(payload["save_dir"]).expanduser().resolve(),
        experiment=experiment,
        analysis_id=_identifier(payload["analysis_id"], "analysis_id"),
        keep_conditions=_optional_list(payload.get("keep_conditions"), "keep_conditions", lower=True),
        recording_ids=_optional_list(payload.get("recording_ids"), "recording_ids"),
        overwrite=payload.get("overwrite", False),
        continue_on_error=payload.get("continue_on_error", True),
        batch_size=batch_size,
        figure_mode=figure_mode,
        show_progress=payload.get("show_progress", True),
        cohort_id=_optional_identifier(payload.get("cohort_id"), "cohort_id"),
        metric=_optional_identifier(payload.get("metric", PAPER_METRIC_ID), "metric") or PAPER_METRIC_ID,
        learner_representation_id=_optional_identifier(
            payload.get("learner_representation_id"), "learner_representation_id"
        ),
        assessment_metric=_optional_identifier(payload.get("assessment_metric", PAPER_METRIC_ID), "assessment_metric") or PAPER_METRIC_ID,
        technical_policy=(Path(payload["technical_policy"]).expanduser().resolve()
                          if isinstance(payload.get("technical_policy"), str) and payload["technical_policy"].strip()
                          else None),
        disabled_discard_checks=_optional_list(
            payload.get("disabled_discard_checks"), "disabled_discard_checks"
        ) or (),
        assessment_enabled=payload.get("assessment_enabled", True),
        observation_only=True,
        expected_recording_ids=_optional_list(payload.get("expected_recording_ids"), "expected_recording_ids") or (),
        protocol_timing_config=(Path(payload["protocol_timing_config"]).expanduser().resolve()
                                if payload.get("protocol_timing_config") else None),
        expected_source_sha256=payload.get("expected_source_sha256"),
    )
    if config.metric and config.metric not in METRIC_IDS.values():
        raise ConfigurationError(
            f"metric must be one of {sorted(METRIC_IDS.values())}."
        )
    if config.metric != PAPER_METRIC_ID or config.assessment_metric != PAPER_METRIC_ID:
        raise ConfigurationError(
            f"Routine analysis uses the frozen paper metric {PAPER_METRIC_ID}; "
            "use dedicated sensitivity/comparison commands for other metrics."
        )
    if config.keep_conditions:
        config = replace(config, keep_conditions=tuple(dict.fromkeys(
            resolve_condition(experiment, c) for c in config.keep_conditions)))
    valid_conditions = {
        condition.condition_id for condition in get_experiment_spec(experiment).conditions
    }
    if config.keep_conditions and set(config.keep_conditions) - valid_conditions:
        raise ConfigurationError(
            f"keep_conditions must be chosen from {sorted(valid_conditions)}."
        )
    assert_project_dir_allowed(config.raw_dir, config.save_dir)
    if config.protocol_timing_config:
        from classical_conditioning.config.protocol_timing import load_timing_config
        if load_timing_config(config.protocol_timing_config).experiment_id != experiment:
            raise ConfigurationError("Timing configuration experiment must match the pipeline experiment")
    return config


def pipeline_config_to_dict(config: PipelineRunConfig) -> dict[str, Any]:
    """Record every effective setting in the invocation summary."""
    return {
        "raw_dir": str(config.raw_dir),
        "save_dir": str(config.save_dir),
        "experiment": config.experiment,
        "analysis_id": config.analysis_id,
        "keep_conditions": list(config.keep_conditions or ()),
        "recording_ids": list(config.recording_ids or ()),
        "overwrite": config.overwrite,
        "continue_on_error": config.continue_on_error,
        "batch_size": config.batch_size,
        "figure_mode": config.figure_mode,
        "show_progress": config.show_progress,
        "cohort_id": config.cohort_id,
        "metric": config.metric,
        "learner_representation_id": config.learner_representation_id,
        "assessment_metric": config.assessment_metric,
        "technical_policy": str(config.technical_policy) if config.technical_policy else None,
        "disabled_discard_checks": list(config.disabled_discard_checks),
        "assessment_enabled": config.assessment_enabled,
        "observation_only": config.observation_only,
        "expected_recording_ids": list(config.expected_recording_ids),
        "protocol_timing_config": str(config.protocol_timing_config) if config.protocol_timing_config else None,
        "expected_source_sha256": config.expected_source_sha256,
    }
