"""Exact per-trial candidate outcomes from authenticated measured-time artifacts.

Review note: outcomes are calculated from authenticated measured-time profiles
with explicit baseline/response coverage. Missing/invalid windows remain rows
with stated reasons rather than being converted into behavioural zeros.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_TIME, METRIC_RECIPE as CAPTURE_METRIC_RECIPE, attach_grid_onset_status, event_edge_status, frame_clock, verify_frame_identity,
)
from classical_conditioning.analysis.bout_vigor import VIGOR_SAMPLE_POLICY
from classical_conditioning.analysis.cs_us_windows import (
    POLICY, evaluate_margin, pulse_bounds, ratio_comparison, resolve_endpoint,
    resolve_pairs, reviewed_pair_map, summarize_vigor,
)
from classical_conditioning.config.domain import ConditionRole
from classical_conditioning.preprocessing.bout_detector import DETECTOR_VALID_COLUMN, SELECTED_SPEED_COLUMN

from classical_conditioning.analysis.movement_state import (
    CandidateMetricSource,
    DETECTOR_COLUMNS,
    LEGACY_DETECTOR_ID,
    METRIC_IDS,
    SHARED_DETECTOR_ID,
    resolve_candidate_metric_source,
)
from classical_conditioning.artifacts import (
    VerifiedArtifactSet,
    artifact_staging,
    load_and_verify_source_manifest,
    publish_transaction,
    sha256_file,
    verify_completed_parquet_set,
    write_json_atomic,
)
from classical_conditioning.config import get_experiment_spec
from classical_conditioning.config.experiments import resolve_condition
from classical_conditioning.config.trial_map import trial_map_sha256, require_current_trial_map
from classical_conditioning.exceptions import (
    ArtifactIntegrityError,
    ConfigurationError,
    SchemaValidationError,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import CANDIDATE_COLUMNS

DEFAULT_TRIAL_RECIPE_ID = "candidate-trial-outcomes"
RECIPE_ID = DEFAULT_TRIAL_RECIPE_ID  # retained for development-route callers


TRIAL_COUNT_POLICY = "undefined-without-detector-exposure-v1"


def require_trial_generation(
    project_dir: Path, summary: dict, metric_recipe: str, recording_id: str,
) -> None:
    """Check the producer's authenticated detector, vigor and count semantics."""
    if metric_recipe != CAPTURE_METRIC_RECIPE:
        return
    inputs = summary.get("inputs") or {}
    generation = inputs.get("tracking_support_version")
    if generation != SHARED_DETECTOR_ID:
        raise ArtifactIntegrityError(
            f"Stale detector/vigor generation for {recording_id}: "
            f"{generation!r}, expected {SHARED_DETECTOR_ID!r}."
        )
    if inputs.get("trial_count_policy") != TRIAL_COUNT_POLICY:
        raise ArtifactIntegrityError(f"Stale trial bout-count policy for {recording_id}.")
    _, _, _, _, current_inputs, _ = _verify_inputs(project_dir, recording_id, metric_recipe=metric_recipe)
    if inputs != current_inputs:
        raise ArtifactIntegrityError(f"Stale trial upstream lineage for {recording_id}.")


@dataclass(frozen=True)
class TrialOutcomeConfig:
    # The baseline is shared; the response window is resolved from the selected
    # experiment before a recording artifact is built.
    baseline_window_s: tuple[float, float] = (-15.0, 0.0)
    response_window_s: tuple[float, float] = (0.0, 9.0)
    interval_closure: str = "left"

    def __post_init__(self) -> None:
        # Validate window ordering and closure before masks are constructed.
        if self.baseline_window_s[0] >= self.baseline_window_s[1]:
            raise ConfigurationError("Baseline trial window must be increasing.")
        if self.response_window_s[0] >= self.response_window_s[1]:
            raise ConfigurationError("Response trial window must be increasing.")
        if self.baseline_window_s[1] > self.response_window_s[0]:
            raise ConfigurationError("Trial outcome windows cannot overlap.")
        if self.interval_closure != "left":
            raise ConfigurationError(
                f"{RECIPE_ID} uses left-closed, right-open windows."
            )


def trial_outcome_config_for_experiment(experiment_name: str) -> TrialOutcomeConfig:
    """Use the assay's declared conditioned-response window for trial outcomes."""
    window = get_experiment_spec(experiment_name).conditioned_response_window
    return TrialOutcomeConfig(response_window_s=(window.start_s, window.end_s))


def trial_outcome_settings_for_experiment(experiment_name: str) -> dict[str, Any]:
    """Match the JSON shape stored in a completed trial-outcome summary."""
    return json.loads(json.dumps(asdict(trial_outcome_config_for_experiment(experiment_name))))


# Describe the published trial table, coverage table, and completion evidence.
@dataclass(frozen=True)
class TrialOutcomeResult:
    recording_id: str
    outcomes_path: Path
    coverage_path: Path
    summary_path: Path
    completion_marker_path: Path
    row_count: int


def parse_recording_identity(
    recording_name: str,
    *,
    experiment_name: str,
) -> dict[str, str]:
    """Parse the acquisition identity under the validated legacy naming contract."""
    parts = recording_name.split("_")
    if len(parts) < 6:
        raise SchemaValidationError(
            f"Cannot parse recording identity: {recording_name!r}"
        )
    condition_source = parts[2].lower()
    experiment = get_experiment_spec(experiment_name)
    try:
        condition_id = resolve_condition(experiment_name, condition_source)
    except ConfigurationError as exc:
        raise SchemaValidationError(
            f"Recording condition is not configured for {experiment_name}: "
            f"{condition_source!r}"
        ) from exc
    return {
        "experiment_id": experiment.experiment_id,
        "recording_id": f"{parts[0]}_{parts[1]}",
        "fish_id": f"{parts[0]}_{parts[1]}",
        "condition_id": condition_id,
        "day": parts[0],
        "fish_number": parts[1],
    }


def _window_mask(
    absolute_time: np.ndarray,
    event_start_ms: int,
    window_s: tuple[float, float],
) -> np.ndarray:
    # Translate an event-relative interval into a boolean sample mask, honoring
    # the configured endpoint convention.
    relative_ms = absolute_time - event_start_ms
    return (
        (relative_ms >= int(round(window_s[0] * 1_000)))
        & (relative_ms < int(round(window_s[1] * 1_000)))
    )


def _finite_mean(values: np.ndarray, mask: np.ndarray) -> float:
    # Average only selected finite values; an empty usable window remains NaN.
    selected = values[mask & np.isfinite(values)]
    return float(np.mean(selected)) if selected.size else np.nan


# Return the fraction of eligible weight satisfying the numerator mask.
def _weighted_fraction(
    numerator: np.ndarray,
    denominator: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> float:
    eligible = mask & denominator & np.isfinite(weights) & (weights > 0)
    denominator_weight = float(np.sum(weights[eligible]))
    if denominator_weight <= 0:
        return np.nan
    numerator_weight = float(np.sum(weights[eligible & numerator]))
    return numerator_weight / denominator_weight


def aggregate_trial_outcomes(
    frames: pd.DataFrame,
    movement: pd.DataFrame,
    protocol: pd.DataFrame,
    *,
    identity: dict[str, str],
    experiment_name: str,
    config: TrialOutcomeConfig | None = None,
    detector_id: str = SHARED_DETECTOR_ID,
    apply_cs_us_policy: bool | None = None,
    protocol_sha256: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate half-open capture-time windows without population aggregation."""
    config = config or trial_outcome_config_for_experiment(experiment_name)
    if apply_cs_us_policy is None:
        apply_cs_us_policy = CAPTURE_TIME in frames and DETECTOR_VALID_COLUMN in frames
    required_frames = {
        "FrameID",
        "FrameStep",
        "DeltaTimeMs",
        *CANDIDATE_COLUMNS,
    }
    missing_frames = required_frames.difference(frames.columns)
    if missing_frames:
        raise SchemaValidationError(
            f"Candidate frames are missing columns: {sorted(missing_frames)}"
        )
    required_movement = {"FrameID", *DETECTOR_COLUMNS}
    missing_movement = required_movement.difference(movement.columns)
    if missing_movement:
        raise SchemaValidationError(
            f"Movement state is missing columns: {sorted(missing_movement)}"
        )
    try:
        verify_frame_identity(frames, movement)
    except ArtifactIntegrityError as error:
        raise SchemaValidationError("Candidate frame and movement-state identities do not align.") from error
    required_protocol = {"Type", "Beg", "End"}
    missing_protocol = required_protocol.difference(protocol.columns)
    if missing_protocol:
        raise SchemaValidationError(
            f"Protocol is missing columns: {sorted(missing_protocol)}"
        )

    experiment = get_experiment_spec(experiment_name)
    trial_specs = {
        (trial.alignment.value, trial.trial_number): trial
        for trial in experiment.analysis_trials
    }
    time_ms, epoch_ms = frame_clock(frames)
    frame_ids = frames["FrameID"].to_numpy(dtype=np.int64)
    delta_time = frames["DeltaTimeMs"].to_numpy(dtype=float)
    adjacent = frames["FrameStep"].to_numpy(dtype=np.int64) == 1
    event_types = {"Cycle": "CS", "Reinforcer": "US"}
    counters = {"CS": 0, "US": 0}
    rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []

    relevant = protocol.loc[
        protocol["Type"].astype(str).isin(event_types)
    ].sort_values("SourceOrder" if "SourceOrder" in protocol else "Beg", kind="stable")
    valid = movement["valid"].to_numpy(dtype=bool)
    moving = movement["moving"].to_numpy(dtype=bool)
    bout_ids = movement["bout_id"].to_numpy(dtype=np.int64)
    bout_start = (bout_ids > 0) & np.r_[True, bout_ids[1:] != bout_ids[:-1]]
    eligible = valid & adjacent & np.isfinite(delta_time) & (delta_time > 0)
    duration_rows = eligible
    duration_by_bout = np.bincount(bout_ids[duration_rows], weights=delta_time[duration_rows],
                                   minlength=int(bout_ids.max(initial=0)) + 1)
    measured = {column: frames[column].to_numpy(dtype=float) for column in METRIC_IDS}
    if apply_cs_us_policy:
        condition = next(c for c in experiment.conditions if c.condition_id == identity["condition_id"])
        conditioned = condition.role is ConditionRole.CONDITIONED
        pulses = list(relevant.loc[relevant.Type.eq("Reinforcer")].itertuples(index=False))
        shock_intervals = pulse_bounds(pulses)
        scheduled = resolve_pairs(identity["recording_id"], conditioned, protocol_sha256,
                                  relevant.Type.eq("Cycle").sum(), len(pulses))
        nominal_ms = int(round(config.response_window_s[1] * 1000))
        vigor_eligible = eligible & moving

    def event_slice(stamp: int, window: tuple[float, float]) -> slice:
        offsets = [stamp - epoch_ms + int(round(limit * 1000)) for limit in window]
        lo, hi = np.searchsorted(time_ms, offsets, side="left")
        return slice(lo, hi)

    for event in relevant.itertuples(index=False):
        alignment = event_types[str(event.Type)]
        counters[alignment] += 1
        trial_number = counters[alignment]
        event_start = int(event.Beg)
        missing_alignment = None
        if CAPTURE_TIME in frames:
            status = getattr(event, "GridOnsetStatus", None)
            if status is None:
                status, _ = event_edge_status(frame_ids, time_ms, event_start - epoch_ms)
            if status != "supported":
                missing_alignment = f"stimulus_onset_{status}"
            elif int(event.End) <= event_start:
                missing_alignment = "invalid_logged_event_interval"
        if missing_alignment is None:
            baseline = event_slice(event_start, config.baseline_window_s)
            response = event_slice(event_start, config.response_window_s)
        else:
            baseline = response = slice(0, 0)
        timing = {}
        if apply_cs_us_policy and alignment == "CS":
            paired_us = scheduled.get(trial_number) if scheduled else None
            start_us = None
            original_missing = missing_alignment
            if scheduled is None:
                missing_alignment = missing_alignment or "unresolved_nonstandard_pair_map"
            elif paired_us is not None:
                pulse = pulses[paired_us - 1]
                start_us = int(pulse.Beg)
                if getattr(pulse, "GridStartStatus", getattr(pulse, "GridOnsetStatus", "supported")) != "supported":
                    missing_alignment = missing_alignment or "unresolved_paired_us_onset"
            try:
                endpoint = resolve_endpoint(event_start, int(event.End), nominal_ms, start_us)
            except ValueError as exc:
                missing_alignment = missing_alignment or str(exc)
            timing = {"cs_us_window_policy": POLICY,
                      "paired_us_ordinal": paired_us, "cs_us_missing_reason": missing_alignment}
            priming_qc = scheduled is None and ("CS", trial_number) not in trial_specs
            for margin, suffix in ((100, ""), (0, "_zero_margin")):
                if missing_alignment:
                    base_part = response_part = slice(0, 0)
                    overlaps = None
                    metrics = summarize_vigor([], [])
                else:
                    bounds, (base_part, response_part), hits, metrics = evaluate_margin(
                        frame_ids, measured[SELECTED_SPEED_COLUMN], epoch_ms, event_start, endpoint,
                        margin, shock_intervals, paired_us, eligible=vigor_eligible)
                    overlaps = [len(ids) for ids in hits]
                    timing["baseline_unrelated_us_ids" + suffix] = hits[0]
                    timing["response_unrelated_us_ids" + suffix] = hits[1]
                    for name, interval in zip(("baseline", "response"), bounds):
                        timing[name + "_bounds_ms" + suffix] = list(interval)
                # Priming-only QC can still measure exposure in a partial log.
                # Keep the CS/US estimands unresolved without an identified map.
                if margin and not priming_qc:
                    baseline, response = base_part, response_part
                timing["baseline_us_overlap" + suffix] = overlaps[0] if overlaps is not None else None
                timing["response_us_overlap" + suffix] = overlaps[1] if overlaps is not None else None
                timing.update({name + suffix: value for name, value in metrics.items()})
            timing["common_defined_ratio"] = bool(np.isfinite(timing["arithmetic_ratio"]) and
                                                  np.isfinite(timing["arithmetic_ratio_zero_margin"]))
            if priming_qc:
                missing_alignment = original_missing
        trial_spec = trial_specs.get((alignment, trial_number))
        event_id = f"{alignment}-{trial_number:03d}-{event_start}"
        trial_id = f"{identity['recording_id']}:{alignment}:{trial_number:03d}"

        response_valid = eligible[response]
        response_moving = response_valid & moving[response]
        baseline_valid = eligible[baseline]
        baseline_moving = baseline_valid & moving[baseline]
        response_dt = delta_time[response]
        response_duration_ms = float(np.sum(response_dt[response_valid & np.isfinite(response_dt)]))
        bout_count = (
            int(np.count_nonzero(bout_start[response] & response_valid))
            if response_duration_ms > 0 else np.nan
        )
        response_bout_ids = bout_ids[response]
        baseline_duration_ms = np.sum(delta_time[baseline][baseline_valid])
        bout_durations = duration_by_bout[np.unique(response_bout_ids[response_moving & (response_bout_ids > 0)])]
        for source_column, metric_id in METRIC_IDS.items():
            baseline_values = measured[source_column][baseline]
            response_values = measured[source_column][response]
            conditional_values = response_moving & np.isfinite(response_values)
            if response.stop == response.start:
                missing_reason = missing_alignment or "no_acquisition_samples"
            elif not response_valid.any():
                missing_reason = "no_detector_valid_samples"
            elif not response_moving.any():
                missing_reason = "no_detected_movement"
            elif not conditional_values.any():
                missing_reason = "no_finite_moving_metric"
            else:
                missing_reason = None
            rows.append(
                {
                    **identity,
                    **(timing if source_column == SELECTED_SPEED_COLUMN else {}),
                    "trial_id": trial_id,
                    "alignment": alignment,
                    "event_id": event_id,
                    "event_start_absolute_time_ms": event_start,
                    "trial_number": trial_number,
                    "phase": (
                        trial_spec.phase.value if trial_spec is not None else None
                    ),
                    "block_10_id": (
                        trial_spec.block_10_id if trial_spec is not None else None
                    ),
                    "block_10_name": (
                        trial_spec.block_10_name if trial_spec is not None else None
                    ),
                    "is_catch": (
                        trial_spec.catch if trial_spec is not None else None
                    ),
                    "metric_id": metric_id,
                    "detector_id": detector_id,
                    "vigor_sample_policy": VIGOR_SAMPLE_POLICY,
                    "baseline_total_activity": _finite_mean(
                        baseline_values,
                        baseline_moving,
                    ),
                    "baseline_conditional_intensity": _finite_mean(
                        baseline_values,
                        baseline_moving,
                    ),
                    "response_total_activity": _finite_mean(
                        response_values,
                        response_moving,
                    ),
                    "movement_probability": (
                        float(np.mean(moving[response][response_valid]))
                        if np.any(response_valid)
                        else np.nan
                    ),
                    "baseline_movement_probability": (float(moving[baseline][baseline_valid].mean())
                                                      if baseline_valid.any() else np.nan),
                    "baseline_fraction_time_moving": _weighted_fraction(
                        moving[baseline], valid[baseline], delta_time[baseline], adjacent[baseline]),
                    "baseline_bout_rate_per_minute": (
                        float(np.count_nonzero(bout_start[baseline] & baseline_valid) * 60000 / baseline_duration_ms)
                        if baseline_duration_ms > 0 else np.nan),
                    "fraction_time_moving": _weighted_fraction(
                        moving[response],
                        valid[response],
                        response_dt,
                        adjacent[response],
                    ),
                    "conditional_intensity": (
                        float(np.mean(response_values[conditional_values]))
                        if np.any(conditional_values)
                        else np.nan
                    ),
                    "bout_count": bout_count,
                    "bout_rate_per_minute": (
                        bout_count * 60_000 / response_duration_ms
                        if response_duration_ms > 0
                        else np.nan
                    ),
                    "mean_bout_duration_ms": (
                        float(np.mean(bout_durations))
                        if bout_durations.size
                        else np.nan
                    ),
                    "baseline_valid_sample_count": int(
                        np.count_nonzero(baseline_valid)
                    ),
                    "response_valid_sample_count": int(
                        np.count_nonzero(response_valid)
                    ),
                    "response_moving_sample_count": int(
                        np.count_nonzero(response_moving)
                    ),
                }
            )
            coverage_rows.append(
                {
                    **identity,
                    "trial_id": trial_id,
                    "alignment": alignment,
                    "trial_number": trial_number,
                    "metric_id": metric_id,
                    "baseline_sample_count": int(
                        baseline.stop - baseline.start
                    ),
                    "baseline_valid_sample_count": int(
                        np.count_nonzero(baseline_valid)
                    ),
                    "baseline_valid_fraction": (
                        float(np.mean(valid[baseline]))
                        if baseline.stop > baseline.start
                        else 0.0
                    ),
                    "response_sample_count": int(
                        response.stop - response.start
                    ),
                    "response_valid_sample_count": int(
                        np.count_nonzero(response_valid)
                    ),
                    "response_valid_fraction": (
                        float(np.mean(valid[response]))
                        if response.stop > response.start
                        else 0.0
                    ),
                    "response_valid_duration_ms": response_duration_ms,
                    "missing_reason": missing_reason,
                }
            )
    outcomes = pd.DataFrame(rows)
    coverage = pd.DataFrame(coverage_rows)
    key = ["recording_id", "trial_id", "alignment", "metric_id"]
    if outcomes.duplicated(key).any() or coverage.duplicated(key).any():
        raise SchemaValidationError("Trial outcome identities are not unique.")
    return outcomes, coverage


def _verify_inputs(
    project_dir: Path,
    recording_id: str,
    *,
    metric_recipe: str = CAPTURE_METRIC_RECIPE,
    allow_partial_observation: bool = False,
) -> tuple[str, Path, Path, Path, dict[str, str], CandidateMetricSource]:
    # Authenticate the metric and movement artifacts before deriving trial-level
    # outcomes from them.
    source = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    source_dir = project_dir / "Processed data" / recording_id
    frame_path = source_dir / source.metrics_name
    movement_path = source_dir / source.movement_artifact_name
    protocol_path = source_dir / "stimulus_events.parquet"
    candidate_marker_path = (
        project_dir / "Metadata" / f"{recording_id}_{source.metric_marker_suffix}"
    )
    movement_marker_path = (
        project_dir
        / "Metadata"
        / f"{recording_id}_{source.movement_marker_suffix}"
    )
    candidate_summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / source.metric_summary_name
    )
    movement_summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / source.movement_summary_name
    )
    recording_name, source_artifacts, _ = load_and_verify_source_manifest(
        project_dir,
        recording_id,
    )
    candidate_marker = json.loads(
        candidate_marker_path.read_text(encoding="utf-8")
    )
    movement_marker = json.loads(
        movement_marker_path.read_text(encoding="utf-8")
    )
    candidate_summary = json.loads(
        candidate_summary_path.read_text(encoding="utf-8")
    )
    movement_summary = json.loads(
        movement_summary_path.read_text(encoding="utf-8")
    )
    frame_hash = sha256_file(frame_path)
    movement_hash = sha256_file(movement_path)
    if (
        candidate_marker.get("recipe") != source.metric_recipe
        or movement_marker.get("recipe") != source.movement_recipe
        or candidate_marker.get("metrics_sha256") != frame_hash
        or candidate_marker.get("summary_sha256")
        != sha256_file(candidate_summary_path)
        or candidate_summary.get("artifact", {}).get("sha256") != frame_hash
        or movement_marker.get("movement_sha256") != movement_hash
        or movement_marker.get("summary_sha256")
        != sha256_file(movement_summary_path)
        or movement_summary.get("artifact", {}).get("sha256") != movement_hash
        or movement_summary.get("inputs", {})
        .get("candidate_metrics", {})
        .get("sha256")
        != frame_hash
        or sha256_file(protocol_path) != source_artifacts["protocol"]["sha256"]
    ):
        raise ArtifactIntegrityError(
            f"Candidate trial inputs have invalid lineage for {recording_id}."
        )
    capture_clock = {}
    if source.metric_recipe == CAPTURE_METRIC_RECIPE:
        from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import verify_capture_metric_clock

        clock = verify_capture_metric_clock(project_dir, recording_id, candidate_summary, require_alignment=True, movement_summary=movement_summary, allow_partial_observation=allow_partial_observation)
        if movement_summary.get("capture_clock") != clock:
            raise ArtifactIntegrityError("Movement and metric artifacts use different capture clocks.")
        capture_clock = {"capture_alignment": clock["alignment"]["sha256"],
                         "tracking_support_version": SHARED_DETECTOR_ID,
                         "trial_count_policy": TRIAL_COUNT_POLICY, "cs_us_window_policy": POLICY}
        selected = reviewed_pair_map(recording_id)
        if selected is not None:
            manifest = project_dir / "Metadata" / f"{recording_id}_source_manifest.json"
            raw_hash = json.loads(manifest.read_bytes())["sources"]["protocol"]["sha256"]
            if raw_hash != selected["protocol_sha256"]:
                raise ArtifactIntegrityError("Reviewed pairing map requires the selected raw stimulus log.")
            capture_clock["reviewed_raw_protocol_sha256"] = raw_hash
            capture_clock["reviewed_cs_us_map_sha256"] = sha256(
                json.dumps(selected, sort_keys=True).encode()).hexdigest()
    return (
        recording_name,
        frame_path,
        movement_path,
        protocol_path,
        {
            "candidate_frames": frame_hash,
            "movement_state": movement_hash,
            "protocol": source_artifacts["protocol"]["sha256"],
            "metric_recipe": source.metric_recipe,
            "movement_recipe": source.movement_recipe,
            "trial_recipe": source.trial_recipe,
            **capture_clock,
        },
        source,
    )


def verify_candidate_trial_outcomes(
    project_dir: Path,
    recording_id: str,
    *,
    metric_recipe: str = CAPTURE_METRIC_RECIPE,
    allow_partial_observation: bool = False,
) -> VerifiedArtifactSet:
    """Authenticate trial outputs and bind them to current upstream artifacts."""
    project_dir = project_dir.resolve()
    source = resolve_candidate_metric_source(metric_recipe=metric_recipe)
    source_dir = project_dir / "Processed data" / recording_id
    verified = verify_completed_parquet_set(
        {
            "outcomes": source_dir / source.trial_outcomes_name,
            "coverage": source_dir / source.trial_coverage_name,
        },
        project_dir
        / "Quality checks"
        / recording_id
        / source.trial_summary_name,
        project_dir / "Metadata" / f"{recording_id}_{source.trial_marker_suffix}",
        recipe=source.trial_recipe,
        recording_id=recording_id,
    )
    experiment_name = verified.summary.get("experiment")
    try:
        expected_settings = (
            trial_outcome_settings_for_experiment(experiment_name)
            if isinstance(experiment_name, str)
            else None
        )
    except ConfigurationError as error:
        raise ArtifactIntegrityError(
            f"{source.trial_recipe} records an unknown experiment for {recording_id}."
        ) from error
    if (
        expected_settings is None
        or verified.summary.get("config") != expected_settings
    ):
        raise ArtifactIntegrityError(
            f"{source.trial_recipe} response window does not match the "
            f"configured experiment for {recording_id}."
        )
    _, _, _, _, current_inputs, _ = _verify_inputs(
        project_dir,
        recording_id,
        metric_recipe=metric_recipe,
        allow_partial_observation=allow_partial_observation,
    )
    if verified.summary.get("inputs") != current_inputs:
        raise ArtifactIntegrityError(
            f"{source.trial_recipe} uses stale upstream artifacts for {recording_id}."
        )
    require_current_trial_map(verified.summary, experiment_name)
    return verified


def build_candidate_trial_outcomes(
    project_dir: Path,
    recording_id: str,
    *,
    experiment_name: str = "allDelay",
    config: TrialOutcomeConfig | None = None,
    metric_recipe: str = CAPTURE_METRIC_RECIPE,
    overwrite: bool = False,
    allow_partial_observation: bool = False,
) -> TrialOutcomeResult:
    """Publish exact candidate trial outcomes and coverage."""
    expected_config = trial_outcome_config_for_experiment(experiment_name)
    if config is not None and config != expected_config:
        raise ConfigurationError(
            "Candidate trial outcomes must use the selected experiment's "
            "conditioned-response window."
        )
    config = expected_config
    project_dir = project_dir.resolve()
    (
        recording_name,
        frame_path,
        movement_path,
        protocol_path,
        input_hashes,
        source,
    ) = _verify_inputs(
        project_dir,
        recording_id,
        metric_recipe=metric_recipe,
        allow_partial_observation=allow_partial_observation,
    )
    identity = parse_recording_identity(
        recording_name,
        experiment_name=experiment_name,
    )
    if identity["recording_id"] != recording_id:
        raise ArtifactIntegrityError(
            "Parsed recording identity differs from the authenticated source."
        )
    frames = pq.read_table(frame_path).to_pandas()
    movement = pq.read_table(movement_path).to_pandas()
    protocol = pq.read_table(protocol_path).to_pandas()
    if "capture_alignment" in input_hashes:
        from classical_conditioning.preprocessing.corrected_frame_preprocessing import ALIGNMENT_NAME

        protocol = attach_grid_onset_status(protocol, protocol_path.with_name(ALIGNMENT_NAME),
                                            input_hashes["capture_alignment"])
    # Derive trial metrics and their coverage from the same verified inputs.
    outcomes, coverage = aggregate_trial_outcomes(
        frames,
        movement,
        protocol,
        identity=identity,
        experiment_name=experiment_name,
        config=config,
        detector_id=SHARED_DETECTOR_ID if source.metric_recipe == CAPTURE_METRIC_RECIPE else LEGACY_DETECTOR_ID,
        apply_cs_us_policy=source.metric_recipe == CAPTURE_METRIC_RECIPE,
        protocol_sha256=input_hashes.get("reviewed_raw_protocol_sha256"),
    )

    output_dir = project_dir / "Processed data" / recording_id
    ratio_report = {}
    if "arithmetic_ratio" in outcomes:
        cs = outcomes.loc[outcomes.cs_us_window_policy.eq(POLICY)]
        ratio_report = {"cs_us_window_policy": POLICY,
                        "arithmetic_ratio_comparison": ratio_comparison(cs)}
    outcomes_path = output_dir / source.trial_outcomes_name
    coverage_path = output_dir / source.trial_coverage_name
    summary_path = (
        project_dir
        / "Quality checks"
        / recording_id
        / source.trial_summary_name
    )
    marker_path = (
        project_dir / "Metadata" / f"{recording_id}_{source.trial_marker_suffix}"
    )
    outputs = (outcomes_path, coverage_path, summary_path, marker_path)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{source.trial_recipe} outputs already exist: {existing}"
        )

    with artifact_staging(
        project_dir,
        prefix=f".{recording_id}-{source.trial_recipe}-",
    ) as staging_root:
        staged_outcomes = staging_root / outcomes_path.name
        staged_coverage = staging_root / coverage_path.name
        staged_summary = staging_root / summary_path.name
        staged_marker = staging_root / marker_path.name
        pq.write_table(
            pa.Table.from_pandas(outcomes, preserve_index=False, safe=True),
            staged_outcomes,
            compression="zstd",
            write_statistics=True,
        )
        pq.write_table(
            pa.Table.from_pandas(coverage, preserve_index=False, safe=True),
            staged_coverage,
            compression="zstd",
            write_statistics=True,
        )
        artifact_hashes = {
            "outcomes": sha256_file(staged_outcomes),
            "coverage": sha256_file(staged_coverage),
        }
        write_json_atomic(
            staged_summary,
            {
                "recipe": source.trial_recipe,
                "scientific_status": "candidate_development",
                "paper_approved": False,
                "recording_id": recording_id,
                "recording_name": recording_name,
                "experiment": experiment_name,
                "trial_map_sha256": trial_map_sha256(experiment_name),
                "identity": identity,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "config": asdict(config),
                **ratio_report,
                "metric_ids": list(METRIC_IDS.values()),
                "row_count": len(outcomes),
                "trial_counts": {
                    alignment: int(
                        outcomes.loc[
                            outcomes["alignment"] == alignment,
                            "trial_id",
                        ].nunique()
                    )
                    for alignment in ("CS", "US")
                },
                "inputs": input_hashes,
                "artifacts": {
                    "outcomes": {
                        "path": str(outcomes_path),
                        "sha256": artifact_hashes["outcomes"],
                        "compression": "zstd",
                        "compression_lossless": True,
                    },
                    "coverage": {
                        "path": str(coverage_path),
                        "sha256": artifact_hashes["coverage"],
                        "compression": "zstd",
                        "compression_lossless": True,
                    },
                },
                "limits": [
                    "Angular-speed CS ratios use the selected within-bout SG metric on the supported grid.",
                    "Trial estimates do not establish whole-fish eligibility or population inference.",
                ],
            },
        )
        write_json_atomic(
            staged_marker,
            {
                "status": "complete",
                "recipe": source.trial_recipe,
                "recording_id": recording_id,
                "artifact_sha256": artifact_hashes,
                "summary_sha256": sha256_file(staged_summary),
            },
        )
        if (
            sha256_file(frame_path) != input_hashes["candidate_frames"]
            or sha256_file(movement_path) != input_hashes["movement_state"]
            or sha256_file(protocol_path) != input_hashes["protocol"]
        ):
            raise ArtifactIntegrityError(
                "Candidate trial inputs changed during outcome generation."
            )
        publish_transaction(
            (
                (staged_outcomes, outcomes_path),
                (staged_coverage, coverage_path),
                (staged_summary, summary_path),
                (staged_marker, marker_path),
            ),
            staging_root,
            overwrite=overwrite,
        )
    return TrialOutcomeResult(
        recording_id=recording_id,
        outcomes_path=outcomes_path,
        coverage_path=coverage_path,
        summary_path=summary_path,
        completion_marker_path=marker_path,
        row_count=len(outcomes),
    )
