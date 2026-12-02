"""Legacy-style allDelay cohort plots for the active candidate vigor metrics."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.analysis.inference.model_input import (
    load_authenticated_trial_outcomes,
)
from classical_conditioning.analysis.movement_state import METRIC_IDS
from classical_conditioning.artifacts import (
    artifact_staging,
    publish_transaction,
    sha256_file,
    write_json_atomic,
)
from classical_conditioning.exceptions import ConfigurationError, SchemaValidationError
from classical_conditioning.figures.metric_comparison import (
    CONDITION_DISPLAY,
    SHORT_METRIC_LABELS,
)

RECIPE_ID = "metric-allDelay-cohort-plots"
METRIC_RECIPE = "tail-candidate-corrected-v1"
EXPECTED_METRICS = tuple(METRIC_IDS.values())
BLOCK_ORDER = (
    "Pre-train", "Train 1", "Train 2", "Train 3", "Train 4",
    "Train 5", "Test 1", "Test 2", "Test 3",
)
SCORE_SPECS = {
    "total_activity_log_suppression": (
        "baseline_total_activity", "response_total_activity",
        "baseline_valid_sample_count", "response_valid_sample_count",
        "All valid frames, including rest.",
    ),
    "bout_conditional_log_suppression": (
        "baseline_conditional_intensity", "conditional_intensity",
        "baseline_moving_sample_count", "response_moving_sample_count",
        "Only frames classified as moving by the shared historical detector.",
    ),
}


@dataclass(frozen=True)
class MetricCohortPlotConfig:
    experiment_name: str = "allDelay"
    alignment: str = "CS"
    block_order: tuple[str, ...] = BLOCK_ORDER
    n_bootstrap: int = 4_999
    seed: int = 10

    def __post_init__(self) -> None:
        if self.experiment_name != "allDelay" or self.alignment != "CS":
            raise ConfigurationError("This plot recipe is frozen to allDelay CS trials.")
        if self.n_bootstrap < 99:
            raise ConfigurationError("Use at least 99 fish-level bootstrap replicates.")


@dataclass(frozen=True)
class MetricCohortPlotResult:
    analysis_id: str
    recording_ids: tuple[str, ...]
    trial_scores_path: Path
    fish_block_path: Path
    summary_path: Path
    completion_marker_path: Path
    figure_paths: tuple[Path, ...]


def _validate_analysis_id(analysis_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", analysis_id):
        raise ConfigurationError(
            "Analysis ID must use letters, numbers, dot, underscore, or hyphen."
        )


def discover_completed_metric_recordings(project_dir: Path) -> tuple[str, ...]:
    """Discover completed artifacts from the canonical corrected route."""
    metadata = project_dir / "Metadata"
    suffix = "_candidate-trial-outcomes-corrected-v1_complete.json"
    recording_ids: list[str] = []
    for path in sorted(metadata.glob(f"*{suffix}")):
        recording_id = path.name[: -len(suffix)]
        try:
            marker = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ConfigurationError(f"Invalid corrected trial marker: {path}") from error
        if (
            marker.get("status") == "complete"
            and marker.get("recipe") == "candidate-trial-outcomes-corrected-v1"
            and marker.get("recording_id") == recording_id
        ):
            recording_ids.append(recording_id)
    if not recording_ids:
        raise FileNotFoundError("No completed corrected trial outcomes were found.")
    return tuple(recording_ids)


def build_trial_log_suppression_scores(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Calculate no-offset baseline-minus-response log suppression per trial."""
    required = {
        "recording_id", "fish_id", "condition_id", "experiment_id", "alignment",
        "trial_id", "trial_number", "block_10_name", "metric_id",
        *(column for spec in SCORE_SPECS.values() for column in spec[:4]),
    }
    missing = required.difference(outcomes.columns)
    if missing:
        raise SchemaValidationError(f"Trial outcomes missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for row in outcomes.itertuples(index=False):
        identity = {
            "recording_id": str(row.recording_id), "fish_id": str(row.fish_id),
            "condition_id": str(row.condition_id), "experiment_id": str(row.experiment_id),
            "alignment": str(row.alignment), "trial_id": str(row.trial_id),
            "trial_number": int(row.trial_number),
            "block_10_name": None if pd.isna(row.block_10_name) else str(row.block_10_name),
            "metric_id": str(row.metric_id),
        }
        for score_type, spec in SCORE_SPECS.items():
            baseline_column, response_column, baseline_count_column, response_count_column, semantics = spec
            baseline = float(getattr(row, baseline_column))
            response = float(getattr(row, response_column))
            baseline_count = int(getattr(row, baseline_count_column))
            response_count = int(getattr(row, response_count_column))
            reason: str | None = None
            if baseline_count < 1:
                reason = "no_baseline_samples"
            elif response_count < 1:
                reason = "no_response_samples"
            elif not np.isfinite(baseline) or not np.isfinite(response):
                reason = "nonfinite_window_value"
            elif baseline <= 0:
                reason = "nonpositive_baseline"
            elif response <= 0:
                reason = "nonpositive_response"
            rows.append({
                **identity, "score_type": score_type, "semantics": semantics,
                "baseline_value": baseline, "response_value": response,
                "log_suppression": (
                    float(np.log(baseline) - np.log(response)) if reason is None else np.nan
                ),
                "included": reason is None, "exclusion_reason": reason,
            })
    return pd.DataFrame(rows)


def summarize_fish_blocks(
    scores: pd.DataFrame,
    config: MetricCohortPlotConfig = MetricCohortPlotConfig(),
) -> pd.DataFrame:
    """Reproduce the legacy unit of display: one median per fish and block."""
    frame = scores.loc[
        scores["included"]
        & scores["alignment"].eq(config.alignment)
        & scores["block_10_name"].isin(config.block_order)
    ].copy()
    keys = [
        "recording_id", "fish_id", "condition_id", "metric_id",
        "score_type", "block_10_name",
    ]
    result = (
        frame.groupby(keys, observed=True, sort=True)["log_suppression"]
        .agg(fish_block_median="median", included_trial_count="size")
        .reset_index()
    )
    if result.empty:
        raise ConfigurationError("No included CS trial scores remained for plotting.")
    result["block_10_name"] = pd.Categorical(
        result["block_10_name"], categories=config.block_order, ordered=True
    )
    return result.sort_values(
        ["metric_id", "score_type", "block_10_name", "recording_id"]
    )


def _bootstrap_median_interval(
    values: np.ndarray, *, n_bootstrap: int, seed_key: str, seed: int,
) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    derived_seed = int(
        hashlib.sha256(f"{seed}:{seed_key}".encode("utf-8")).hexdigest()[:8], 16
    )
    rng = np.random.default_rng(derived_seed)
    draws = np.median(
        rng.choice(values, size=(n_bootstrap, len(values)), replace=True), axis=1
    )
    return (
        float(np.median(values)), float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )


def _metric_axes(title: str):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        len(EXPECTED_METRICS), 1, figsize=(10.5, 2.9 * len(EXPECTED_METRICS)),
        sharex=True, constrained_layout=True,
    )
    figure.suptitle(title)
    return figure, np.atleast_1d(axes)


def _decorate(axis, metric_id: str) -> None:
    axis.axhline(0, color="black", linewidth=0.8, alpha=0.7)
    axis.set_ylabel(SHORT_METRIC_LABELS.get(metric_id, metric_id))


def _save_block_lines(
    fish_blocks: pd.DataFrame, score_type: str, config: MetricCohortPlotConfig, path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = _metric_axes(f"Block summary — {score_type.replace('_', ' ')}")
    colors = {"control": "#00AEEF", "delay": "#EC008C"}
    x = np.arange(len(config.block_order))
    subset_score = fish_blocks.loc[fish_blocks["score_type"].eq(score_type)]
    for axis, metric_id in zip(axes, EXPECTED_METRICS, strict=True):
        metric = subset_score.loc[subset_score["metric_id"].eq(metric_id)]
        for condition in ("control", "delay"):
            centers, lowers, uppers = [], [], []
            for block in config.block_order:
                values = metric.loc[
                    metric["condition_id"].eq(condition)
                    & metric["block_10_name"].eq(block), "fish_block_median",
                ].to_numpy(dtype=float)
                center, lower, upper = _bootstrap_median_interval(
                    values, n_bootstrap=config.n_bootstrap,
                    seed_key=f"block:{score_type}:{metric_id}:{condition}:{block}",
                    seed=config.seed,
                )
                centers.append(center); lowers.append(lower); uppers.append(upper)
            axis.plot(
                x, centers, marker="o", markersize=3, color=colors[condition],
                label=CONDITION_DISPLAY.get(condition, condition),
            )
            axis.fill_between(x, lowers, uppers, color=colors[condition], alpha=0.18)
        _decorate(axis, metric_id)
    axes[0].legend(frameon=False)
    axes[-1].set_xticks(x, config.block_order, rotation=35, ha="right")
    axes[-1].set_xlabel("10-trial block")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _save_block_boxplots(
    fish_blocks: pd.DataFrame, score_type: str, config: MetricCohortPlotConfig, path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = _metric_axes(f"Per-fish block medians — {score_type.replace('_', ' ')}")
    colors = {"control": "#00AEEF", "delay": "#EC008C"}
    x = np.arange(len(config.block_order), dtype=float)
    subset_score = fish_blocks.loc[fish_blocks["score_type"].eq(score_type)]
    for axis, metric_id in zip(axes, EXPECTED_METRICS, strict=True):
        metric = subset_score.loc[subset_score["metric_id"].eq(metric_id)]
        for condition, offset in (("control", -0.18), ("delay", 0.18)):
            arrays = [
                metric.loc[
                    metric["condition_id"].eq(condition)
                    & metric["block_10_name"].eq(block), "fish_block_median",
                ].dropna().to_numpy(dtype=float)
                for block in config.block_order
            ]
            boxes = axis.boxplot(
                arrays, positions=x + offset, widths=0.28, patch_artist=True,
                showfliers=False, manage_ticks=False,
            )
            for box in boxes["boxes"]:
                box.set(facecolor=colors[condition], alpha=0.28, edgecolor=colors[condition])
            for median in boxes["medians"]:
                median.set(color=colors[condition], linewidth=1.4)
            rng = np.random.default_rng(config.seed + (0 if condition == "control" else 1))
            for position, values in zip(x + offset, arrays, strict=True):
                axis.scatter(
                    position + rng.uniform(-0.055, 0.055, len(values)), values,
                    s=8, alpha=0.45, color=colors[condition],
                )
        _decorate(axis, metric_id)
    axes[-1].set_xticks(x, config.block_order, rotation=35, ha="right")
    axes[-1].set_xlabel("10-trial block")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _save_individual_fish(
    fish_blocks: pd.DataFrame, score_type: str, config: MetricCohortPlotConfig, path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        len(EXPECTED_METRICS), 2, figsize=(12, 2.8 * len(EXPECTED_METRICS)),
        sharex=True, constrained_layout=True,
    )
    figure.suptitle(f"Individual fish block trajectories — {score_type.replace('_', ' ')}")
    x = np.arange(len(config.block_order))
    subset_score = fish_blocks.loc[fish_blocks["score_type"].eq(score_type)]
    for row_index, metric_id in enumerate(EXPECTED_METRICS):
        for column_index, condition in enumerate(("control", "delay")):
            axis = axes[row_index, column_index]
            metric = subset_score.loc[
                subset_score["metric_id"].eq(metric_id)
                & subset_score["condition_id"].eq(condition)
            ]
            for _, fish in metric.groupby("recording_id", observed=True):
                values = fish.set_index("block_10_name")["fish_block_median"].reindex(config.block_order)
                axis.plot(x, values.to_numpy(dtype=float), color="0.55", alpha=0.3, linewidth=0.7)
            axis.set_title(CONDITION_DISPLAY.get(condition, condition))
            _decorate(axis, metric_id if column_index == 0 else "")
    for axis in axes[-1, :]:
        axis.set_xticks(x, config.block_order, rotation=35, ha="right")
        axis.set_xlabel("10-trial block")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _save_trial_trajectories(
    scores: pd.DataFrame, score_type: str, config: MetricCohortPlotConfig, path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = _metric_axes(f"Trial-by-trial — {score_type.replace('_', ' ')}")
    colors = {"control": "#00AEEF", "delay": "#EC008C"}
    frame = scores.loc[
        scores["included"] & scores["alignment"].eq(config.alignment)
        & scores["score_type"].eq(score_type)
    ]
    all_trials = np.array(sorted(frame["trial_number"].unique()), dtype=int)
    for axis, metric_id in zip(axes, EXPECTED_METRICS, strict=True):
        metric = frame.loc[frame["metric_id"].eq(metric_id)]
        for condition in ("control", "delay"):
            centers, lowers, uppers = [], [], []
            for trial in all_trials:
                values = metric.loc[
                    metric["condition_id"].eq(condition)
                    & metric["trial_number"].eq(trial), "log_suppression",
                ].to_numpy(dtype=float)
                center, lower, upper = _bootstrap_median_interval(
                    values, n_bootstrap=config.n_bootstrap,
                    seed_key=f"trial:{score_type}:{metric_id}:{condition}:{trial}",
                    seed=config.seed,
                )
                centers.append(center); lowers.append(lower); uppers.append(upper)
            axis.plot(
                all_trials, centers, color=colors[condition], linewidth=1.2,
                label=CONDITION_DISPLAY.get(condition, condition),
            )
            axis.fill_between(all_trials, lowers, uppers, color=colors[condition], alpha=0.16)
        for boundary in (14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 74.5, 84.5):
            axis.axvline(boundary, color="0.8", linewidth=0.6)
        _decorate(axis, metric_id)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Trial number")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_legacy_style_plots(
    scores: pd.DataFrame, fish_blocks: pd.DataFrame,
    config: MetricCohortPlotConfig, output_dir: Path,
) -> tuple[Path, ...]:
    """Write legacy cohort plot families for both activity definitions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    writers = (
        ("block-summary-lines", lambda score, path: _save_block_lines(fish_blocks, score, config, path)),
        ("block-summary-boxplots", lambda score, path: _save_block_boxplots(fish_blocks, score, config, path)),
        ("individual-fish-block-trajectories", lambda score, path: _save_individual_fish(fish_blocks, score, config, path)),
        ("trial-by-trial", lambda score, path: _save_trial_trajectories(scores, score, config, path)),
    )
    for score_type in SCORE_SPECS:
        for name, writer in writers:
            path = output_dir / f"{score_type}_{name}.png"
            writer(score_type, path)
            paths.append(path)
    return tuple(paths)


def build_metric_cohort_plots(
    project_dir: Path, *, analysis_id: str,
    config: MetricCohortPlotConfig = MetricCohortPlotConfig(),
    overwrite: bool = False,
) -> MetricCohortPlotResult:
    """Build authenticated legacy-style plots for every active candidate metric."""
    _validate_analysis_id(analysis_id)
    project_dir = project_dir.resolve()
    recording_ids = discover_completed_metric_recordings(project_dir)
    outcomes, inputs, resolved_recipe = load_authenticated_trial_outcomes(
        project_dir, recording_ids, metric_recipe=METRIC_RECIPE
    )
    if resolved_recipe != METRIC_RECIPE:
        raise ConfigurationError("Resolved metric recipe differs from the corrected route.")
    observed = outcomes.assign(metric_id=outcomes["metric_id"].astype(str)).groupby(
        "recording_id", observed=True
    )["metric_id"].agg(lambda values: set(values))
    invalid = observed.loc[observed.apply(lambda values: values != set(EXPECTED_METRICS))]
    if not invalid.empty:
        detail = {str(key): sorted(value) for key, value in invalid.items()}
        raise SchemaValidationError(
            f"Every recording must contain exactly the active metrics: {detail}"
        )
    identity = outcomes[["recording_id", "experiment_id", "condition_id"]].drop_duplicates()
    if not identity["experiment_id"].astype(str).eq(config.experiment_name).all():
        raise ConfigurationError("Completed recordings are not all allDelay artifacts.")
    if set(identity["condition_id"].astype(str)) != {"control", "delay"}:
        raise ConfigurationError("Cohort must contain exactly control and delay conditions.")

    scores = build_trial_log_suppression_scores(outcomes)
    fish_blocks = summarize_fish_blocks(scores, config)
    output_dir = project_dir / "Processed data" / "Analyses" / analysis_id
    figure_dir = project_dir / "Figures" / "PNG" / "Analyses" / analysis_id
    qc_dir = project_dir / "Quality checks" / "Analyses" / analysis_id
    trial_scores_path = output_dir / "trial_log_suppression.parquet"
    fish_block_path = output_dir / "fish_block_medians.parquet"
    summary_path = qc_dir / f"{RECIPE_ID}_summary.json"
    marker_path = project_dir / "Metadata" / f"{analysis_id}_{RECIPE_ID}_complete.json"
    declared = (trial_scores_path, fish_block_path, summary_path, marker_path)
    if any(path.exists() for path in declared) and not overwrite:
        raise FileExistsError("Cohort plot outputs already exist; choose a new analysis ID.")

    with artifact_staging(project_dir, prefix=f".{analysis_id}-{RECIPE_ID}-") as staging:
        staged_scores = staging / trial_scores_path.name
        staged_blocks = staging / fish_block_path.name
        pq.write_table(pa.Table.from_pandas(scores, preserve_index=False), staged_scores, compression="zstd")
        pq.write_table(pa.Table.from_pandas(fish_blocks, preserve_index=False), staged_blocks, compression="zstd")
        staged_figures = write_legacy_style_plots(
            scores, fish_blocks, config, staging / "figures"
        )
        table_hashes = {
            "trial_scores": sha256_file(staged_scores),
            "fish_blocks": sha256_file(staged_blocks),
        }
        figure_hashes = {path.name: sha256_file(path) for path in staged_figures}
        summary = {
            "recipe": RECIPE_ID, "scientific_status": "exploratory_descriptive",
            "paper_approved": False, "analysis_id": analysis_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config), "recording_ids": list(recording_ids),
            "metric_recipe": METRIC_RECIPE, "metric_ids": list(EXPECTED_METRICS),
            "inputs": inputs,
            "score_semantics": {name: spec[4] for name, spec in SCORE_SPECS.items()},
            "plots": [path.name for path in staged_figures],
            "table_sha256": table_hashes, "figure_sha256": figure_hashes,
            "no_p_values": True,
        }
        staged_summary = staging / summary_path.name
        staged_marker = staging / marker_path.name
        write_json_atomic(staged_summary, summary)
        write_json_atomic(staged_marker, {
            "status": "complete", "recipe": RECIPE_ID, "analysis_id": analysis_id,
            "recording_ids": list(recording_ids),
            "summary_sha256": sha256_file(staged_summary),
            "table_sha256": table_hashes, "figure_sha256": figure_hashes,
        })
        published_figures = tuple(figure_dir / path.name for path in staged_figures)
        transaction = [
            (staged_scores, trial_scores_path), (staged_blocks, fish_block_path),
            (staged_summary, summary_path), (staged_marker, marker_path),
            *zip(staged_figures, published_figures, strict=True),
        ]
        publish_transaction(tuple(transaction), staging, overwrite=overwrite)

    return MetricCohortPlotResult(
        analysis_id=analysis_id, recording_ids=recording_ids,
        trial_scores_path=trial_scores_path, fish_block_path=fish_block_path,
        summary_path=summary_path, completion_marker_path=marker_path,
        figure_paths=published_figures,
    )
