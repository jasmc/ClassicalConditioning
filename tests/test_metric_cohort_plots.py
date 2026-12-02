from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.analysis.metric_cohort_plots import (
    EXPECTED_METRICS,
    MetricCohortPlotConfig,
    build_trial_log_suppression_scores,
    summarize_fish_blocks,
    write_legacy_style_plots,
)


def _row(
    *, fish: str, condition: str, block: str, trial: int, metric: str,
    baseline: float = 2.0, response: float = 1.0,
    baseline_conditional: float = 2.0, conditional: float = 1.0,
    baseline_moving_count: int = 4, response_moving_count: int = 4,
) -> dict[str, object]:
    return {
        "recording_id": fish, "fish_id": fish, "condition_id": condition,
        "experiment_id": "allDelay", "alignment": "CS",
        "trial_id": f"{fish}:{trial}", "trial_number": trial,
        "block_10_name": block, "metric_id": metric,
        "baseline_valid_sample_count": 5, "response_valid_sample_count": 5,
        "baseline_moving_sample_count": baseline_moving_count,
        "response_moving_sample_count": response_moving_count,
        "baseline_total_activity": baseline, "response_total_activity": response,
        "baseline_conditional_intensity": baseline_conditional,
        "conditional_intensity": conditional,
    }


def test_log_scores_use_score_specific_coverage() -> None:
    frame = pd.DataFrame([
        _row(
            fish="f1", condition="delay", block="Pre-train", trial=5,
            metric=EXPECTED_METRICS[0], baseline_moving_count=0,
        ),
        _row(
            fish="f2", condition="control", block="Pre-train", trial=5,
            metric=EXPECTED_METRICS[0], baseline=0,
        ),
    ])
    scores = build_trial_log_suppression_scores(frame)
    total = scores.loc[
        (scores["fish_id"] == "f1")
        & (scores["score_type"] == "total_activity_log_suppression")
    ].iloc[0]
    assert total["included"]
    bout = scores.loc[
        (scores["fish_id"] == "f1")
        & (scores["score_type"] == "bout_conditional_log_suppression")
    ].iloc[0]
    assert not bout["included"] and bout["exclusion_reason"] == "no_baseline_samples"
    zero = scores.loc[
        (scores["fish_id"] == "f2")
        & (scores["score_type"] == "total_activity_log_suppression")
    ].iloc[0]
    assert not zero["included"] and zero["exclusion_reason"] == "nonpositive_baseline"


def test_fish_block_summary_uses_trial_median() -> None:
    metric = EXPECTED_METRICS[0]
    outcomes = pd.DataFrame([
        _row(fish="f1", condition="delay", block="Pre-train", trial=5, metric=metric, baseline=1, response=1),
        _row(fish="f1", condition="delay", block="Pre-train", trial=6, metric=metric, baseline=np.e, response=1),
        _row(fish="f1", condition="delay", block="Pre-train", trial=7, metric=metric, baseline=np.e**10, response=1),
    ])
    blocks = summarize_fish_blocks(build_trial_log_suppression_scores(outcomes))
    total = blocks.loc[blocks["score_type"] == "total_activity_log_suppression"].iloc[0]
    assert total["fish_block_median"] == 1.0
    assert total["included_trial_count"] == 3


def test_legacy_plot_families_are_written_for_every_score() -> None:
    rows = []
    for metric in EXPECTED_METRICS:
        for fish, condition in (("c1", "control"), ("d1", "delay")):
            rows.extend([
                _row(fish=fish, condition=condition, block="Pre-train", trial=5, metric=metric),
                _row(fish=fish, condition=condition, block="Train 1", trial=15, metric=metric),
            ])
    config = MetricCohortPlotConfig(n_bootstrap=99)
    scores = build_trial_log_suppression_scores(pd.DataFrame(rows))
    blocks = summarize_fish_blocks(scores, config)
    with tempfile.TemporaryDirectory() as temporary:
        paths = write_legacy_style_plots(scores, blocks, config, Path(temporary))
        assert len(paths) == 8
        assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
