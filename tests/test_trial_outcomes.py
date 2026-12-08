from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from classical_conditioning.analysis.trial_outcomes import (
    METRIC_IDS,
    TrialOutcomeConfig,
    aggregate_trial_outcomes,
    build_candidate_trial_outcomes,
    trial_outcome_config_for_experiment,
    trial_outcome_settings_for_experiment,
    verify_candidate_trial_outcomes,
)
from classical_conditioning.analysis.movement_state import SHARED_DETECTOR_ID
from classical_conditioning.cli import build_parser
from classical_conditioning.exceptions import (
    ArtifactIntegrityError,
    ConfigurationError,
    SchemaValidationError,
)
from classical_conditioning.preprocessing.frame_clock import CAPTURE_EPOCH, CAPTURE_TIME


class TrialOutcomeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = pd.DataFrame(
            {
                "FrameID": [0, 1, 2, 3, 4],
                "AbsoluteTime": [0, 500, 1_000, 1_500, 2_000],
                "FrameStep": [1] * 5,
                "DeltaTimeMs": [500.0] * 5,
                **{
                    column: [2.0, np.nan, 0.0, 4.0, 8.0]
                    for column in METRIC_IDS
                },
            }
        )
        self.movement = pd.DataFrame(
            {
                "FrameID": [0, 1, 2, 3, 4],
                "AbsoluteTime": [0, 500, 1_000, 1_500, 2_000],
                "valid": [True, False, True, True, True],
                "moving": [True, False, False, True, True],
                "bout_id": [0, 0, 0, 1, 1],
            }
        )
        self.protocol = pd.DataFrame(
            {"Type": ["Cycle"], "Beg": [1_000], "End": [1_100]}
        )
        self.identity = {
            "experiment_id": "allDelay",
            "recording_id": "20221115_04",
            "fish_id": "20221115_04",
            "condition_id": "delay-5s",
            "day": "20221115",
            "fish_number": "04",
        }
        self.config = TrialOutcomeConfig(
            baseline_window_s=(-1.0, 0.0),
            response_window_s=(0.0, 1.0),
        )

    def test_uses_exact_half_open_windows_and_ignores_rest(self) -> None:
        outcomes, coverage = aggregate_trial_outcomes(
            self.frames,
            self.movement,
            self.protocol,
            identity=self.identity,
            experiment_name="allDelay",
            config=self.config,
        )

        metric_id = next(iter(METRIC_IDS.values()))
        outcome = outcomes[outcomes["metric_id"] == metric_id].iloc[0]
        trial_coverage = coverage[coverage["metric_id"] == metric_id].iloc[0]

        self.assertEqual(outcome["baseline_total_activity"], 2.0)
        self.assertEqual(outcome["baseline_conditional_intensity"], 2.0)
        self.assertEqual(outcome["response_total_activity"], 4.0)
        self.assertEqual(outcome["movement_probability"], 0.5)
        self.assertEqual(outcome["fraction_time_moving"], 0.5)
        self.assertEqual(outcome["conditional_intensity"], 4.0)
        self.assertEqual(outcome["bout_count"], 1)
        self.assertEqual(outcome["bout_rate_per_minute"], 60.0)
        self.assertEqual(outcome["mean_bout_duration_ms"], 1_000.0)
        self.assertEqual(outcome["detector_id"], SHARED_DETECTOR_ID)
        self.assertEqual(trial_coverage["baseline_sample_count"], 2)
        self.assertEqual(trial_coverage["baseline_valid_sample_count"], 1)
        self.assertEqual(trial_coverage["baseline_valid_fraction"], 0.5)

    def test_no_bout_window_has_nan_conditional_intensity(self) -> None:
        movement = self.movement.copy()
        movement.loc[:, "moving"] = False
        outcomes, _ = aggregate_trial_outcomes(
            self.frames,
            movement,
            self.protocol,
            identity=self.identity,
            experiment_name="allDelay",
            config=self.config,
        )
        self.assertTrue(outcomes["baseline_conditional_intensity"].isna().all())
        self.assertTrue(outcomes["conditional_intensity"].isna().all())
        self.assertTrue(outcomes["response_total_activity"].isna().all())
        self.assertTrue(outcomes["baseline_total_activity"].isna().all())

    def test_count_requires_detector_exposure_and_retains_observed_silence(self):
        epoch = 1_700_000_000_000
        clock = {CAPTURE_TIME: self.frames.AbsoluteTime, CAPTURE_EPOCH: epoch}
        frames = self.frames.assign(**clock)
        movement = self.movement.assign(**clock, valid=True, moving=False, bout_id=0)
        for status, valid, expected_reason in (
            ("tracking_gap", True, "stimulus_onset_tracking_gap"),
            ("supported", False, "no_detector_valid_samples"),
            ("supported", True, "no_detected_movement"),
        ):
            with self.subTest(status=status, valid=valid):
                protocol = self.protocol.assign(Beg=epoch + 1000, End=epoch + 1100, GridOnsetStatus=status)
                outcomes, coverage = aggregate_trial_outcomes(
                    frames, movement.assign(valid=valid), protocol, identity=self.identity,
                    experiment_name="allDelay", config=self.config,
                )
                observed = valid and status == "supported"
                self.assertTrue(coverage.missing_reason.eq(expected_reason).all())
                self.assertTrue(coverage.response_valid_duration_ms.eq(1000 if observed else 0).all())
                if observed:
                    self.assertTrue(outcomes.bout_count.eq(0).all())
                    self.assertTrue(outcomes.bout_rate_per_minute.eq(0).all())
                else:
                    self.assertTrue(outcomes.bout_count.isna().all())
                    self.assertTrue(outcomes.bout_rate_per_minute.isna().all())

    def test_native_bout_crossing_cs_and_us_contributes_without_a_new_start(self) -> None:
        epoch = 1_700_000_000_000
        clock = {CAPTURE_TIME: self.frames.AbsoluteTime, CAPTURE_EPOCH: epoch}
        frames = self.frames.assign(**clock)
        movement = self.movement.assign(**clock, valid=True, moving=True, bout_id=1)
        protocol = pd.DataFrame({
            "Type": ["Cycle", "Reinforcer"],
            "Beg": [epoch + 1_000, epoch + 1_600],
            "End": [epoch + 1_100, epoch + 1_700],
        })
        outcomes, _ = aggregate_trial_outcomes(
            frames, movement, protocol, identity=self.identity,
            experiment_name="allDelay", config=self.config,
        )
        selected = outcomes[outcomes.metric_id.eq(next(iter(METRIC_IDS.values())))].set_index("alignment")
        self.assertEqual(selected.loc["CS", "bout_count"], 0)
        self.assertEqual(selected.loc["US", "bout_count"], 0)
        self.assertEqual(selected.loc["CS", "conditional_intensity"], 2.0)
        self.assertEqual(selected.loc["US", "conditional_intensity"], 8.0)

    def test_rejects_duplicate_movement_rows(self) -> None:
        duplicated = pd.concat(
            [self.movement, self.movement.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(SchemaValidationError):
            aggregate_trial_outcomes(
                self.frames,
                duplicated,
                self.protocol,
                identity=self.identity,
                experiment_name="allDelay",
                config=self.config,
            )

    def test_default_response_window_follows_experiment(self) -> None:
        frames = pd.DataFrame({
            "FrameID": range(5),
            "AbsoluteTime": [-500, 500, 9_500, 11_500, 18_500],
            "FrameStep": [1] * 5,
            "DeltaTimeMs": [1_000.0] * 5,
            **{column: [1.0, 2.0, 4.0, 8.0, 16.0] for column in METRIC_IDS},
        })
        movement = pd.DataFrame({
            "FrameID": range(5),
            "AbsoluteTime": frames["AbsoluteTime"],
            "valid": [True] * 5,
            "moving": [True] * 5,
            "bout_id": [0] * 5,
        })
        protocol = pd.DataFrame({"Type": ["Cycle"], "Beg": [0], "End": [100]})
        for experiment, end_s, expected in (
            ("allDelay", 9.0, 2.0),
            ("all3sTrace", 13.0, 14.0 / 3.0),
            ("all10sTrace", 20.0, 7.5),
        ):
            with self.subTest(experiment=experiment):
                self.assertEqual(
                    trial_outcome_config_for_experiment(experiment).response_window_s,
                    (0.0, end_s),
                )
                outcomes, _ = aggregate_trial_outcomes(
                    frames, movement, protocol,
                    identity={**self.identity, "experiment_id": experiment},
                    experiment_name=experiment,
                )
                metric_id = next(iter(METRIC_IDS.values()))
                row = outcomes.loc[outcomes["metric_id"].eq(metric_id)].iloc[0]
                self.assertAlmostEqual(row["response_total_activity"], expected)

    def test_recording_builder_rejects_window_other_than_experiment(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "selected experiment"):
            build_candidate_trial_outcomes(
                Path("paper"), "recording-a", experiment_name="all3sTrace",
                config=TrialOutcomeConfig(),
            )

    def test_cli_exposes_trial_outcome_recipe(self) -> None:
        args = build_parser().parse_args(
            [
                "candidate-trial-outcomes",
                "--project-dir",
                "paper",
                "--recording-id",
                "20221115_04",
            ]
        )

        self.assertEqual(args.recipe, "candidate-trial-outcomes-grid700")

    @patch(
        "classical_conditioning.analysis.trial_outcomes._verify_inputs",
        return_value=(
            "recording",
            None,
            None,
            None,
            {
                "candidate_frames": "current-frame",
                "movement_state": "current-movement",
                "protocol": "current-protocol",
            },
            None,
        ),
    )
    @patch(
        "classical_conditioning.analysis.trial_outcomes.verify_completed_parquet_set"
    )
    def test_verifier_rejects_stale_upstream_lineage(
        self,
        mock_verify_completed,
        _mock_verify_inputs,
    ) -> None:
        mock_verify_completed.return_value = SimpleNamespace(
            summary={
                "experiment": "allDelay",
                "config": trial_outcome_settings_for_experiment("allDelay"),
                "inputs": {
                    "candidate_frames": "old-frame",
                    "movement_state": "current-movement",
                    "protocol": "current-protocol",
                }
            }
        )

        with self.assertRaisesRegex(ArtifactIntegrityError, "stale"):
            verify_candidate_trial_outcomes(
                Path("paper"),
                "recording-a",
            )
