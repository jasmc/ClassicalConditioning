from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from classical_conditioning.analysis.movement_state import (
    MovementCalibrationConfig,
    SHARED_DETECTOR_ID,
    _positive_control,
    _selected_movement,
    _sensitivity_comparison,
    detect_legacy_envelope_bouts,
    evaluate_smoothing_sensitivity,
    resolve_candidate_metric_source,
    rolling_extreme_envelope,
    selected_detector_settings,
    smooth_contiguous_median,
    supported_detector_speed,
)
from classical_conditioning.preprocessing.bout_detector import (
    BOUT_ID_COLUMN, DETECTOR_VALID_COLUMN, ENVELOPE_COLUMN, RAW_DISTAL_SPEED_COLUMN,
    SELECTED_SPEED_COLUMN,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import CANDIDATE_COLUMNS


def _detector_frame(rows: int, elapsed: np.ndarray | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "FrameID": np.arange(rows),
            "ElapsedTime": (
                np.arange(rows, dtype=float) if elapsed is None else elapsed
            ),
            "AbsoluteTime": np.arange(rows, dtype=np.int64),
            "FrameStep": np.concatenate([[0], np.ones(rows - 1)]),
            "DeltaTimeMs": np.ones(rows),
            "valid_derivative": np.concatenate(
                [[False], np.ones(rows - 1, dtype=bool)]
            ),
            "xy_valid_tail_fraction": np.ones(rows),
            "angular_valid_tail_fraction": np.ones(rows),
            "reference_tail_length_px": np.full(rows, 10.0),
            **{
                column: np.linspace(0.1, 1.0, rows)
                + 0.01 * np.sin(np.arange(rows))
                for column in CANDIDATE_COLUMNS
            },
        }
    )


class MovementStateTests(unittest.TestCase):
    def test_selected_masks_keep_producer_ids_and_interior_vigor(self):
        frames = pd.DataFrame({
            "FrameID": np.arange(120), BOUT_ID_COLUMN: np.zeros(120, dtype=np.int32),
            DETECTOR_VALID_COLUMN: np.ones(120, dtype=bool), ENVELOPE_COLUMN: np.zeros(120),
            SELECTED_SPEED_COLUMN: np.full(120, np.nan),
        })
        for start, bout in [(5, 1), (64, 2)]:
            frames.loc[start:start + 40, BOUT_ID_COLUMN] = bout
            frames.loc[start + 4:start + 37, SELECTED_SPEED_COLUMN] = 0.031
        valid, moving, ids = _selected_movement(frames)
        self.assertEqual(int(valid.sum()), 120)
        self.assertEqual(int(moving.sum()), 82)
        np.testing.assert_array_equal(ids, frames[BOUT_ID_COLUMN])
        for column, index, value, message in [
            (SELECTED_SPEED_COLUMN, 6, 0.0, "within-bout support"),
            (SELECTED_SPEED_COLUMN, 70, np.nan, "within-bout support"),
            (DETECTOR_VALID_COLUMN, 6, False, "envelope"),
            (BOUT_ID_COLUMN, 10, 0, "bout IDs"),
        ]:
            with self.subTest(column=column, index=index):
                invalid = frames.copy()
                invalid.loc[index, column] = value
                with self.assertRaisesRegex(ValueError, message):
                    _selected_movement(invalid)

    def test_legacy_comparison_uses_raw_diagnostic_on_selected_metrics(self):
        frames = _detector_frame(100)
        frames[RAW_DISTAL_SPEED_COLUMN] = 9.0
        frames[SELECTED_SPEED_COLUMN] = np.nan
        np.testing.assert_array_equal(supported_detector_speed(frames, 0.8)[1:], 9.0)

    def test_metric_movement_recipe_pairing_is_frozen(self) -> None:
        development = resolve_candidate_metric_source(
            metric_recipe="tail-candidate-development"
        )
        self.assertEqual(development.movement_recipe, "movement-candidate")
        corrected = resolve_candidate_metric_source(
            movement_recipe="movement-candidate-corrected"
        )
        self.assertEqual(
            corrected.metric_recipe,
            "tail-candidate-corrected",
        )
        self.assertEqual(
            corrected.comparison_recipe,
            "candidate-metric-comparison-corrected",
        )
        self.assertEqual(
            corrected.runner_recipe,
            "candidate-corrected-runner",
        )
        with self.assertRaisesRegex(ValueError, "frozen pairing"):
            resolve_candidate_metric_source(
                metric_recipe="tail-candidate-development",
                movement_recipe="movement-candidate-corrected",
            )

    def test_smoothing_does_not_cross_frame_gap(self) -> None:
        values = np.array([0.0, 0.0, 100.0, 10.0, 10.0, 10.0])
        frame_steps = np.array([0, 1, 1, 2, 1, 1])
        smoothed = smooth_contiguous_median(
            values,
            frame_steps,
            window_samples=3,
        )
        self.assertTrue(np.isnan(smoothed[2]))
        self.assertTrue(np.isnan(smoothed[3]))
        self.assertEqual(smoothed[4], 10.0)

    def test_historical_thresholds_are_converted_from_degrees(self) -> None:
        config = MovementCalibrationConfig()
        self.assertAlmostEqual(
            config.envelope_threshold_rad_per_ms,
            4.0 * np.pi / 180.0,
        )
        self.assertAlmostEqual(
            config.bout_amplitude_threshold_rad_per_ms,
            1.0 * np.pi / 180.0,
        )
        # Historical frame counts at the interpolated 700 FPS rate.
        self.assertAlmostEqual(config.envelope_max_window_ms, 20 / 700 * 1_000)
        self.assertAlmostEqual(config.envelope_min_window_ms, 400 / 700 * 1_000)

    def test_envelope_is_rolling_max_minus_rolling_min(self) -> None:
        values = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
        envelope = rolling_extreme_envelope(
            values,
            np.array([0, 1, 1, 1, 1]),
            max_window_samples=3,
            min_window_samples=3,
        )
        self.assertTrue(np.isnan(envelope[0]))
        self.assertTrue(np.isnan(envelope[4]))
        self.assertEqual(envelope[1:4].tolist(), [10.0, 10.0, 10.0])

    def test_envelope_never_spans_a_frame_discontinuity(self) -> None:
        values = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
        envelope = rolling_extreme_envelope(
            values,
            np.array([0, 1, 2, 1, 1]),
            max_window_samples=3,
            min_window_samples=3,
        )
        # The gap splits the trace into a 2-sample and a 3-sample segment, so
        # only the center of the second segment has a full window.
        self.assertTrue(np.all(np.isnan(envelope[[0, 1, 2, 4]])))
        self.assertEqual(envelope[3], 10.0)

    def test_envelope_above_threshold_becomes_a_bout(self) -> None:
        moving, bout_ids = detect_legacy_envelope_bouts(
            np.array([0.0, 5.0, 5.0, 5.0, 0.0]),
            np.ones(5),
            np.full(5, 10.0),
            np.array([0, 1, 1, 1, 1]),
            np.ones(5, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=0.0,
        )
        self.assertEqual(moving.tolist(), [False, True, True, True, False])
        self.assertEqual(int(bout_ids.max()), 1)

    def test_short_bout_is_removed(self) -> None:
        moving, _ = detect_legacy_envelope_bouts(
            np.array([0.0, 5.0, 0.0]),
            np.ones(3),
            np.full(3, 10.0),
            np.array([0, 1, 1]),
            np.ones(3, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=20.0,
            maximum_interbout_gap_ms=0.0,
        )
        self.assertFalse(moving.any())

    def test_short_gap_is_merged_but_frame_gap_is_not(self) -> None:
        envelope = np.array([5.0, 5.0, 0.0, 5.0, 5.0])
        merged, _ = detect_legacy_envelope_bouts(
            envelope,
            np.ones(5),
            np.full(5, 5.0),
            np.array([0, 1, 1, 1, 1]),
            np.ones(5, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=15.0,
        )
        self.assertTrue(merged.all())

        not_merged, _ = detect_legacy_envelope_bouts(
            envelope,
            np.ones(5),
            np.full(5, 5.0),
            np.array([0, 1, 2, 1, 1]),
            np.ones(5, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=15.0,
        )
        self.assertFalse(not_merged[2])

    def test_weak_bout_below_amplitude_threshold_is_removed(self) -> None:
        envelope = np.array([0.0, 5.0, 5.0, 5.0, 0.0])
        weak, _ = detect_legacy_envelope_bouts(
            envelope,
            np.full(5, 0.1),
            np.full(5, 10.0),
            np.array([0, 1, 1, 1, 1]),
            np.ones(5, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=1.0,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=0.0,
        )
        self.assertFalse(weak.any())

        # A single sample reaching the amplitude threshold keeps the bout.
        strong, _ = detect_legacy_envelope_bouts(
            envelope,
            np.array([0.1, 0.1, 1.5, 0.1, 0.1]),
            np.full(5, 10.0),
            np.array([0, 1, 1, 1, 1]),
            np.ones(5, dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=1.0,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=0.0,
        )
        self.assertEqual(strong.tolist(), [False, True, True, True, False])

    def test_rejected_frame_cannot_influence_detector_neighbors(self) -> None:
        frames = _detector_frame(1200)
        frames.loc[600, "angular_valid_tail_fraction"] = 11 / 15
        envelopes = []
        for spike in (0.0, 1e6):
            frames.loc[600, CANDIDATE_COLUMNS[2]] = spike
            speed = supported_detector_speed(frames, 0.8)
            smooth = smooth_contiguous_median(speed, frames.FrameStep, window_samples=7)
            envelopes.append(rolling_extreme_envelope(
                smooth, frames.FrameStep, max_window_samples=21, min_window_samples=401,
            ))
        np.testing.assert_array_equal(envelopes[0], envelopes[1])
        self.assertTrue(np.isnan(envelopes[0][397:804]).all())
        self.assertTrue(np.isfinite(envelopes[0][[396, 804]]).all())

    def test_active_discontinuity_splits_bout(self) -> None:
        _, ids = detect_legacy_envelope_bouts(
            np.ones(5), np.ones(5), np.ones(5), np.array([1, 1, 2, 1, 1]),
            np.ones(5, dtype=bool), envelope_threshold=0.5, amplitude_threshold=0.5,
            minimum_bout_duration_ms=0, maximum_interbout_gap_ms=100,
        )
        np.testing.assert_array_equal(ids, [1, 1, 0, 2, 2])

    def test_gap_duration_on_either_side_of_inclusive_limit(self) -> None:
        limit = 1000 * 10 / 700
        for offset, expected in ((-1e-6, 1), (0, 1), (1e-6, 2)):
            with self.subTest(offset=offset):
                _, ids = detect_legacy_envelope_bouts(
                    np.array([2, 0, 2]), np.ones(3), np.array([1, limit + offset, 1]),
                    np.ones(3), np.ones(3, dtype=bool), envelope_threshold=1,
                    amplitude_threshold=0.5, minimum_bout_duration_ms=0,
                    maximum_interbout_gap_ms=limit,
                )
                self.assertEqual(ids.max(), expected)

    def test_exact_legacy_duration_boundaries_are_retained_and_merged(self) -> None:
        interval = 1_000 / 700
        envelope = np.concatenate([np.zeros(2), np.full(40, 5.0), np.zeros(2)])
        moving, _ = detect_legacy_envelope_bouts(
            envelope,
            np.ones(len(envelope)),
            np.full(len(envelope), interval),
            np.concatenate([[0], np.ones(len(envelope) - 1)]),
            np.ones(len(envelope), dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=40 / 700 * 1_000,
            maximum_interbout_gap_ms=0.0,
        )
        self.assertEqual(int(moving.sum()), 40)

        gap_envelope = np.concatenate(
            [np.full(20, 5.0), np.zeros(10), np.full(20, 5.0)]
        )
        merged, _ = detect_legacy_envelope_bouts(
            gap_envelope,
            np.ones(len(gap_envelope)),
            np.full(len(gap_envelope), interval),
            np.concatenate([[0], np.ones(len(gap_envelope) - 1)]),
            np.ones(len(gap_envelope), dtype=bool),
            envelope_threshold=4.0,
            amplitude_threshold=0.5,
            minimum_bout_duration_ms=0.0,
            maximum_interbout_gap_ms=10 / 700 * 1_000,
        )
        self.assertTrue(merged.all())

    def test_positive_control_coverage_uses_frame_span(self) -> None:
        result = _positive_control(
            np.array([0, 1, 3, 4]),
            np.array([0, 1, 3, 4]),
            np.ones(4, dtype=bool),
            np.ones(4, dtype=bool),
            pd.DataFrame({"Type": ["Reinforcer"], "Beg": [0], "End": [1]}),
            MovementCalibrationConfig(positive_control_window_ms=4.0),
        )
        self.assertEqual(result["post_us_evaluated_event_count"], 1)
        self.assertEqual(result["post_us_valid_fraction"], 0.75)

    def test_smoothing_sensitivity_reports_one_shared_detector(self) -> None:
        result = evaluate_smoothing_sensitivity(
            _detector_frame(1_000),
            pd.DataFrame({"Type": ["Reinforcer"], "Beg": [500], "End": [510]}),
            smoothing_windows_ms=(0.0, 10.0),
            base_config=MovementCalibrationConfig(
                minimum_bout_duration_ms=0.0,
            ),
        )
        self.assertEqual(set(result), {"0ms", "10ms"})
        # Sensitivity is reported per smoothing window, not per metric, because
        # one detector serves every metric.
        self.assertIn("positive_control", result["10ms"])
        self.assertIn("bout_count", result["10ms"])
        self.assertEqual(
            result["10ms"]["detector_source_column"],
            CANDIDATE_COLUMNS[-1],
        )
        for metric_id in (
            "whole_tail_xy_mean_speed_normalized",
            "tail_length_weighted_angular_l1",
        ):
            self.assertNotIn(metric_id, result["10ms"])

    def test_sensitivity_alignment_only_controls_event_evaluation(self) -> None:
        frames = _detector_frame(1_000)
        frames[RAW_DISTAL_SPEED_COLUMN] = 0.0
        frames[DETECTOR_VALID_COLUMN] = True
        frames[ENVELOPE_COLUMN] = 0.0
        frames.loc[0, DETECTOR_VALID_COLUMN] = False
        frames.loc[0, ENVELOPE_COLUMN] = np.nan
        frames[BOUT_ID_COLUMN] = 0
        frames.loc[5:45, BOUT_ID_COLUMN] = 1
        frames[SELECTED_SPEED_COLUMN] = np.nan
        frames.loc[9:42, SELECTED_SPEED_COLUMN] = 0.031
        protocol = pd.DataFrame({"Type": ["Reinforcer"], "Beg": [500], "End": [510]})
        original = frames.copy(deep=True)
        for aligned in (True, False):
            with self.subTest(aligned=aligned):
                results, selected = _sensitivity_comparison(
                    frames, protocol, alignment_available=aligned, smoothing_windows_ms=(0.0, 10.0)
                )
                self.assertEqual(list(results), ["0ms", "10ms"])
                for row in results.values():
                    self.assertEqual(row["positive_control"]["event_count"], int(aligned))
                    self.assertEqual(row["bout_count"], 0)
                self.assertEqual(selected, {
                    "id": SHARED_DETECTOR_ID,
                    "settings": selected_detector_settings(),
                    "valid_fraction": 999 / 1_000,
                    "movement_fraction": 41 / 999,
                    "bout_count": 1,
                })
        pd.testing.assert_frame_equal(frames, original)

    def test_sensitivity_retains_missing_fraction_and_validates_selected_support(self) -> None:
        frames = _detector_frame(100)
        frames[DETECTOR_VALID_COLUMN] = False
        frames[ENVELOPE_COLUMN] = np.nan
        frames[BOUT_ID_COLUMN] = 0
        frames[SELECTED_SPEED_COLUMN] = np.nan
        protocol = pd.DataFrame(columns=["Type", "Beg", "End"])
        results, selected = _sensitivity_comparison(
            frames, protocol, alignment_available=False, smoothing_windows_ms=()
        )
        self.assertEqual(results, {})
        self.assertEqual(selected["valid_fraction"], 0.0)
        self.assertIsNone(selected["movement_fraction"])
        frames.loc[0, BOUT_ID_COLUMN] = 1
        with self.assertRaisesRegex(ValueError, "unsupported nodes"):
            _sensitivity_comparison(
                frames, protocol, alignment_available=False, smoothing_windows_ms=()
            )

    def test_sensitivity_rejects_unordered_timeline(self) -> None:
        rows = 200
        elapsed = np.concatenate([np.arange(rows - 1, dtype=float), [1.0]])
        with self.assertRaisesRegex(ValueError, "increasing elapsed time"):
            evaluate_smoothing_sensitivity(
                _detector_frame(rows, elapsed=elapsed),
                pd.DataFrame(
                    {"Type": ["Reinforcer"], "Beg": [100], "End": [110]}
                ),
            )


if __name__ == "__main__":
    unittest.main()
