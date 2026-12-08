from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from classical_conditioning.analysis.movement_state import METRIC_IDS
from classical_conditioning.analysis.review.trace_review import (
    _static_figure,
    extract_review_traces,
    select_review_windows,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import CANDIDATE_COLUMNS
from classical_conditioning.preprocessing.bout_detector import ENVELOPE_COLUMN


class TraceReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = 5_000
        self.frames = pd.DataFrame(
            {
                "FrameID": np.arange(rows),
                "ElapsedTime": np.arange(rows, dtype=float),
                "AbsoluteTime": np.arange(rows, dtype=np.int64),
                "valid_derivative": np.arange(rows) > 0,
                "angular_valid_tail_fraction": np.ones(rows),
                "FrameStep": np.concatenate([[0], np.ones(rows - 1)]),
                **{
                    column: np.linspace(0.1, 1.0, rows)
                    for column in CANDIDATE_COLUMNS
                },
            }
        )
        xy_column = "whole_tail_xy_mean_speed_tail_lengths_per_ms"
        self.frames.loc[1_000:1_999, xy_column] = 0.0
        self.frames.loc[3_000, xy_column] = 10.0
        # One shared segmentation with several bouts, so boundary windows exist.
        moving = np.zeros(rows, dtype=bool)
        moving[2_000:2_100] = True
        moving[2_150:2_200] = True
        bout_id = np.zeros(rows, dtype=np.int32)
        bout_id[2_000:2_100] = 1
        bout_id[2_150:2_200] = 2
        self.movement = pd.DataFrame(
            {
                "FrameID": np.arange(rows),
                "AbsoluteTime": self.frames["AbsoluteTime"],
                "valid": np.ones(rows, dtype=bool),
                "moving": moving,
                "bout_id": bout_id,
            }
        )
        self.protocol = pd.DataFrame(
            {
                "Type": ["Reinforcer", "Reinforcer", "Reinforcer"],
                "Beg": [500, 2_500, 4_500],
                "End": [510, 2_510, 4_510],
            }
        )

    def test_selects_balanced_unique_windows(self) -> None:
        windows = select_review_windows(
            self.frames,
            self.movement,
            self.protocol,
            half_window_ms=200,
        )
        self.assertIn("quiet", set(windows["Window ID"]))
        self.assertIn("strong", set(windows["Window ID"]))
        self.assertIn("boundary", set(windows["Window ID"]))
        self.assertEqual(
            windows["Center absolute time (ms)"].nunique(),
            len(windows),
        )

    def test_us_windows_require_observable_onsets_and_positive_pulse_duration(self):
        protocol = self.protocol.assign(GridOnsetStatus=["tracking_gap", "supported", "supported"])
        protocol.loc[1, "End"] = protocol.loc[1, "Beg"]
        windows = select_review_windows(self.frames, self.movement, protocol, half_window_ms=200)
        us = windows.loc[windows["Window ID"].str.startswith("us-")]
        self.assertEqual(us["Center absolute time (ms)"].tolist(), [4500])

    def test_extracts_all_metrics_with_threshold_context(self) -> None:
        windows = select_review_windows(
            self.frames,
            self.movement,
            self.protocol,
            half_window_ms=200,
        ).iloc[:1]
        calibration = {
            "envelope_threshold_rad_per_ms": 1.0,
            "bout_amplitude_threshold_rad_per_ms": 0.5,
        }
        traces = extract_review_traces(
            self.frames,
            self.movement,
            windows,
            calibration,
            half_window_ms=100,
        )
        self.assertEqual(set(traces["Metric ID"]), set(METRIC_IDS.values()))
        self.assertIn("Detector input / high threshold", traces)
        self.assertIn("Moving", traces)
        self.assertIn("Bout ID", traces)

    def test_selected_detector_review_displays_the_saved_envelope(self) -> None:
        self.frames[ENVELOPE_COLUMN] = 3.0
        windows = select_review_windows(self.frames, self.movement, self.protocol,
                                        half_window_ms=200).iloc[:1]
        traces = extract_review_traces(
            self.frames, self.movement, windows,
            {"source_column": ENVELOPE_COLUMN, "envelope_threshold_deg_per_ms": 2.0},
            half_window_ms=100,
        )
        np.testing.assert_allclose(traces["Detector input / high threshold"], 1.5)
        self.assertTrue(traces["Low threshold"].isna().all())

    def test_static_figure_uses_theme_size_and_spines(self) -> None:
        windows = select_review_windows(
            self.frames,
            self.movement,
            self.protocol,
            half_window_ms=200,
        )
        calibration = {
            "envelope_threshold_rad_per_ms": 1.0,
            "bout_amplitude_threshold_rad_per_ms": 0.5,
        }
        traces = extract_review_traces(
            self.frames,
            self.movement,
            windows,
            calibration,
            half_window_ms=100,
        )
        figure = _static_figure(traces, windows)
        try:
            self.assertLess(figure.get_size_inches()[0], 8.0)
            for axis in figure.axes:
                self.assertFalse(axis.spines["top"].get_visible())
                self.assertFalse(axis.spines["right"].get_visible())
        finally:
            __import__("matplotlib.pyplot").pyplot.close(figure)


if __name__ == "__main__":
    unittest.main()
