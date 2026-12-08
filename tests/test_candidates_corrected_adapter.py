from __future__ import annotations

import unittest
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.preprocessing import candidate_metrics_from_corrected_frames as adapter
from classical_conditioning.preprocessing.bout_detector import (
    BOUT_ID_COLUMN, DETECTOR_SETTINGS, DETECTOR_VALID_COLUMN, ENVELOPE_COLUMN,
    RAW_DISTAL_SPEED_COLUMN, SELECTED_SPEED_COLUMN, TRACKING_SUPPORT_VERSION,
)
from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import (
    apply_corrected_validity_mask,
)
from classical_conditioning.preprocessing.candidate_metric_kernel import (
    CANDIDATE_COLUMNS,
    CandidateMetricConfig,
    calculate_candidate_metrics,
)


class CorrectedCandidateAdapterTests(unittest.TestCase):
    def test_published_metrics_match_frozen_detector_across_gaps_and_storage_batches(self):
        frozen = (Path(__file__).resolve().parents[1] / "records/frozen-analyses/shared"
                  / "bout-detector-20261204/detector.py")
        full = np.arange(680)
        grid = full[(full < 174) | (full > 192)]
        steps = np.diff(grid, prepend=grid[0])
        derivative = steps == 1
        derivative[grid == 444] = False  # Consecutive grid indices across a native tracking loss.
        trace = np.sin(2 * np.pi * 24 * grid / 700)
        trace *= ((grid > 40) & (grid < 320)) | ((grid > 375) & (grid < 625))
        local = np.zeros((len(grid), 16))
        local[:, 1:15] = trace[:, None] / 12
        heading = np.cumsum(local[:, :15], axis=1)
        x = np.column_stack((np.zeros(len(grid)), np.cumsum(np.cos(heading), axis=1)))
        y = np.column_stack((np.zeros(len(grid)), np.cumsum(np.sin(heading), axis=1)))
        dt = 1000 / 700
        frame = pd.DataFrame(dict(FrameID=grid, FrameStep=steps, ElapsedTime=grid*dt,
                                  AbsoluteTime=np.rint(grid*dt).astype(np.int64),
                                  CaptureTimeMs=grid*dt, CaptureEpochMs=0,
                                  DeltaTimeMs=np.where(steps == 0, np.nan, steps*dt),
                                  derivative_valid=derivative, frame_valid=True))
        for prefix, values in (("x", x), ("y", y), ("angle", local)):
            for idx in range(16):
                frame[prefix+str(idx)] = values[:, idx]
        # Independent endpoint reduction, dense-grid gap semantics, and frozen numerical oracle.
        cumulative = np.cumsum(local, axis=1)
        distal = (cumulative[:, 15] + cumulative[:, 13:16].mean(axis=1)) / 2
        supported = np.full(full.shape, np.nan)
        supported[grid] = np.where(derivative, distal, np.nan)
        expected = runpy.run_path(str(frozen))["detect_bouts"](full, supported)
        self.assertGreater(len(expected.intervals), 2)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.parquet"
            pq.write_table(pa.Table.from_pandas(frame), path, row_group_size=31)
            inputs = {k: {"sha256": k} for k in ("tracking", "camera", "protocol")}
            corrected = {"frames_path": path, "frames_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "summary": {"input_artifacts": inputs, "capture_clock": {
                             "epoch_ms": 0, "grid": {"interval_ms": dt}}}}
            with patch.object(adapter, "verify_corrected_preprocess_source", return_value=corrected), patch.object(
                    adapter, "_load_and_verify_source_manifest", return_value=("fish", inputs, None)):
                for batch in (37, 1000):
                    result = adapter.build_candidate_activity_metrics_from_corrected(
                        root, "fish", batch_size=batch, overwrite=batch == 1000)
                    actual = pd.read_parquet(result.metrics_path)
                    np.testing.assert_array_equal(actual.FrameID, grid)
                    for column, values in ((DETECTOR_VALID_COLUMN, expected.detector_valid),
                                           (BOUT_ID_COLUMN, expected.bout_id),
                                           (ENVELOPE_COLUMN, expected.envelope_deg_per_ms),
                                           (SELECTED_SPEED_COLUMN, expected.sg_vigor_rad_per_ms)):
                        np.testing.assert_array_equal(actual[column], values[grid])
                    self.assertTrue(actual[RAW_DISTAL_SPEED_COLUMN].notna().sum() > actual[SELECTED_SPEED_COLUMN].count())
                    self.assertEqual(actual[ENVELOPE_COLUMN].dtype, np.dtype("float32"))
                    self.assertEqual(json.loads(result.summary_path.read_bytes())["detector"], DETECTOR_SETTINGS)
                    self.assertEqual(json.loads(result.completion_marker_path.read_bytes())["tracking_support_version"],
                                     TRACKING_SUPPORT_VERSION)

    def test_mask_invalidates_long_interval_kept_by_candidate_alone(self) -> None:
        config = CandidateMetricConfig(point_count=4)
        frame_ids = np.array([10, 11, 12], dtype=np.int64)
        # FrameStep==1 throughout, but last interval is longer than corrected max.
        elapsed = np.array([0.0, 1.4, 20.0], dtype=np.float64)
        x = np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 4.0],
            ],
            dtype=np.float64,
        )
        y = np.zeros_like(x)
        angles = np.zeros_like(x)
        metrics, _ = calculate_candidate_metrics(
            frame_ids,
            elapsed,
            x,
            y,
            angles,
            config=config,
        )
        self.assertTrue(bool(metrics.loc[2, "valid_derivative"]))

        corrected_valid = np.array([False, True, False])
        corrected_step = np.array([0, 1, 1], dtype=np.int64)
        corrected_delta = np.array([np.nan, 1.4, 18.6], dtype=np.float64)
        masked = apply_corrected_validity_mask(
            metrics,
            corrected_derivative_valid=corrected_valid,
            corrected_frame_step=corrected_step,
            corrected_delta_time_ms=corrected_delta,
        )
        self.assertEqual(
            masked["valid_derivative"].tolist(),
            [False, True, False],
        )
        self.assertTrue(np.isnan(masked.loc[2, CANDIDATE_COLUMNS[0]]))
        self.assertFalse(np.isnan(masked.loc[1, CANDIDATE_COLUMNS[2]]))
        self.assertEqual(int(masked.loc[2, "FrameStep"]), 1)
        self.assertAlmostEqual(float(masked.loc[2, "DeltaTimeMs"]), 18.6)

    def test_mask_length_mismatch_is_rejected(self) -> None:
        metrics = pd.DataFrame(
            {
                "valid_derivative": [True, True],
                "FrameStep": [1, 1],
                "DeltaTimeMs": [1.0, 1.0],
                **{column: [0.1, 0.2] for column in CANDIDATE_COLUMNS},
            }
        )
        with self.assertRaisesRegex(ValueError, "length"):
            apply_corrected_validity_mask(
                metrics,
                corrected_derivative_valid=np.array([True]),
                corrected_frame_step=np.array([1]),
                corrected_delta_time_ms=np.array([1.0]),
            )


if __name__ == "__main__":
    unittest.main()
