import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.analysis.trial_outcomes import aggregate_trial_outcomes
from classical_conditioning.analysis.candidate_runner import run_candidate_development_pipeline
from classical_conditioning.exceptions import ArtifactIntegrityError
from classical_conditioning.intake import _read_chunks, _schema_for, intake_recordings
from classical_conditioning.preprocessing.candidate_metric_kernel import CANDIDATE_COLUMNS
from classical_conditioning.preprocessing.corrected_frame_preprocessing import (
    CorrectedPreprocessConfig,
    build_corrected_preprocessing,
    calculate_corrected_frames,
)
from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_EPOCH,
    CAPTURE_STARTUP_ROWS,
    CAPTURE_TIME,
    CaptureAlignmentUnavailable,
    CaptureClockUnavailable,
    event_alignment,
    fit_native_capture_clock,
    stimulus_timestamp_resolution,
    verify_frame_identity,
)


EPOCH = 1_668_522_003_720


def camera():
    rows = CAPTURE_STARTUP_ROWS + 24_000
    elapsed = np.arange(rows, dtype=float) * 1.4234
    return pd.DataFrame({
        "FrameID": np.arange(428_973, 428_973 + rows),
        "ElapsedTime": elapsed,
        "AbsoluteTime": EPOCH + np.rint(elapsed).astype(np.int64),
    })


class CaptureClockTests(unittest.TestCase):
    def test_buffered_arrival_catch_up_does_not_change_native_capture_interval(self):
        source = camera()
        index = CAPTURE_STARTUP_ROWS + 150
        delayed = np.r_[np.linspace(18, 0, 20)]
        source.loc[index:index + len(delayed) - 1, "ElapsedTime"] += delayed
        source["AbsoluteTime"] = EPOCH + np.rint(source["ElapsedTime"]).astype(np.int64)
        fitted = fit_native_capture_clock(source)
        self.assertAlmostEqual(fitted.cadence.interval_ms, 1.4234)
        self.assertFalse(fitted.epoch_issues)
        ids = source["FrameID"].to_numpy()[index - 2:index + 5]
        points = np.broadcast_to(np.arange(16, dtype=float), (len(ids), 16))
        config = CorrectedPreprocessConfig()
        state = None
        deltas = []
        for batch in (slice(0, 3), slice(3, None)):
            offsets = fitted.offsets(ids[batch])
            result, state = calculate_corrected_frames(
                ids[batch], offsets, offsets, points[batch], points[batch],
                points[batch], config=config, previous=state,
                capture_interval_ms=fitted.cadence.interval_ms,
            )
            deltas.extend(result["DeltaTimeMs"])
        self.assertTrue(np.isnan(deltas[0]))
        np.testing.assert_array_equal(deltas[1:], np.full(len(ids) - 1, fitted.cadence.interval_ms))

    def test_discontinuous_camera_ids_are_unavailable_even_before_reference(self):
        source = camera()
        for location in (20, CAPTURE_STARTUP_ROWS + 40):
            with self.subTest(location=location):
                with self.assertRaisesRegex(CaptureClockUnavailable, "FrameIDs"):
                    fit_native_capture_clock(source.drop(index=location))

    def test_midrecording_elapsed_drift_fails_independent_checkpoint(self):
        source = camera()
        position = np.arange(len(source)) - CAPTURE_STARTUP_ROWS
        source["ElapsedTime"] += np.interp(position, [0, 8_000, 16_000, 24_000], [0, 8, 8, 0])
        with self.assertRaisesRegex(CaptureClockUnavailable, "cadence residual"):
            fit_native_capture_clock(source)

    def test_bad_absolute_epoch_does_not_invalidate_relative_cadence(self):
        source = camera()
        source.loc[CAPTURE_STARTUP_ROWS + 8_000:, "AbsoluteTime"] -= 300
        fitted = fit_native_capture_clock(source)
        self.assertAlmostEqual(fitted.cadence.interval_ms, 1.4234)
        self.assertIn("camera_absolute_epoch_reversal", fitted.epoch_issues)
        self.assertIn("camera_absolute_elapsed_disagreement_at_stable_checkpoint", fitted.epoch_issues)

    def test_tail_extrapolation_is_bounded(self):
        source = camera()
        start = len(source) - 1_800
        source.loc[start:, "ElapsedTime"] += np.tile([0.0, .20], 900)
        source["AbsoluteTime"] = EPOCH + np.rint(source["ElapsedTime"]).astype(np.int64)
        fitted = fit_native_capture_clock(source)
        last_anchor = source.iloc[CAPTURE_STARTUP_ROWS + fitted.cadence.end_position]["FrameID"]
        self.assertEqual(fitted.last_supported_frame_id, last_anchor + 700)
        self.assertLess(fitted.last_supported_frame_id, source["FrameID"].iat[-1])

    def test_timestamp_precision_uses_raw_lexemes_even_if_parsed_values_match(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "protocol.txt"
            path.write_text("Type Beg End\nCycle 1669110000000 1669110000001\n")
            self.assertEqual(stimulus_timestamp_resolution(path), {"Beg": 1, "End": 1})
            path.write_text("Type Beg End\nCycle 1.66911E+12 1669110000001\n")
            self.assertEqual(stimulus_timestamp_resolution(path), {"Beg": 10_000_000, "End": 1})

    def test_alignment_uses_fractional_offsets_and_explicit_missing_support(self):
        ids = np.array([10, 11, 12, 14])
        time = np.array([0., .99999, 2.00001, 4.1])
        protocol = pd.DataFrame({
            "Type": ["Reinforcer", "Cycle", "Cycle", "Cycle"],
            "Beg": [EPOCH - 2, EPOCH + 1, EPOCH + 3, EPOCH + 5],
            "End": [EPOCH - 1, EPOCH + 2, EPOCH + 4, EPOCH + 6],
        })
        ledger = event_alignment(protocol, ids, time, EPOCH, cs_baseline_start_ms=-1, cs_response_end_ms=2)
        onset = ledger[ledger["edge"].eq("onset")]
        self.assertEqual(onset["status"].tolist(), ["before_support", "supported", "tracking_gap", "after_support"])
        self.assertEqual(onset.iloc[1]["capture_first_id"], 12)
        self.assertAlmostEqual(onset.iloc[1]["native_capture_first_after_ms"], 1.00001)
        blocked = event_alignment(protocol, ids, time, EPOCH, cs_baseline_start_ms=-1,
                                  cs_response_end_ms=2, alignment_issues=("coarse",))
        self.assertTrue(blocked["capture_first_id"].isna().all())
        self.assertTrue(blocked["status"].eq("alignment_unavailable").all())

    def test_same_ids_require_same_fractional_offsets_and_epoch(self):
        frame = pd.DataFrame({"FrameID": [10, 11], CAPTURE_EPOCH: [EPOCH] * 2, CAPTURE_TIME: [0., 1.00001]})
        verify_frame_identity(frame, frame.copy())
        for replacement in [
            frame.assign(FrameID=[10, 12]), frame.assign(CaptureTimeMs=[0., 1.]),
            frame.assign(CaptureEpochMs=[EPOCH + 1] * 2), frame.drop(columns=CAPTURE_EPOCH),
            frame.drop(columns=[CAPTURE_EPOCH, CAPTURE_TIME]).assign(AbsoluteTime=[0, 1]),
        ]:
            with self.assertRaises(ArtifactIntegrityError):
                verify_frame_identity(frame, replacement)

    def test_grid_preprocessing_keeps_one_phase_across_chunks_and_tracking_gaps(self):
        with tempfile.TemporaryDirectory() as root:
            raw, output = Path(root) / "raw", Path(root) / "output"
            raw.mkdir()
            name, record = "20221115_07_delay_blue-1_test_6dpf", "20221115_07"
            cam = camera().iloc[:CAPTURE_STARTUP_ROWS + 4_000]
            fitted = fit_native_capture_clock(cam)
            cam.to_csv(raw / f"{name}_cam.txt", index=False, sep=" ")
            ids = cam.FrameID.to_numpy()
            removed = ids[-2_010:-2_000]
            available = ids[~np.isin(ids, removed)]
            value = (available - ids[0]) / 100_000.0
            tracking = {"FrameID": available}
            for point in range(16):
                tracking.update({f"x{point}": point, f"y{point}": point * value,
                                 f"angle{point}": value})
            pd.DataFrame(tracking).to_csv(raw / f"{name}_mp tail tracking.txt", index=False, sep=" ")
            gap_stamp = int(cam.AbsoluteTime.iloc[-2_005])
            (raw / f"{name}_stim control.txt").write_text(
                f"Type Beg End\nCycle {gap_stamp} {gap_stamp + 200}\n"
            )
            intake = intake_recordings(raw, output, recording_ids=(record,))
            self.assertEqual(intake.completed, (record,), intake.failed)
            data = output / "Processed data" / record
            native_path = data / "frame_preprocessed_capture.parquet"
            native_path.write_bytes(b"existing native generation")
            def read_grid(batch_size, overwrite):
                result = build_corrected_preprocessing(output, record, experiment_name="allDelay",
                                                      batch_size=batch_size, overwrite=overwrite)
                return pd.read_parquet(result.frames_path, columns=[
                    "FrameID", CAPTURE_TIME, "SourceFrameLeft", "SourceFrameRight",
                    "SourceRightWeight", "angle0", "y1", "derivative_valid",
                ])
            grid = read_grid(1_071, False)
            pd.testing.assert_frame_equal(grid, read_grid(703, True), check_exact=True)
            self.assertEqual(native_path.read_bytes(), b"existing native generation")
            times = grid[CAPTURE_TIME].to_numpy()
            np.testing.assert_allclose(times, grid.FrameID.to_numpy() * (1_000 / 700),
                                       atol=1e-10, rtol=0)
            left = grid.SourceFrameLeft.to_numpy()
            right = grid.SourceFrameRight.to_numpy()
            weight = grid.SourceRightWeight.to_numpy()
            self.assertTrue(np.isin(left, available).all() and np.isin(right, available).all())
            self.assertTrue(np.isin(right - left, [0, 1]).all())
            self.assertTrue(((0 <= weight) & (weight <= 1)).all())
            self.assertGreater(np.count_nonzero((weight > 0) & (weight < 1)), 100)
            expected_time = fitted.offsets(left) + weight * (right - left) * fitted.cadence.interval_ms
            np.testing.assert_allclose(times, expected_time, rtol=0, atol=1e-8)
            expected_value = ((left - ids[0]) + weight * (right - left)) / 100_000
            np.testing.assert_allclose(grid.angle0, expected_value, atol=1e-7)
            np.testing.assert_allclose(grid.y1, expected_value, atol=1e-7)
            gaps = np.flatnonzero(np.diff(grid.FrameID) > 1)
            self.assertEqual(len(gaps), 1)
            self.assertFalse(grid.derivative_valid.iloc[gaps[0] + 1])
            ledger = pd.read_parquet(data / "grid700_stimulus_alignment.parquet")
            self.assertEqual(ledger.loc[ledger.edge.eq("onset"), "status"].item(), "tracking_gap")

    def test_truncated_camera_tail_aborts_intake_with_recording_identity(self):
        with tempfile.TemporaryDirectory() as root:
            location = Path(root)
            raw = location / "raw"
            raw.mkdir()
            name = "20221115_07_delay_blue-1_test_6dpf"
            camera_path = raw / f"{name}_cam.txt"
            camera_path.write_text("FrameID ElapsedTime AbsoluteTime\n10 0 1000\n11 1.4 1001\n12 2.8\n")
            columns = ["FrameID", "ElapsedTime", "AbsoluteTime"]
            with self.assertRaisesRegex(ValueError, "Malformed camera log .*AbsoluteTime"):
                list(_read_chunks(camera_path, "camera", _schema_for("camera", columns), 2, columns))
            (raw / f"{name}_stim control.txt").write_text("Type Beg End\nCycle 1000 1001\n")
            (raw / f"{name}_mp tail tracking.txt").write_text(
                "FrameID x0 y0 x1 y1 angle0 angle1\n10 0 0 1 1 0 0\n11 0 0 1 1 0 0\n"
            )
            result = intake_recordings(raw, location / "output", recording_ids=("20221115_07",))
            self.assertEqual(result.completed, ())
            self.assertEqual(result.failed[0][0], "20221115_07")
            self.assertIn("Malformed camera log", result.failed[0][1])
            self.assertFalse((location / "output/Processed data/20221115_07/camera.parquet").exists())

    def test_valid_silence_is_distinct_from_missing_detector_samples(self):
        frame = pd.DataFrame({
            "FrameID": [10, 11, 12], CAPTURE_EPOCH: [EPOCH] * 3, CAPTURE_TIME: [0., 1.2, 2.4],
            "FrameStep": [0, 1, 1], "DeltaTimeMs": [np.nan, 1.2, 1.2],
            **{column: [np.nan, 0., 0.] for column in CANDIDATE_COLUMNS},
        })
        movement = frame[["FrameID", CAPTURE_EPOCH, CAPTURE_TIME]].assign(
            valid=[False, True, True], moving=False, bout_id=0,
        )
        protocol = pd.DataFrame({"Type": ["Cycle"], "Beg": [EPOCH+1], "End": [EPOCH+2]})
        outcomes, coverage = aggregate_trial_outcomes(
            frame, movement, protocol, identity={"recording_id": "test"}, experiment_name="allDelay",
        )
        self.assertTrue(outcomes.movement_probability.eq(0).all())
        self.assertTrue(outcomes.conditional_intensity.isna().all())
        self.assertTrue(coverage.missing_reason.eq("no_detected_movement").all())

    def test_coarse_stimulus_epoch_leaves_relative_capture_products(self):
        with tempfile.TemporaryDirectory() as root:
            location = Path(root)
            raw, output = location / "raw", location / "output"
            raw.mkdir()
            name, record = "20221115_07_delay_blue-1_test_6dpf", "20221115_07"
            cam = camera().iloc[:CAPTURE_STARTUP_ROWS + 1000]
            cam.to_csv(raw / f"{name}_cam.txt", index=False, sep=" ")
            ids = cam.FrameID.to_numpy()
            tracking = {"FrameID": ids}
            for point in range(16):
                tracking.update({f"x{point}": point, f"y{point}": 0, f"angle{point}": 0})
            pd.DataFrame(tracking).to_csv(raw / f"{name}_mp tail tracking.txt", index=False, sep=" ")
            (raw / f"{name}_stim control.txt").write_text(
                "Type Beg End\nCycle 1.668522024E+12 1668522024400\n"
            )
            result = intake_recordings(raw, output, recording_ids=(record,))
            self.assertEqual(result.completed, (record,), result.failed)
            with self.assertRaisesRegex(CaptureAlignmentUnavailable, "stimulus_timestamp_precision_coarser_than_ms"):
                run_candidate_development_pipeline(output, (record,), analysis_id="coarse")
            data = output / "Processed data" / record
            self.assertTrue((data / "frame_activity_candidates-grid700.parquet").is_file())
            self.assertTrue((data / "movement_state_candidates-grid700.parquet").is_file())
            self.assertFalse((data / "candidate_temporal_outcomes-grid700.parquet").exists())
            self.assertFalse((data / "candidate-trial-outcomes-grid700.parquet").exists())
            ledger = pd.read_parquet(data / "grid700_stimulus_alignment.parquet")
            self.assertTrue(ledger["status"].eq("alignment_unavailable").all())
            self.assertTrue(ledger["capture_first_id"].isna().all())
            meta = json.loads((output / "Quality checks" / record / "grid700_preprocessing_summary.json").read_text())
            self.assertEqual(meta["capture_clock"]["alignment"]["status"], "unavailable")
