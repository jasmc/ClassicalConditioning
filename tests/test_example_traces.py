from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.exceptions import ArtifactIntegrityError, ConfigurationError
from classical_conditioning.artifacts import sha256_file
from classical_conditioning.cli import build_parser, main
from classical_conditioning.figures.example_traces import (
    build_example_trace_figure,
    prepare_example_trace_data,
    render_example_trace_figure,
)
from classical_conditioning.figures.export import FigureMode
from classical_conditioning.preprocessing.frame_clock import event_alignment

METRIC = "legacy_distal_angular_speed"
METRIC_COLUMN = "legacy_distal_angular_speed_rad_per_ms"


def example_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    times = np.array([-2, -1, 0, 1, 10, 11], dtype=np.int64) * 1000
    absolute = np.concatenate((100_000 + times, 200_000 + times))
    frame_id = np.arange(len(absolute), dtype=np.int64)
    corrected = pd.DataFrame({
        "FrameID": frame_id,
        "AbsoluteTime": absolute,
        "angle0": [0.1, 0.1, 0.3, 0.5, 0.2, 0.1] * 2,
        "angle1": [0.1, 0.1, 0.2, 0.3, 0.1, 0.1] * 2,
    })
    metrics = pd.DataFrame({
        "FrameID": frame_id,
        "AbsoluteTime": absolute,
        METRIC_COLUMN: np.arange(1, len(absolute) + 1, dtype=float),
    })
    protocol = pd.DataFrame({
        "Type": ["Cycle", "Reinforcer", "Cycle", "Reinforcer"],
        "Beg": [100_000, 109_000, 200_000, 209_000],
        "End": [110_000, 109_100, 210_000, 209_100],
    })
    return corrected, metrics, protocol




def _all_bout_state(metrics):
    clock_columns = [
        column for column in ("FrameID", "AbsoluteTime", "CaptureTimeMs", "CaptureEpochMs")
        if column in metrics
    ]
    return metrics[clock_columns].assign(valid=True, moving=True, bout_id=1)


def us_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corrected, metrics, protocol = example_inputs()
    corrected["frame_valid"] = True
    epoch = 1_700_000_000_000
    for frame in (corrected, metrics):
        frame["CaptureTimeMs"] = frame["AbsoluteTime"].astype(float)
        frame.loc[3, "CaptureTimeMs"] += 0.25
        frame["CaptureEpochMs"] = epoch
        frame["AbsoluteTime"] += epoch
    protocol = pd.concat([
        protocol.loc[protocol["Type"].eq("Cycle")],
        pd.DataFrame({
            "Type": ["Reinforcer"] * 3,
            "Beg": [211_000, 100_000, 209_000],
            "End": [211_100, 100_500, 209_100],
        }),
    ], ignore_index=True)
    protocol[["Beg", "End"]] += epoch
    return corrected, metrics, protocol


class ExampleTraceTests(unittest.TestCase):
    def test_selected_trials_pair_angle_and_vigor_on_the_same_frames(self) -> None:
        corrected, metrics, protocol = example_inputs()
        frames, events = prepare_example_trace_data(
            corrected, metrics, protocol,
            trial_numbers=(2, 1), metric_id=METRIC, tail_point=1,
            window_s=(-3, 12),
         movement_state=_all_bout_state(metrics),)
        self.assertEqual(frames["Trial number"].drop_duplicates().tolist(), [2, 1])
        second = frames.loc[frames["Trial number"].eq(2)]
        self.assertEqual(second["FrameID"].tolist(), list(range(6, 12)))
        self.assertEqual(second["Time relative to CS onset (s)"].tolist(),
                         [-2, -1, 0, 1, 10, 11])
        self.assertAlmostEqual(float(second["Tail angle (rad)"].iloc[0]), 0)
        self.assertAlmostEqual(float(second["Tail angle (rad)"].iloc[3]), 0.6)
        self.assertEqual(second["Vigor"].tolist(), [7, 8, 9, 10, 11, 12])
        actual_us = events.loc[events["Event"].eq("actual US onset")]
        self.assertEqual(actual_us["Time (s)"].tolist(), [9, 9])

    def test_rejects_mismatched_frames_and_unavailable_trials(self) -> None:
        corrected, metrics, protocol = example_inputs()
        metrics.loc[0, "FrameID"] = 99
        with self.assertRaisesRegex(Exception, "do not align"):
            prepare_example_trace_data(
                corrected, metrics, protocol,
                trial_numbers=(1,), metric_id=METRIC, tail_point=1,
             movement_state=_all_bout_state(metrics),)
        metrics.loc[0, "FrameID"] = 0
        with self.assertRaisesRegex(Exception, "outside the recording"):
            prepare_example_trace_data(
                corrected, metrics, protocol,
                trial_numbers=(3,), metric_id=METRIC, tail_point=1,
             movement_state=_all_bout_state(metrics),)

    def test_adjacent_frames_may_share_a_millisecond_timestamp(self) -> None:
        corrected, metrics, protocol = example_inputs()
        corrected.loc[1, "AbsoluteTime"] = corrected.loc[0, "AbsoluteTime"]
        metrics.loc[1, "AbsoluteTime"] = corrected.loc[1, "AbsoluteTime"]
        frames, _ = prepare_example_trace_data(
            corrected, metrics, protocol,
            trial_numbers=(1,), metric_id=METRIC, tail_point=1,
         movement_state=_all_bout_state(metrics),)
        self.assertEqual(frames["FrameID"].iloc[:2].tolist(), [0, 1])

    def test_figure_and_cli_keep_user_selected_trial_order(self) -> None:
        corrected, metrics, protocol = example_inputs()
        frames, events = prepare_example_trace_data(
            corrected, metrics, protocol,
            trial_numbers=(2, 1), metric_id=METRIC, tail_point=1,
         movement_state=_all_bout_state(metrics),)
        figure, panel_ids, mappings = render_example_trace_figure(
            frames, events, trial_numbers=(2, 1),
            metric_id=METRIC, window_s=(-20, 20),
        )
        try:
            self.assertEqual(panel_ids, ["C_trial_2", "D_trial_2", "C_trial_1", "D_trial_1"])
            self.assertEqual(len(figure.axes), 4)
            self.assertEqual(
                figure.axes[0].lines[0].get_xdata().tolist(),
                figure.axes[1].lines[0].get_xdata().tolist(),
            )
            self.assertEqual(mappings["trace__d_trial_2"]["metric_id"], METRIC)
        finally:
            plt.close(figure)
        args = build_parser().parse_args([
            "figure-example-traces", "--project-dir", "/tmp/project",
            "--recording-id", "fish-1", "--experiment", "allDelay",
            "--trial", "2", "--trial", "1", "--metric", METRIC,
        ])
        self.assertEqual(args.trial, [2, 1])
        self.assertEqual(args.alignment, "CS")

    def test_us_alignment_uses_chronological_pulse_identity_and_requested_order(self) -> None:
        corrected, metrics, protocol = us_inputs()
        for frame in (corrected, metrics):
            frame.loc[11, "FrameID"] = 13
        movement = _all_bout_state(metrics)
        movement.loc[2, "moving"] = False
        movement.loc[3, "valid"] = False
        frames, events = prepare_example_trace_data(
            corrected, metrics, protocol, trial_numbers=(3, 1), metric_id=METRIC,
            tail_point=1, window_s=(-2, 2), movement_state=movement, alignment="US",
        )
        identity = "US event number"
        time = "Time relative to US onset (s)"
        self.assertEqual(frames[identity].drop_duplicates().tolist(), [3, 1])
        terminal = frames.loc[frames[identity].eq(3)]
        self.assertEqual(terminal["FrameID"].tolist(), [10, 13])
        self.assertEqual(terminal[time].tolist(), [-1, 0])
        first = frames.loc[frames[identity].eq(1)]
        self.assertEqual(first["FrameID"].tolist(), [0, 1, 2, 3])
        np.testing.assert_allclose(first[time], [-2, -1, 0, 1.00025])
        np.testing.assert_allclose(first["Tail angle (rad)"], [0, 0, 0.3, 0.6])
        np.testing.assert_allclose(first["Vigor"], [1, 2, np.nan, np.nan])
        self.assertEqual(
            events.loc[events["Event"].eq("actual US onset"), "Time (s)"].tolist(),
            [0, 0],
        )
        offsets = events.loc[events["Event"].eq("actual US offset")]
        self.assertEqual(offsets[[identity, "Time (s)"]].values.tolist(), [[1, 0.5]])

        figure, panels, mappings = render_example_trace_figure(
            frames, events, trial_numbers=(3, 1), metric_id=METRIC,
            window_s=(-2, 2), alignment="US",
        )
        try:
            self.assertEqual(panels, ["C_us_3", "D_us_3", "C_us_1", "D_us_1"])
            self.assertEqual(figure.axes[2].get_xlabel(), time)
            self.assertEqual(figure.axes[0].get_xlim(), (-2, 2))
            np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), [-1, np.nan, 0])
            for left, right in zip(figure.axes[::2], figure.axes[1::2]):
                np.testing.assert_array_equal(left.lines[0].get_xdata(), right.lines[0].get_xdata())
                self.assertEqual(mappings[left.lines[0].get_gid()]["x_field"], time)
        finally:
            plt.close(figure)

    def test_us_alignment_requires_movement_and_onset_support(self) -> None:
        corrected, metrics, protocol = us_inputs()
        options = dict(trial_numbers=(3,), metric_id=METRIC, tail_point=1, alignment="US")
        with self.assertRaisesRegex(ConfigurationError, "movement state"):
            prepare_example_trace_data(corrected, metrics, protocol, **options)

        historical_corrected, historical_metrics, historical_protocol = example_inputs()
        with self.assertRaisesRegex(ConfigurationError, "measured capture"):
            prepare_example_trace_data(
                historical_corrected, historical_metrics, historical_protocol,
                movement_state=_all_bout_state(historical_metrics), **options,
            )

        movement = _all_bout_state(metrics)
        late = protocol["Beg"].idxmax()
        protocol.loc[late, ["Beg", "End"]] += 500
        with self.assertRaisesRegex(ConfigurationError, "US.*3.*(support|after_support)"):
            prepare_example_trace_data(
                corrected, metrics, protocol, movement_state=movement, **options,
            )

    def test_us_alignment_with_missing_angle_baseline_preserves_bout_vigor(self) -> None:
        corrected, metrics, protocol = us_inputs()
        corrected.loc[0, "angle1"] = np.nan
        corrected.loc[1, "frame_valid"] = False
        frames, _ = prepare_example_trace_data(
            corrected, metrics, protocol, trial_numbers=(1,), metric_id=METRIC,
            tail_point=1, window_s=(-2, 2), movement_state=_all_bout_state(metrics), alignment="US",
        )
        self.assertEqual(frames["FrameID"].tolist(), [0, 1, 2, 3])
        self.assertTrue(frames["Tail angle (rad)"].isna().all())
        self.assertEqual(frames["Vigor"].tolist(), [1, 2, 3, 4])

    def test_static_builder_exports_both_columns_with_provenance(self) -> None:
        corrected, metrics, protocol = us_inputs()
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            root = project / "Processed data" / "fish-1"
            root.mkdir(parents=True)
            corrected_path = root / "frame_preprocessed_grid700.parquet"
            metrics_path = root / "frame_activity_candidates-grid700.parquet"
            protocol_path = root / "stimulus_events.parquet"
            quality = project / "Quality checks" / "fish-1"
            quality.mkdir(parents=True)
            (quality / "candidate-grid700_activity_summary.json").write_text("{}", encoding="utf-8")
            movement_path = root / "movement_state_candidates-grid700.parquet"
            _all_bout_state(metrics).to_parquet(movement_path, index=False)
            for path, frame in (
                (corrected_path, corrected), (metrics_path, metrics),
                (protocol_path, protocol),
            ):
                pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
            alignment_path = root / "grid700_stimulus_alignment.parquet"
            ledger = event_alignment(
                protocol, corrected["FrameID"].to_numpy(), corrected["CaptureTimeMs"].to_numpy(),
                int(corrected["CaptureEpochMs"].iloc[0]),
                cs_baseline_start_ms=-500, cs_response_end_ms=None,
            )
            second_pulse = ledger["type"].eq("Reinforcer") & ledger["event"].eq(2)
            ledger.loc[second_pulse & ledger["edge"].eq("end"), "status"] = "tracking_gap"
            ledger.to_parquet(alignment_path, index=False)
            receipt = {"path": str(alignment_path), "sha256": sha256_file(alignment_path)}
            clock = {"alignment": receipt}
            with (
                patch("classical_conditioning.figures.example_traces._verify_movement"),
                patch("classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames.verify_capture_metric_clock",
                      return_value=clock),
                patch("classical_conditioning.figures.example_traces._verify_corrected_preprocess"),
                patch("classical_conditioning.figures.example_traces._verify_metrics"),
                patch("classical_conditioning.figures.example_traces.load_and_verify_source_manifest",
                      return_value=(None, {"protocol": {"sha256": sha256_file(protocol_path)}}, None)),
            ):
                result = build_example_trace_figure(
                    project, "fish-1", trial_numbers=(2, 1),
                    metric_id=METRIC, experiment="allDelay",
                    tail_point=1, mode=FigureMode.STATIC,
                )
                cli_arguments = [
                    "figure-example-traces", "--project-dir", str(project), "--recording-id", "fish-1",
                    "--experiment", "allDelay", "--metric", METRIC, "--tail-point", "1",
                    "--alignment", "US", "--trial", "2", "--trial", "1",
                    "--window-start", "-2", "--window-end", "2",
                ]
                with patch("builtins.print"):
                    main(cli_arguments)
                us_sidecars = list(result.sidecar.parent.glob("example-traces-grid700_us_*.json"))
                self.assertEqual(len(us_sidecars), 1)
                self.assertNotEqual(us_sidecars[0], result.sidecar)
                us_sidecar = json.loads(us_sidecars[0].read_text(encoding="utf-8"))
                second_onset = second_pulse & ledger["edge"].eq("onset")
                ledger.loc[second_onset, "status"] = "tracking_gap"
                ledger.to_parquet(alignment_path, index=False)
                with self.assertRaisesRegex(ArtifactIntegrityError, "Grid alignment changed"):
                    main(cli_arguments)
                clock["alignment"] = {"path": str(alignment_path), "sha256": sha256_file(alignment_path)}
                with self.assertRaisesRegex(ConfigurationError, "US 2.*tracking_gap"):
                    main(cli_arguments)

                ledger = ledger.loc[~second_onset].copy()
                ledger.to_parquet(alignment_path, index=False)
                clock["alignment"] = {"path": str(alignment_path), "sha256": sha256_file(alignment_path)}
                with self.assertRaisesRegex(ConfigurationError, "US 2.*missing_onset"):
                    main(cli_arguments)

                ledger.loc[ledger["type"].eq("Cycle") & ledger["event"].eq(1), "status"] = "tracking_gap"
                ledger.to_parquet(alignment_path, index=False)
                clock["alignment"] = {"path": str(alignment_path), "sha256": sha256_file(alignment_path)}
                with self.assertRaisesRegex(ConfigurationError, "CS 1.*tracking_gap"):
                    build_example_trace_figure(
                        project, "fish-1", trial_numbers=(1,), metric_id=METRIC,
                        experiment="allDelay", tail_point=1, mode=FigureMode.STATIC,
                    )
            self.assertTrue(result.outputs[0].is_file())
            self.assertTrue(result.outputs[0].name.startswith(f"example-traces-grid700_{METRIC}_2-1."))
            sidecar = json.loads(result.sidecar.read_text(encoding="utf-8"))
            self.assertIn("trace__c_trial_2", sidecar["artist_registry"])
            self.assertIn("trace__d_trial_1", sidecar["artist_registry"])
            self.assertEqual(len(sidecar["input_artifacts"]), 5)
            self.assertIn(receipt, sidecar["input_artifacts"])
            self.assertEqual(us_sidecar["input_artifacts"], sidecar["input_artifacts"])
            self.assertIn("--alignment US", us_sidecar["reproduction_snippet"])
            self.assertIn("--trial 2 --trial 1", us_sidecar["reproduction_snippet"])
            self.assertIn("trace__c_us_2", us_sidecar["artist_registry"])
            self.assertIn("trace__d_us_1", us_sidecar["artist_registry"])
            self.assertEqual(us_sidecar["analysis_identity"]["alignment"], "US")
            self.assertEqual(us_sidecar["analysis_identity"]["event_numbers"], [2, 1])
            second_us, first_us = us_sidecar["analysis_identity"]["events"]
            self.assertEqual(second_us["logged_onset_ms"], 1_700_000_209_000)
            self.assertEqual(second_us["logged_end_ms"], 1_700_000_209_100)
            self.assertEqual(second_us["offset_status"], "tracking_gap")
            self.assertFalse(second_us["offset_rendered"])
            self.assertTrue(first_us["offset_rendered"])


if __name__ == "__main__":
    unittest.main()
