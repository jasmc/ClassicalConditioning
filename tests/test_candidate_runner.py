from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from classical_conditioning.analysis import candidate_runner, candidate_verification, metric_comparison
from classical_conditioning.analysis.candidate_runner import (
    CORRECTED_RUNNER_RECIPE_ID,
    _verify_movement,
    run_candidate_development_pipeline,
)
from classical_conditioning.analysis.movement_state import resolve_candidate_metric_source
from classical_conditioning.artifacts import sha256_file
from classical_conditioning.cli import build_parser
from classical_conditioning.config.trial_map import trial_map_sha256
from classical_conditioning.exceptions import ArtifactIntegrityError


class CandidateVerificationTests(unittest.TestCase):
    def test_runner_keeps_shared_verifiers_and_recipe(self):
        self.assertIs(candidate_runner._verify_temporal, candidate_verification._verify_temporal)
        self.assertIs(
            candidate_runner._verify_single_artifact, candidate_verification._verify_single_artifact
        )
        self.assertEqual(candidate_runner.METRIC_RECIPE_ID, "tail-candidate-grid700")

    def test_comparison_requires_upstream_verification_for_grid_only(self):
        project = Path("synthetic")
        for recipe in ("tail-candidate-grid700", "tail-candidate-corrected", "tail-candidate-development"):
            source = resolve_candidate_metric_source(metric_recipe=recipe)
            identity = {"recording_id": "fish", "recipe": source.temporal_recipe}
            summary = {
                **identity,
                "artifact": {"sha256": "profiles"},
                "experiment": "allDelay",
                "trial_map_sha256": trial_map_sha256("allDelay"),
            }
            marker = {
                **identity, "status": "complete",
                "profiles_sha256": "profiles", "summary_sha256": "summary",
            }
            with (
                self.subTest(recipe=recipe),
                patch.object(Path, "is_file", return_value=True),
                patch.object(Path, "read_text", side_effect=[json.dumps(summary), json.dumps(marker)]),
                patch.object(Path, "stat", return_value=SimpleNamespace(st_size=1, st_mtime_ns=2)),
                patch.object(metric_comparison, "sha256_file", side_effect=["profiles", "summary"]),
                patch.object(
                    candidate_verification, "_verify_temporal",
                    side_effect=ArtifactIntegrityError("Stale capture alignment"),
                ) as verify,
            ):
                if recipe == "tail-candidate-grid700":
                    with self.assertRaisesRegex(ArtifactIntegrityError, "Stale capture alignment"):
                        metric_comparison._verify_temporal_profiles(project, "fish", source)
                    verify.assert_called_once_with(project, "fish", "allDelay", source)
                else:
                    result = metric_comparison._verify_temporal_profiles(project, "fish", source)
                    self.assertEqual(result.digest, "profiles")
                    verify.assert_not_called()


class CandidateRunnerTests(unittest.TestCase):
    def setUp(self):
        # These orchestration tests mock all data stages. Supply the new
        # diagnostic stage too; real intake/audit coverage lives separately.
        def audit(project_dir, recording_id, **kwargs):
            target = project_dir / "Quality checks" / recording_id / "protocol_verification.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"status": "warn"}))
            return {"status": "warn"}
        self.preprocess = self.enterContext(patch(
            "classical_conditioning.analysis.candidate_runner.build_corrected_preprocessing"))
        self.enterContext(patch(
            "classical_conditioning.analysis.candidate_runner._verify_corrected_preprocess",
            return_value="verified-capture-clock"))
        self.protocol_audit = self.enterContext(patch(
            "classical_conditioning.analysis.candidate_runner.verify_recording_protocol",
            side_effect=audit))

    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_comparison",
        return_value="comparison-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_temporal",
        return_value="temporal-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_trial_outcomes",
        return_value="trial-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_movement",
        return_value="movement-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_metrics",
        return_value="metric-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_metric_comparison"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_temporal_profiles"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_trial_outcomes"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_movement_state"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_activity_metrics_from_corrected"
    )
    def test_runs_each_recording_then_one_cohort_comparison(
        self,
        mock_metrics,
        mock_movement,
        mock_trial,
        mock_temporal,
        mock_comparison,
        mock_verify_metrics,
        mock_verify_movement,
        mock_verify_trial,
        mock_verify_temporal,
        mock_verify_comparison,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)

            result = run_candidate_development_pipeline(
                project_dir,
                ["recording-a", "recording-b"],
                analysis_id="candidate-a",
            )

            self.assertEqual(self.preprocess.call_count, 2)
            self.assertEqual(mock_metrics.call_count, 2)
            self.assertEqual(mock_movement.call_count, 2)
            self.assertEqual(mock_temporal.call_count, 2)
            self.assertEqual(mock_trial.call_count, 2)
            self.assertEqual(mock_comparison.call_count, 1)
            self.assertEqual(self.protocol_audit.call_count, 2)
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertFalse(manifest["paper_approved"])
            self.assertEqual(
                manifest["recording_ids"],
                ["recording-a", "recording-b"],
            )
            self.assertEqual(len(manifest["blocked_next_steps"]), 5)

    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_comparison",
        return_value="comparison-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_temporal",
        return_value="temporal-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_trial_outcomes",
        return_value="trial-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_movement",
        return_value="movement-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner._verify_metrics",
        return_value="metric-marker",
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_metric_comparison"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_temporal_profiles"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_trial_outcomes"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_movement_state"
    )
    @patch(
        "classical_conditioning.analysis.candidate_runner.build_candidate_activity_metrics_from_corrected"
    )
    def test_resume_verifies_markers_without_rebuilding(
        self,
        mock_metrics,
        mock_movement,
        mock_trial,
        mock_temporal,
        mock_comparison,
        mock_verify_metrics,
        mock_verify_movement,
        mock_verify_trial,
        mock_verify_temporal,
        mock_verify_comparison,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)
            metadata = project_dir / "Metadata"
            metadata.mkdir()
            for name in (
                "recording-a_grid700-preprocess_complete.json",
                "recording-a_candidate-grid700_complete.json",
                "recording-a_movement-candidate-grid700_complete.json",
                "recording-a_candidate-temporal-outcomes-grid700_complete.json",
                "recording-a_candidate-trial-outcomes-grid700_complete.json",
                "candidate-a_candidate-metric-comparison-grid700_complete.json",
            ):
                (metadata / name).write_text("{}", encoding="utf-8")

            result = run_candidate_development_pipeline(
                project_dir,
                ["recording-a"],
                analysis_id="candidate-a",
            )

            self.assertEqual(self.preprocess.call_count, 0)
            self.assertEqual(mock_metrics.call_count, 0)
            self.assertEqual(mock_movement.call_count, 0)
            self.assertEqual(mock_temporal.call_count, 0)
            self.assertEqual(mock_trial.call_count, 0)
            self.assertEqual(mock_comparison.call_count, 0)
            self.assertEqual(
                result.step_status["recording-a"],
                {
                    "protocol-verification": "warn",
                    "grid700-preprocess": "existing",
                    "activity-metrics": "existing",
                    "movement-state": "existing",
                    "temporal-profiles": "existing",
                    "trial-outcomes": "existing",
                },
            )

    def test_cli_exposes_candidate_runner(self) -> None:
        args = build_parser().parse_args(
            [
                "candidate-runner",
                "--project-dir",
                "paper",
                "--recording-id",
                "recording-a",
                "--analysis-id",
                "candidate-a",
            ]
        )

        self.assertEqual(args.recipe, CORRECTED_RUNNER_RECIPE_ID)
        self.assertEqual(args.recording_id, ["recording-a"])

    def test_cli_exposes_capture_candidate_runner(self) -> None:
        args = build_parser().parse_args(
            [
                "candidate-runner",
                "--project-dir",
                "paper",
                "--recording-id",
                "recording-a",
                "--analysis-id",
                "candidate-corrected",
                "--recipe",
                "candidate-grid700-runner",
            ]
        )

        self.assertEqual(args.recipe, CORRECTED_RUNNER_RECIPE_ID)

    def test_cli_rejects_arrival_time_runner(self) -> None:
        for recipe in ("candidate-development-runner", "candidate-corrected-runner"):
            with self.subTest(recipe=recipe), self.assertRaises(SystemExit):
                build_parser().parse_args([
                    "candidate-runner", "--project-dir", "paper",
                    "--recording-id", "recording-a", "--analysis-id", "benchmark",
                    "--recipe", recipe,
                ])

    def test_resume_rejects_stale_cross_stage_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)
            recording_id = "recording-a"
            processed = project_dir / "Processed data" / recording_id
            quality = project_dir / "Quality checks" / recording_id
            metadata = project_dir / "Metadata"
            processed.mkdir(parents=True)
            quality.mkdir(parents=True)
            metadata.mkdir(parents=True)

            movement_path = processed / "movement_state_candidates-grid700.parquet"
            movement_path.write_bytes(b"movement")
            movement_hash = sha256_file(movement_path)
            movement_summary = quality / "movement-candidate-grid700_summary.json"
            movement_summary.write_text(
                json.dumps(
                    {
                        "recipe": "movement-candidate-grid700",
                        "recording_id": recording_id,
                        "capture_clock": "fixture",
                        "artifact": {"sha256": movement_hash},
                        "inputs": {
                            "candidate_metrics": {"sha256": "stale-metric"}
                        },
                    }
                ),
                encoding="utf-8",
            )
            (
                metadata / f"{recording_id}_movement-candidate-grid700_complete.json"
            ).write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "recipe": "movement-candidate-grid700",
                        "recording_id": recording_id,
                        "movement_sha256": movement_hash,
                        "summary_sha256": sha256_file(movement_summary),
                    }
                ),
                encoding="utf-8",
            )
            (
                metadata / f"{recording_id}_candidate-grid700_complete.json"
            ).write_text(
                json.dumps({"metrics_sha256": "current-metric"}),
                encoding="utf-8",
            )

            (quality / "candidate-grid700_activity_summary.json").write_text(json.dumps({"capture_clock": "fixture"}))
            with self.assertRaisesRegex(ArtifactIntegrityError, "stale"):
                _verify_movement(project_dir, recording_id)


if __name__ == "__main__":
    unittest.main()
