from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from classical_conditioning.analysis.cohort_outcomes import (
    build_analysis_eligibility,
    build_cohort_trial_outcomes,
    load_cohort_trial_outcomes,
    load_historical_grid_cohort,
)
from classical_conditioning.analysis.movement_state import (
    resolve_candidate_metric_source,
)
from classical_conditioning.analysis.inference.model_input import load_authenticated_trial_outcomes
from classical_conditioning.analysis.trial_outcomes import TRIAL_COUNT_POLICY, SHARED_DETECTOR_ID
from classical_conditioning.analysis.trial_outcomes import trial_outcome_settings_for_experiment
from classical_conditioning.artifacts import sha256_file
from classical_conditioning.config.trial_map import trial_map_sha256
from classical_conditioning.cohort import freeze_cohort_manifest, load_cohort_manifest, logical_cohort_hash
from classical_conditioning.exceptions import ArtifactIntegrityError, ConfigurationError


METRIC = "tail_length_weighted_angular_l1"


def reviewed_cohort() -> pd.DataFrame:
    common = {
        "behavioral_engagement": pd.NA,
        "behavioral_engagement_reason": pd.NA,
        "sensitivity_population_ids": [],
        "review_status": "approved",
        "reviewer": "reviewer",
        "reviewed_at": "2026-09-17T12:00:00Z",
    }
    return pd.DataFrame(
        [
            {
                **common,
                "experiment_id": "allDelay",
                "recording_id": "recording-a",
                "fish_id": "fish-a",
                "condition_id": "delay",
                "technical_valid": True,
                "technical_exclusion_reason": pd.NA,
                "primary_included": True,
                "source_qc_artifact_id": "qc-a",
            },
            {
                **common,
                "experiment_id": "allDelay",
                "recording_id": "recording-b",
                "fish_id": "fish-b",
                "condition_id": "control",
                "technical_valid": False,
                "technical_exclusion_reason": "tracking-failed",
                "primary_included": False,
                "source_qc_artifact_id": "qc-b",
            },
        ]
    )


def write_authenticated_trial_outcomes(
    project_dir: Path,
    recording_id: str,
    outcomes: pd.DataFrame,
    *,
    experiment: str = "allDelay",
    config: dict | None = None,
) -> None:
    route = resolve_candidate_metric_source(
        metric_recipe="tail-candidate-grid700"
    )
    outcomes_path = (
        project_dir / "Processed data" / recording_id / route.trial_outcomes_name
    )
    summary_path = (
        project_dir / "Quality checks" / recording_id / route.trial_summary_name
    )
    marker_path = (
        project_dir / "Metadata" / f"{recording_id}_{route.trial_marker_suffix}"
    )
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(outcomes), outcomes_path)
    digest = sha256_file(outcomes_path)
    summary = {
        "recipe": route.trial_recipe,
        "recording_id": recording_id,
        "experiment": experiment,
        "trial_map_sha256": trial_map_sha256(experiment),
        "inputs": {"tracking_support_version": SHARED_DETECTOR_ID, "trial_count_policy": TRIAL_COUNT_POLICY},
        "config": config or trial_outcome_settings_for_experiment(experiment),
        "artifacts": {"outcomes": {"sha256": digest}},
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    marker = {
        "status": "complete",
        "recipe": route.trial_recipe,
        "recording_id": recording_id,
        "artifact_sha256": {"outcomes": digest},
        "summary_sha256": sha256_file(summary_path),
    }
    marker_path.write_text(json.dumps(marker), encoding="utf-8")


def cohort_outcomes_fixture() -> pd.DataFrame:
    rows = []
    for trial in range(5, 9):
        rows.append(
            {
                "cohort_id": "paper",
                "cohort_hash": "abc",
                "experiment_id": "allDelay",
                "recording_id": "recording-a",
                "fish_id": "fish-a",
                "condition_id": "delay",
                "trial_id": f"fish-a:CS:{trial:03d}",
                "alignment": "CS",
                "trial_number": trial,
                "block_10_name": "Pre-train",
                "metric_id": METRIC,
                "baseline_valid_sample_count": 10,
                "response_valid_sample_count": 10,
                "baseline_total_activity": 2.0,
                "response_total_activity": 1.0,
                "baseline_conditional_intensity": 2.0,
                "conditional_intensity": 1.0,
            }
        )
    return pd.DataFrame(rows)


class AnalysisEligibilityTests(unittest.TestCase):
    def setUp(self):
        # The cohort fixtures model authenticated upstream artifacts. Recording
        # integration tests exercise _verify_inputs against real stage bytes.
        inputs = {"tracking_support_version": SHARED_DETECTOR_ID, "trial_count_policy": TRIAL_COUNT_POLICY}
        verifier = patch("classical_conditioning.analysis.trial_outcomes._verify_inputs",
                         return_value=(None, None, None, None, inputs, None))
        verifier.start()
        self.addCleanup(verifier.stop)

    def test_existing_native_cohort_is_readable_only_by_its_explicit_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project = Path(temporary_directory)
            freeze_cohort_manifest(project, reviewed_cohort(), cohort_id="paper", policy_id="technical")
            cohort_hash = logical_cohort_hash(load_cohort_manifest(project, "paper"))
            outputs = project / "Processed data" / "Cohorts" / "paper"
            qc = project / "Quality checks"
            meta = project / "Metadata"
            source = project / "Processed data" / "recording-a"
            source.mkdir(parents=True)
            (qc / "recording-a").mkdir(parents=True)
            trial = "candidate-trial-outcomes-capture"
            cohort = "cohort-trial-outcomes-capture"
            metric_recipe = "tail-candidate-capture"
            rows = cohort_outcomes_fixture().assign(cohort_hash=cohort_hash)
            rows.to_parquet(source / f"{trial}.parquet")
            rows.to_parquet(outputs / f"{cohort}.parquet")
            pd.DataFrame({"fish_id": ["fish-a", "fish-b"]}).to_parquet(outputs / "cohort-sample-flow-capture.parquet")
            source_hash = sha256_file(source / f"{trial}.parquet")
            source_summary = qc / "recording-a" / f"{trial}_summary.json"
            source_summary.write_text(json.dumps({
                "recipe": trial, "experiment": "allDelay", "artifacts": {"outcomes": {"sha256": source_hash}},
                "trial_map_sha256": trial_map_sha256("allDelay"), "config": trial_outcome_settings_for_experiment("allDelay"),
            }))
            (meta / f"recording-a_{trial}_complete.json").write_text(json.dumps({
                "status": "complete", "recipe": trial, "recording_id": "recording-a",
                "artifact_sha256": {"outcomes": source_hash}, "summary_sha256": sha256_file(source_summary),
            }))
            summary_path = qc / "Cohorts" / "paper" / f"{cohort}_summary.json"
            identity = {"cohort_id": "paper", "cohort_hash": cohort_hash, "recipe": cohort}
            summary_path.write_text(json.dumps({**identity, "metric_recipe": metric_recipe,
                "inputs": {"recording-a": {"recipe": trial, "sha256": source_hash}}}))
            (meta / f"paper_{cohort}_complete.json").write_text(json.dumps({
                **identity, "status": "complete", "summary_sha256": sha256_file(summary_path),
                "artifact_sha256": {"outcomes": sha256_file(outputs / f"{cohort}.parquet"),
                                    "sample_flow": sha256_file(outputs / "cohort-sample-flow-capture.parquet")},
            }))
            loaded, _ = load_cohort_trial_outcomes(project, "paper", metric_recipe=metric_recipe)
            self.assertEqual(list(loaded.trial_number), list(rows.trial_number))
            with self.assertRaises(FileNotFoundError):
                load_cohort_trial_outcomes(project, "paper")
            with self.assertRaisesRegex(ConfigurationError, "producing revision"):
                build_cohort_trial_outcomes(project, cohort_id="paper", metric_recipe=metric_recipe, overwrite=True)
    def test_cohort_boundary_excludes_fish_once_and_preserves_flow(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)
            freeze_cohort_manifest(
                project_dir,
                reviewed_cohort(),
                cohort_id="paper",
                policy_id="technical-policy",
            )
            outcomes = cohort_outcomes_fixture().drop(
                columns=["cohort_id", "cohort_hash"]
            )
            write_authenticated_trial_outcomes(
                project_dir, "recording-a", outcomes
            )

            result = build_cohort_trial_outcomes(
                project_dir,
                cohort_id="paper",
            )
            loaded, summary = load_cohort_trial_outcomes(project_dir, "paper")
            flow = pq.read_table(result.sample_flow_path).to_pandas()

            self.assertEqual(set(loaded["fish_id"]), {"fish-a"})
            self.assertEqual(summary["fish_count"], 1)
            self.assertEqual(set(flow["fish_id"]), {"fish-a", "fish-b"})
            excluded = flow.loc[flow["fish_id"] == "fish-b"].iloc[0]
            self.assertEqual(excluded["disposition"], "excluded_without_outcomes")

    def test_loader_rejects_old_trace_response_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)
            write_authenticated_trial_outcomes(
                project_dir,
                "recording-a",
                cohort_outcomes_fixture().drop(columns=["cohort_id", "cohort_hash"]),
                experiment="all3sTrace",
                config=trial_outcome_settings_for_experiment("allDelay"),
            )
            with self.assertRaises(ArtifactIntegrityError):
                load_authenticated_trial_outcomes(project_dir, ("recording-a",))

    def test_intact_earlier_grid_cohort_requires_explicit_historical_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            freeze_cohort_manifest(project, reviewed_cohort(), cohort_id="paper", policy_id="technical")
            rows = cohort_outcomes_fixture().drop(columns=["cohort_id", "cohort_hash"])
            write_authenticated_trial_outcomes(project, "recording-a", rows)
            cohort = build_cohort_trial_outcomes(project, cohort_id="paper")
            route = resolve_candidate_metric_source(metric_recipe="tail-candidate-grid700")
            summary_path = project / "Quality checks" / "recording-a" / route.trial_summary_name
            marker_path = project / "Metadata" / f"recording-a_{route.trial_marker_suffix}"
            source = json.loads(summary_path.read_bytes())
            source["inputs"].pop("tracking_support_version")
            source["inputs"].pop("trial_count_policy")
            summary_path.write_text(json.dumps(source), encoding="utf-8")
            marker = json.loads(marker_path.read_bytes())
            marker["summary_sha256"] = sha256_file(summary_path)
            marker_path.write_text(json.dumps(marker), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactIntegrityError, "Stale detector/vigor"):
                load_cohort_trial_outcomes(project, "paper")
            with self.assertRaisesRegex(ArtifactIntegrityError, "Stale detector/vigor"):
                load_authenticated_trial_outcomes(project, ("recording-a",))
            historical, _ = load_historical_grid_cohort(
                project, "paper", summary_sha256=sha256_file(cohort.summary_path))
            self.assertEqual(historical.trial_number.tolist(), rows.trial_number.tolist())

    def test_cohort_loader_rejects_stale_source_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_dir = Path(temporary_directory)
            freeze_cohort_manifest(
                project_dir, reviewed_cohort(), cohort_id="paper",
                policy_id="technical-policy",
            )
            write_authenticated_trial_outcomes(
                project_dir, "recording-a",
                cohort_outcomes_fixture().drop(columns=["cohort_id", "cohort_hash"]),
            )
            build_cohort_trial_outcomes(project_dir, cohort_id="paper")
            route = resolve_candidate_metric_source(metric_recipe="tail-candidate-grid700")
            summary_path = (
                project_dir / "Quality checks" / "recording-a" / route.trial_summary_name
            )
            source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            source_summary["config"] = trial_outcome_settings_for_experiment("all3sTrace")
            summary_path.write_text(json.dumps(source_summary), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactIntegrityError, "stale source settings"):
                load_cohort_trial_outcomes(project_dir, "paper")

    def test_eligibility_preserves_rows_and_names_reasons(self) -> None:
        outcomes = cohort_outcomes_fixture()
        outcomes.loc[0, "baseline_conditional_intensity"] = 0.0
        outcomes.loc[1, "conditional_intensity"] = np.nan
        outcomes.loc[2, "baseline_valid_sample_count"] = 0

        result = build_analysis_eligibility(
            outcomes,
            metric_id=METRIC,
            outcome_id="total-activity",
        )

        self.assertEqual(len(result), len(outcomes))
        self.assertEqual(
            result.loc[0, "ineligible_reason"], "nonpositive_ratio_baseline"
        )
        self.assertEqual(result.loc[1, "ineligible_reason"], "nonfinite_response")
        self.assertEqual(result.loc[2, "ineligible_reason"], "missing_baseline_window")
        self.assertTrue(result.loc[3, "eligible"])

    def test_conditional_intensity_has_named_no_bout_reason(self) -> None:
        outcomes = cohort_outcomes_fixture()
        outcomes.loc[0, "conditional_intensity"] = np.nan

        result = build_analysis_eligibility(
            outcomes,
            metric_id=METRIC,
            outcome_id="conditional-intensity",
        )

        self.assertEqual(
            result.loc[0, "ineligible_reason"],
            "conditional_intensity_undefined_no_bout",
        )

    def test_conditional_intensity_rejects_nonpositive_values(self) -> None:
        outcomes = cohort_outcomes_fixture()
        outcomes.loc[0, "conditional_intensity"] = 0.0

        result = build_analysis_eligibility(
            outcomes,
            metric_id=METRIC,
            outcome_id="conditional-intensity",
        )

        self.assertEqual(
            result.loc[0, "ineligible_reason"],
            "nonpositive_conditional_intensity",
        )


if __name__ == "__main__":
    unittest.main()
