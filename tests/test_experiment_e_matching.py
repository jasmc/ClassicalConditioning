"""Experiment E uses the assigned dose for both independent recording blocks."""

from itertools import combinations
import unittest

from classical_conditioning.config.experiments import matched_condition_pair, resolve_condition
from classical_conditioning.config.spaced_delay import ASSIGNED_DOSE_MG_L
from classical_conditioning.exceptions import ConfigurationError
from tests.test_drug_matching import check, spaced
from tests.test_protocol_verification import codes


class ExperimentEMatchingTests(unittest.TestCase):
    def test_only_same_dose_control_delay_pairs_in_the_requested_block(self):
        assignments = {
            "controlspacednopuromycin": 0, "delayspacednopuromycin": 0,
            "controlspacedpuromycin": 5, "delayspacedpuromycin": 5,
        }
        expected = {f"{arm}-{block}": dose for block in (1, 2)
                    for arm, dose in assignments.items()}
        self.assertEqual(ASSIGNED_DOSE_MG_L, expected)
        universe = set(expected) | {"unknown", "control", "delay", "tracepuromycin",
                                    "controlspacedpuromycin-3", "delayspacedpuromycin-3"}
        for block in (1, 2):
            experiment = f"delaySpacedPuromycin5mg-{block}"
            valid = [(f"controlspaced{dose}-{block}", f"delayspaced{dose}-{block}")
                     for dose in ("nopuromycin", "puromycin")]
            for a, b in combinations(sorted(universe), 2):
                matched = matched_condition_pair(experiment, {a, b})
                self.assertEqual(matched, (a, b) if (a, b) in valid else None,
                                 (experiment, a, b))
            for ids in (set(), {valid[0][0]}, set(valid[1]) | {valid[0][0]}):
                self.assertIsNone(matched_condition_pair(experiment, ids))

    def test_recording_aliases_preserve_assignment_and_physical_block(self):
        for block in (1, 2):
            experiment = f"delaySpacedPuromycin5mg-{block}"
            for arm in ("control", "delay"):
                for suffix in ("NoPuromycin", "Puromycin"):
                    raw = f"{arm}Spaced{suffix}"
                    key = f"{raw.lower()}-{block}"
                    for alias in (f"{raw}-{block}", f"{raw}{block}"):
                        self.assertEqual(resolve_condition(experiment, alias), key)
                        with self.assertRaises(ConfigurationError):
                            resolve_condition(f"delaySpacedPuromycin5mg-{3-block}", alias)
                    result = check(spaced(block, arm == "delay"), block, arm, suffix)
                    self.assertEqual(result["condition_id"], key)
                    self.assertEqual(result["status"], "pass", result["findings"])

    def test_malformed_timestamps_preserve_source_row_evidence(self):
        for block in (1, 2):
            for column in ("Beg", "End"):
                for value in (None, float("inf"), 1.5, "invalid"):
                    frame = spaced(block).astype({column: object})
                    frame.loc[0, column] = value
                    result = check(frame, block)
                    self.assertIn("invalid_timestamps", codes(result))
                    self.assertIn("event_count_mismatch", codes(result))
                    self.assertEqual(result["events"][-1]["source_row"], len(frame))

    def test_reject_wrong_condition_or_schedule(self):
        for block in (1, 2):
            self.assertIn("filename_experiment_mismatch",
                          codes(check(spaced(block), block, suffix="puro-mycin")))
            self.assertIn("event_count_mismatch", codes(check(spaced(3-block), block)))
        self.assertIn("control_has_fixed_pairing", codes(check(spaced(1), 1, "control")))
        self.assertIn("unresolved_paired_us_gap", codes(check(spaced(1, False), 1)))
        # During Block 2 retraining the original unpaired controls receive paired cues.
        self.assertEqual(check(spaced(2), 2, "control")["status"], "pass")
