"""Regression cases for evidence and method comparison routing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.reviews import delay_cases, evidence


class DelayChecks(unittest.TestCase):
    def test_equal_day_contrast_ignores_unmatched_cells(self):
        frame = pd.DataFrame([
            (1, "A", "Delay", 8), (1, "A", "Control", 0),
            (1, "B", "Delay", 4), (1, "B", "Control", 0),
            (2, "A", "Delay", 0), (2, "A", "Control", 2),
            (2, "B", "Delay", 99)
        ], columns=["day", "stratum", "condition", "change"])
        result = delay_cases.matched_effect(frame, "change")
        self.assertEqual(result["mean_day_difference"], 2)
        self.assertEqual(result["paired_n"], 3)
        self.assertEqual(result["omit_one_day_low"], -2)
        self.assertEqual(result["omit_one_day_high"], 6)
        no_controls = frame[frame.condition == "Delay"]
        self.assertIsNone(delay_cases.matched_effect(no_controls, "change")["mean_day_difference"])

    def test_stale_input_and_missing_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.write_text("test")
            pin = evidence.digest(data)
            manifest = root / "manifest.json"
            record = dict(inputs={str(data): pin}, files={"result": pin})
            (root / "result").write_text("test")
            manifest.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                delay_cases.authenticate(root, evidence.digest(manifest))
            manifest.write_text(json.dumps(dict(record, command=["run"])))
            anchor = evidence.digest(manifest)
            delay_cases.authenticate(root, anchor)
            data.write_text("replacement")
            with self.assertRaisesRegex(ValueError, "stale"):
                delay_cases.authenticate(root, anchor)

    def test_relocated_input_still_requires_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moved = root / "moved"
            moved.write_bytes(b"original")
            pin = evidence.digest(moved)
            (root / "result").write_bytes(b"original")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(command=["run"], inputs={"former": pin},
                                                files={"result": pin})))
            anchor = evidence.digest(manifest)
            with patch.object(delay_cases, "evidence_path", return_value=moved) as resolve:
                delay_cases.authenticate(root, anchor)
                resolve.assert_called_once_with("former")
                moved.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "stale"):
                    delay_cases.authenticate(root, anchor)
                moved.unlink()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    delay_cases.authenticate(root, anchor)

    def test_wrong_scope_fails_closed(self):
        with patch("sys.argv", ["evidence", "verify", "stillness", "--measure", "log-difference"]), \
                patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
            evidence.main()
        self.assertEqual(caught.exception.code, 2)

    @unittest.skipUnless(delay_cases.DATA.is_dir(), "Delay evidence offline")
    def test_pinned_cli_scopes(self):
        results = {}
        for scope in delay_cases.PINS:
            with patch("sys.argv", ["evidence", "review", scope]), patch("builtins.print") as output:
                status = evidence.main()
            response = json.loads(output.call_args.args[0])
            self.assertEqual(status, 0, response)
            self.assertFalse(response["release_ready"])
            results[scope] = response["computation"]
            if scope == "vigor":
                self.assertIsNone(response["execution"][1]["command"])
        quiet = results["stillness"]["Delay"]
        self.assertAlmostEqual(quiet["conditional_trial_fraction"], 15/190)
        self.assertAlmostEqual(quiet["fish_fraction_at_least_once"], 9/43)
        vigor = results["vigor"]
        self.assertNotIn("Early Test", vigor["gap_windows_by_segment"]["7"])
        self.assertEqual(vigor["matched_by_series"]["all"]["primary"]["common"]["days"], 14)
        self.assertAlmostEqual(vigor["matched_by_series"]["all"]["strict"]["common"]["mean_day_difference"],
                               -0.124624147459586)
        trajectory = results["trajectory"]
        self.assertEqual(trajectory["Control"]["training_flags_without_test"], ["20221124_09"])
        self.assertEqual(trajectory["Delay"]["common_joint_n"], 10)
        self.assertEqual(len(trajectory["Delay"]["changed_joint_ids"]), 3)
