"""Analysis preflight must never require the sibling checkout by default."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/analysis-commit-review/scripts/preflight.py"
spec = importlib.util.spec_from_file_location("commit_review", SCRIPT)
review = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(review)


class CommitReviewTests(unittest.TestCase):
    def run_review(self, *args):
        def git(*command):
            if command[0] == "rev-parse":
                return str(ROOT)
            return "## main" if "--branch" in command else ""

        guide = dict(pages=review.PAGES, issues=[])
        out = io.StringIO()
        with patch.object(sys, "argv", ["preflight", *args]), redirect_stdout(out), \
                patch.object(review, "verify_checkout"), patch.object(review, "git", git), \
                patch.object(review, "check_guide", return_value=guide), patch.object(review, "inspect_path"), \
                patch.object(review, "check_folders", side_effect=lambda *a, **kw: kw), \
                patch.object(Path, "iterdir", return_value=[]), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_text", return_value="| Fish catalog and paper cohorts | [x](<x.xlsx>) |"), \
                patch.object(Path, "cwd", return_value=ROOT):
            status = review.main()
        return status, json.loads(out.getvalue())

    def test_analysis_and_guide_only_skip_manuscript(self):
        with patch.object(review, "manuscript_audit", side_effect=AssertionError):
            for args in ([], ["--guide-only"], ["--milestone"]):
                status, result = self.run_review(*args)
                self.assertEqual(status, 0)
                self.assertNotIn("manuscript", result)
                self.assertFalse(result.get("folder_review", {}).get("include_manuscript"))

    def test_opt_in_reports_separate_failure(self):
        with patch.object(review, "manuscript_audit", return_value={"passed": False}) as audit:
            status, result = self.run_review("--manuscript")
        audit.assert_called_once_with()
        self.assertEqual(status, 1)
        self.assertFalse(result["manuscript"]["passed"])
        self.assertTrue(result["folder_review"]["include_manuscript"])
        self.assertEqual(result["whitespace"]["staged"], "passed")

    def test_analysis_folder_check_skips_sibling_even_in_project_index(self):
        source = "| `.` | Index | Home |\n| `Manuscript` | Index | Paper |\n"
        with patch.object(Path, "read_text", return_value=source), patch("os.scandir") as scan:
            entry = unittest.mock.Mock()
            entry.name = "Manuscript"
            scan.return_value.__enter__.return_value = [entry]
            result = review.check_folders(ROOT.parent, [], lambda *args: None)
            self.assertNotIn("Manuscript", result["checked"])
            entry.stat.assert_not_called()

    def test_audit_uses_sibling_index_offline(self):
        sibling = ROOT.parent / "Manuscript"

        def run(command, **kwargs):
            self.assertEqual(kwargs["cwd"], sibling)
            self.assertNotIn("GIT_INDEX_FILE", kwargs["env"])
            return subprocess.CompletedProcess(command, 0, stdout=str(sibling) if "rev-parse" in command else "")

        with patch.object(review, "inspect_path"), patch.object(review.os, "environ", {"GIT_INDEX_FILE": "other"}), \
                patch.object(subprocess, "run", side_effect=run) as commands:
            self.assertTrue(review.manuscript_audit()["passed"])
            self.assertEqual(commands.call_args.args[0], (sys.executable, "-B", "scripts/check.py", "--audit"))
        with patch.object(review, "inspect_path", side_effect=FileNotFoundError("missing sibling")), \
                patch.object(subprocess, "run", side_effect=AssertionError):
            self.assertFalse(review.manuscript_audit()["passed"])
