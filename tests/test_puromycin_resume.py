"""Verify the read-only file and intake checks against a synthetic B ledger."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.maintenance.check_puromycin_resume import check, digest, producers


class ResumeInputs(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo = root / "Analysis"
        self.run = root / "project/run"
        self.module = self.repo / "src/classical_conditioning/figures/view.py"
        self.module.parent.mkdir(parents=True)
        self.run.mkdir(parents=True)
        for path in (self.module, *producers(self.repo, self.run)):
            path.write_bytes(b"fixture")
        self.artifact = self.run / "catalogue.tsv"
        self.artifact.write_bytes(b"recording")
        self.intake = self.run / "manifest.json"
        self.save({"A": 1})
        inputs = dict(producers={str(p): digest(p) for p in producers(self.repo, self.run)},
                      inventory_sha256=hashlib.sha256(b'{"A": 1}').hexdigest(),
                      intake_manifest=str(self.intake), author_approval="processing")
        (self.run / "analysis.json").write_text(json.dumps(dict(status="running", inputs=inputs)))

    def save(self, inventory, decision="processing"):
        self.intake.write_text(json.dumps(dict(
            inventory=inventory, decision=decision,
            input_sha256={str(self.artifact): digest(self.artifact)},
        )))

    def test_matched_inputs_leave_ledger_untouched(self):
        before = {p: digest(p) for p in self.run.rglob("*") if p.is_file()}
        result = check(self.repo, self.run)
        self.assertTrue(result["matches"])
        self.assertEqual(result["recorded_status"], "running")
        self.assertEqual(before, {p: digest(p) for p in self.run.rglob("*") if p.is_file()})

    def test_new_and_renamed_figure_helpers_block_resume(self):
        new = self.module.with_name("another.py")
        new.write_bytes(self.module.read_bytes())
        self.assertFalse(check(self.repo, self.run)["matches"])
        self.module.unlink()
        result = check(self.repo, self.run)
        self.assertEqual(result["added"], [str(new)])
        self.assertEqual(result["missing"], [str(self.module)])

    def test_modified_or_missing_dependencies(self):
        self.artifact.unlink()
        self.module.write_bytes(b"altered")
        result = check(self.repo, self.run)
        self.assertFalse(result["matches"])
        self.assertEqual({row["group"] for row in result["changed"]}, {"intake", "processing"})

    def test_inventory_and_decision_both_matter(self):
        self.save({"B": 1}, "different")
        report = check(self.repo, self.run)
        self.assertFalse(report["matches"])
        self.assertFalse(report["checks"]["inventory"])
        self.assertFalse(report["checks"]["decision"])
