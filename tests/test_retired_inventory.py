"""Verify PC archive explanations with an isolated, synthetic enrollment."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from classical_conditioning import pc_working_storage as pc
from scripts.reviews import retired_inventory as audit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RetiredInventoryTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(pc, "PC_HOME", self.home))
        self.enterContext(patch.object(pc, "on_working_pc", return_value=True))
        self.enterContext(patch.object(pc, "_volume_guid", return_value=pc.PC_VOLUME_GUID))
        self.workspace = self.home / pc.FIGURE_ROOT_NAMES[pc.TECHNICAL]
        self.archive = self.home / pc.DATA_ROOT_NAMES[pc.ARCHIVE]
        self.enterContext(patch.object(audit, "relocated_external_directory", return_value=self.archive))
        self.archive.mkdir()
        folder = self.workspace / "Review Library"
        folder.mkdir(parents=True)
        self.control = folder / "catalogue-publication.json"
        self.model = folder / "versions.json"
        self.manifest = self.home / "manifest.json"
        self.target = self.archive / "saved.txt"
        self.target.write_bytes(b"saved")
        self.pin = {"bytes": 5, "sha256": digest(self.target)}
        self.sources = ["old.txt", "other.txt"]
        self.rows = [
            {"storage": "archive", "path": (self.home / pc.ARCHIVE / name).as_posix(),
             "relative_path": name} for name in self.sources + [self.target.name]
        ]
        self.rows[0].update(self.pin)
        self.rows[-1].update(self.pin)
        key = pc.ARCHIVE + "/" + self.target.name
        self.active = [dict(relative_path=key, **self.pin)]
        self.retired = [dict(relative_path=pc.ARCHIVE + "/" + name, target=key, **self.pin)
                        for name in self.sources]
        self.publish()

    def publish(self):
        self.model.write_text(json.dumps({"inventory": self.rows}), encoding="utf-8")
        self.control.write_text(json.dumps({"versions": {
            "path": "Review Library/versions.json", "sha256": digest(self.model)}}), encoding="utf-8")
        self.manifest.write_text(json.dumps({
            "schema": 1, "prefixes": [], "files": self.active,
            "retired_source_files": self.retired}), encoding="utf-8")
        (self.home / pc.ACTIVATION).write_text(json.dumps({
            "schema": 1, "pc_volume_guid": pc.PC_VOLUME_GUID,
            "source_volume_guid": pc.SOURCE_VOLUME_GUID, "figure_roots": pc.FIGURE_ROOT_NAMES,
            "data_roots": pc.DATA_ROOT_NAMES, "manifest": self.manifest.name,
            "sha256": digest(self.manifest)}), encoding="utf-8")

    def inspect(self):
        return audit.audit_retired_inventory(self.workspace, self.archive, repo=self.home)

    def test_many_aliases_are_distinct_from_observed_targets(self):
        before = {p: digest(p) for p in self.home.rglob("*") if p.is_file()}
        result = self.inspect()
        self.assertEqual(result["status"], "checked", result)
        self.assertEqual(result["summary"], {
            "retained_aliases": 2, "distinct_targets": 1, "browser_and_retirement": 1,
            "retirement_only": 1, "unresolved_aliases": 0})
        self.assertEqual(result["activation_sha256"], digest(self.manifest))
        self.assertEqual(before, {p: digest(p) for p in self.home.rglob("*") if p.is_file()})

    def test_conflicting_inventory_hash_and_incomplete_binding_are_held(self):
        self.rows[0]["sha256"] = "0" * 64
        self.rows[1]["bytes"] = 5
        self.publish()
        result = self.inspect()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["unresolved"]), 2)
        self.assertEqual(result["retained"], [])

    def test_live_original_is_not_labeled_retired(self):
        (self.archive / "old.txt").write_bytes(b"saved")
        result = self.inspect()
        self.assertEqual(len(result["retained"]), 1)
        self.assertIn("present", result["unresolved"][0]["reason"])

    def test_detects_missing_or_tampered_destination_even_without_browser_digest(self):
        self.target.write_bytes(b"other")
        self.assertEqual(len(self.inspect()["unresolved"]), 2)
        self.target.unlink()
        self.assertEqual(len(self.inspect()["unresolved"]), 2)

    def test_requires_inventory_and_active_enrollment_for_target(self):
        row = self.rows.pop()
        self.publish()
        self.assertEqual(len(self.inspect()["unresolved"]), 2)
        self.rows.append(row)
        self.active.clear()
        self.publish()
        self.assertEqual(len(self.inspect()["unresolved"]), 2)

    def test_does_not_infer_disposition_from_names_or_hashes_alone(self):
        self.retired.clear()
        self.publish()
        self.assertEqual(self.inspect()["retained"], [])

    def test_stale_activation_or_browser_prevents_classification(self):
        for path in [self.manifest, self.model]:
            with self.subTest(path=path):
                self.publish()
                path.write_bytes(path.read_bytes() + b" ")
                result = self.inspect()
                self.assertEqual(result["status"], "failed")
                self.assertTrue(result["issues"])
                self.assertFalse(result["retained"])

    def test_rejects_mixed_publication_generations(self):
        classify = audit._classify

        def mutate(*args):
            report = classify(*args)
            self.control.write_bytes(self.control.read_bytes() + b" ")
            return report

        with patch.object(audit, "_classify", side_effect=mutate):
            result = self.inspect()
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["retained"])
        self.assertIn("during", result["issues"][0])

    def test_unrelated_workspace_is_outside_scope(self):
        result = audit.audit_retired_inventory(self.home, self.archive, repo=self.home)
        self.assertEqual(result["status"], "not-applicable")
        self.assertEqual(result["issues"], [])
