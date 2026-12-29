"""Offline closeout regression tests. No real ledger, producer or external mounts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sqlite3
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents/skills/chat-artifact-review/scripts"
HOME = ROOT.parent
H = "a" * 64


def load(name):
    spec = importlib.util.spec_from_file_location("artifact_" + name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


receipts = load("receipts")
review = load("closeout")


def row(path, digest=H, operation="created", time="1"):
    return dict(host=socket.gethostname(), path=str(path), digest=digest, operation=operation,
                artifact_group="example", recorded_utc=time, other_writing_chats=[], possible_alias_writers=None)


class TestCloseout(unittest.TestCase):
    def setUp(self):
        self.history = HOME / review.HISTORY
        self.folder = self.history / "bundle"
        self.manifest = self.folder / "manifest.json"
        self.files = {}
        self.reads = []

    def fixture(self, path, doc):
        data = json.dumps(doc).encode()
        digest = hashlib.sha256(data).hexdigest()
        self.files[path] = (digest, data)
        return digest

    def scan(self, rows, changes=()):
        def read(home, path, limit, *, manifest=False):
            self.reads.append(path)
            if path not in self.files:
                raise FileNotFoundError(str(path))
            digest, raw = self.files[path]
            return SimpleNamespace(st_size=1, st_nlink=1), digest, raw

        def listing(folder):
            return iter(sorted({p.parent if folder == self.history else p for p in self.files
                                if p.parent == folder or p.parent.parent == folder}))

        with patch.object(review, "ledger_rows", return_value=rows), \
                patch.object(review, "inspect_path", return_value=SimpleNamespace(st_mode=stat.S_IFDIR)), \
                patch.object(Path, "iterdir", listing), patch.object(review, "read_file", read):
            return review.review(HOME, "A", None, 1000, changes=lambda repo: changes)

    def test_local_only_receipt_and_unowned_sibling(self):
        cache = HOME / "Processed Data/project/run/temp/fontlist-1.json"
        self.files[cache] = (H, None)
        self.files[self.folder / "extra.tmp"] = (H, None)
        self.fixture(self.manifest, {"chat": "A", "files": {str(cache): H}})
        self.fixture(self.history / "other/manifest.json", {"chat": "B", "files": {"other": H}})
        report = self.scan([], [("??", ROOT / "extra.png")])
        self.assertEqual(len(report["local_manifests"]), 1)
        self.assertEqual(len(report["neighbors"]), 1)
        self.assertEqual(review.summarize(report)["verification"], {"matches": 2})
        self.assertEqual(review.summarize(report)["temporary"], [str(cache.relative_to(HOME))])
        self.assertFalse(report["git"][0]["known_path"])
        self.assertTrue(report["git"][0]["flags"])
        self.assertNotIn("temporary or failed work", review.flags(review.HISTORY / "review/scratch.json"))

    def test_receipt_control_and_changed_manifest(self):
        target = self.folder / "source_manifest.json"
        self.files[target] = (H, b"not a receipt")
        digest = self.fixture(self.manifest, {"members": [{"file": target.name, "sha256": H}]})
        valid = self.scan([row(self.manifest, digest)])
        self.assertFalse(valid["gaps"])
        self.assertEqual(review.summarize(valid)["verification"], {"matches": 2})
        self.reads.clear()
        broken = self.scan([row(self.manifest, H)])
        self.assertTrue(broken["gaps"])
        self.assertNotIn(target, self.reads)

    def test_selector_is_an_input_and_proofs_are_receipt_scoped(self):
        selector = HOME / "Manuscript/variants/delay-trace/manifest.json"
        digest = self.fixture(selector, {"overleaf": "main", "replace": ["sections/10-legends.tex"]})
        primary = HOME / "Manuscript/build/main.pdf"
        alternate = HOME / "Manuscript/build/delay-trace.pdf"
        self.files[primary] = self.files[alternate] = (H, None)
        report = self.scan([row(selector, digest), row(primary)])
        self.assertEqual(self.reads, [selector, primary])
        self.assertEqual(report["items"][0]["role"], "manuscript selector")
        self.assertEqual(report["items"][1]["draft"], "main")
        self.assertFalse(report["bundles"] or report["gaps"])
        report = self.scan([row(selector), row(primary), row(alternate)])
        self.assertEqual(report["items"][0]["status"], "changed or conflicting evidence")
        self.assertEqual([x.get("draft") for x in report["items"][1:]], ["main", "delay-trace"])
        other = self.folder / "another/manifest.json"
        digest = self.fixture(other, {"overleaf": "main", "replace": []})
        self.assertTrue(self.scan([row(other, digest)])["gaps"])

    def test_disposition_only_explains_the_reviewed_state_and_write(self):
        target = ROOT / "prior.md"
        retired = dict(row(target), reviews=[dict(reviewed_state="retired")])
        self.assertEqual(self.scan([retired])["items"][0]["status"], "retired")
        new = "b" * 64
        self.files[target] = (new, None)
        self.assertEqual(self.scan([retired])["items"][0]["status"], "changed since review")
        reviewed = dict(row(target), reviews=[dict(reviewed_state=new)])
        report = self.scan([reviewed])
        self.assertEqual(report["items"][0]["status"], "superseded")
        self.assertEqual(review.summarize(report)["readiness"], "author review pending")
        later = row(target, time="2")
        self.assertEqual(self.scan([reviewed, later])["items"][0]["status"], "changed or conflicting evidence")
        self.files[target] = (None, None)
        self.assertEqual(self.scan([reviewed])["items"][0]["status"], "above hash limit")
        self.files[target] = (new, None)
        self.fixture(self.manifest, {"chat": "A", "files": {str(target): H}})
        self.assertEqual(review.summarize(self.scan([reviewed]))["readiness"], "incomplete evidence")

    def test_bad_member_does_not_partially_attribute_bundle(self):
        digest = self.fixture(self.manifest, {"files": {"a": H, "../escape": H}})
        report = self.scan([row(self.manifest, digest)])
        self.assertTrue(report["gaps"])
        self.assertEqual(len(report["items"]), 1)
        self.assertNotIn(self.folder / "a", self.reads)

    def test_latest_write_missing_oversize_and_observation(self):
        path = ROOT / "code.py"
        self.files[path] = (H, None)
        self.files[ROOT / "large"] = (None, None)
        report = self.scan([row(path, H, "modified", "2"), row(path, "b" * 64), row(ROOT / "missing"),
                            row(ROOT / "large"), row(ROOT / "look", operation="observed")])
        summary = review.summarize(report)
        self.assertEqual(summary["verification"], {"matches": 1, "unverified": 1, "above hash limit": 1})
        self.assertEqual(summary["readiness"], "incomplete evidence")
        self.assertNotIn(ROOT / "look", self.reads)

    def test_no_receipts_cannot_clear_a_chat(self):
        self.assertEqual(review.summarize(self.scan([]))["readiness"], "incomplete evidence")

    def test_conflicting_versions_and_duplicates_remain_visible(self):
        target = self.folder / "figure.svg"
        self.files[target] = self.files[self.folder / "copy.svg"] = (H, None)
        digest = self.fixture(self.manifest, {"figure.svg": "b" * 64, "copy.svg": H})
        report = self.scan([row(self.manifest, digest), row(target)])
        summary = review.summarize(report)
        self.assertEqual(summary["verification"]["matches one of several versions"], 1)
        self.assertEqual(summary["repeated_groups"], 1)
        self.assertEqual(summary["readiness"], "incomplete evidence")

    def test_active_journal_blocks_immutable_read(self):
        with patch.object(review, "inspect_path", return_value=object()), \
                self.assertRaisesRegex(ValueError, "ledger journal"):
            review.ledger_rows(HOME, "A", lambda *args: self.fail("unexpected database read"))

    def test_report_still_handles_legacy_receipts(self):
        db = sqlite3.connect(":memory:")
        db.execute(receipts.SCHEMA)
        db.execute("INSERT INTO receipts(chat, host, path, operation) VALUES('A', 'remote-test', 'x', 'created')")
        with patch.object(sqlite3, "connect", return_value=db), \
                patch.object(Path, "is_file", side_effect=[True, False]), \
                patch.object(socket, "gethostname", return_value="local-test"):
            item, = receipts.report(ROOT / "mock.sqlite", "A", ROOT / "missing.sqlite")["items"]
        self.assertEqual(item["current_identity"], "recorded on another host")
        self.assertIsNone(item["recorded_file_id"])

    def test_redirects_rejected_before_target_access(self):
        with patch.object(Path, "lstat", side_effect=AssertionError("unexpected probe")):
            for value in ("Z:/foreign", "Z:relative", "../escape", "//server/share/item", "file:stream"):
                with self.assertRaises(ValueError):
                    review.inspect_path(HOME, value)
        link = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=1024)
        with patch.object(Path, "lstat", return_value=link) as probe, self.assertRaises(ValueError):
            review.inspect_path(HOME, ROOT / "link/file")
        self.assertEqual(probe.call_count, 1)

    def test_legacy_and_current_ledger_writer_attribution(self):
        for modern in (False, True):
            db = sqlite3.connect(":memory:")
            db.execute(receipts.SCHEMA)
            for chat, name in (("A", "panel"), ("B", "panel"), ("C", "alias")):
                db.execute("INSERT INTO receipts(chat, host, path, operation) VALUES(?, 'local', ?, 'created')",
                           (chat, name))
            if modern:
                db.execute(receipts.FILE_IDS)
                db.execute("INSERT INTO receipt_file_ids SELECT rowid, '1', '2', 2 FROM receipts")
            with patch.object(sqlite3, "connect", return_value=db) as connect:
                item, = receipts.receipt_rows(ROOT / "mock.sqlite", "A", immutable=True)
            self.assertIn("mode=ro&immutable=1", connect.call_args.args[0])
            self.assertEqual(item["other_writing_chats"], ["B"])
            self.assertEqual(item["possible_alias_writers"], [{"chat": "C", "path": "alias"}] if modern else None)


if __name__ == "__main__":
    unittest.main()
