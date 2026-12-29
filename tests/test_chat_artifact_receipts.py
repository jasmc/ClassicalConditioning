import argparse
from contextlib import closing
import hashlib
import importlib.util
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / ".agents/skills/chat-artifact-review/scripts/receipts.py"
spec = importlib.util.spec_from_file_location("chat_artifact_receipts", HELPER)
receipts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(receipts)


class ChatArtifactReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ledger = self.root / "receipts.sqlite"
        self.catalogue = self.root / "absent.sqlite"
        self.artwork = self.root / "shared.svg"
        self.artwork.write_bytes(b"first")

    def record(self, chat, path, operation="modified"):
        args = argparse.Namespace(chat=chat, paths=[path], operation=operation,
                                  group="figure", evidence="test producer", before_sha256="")
        receipts.record(self.ledger, args)

    def report(self, chat):
        return receipts.report(self.ledger.resolve(), chat, self.catalogue)["items"]

    def test_live_launch_instructions_keep_their_own_identity(self):
        instructions = self.root / 'AGENTS.md'
        instructions.write_text('launch folder', encoding='utf-8')
        self.record('A', instructions)
        with patch.object(receipts, 'on_working_pc', return_value=True), \
                patch.object(receipts, 'resolve_artifact', return_value=self.artwork) as resolve:
            row, = self.report('A')
            self.assertEqual(row['current_identity'], 'matches receipt')
            self.assertEqual(row['current_path'], str(instructions))
            instructions.write_text('edited in place', encoding='utf-8')
            self.assertEqual(self.report('A')[0]['current_identity'], 'changed')
            resolve.assert_not_called()
            for path, file_id in [(instructions, None), (self.artwork, row['recorded_file_id']),
                                  (instructions, {'device': 'former', 'inode': '0'})]:
                receipts.receipt_path(path, file_id)
                resolve.assert_called_with(path, allow_historical=False)

    def test_review_notes_preserve_authorship_and_reject_stale_or_wrong_scope(self):
        repo = self.root.resolve() / "Analysis"
        repo.mkdir()
        item = repo / "record.md"
        item.write_bytes(b"first")
        self.record("A", item)
        original, = receipts.receipt_rows(self.ledger.resolve(), "A")
        first = original["digest"]
        second = hashlib.sha256(b"second").hexdigest()

        def explain(state, chat="A", prior=first):
            return receipts.reconcile(self.ledger.resolve(), chat, item, prior, state, "verified in Git")

        with patch.object(receipts, "REPO", repo), patch.object(sys, "path", [str(HELPER.parent), *sys.path]):
            with self.assertRaises(ValueError):
                explain("retired")
            item.write_bytes(b"second")
            with self.assertRaises(ValueError):
                explain(second, chat="B")
            with self.assertRaises(ValueError):
                explain(second, prior="a" * 64)
            explain(second)
            explain(second)
            item.unlink()
            explain("retired")
            item.write_bytes(b"second")
            explain(second)
        updated, = receipts.receipt_rows(self.ledger.resolve(), "A")
        self.assertEqual([r["reviewed_state"] for r in updated.pop("reviews")], [second, "retired", second])
        self.assertEqual(updated, original)

    def test_alias_writer_is_potential_and_scoped_to_same_host(self):
        alias = self.root / "alias.svg"
        alias.hardlink_to(self.artwork)
        self.record("A", self.artwork)
        alias.write_bytes(b"edited")
        for chat, path, operation in [
                ("B", self.artwork, "modified"), ("C", alias, "modified"),
                ("observation", alias, "observed"), ("remote", alias, "modified")]:
            self.record(chat, path, operation)
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute("UPDATE receipts SET host='another-host' WHERE chat='remote'")
        row, = self.report("A")
        self.assertEqual(row["other_writing_chats"], ["B"])
        self.assertEqual(row["possible_alias_writers"], [{"chat": "C", "path": str(alias.resolve())}])
        self.assertGreaterEqual(row["recorded_file_id"]["links"], 2)
        self.assertEqual(row["current_identity"], "changed")
        self.assertEqual(row["analysis_head"], row["head"])

    def test_old_ledger_read_only_and_first_modern_write(self):
        digest = hashlib.sha256(self.artwork.read_bytes()).hexdigest()
        historical = ("old", socket.gethostname(), str(self.artwork.resolve()), digest,
                      self.artwork.stat().st_size, "modified", "test producer", "figure",
                      "", "old-analysis-revision", "3.13", "2026-01-01")
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute(receipts.SCHEMA)
            db.execute("INSERT INTO receipts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", historical)
        old_bytes = self.ledger.read_bytes()
        old, = self.report("old")
        self.assertEqual(old["current_identity"], "matches receipt")
        self.assertIsNone(old["recorded_file_id"])
        self.assertIsNone(old["possible_alias_writers"])
        self.assertEqual(old["analysis_head"], "old-analysis-revision")
        self.assertEqual(self.ledger.read_bytes(), old_bytes)
        self.record("old", self.artwork)
        self.record("new", self.artwork)
        self.record("new", self.artwork)
        old, = self.report("old")
        new, = self.report("new")
        self.assertIsNone(old["recorded_file_id"])
        self.assertTrue(new["recorded_file_id"])
        self.assertEqual(new["other_writing_chats"], ["old"])
        with closing(sqlite3.connect(self.ledger)) as db, db:
            self.assertEqual(db.execute("SELECT * FROM receipts WHERE chat='old'").fetchone(), historical)
            db.execute("INSERT INTO receipts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", ("older-client", *historical[1:]))
        older, = self.report("older-client")
        self.assertIsNone(older["possible_alias_writers"])

    def test_different_file_with_matching_bytes_and_ledger_alias(self):
        other = self.root / "another.svg"
        other.write_bytes(self.artwork.read_bytes())
        self.record("A", self.artwork)
        self.record("B", other)
        row, = self.report("A")
        self.assertEqual(row["possible_alias_writers"], [])
        ledger_alias = self.root / "ledger-alias.sqlite"
        os.link(self.ledger, ledger_alias)
        with self.assertRaisesRegex(ValueError, "own ledger"):
            self.record("C", ledger_alias)
        self.assertEqual(self.report("C"), [])
