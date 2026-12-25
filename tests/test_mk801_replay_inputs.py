"""Synthetic evidence for the read-only MK-801 preflight."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.workflows import check_mk801_replay_inputs as inputs


def save(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def document(path, data):
    return save(path, json.dumps(data).encode())


class ReplayInputs(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = home / "Analysis"
        data = home / "Processed Data/paper-behavioral-reanalysis"
        earlier = data / inputs.EARLIER
        continuation = earlier / inputs.CONTINUATION
        reader = self.repo / "scripts/workflows/replay_mk801_historical.py"
        helper = continuation / "run_pilots.py"
        self.sources = [
            reader, helper, earlier / inputs.VERIFIER, continuation / inputs.VERIFIER,
            *(data / inputs.REFERENCE / name for name in inputs.EXPORTS),
        ]
        # Any attempt to execute a fixture instead of hashing its bytes must fail.
        pins = {p: save(p, f"raise RuntimeError({i})".encode()) for i, p in enumerate(self.sources)}
        self.checkpoint = continuation / "checkpoint.json"
        checkpoint = document(self.checkpoint, {
            "original_producers": {inputs.VERIFIER: pins[earlier / inputs.VERIFIER]},
            "successor_producers": {
                inputs.VERIFIER: pins[continuation / inputs.VERIFIER], helper.name: pins[helper],
            },
        })
        self.retirement = data / inputs.INTERMEDIATE / "parquet-retirement.json"
        retirement = document(self.retirement, {"status": "completed", "reader_after_sha256": pins[reader]})
        records = {}
        self.receipts = []
        for run, folder in ((inputs.EARLIER, earlier), (inputs.INTERMEDIATE, continuation)):
            # Use the same ID in both runs to catch accidental deduplication.
            receipt = data / run / "cases/20230419_02/observation-verification.json"
            self.receipts.append(receipt)
            producers = {
                f"former\\{p.name}": pins[p]
                for p in (folder / inputs.VERIFIER, *self.sources[4:])
            }
            records[receipt.relative_to(data).as_posix()] = document(receipt, {
                "recording_id": receipt.parent.name, "verification_producers": producers,
            })
        self.enterContext(patch.multiple(
            inputs, CHECKPOINT=checkpoint, RETIREMENT=retirement,
            RECEIPTS=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        ))

    def test_both_runs_and_no_producer_execution(self):
        result = inputs.check(self.repo)
        self.assertEqual(result["case_receipts"], {inputs.EARLIER: 1, inputs.INTERMEDIATE: 1})
        self.assertEqual(set(result["source_sha256"]), {str(p) for p in self.sources})

    def test_every_imported_source_and_reader_must_match(self):
        for source in self.sources:
            with self.subTest(path=source):
                original = source.read_bytes()
                source.write_bytes(b"# changed")
                with self.assertRaisesRegex(ValueError, "Source SHA-256 mismatch"):
                    inputs.check(self.repo)
                source.write_bytes(original)

    def test_rewritten_evidence_is_rejected(self):
        for path in (self.checkpoint, self.retirement, *self.receipts):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Evidence SHA-256 mismatch|receipt set"):
                    inputs.check(self.repo)
                path.write_bytes(original)

    def test_missing_receipt_is_not_silently_excluded(self):
        self.receipts[0].unlink()
        with self.assertRaisesRegex(ValueError, "receipt set"):
            inputs.check(self.repo)

    def test_command_reports_blocked_on_missing_file(self):
        output = StringIO()
        with patch.object(sys, "argv", ["check_mk801_replay_inputs"]), redirect_stdout(output):
            with patch.object(inputs, "check", side_effect=FileNotFoundError("missing checkpoint")):
                self.assertEqual(inputs.main(), 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "blocked")
