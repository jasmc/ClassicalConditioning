"""Exercise the historical MK-801 reader without running a scientific producer."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from scripts.workflows import replay_mk801_historical as replay


CONTINUATION = "resume-after-analysis-cutover-v2"
EXPORTS = ("compact_export", "figure_inputs_export", "numerical_replay")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class VerifierSelection(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.earlier = root / replay.EARLIER_RUN
        self.case = self.earlier / "cases" / "20230419_02"
        self.continuation = self.earlier / CONTINUATION
        self.reference = root / "reference"
        self.continuation.mkdir(parents=True)
        self.reference.mkdir()
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.dict(sys.path_importer_cache))
        for name in (*EXPORTS, "run_pilots"):
            sys.modules.pop(name, None)
        for name in EXPORTS:
            (self.reference / f"{name}.py").write_bytes(b"# synthetic exporter\n")
        for version in (self.earlier, self.continuation):
            (version / "run_pilots.py").write_text(
                f"generation = {version.name!r}\n", encoding="utf-8"
            )
            (version / "verify_treated_case.py").write_text(
                "import compact_export, figure_inputs_export, numerical_replay\n"
                "from run_pilots import generation, REFERENCE\n"
                f"verifier = {version.name!r}\n", encoding="utf-8"
            )

    def receipt(self, version):
        paths = [self.reference / f"{name}.py" for name in EXPORTS]
        paths.append(version / "verify_treated_case.py")
        return {"verification_producers": {f"former/{p.name}": sha(p) for p in paths}}

    def test_receipt_selects_verifier_and_both_use_the_continuation_helper(self):
        for version in (self.earlier, self.continuation):
            with self.subTest(version=version.name):
                module = replay.load_verifier(self.case, self.reference, self.receipt(version))
                self.assertEqual(module.verifier, version.name)
                self.assertEqual(module.generation, CONTINUATION)
                self.assertEqual(module.REFERENCE, self.reference)

    def test_modified_exporter_is_rejected_before_import(self):
        saved = self.receipt(self.earlier)
        (self.reference / "numerical_replay.py").write_bytes(b"# changed\n")
        with self.assertRaisesRegex(ValueError, "Historical producers changed"):
            replay.load_verifier(self.case, self.reference, saved)
        self.assertNotIn("run_pilots", sys.modules)

    def test_cached_helper_from_the_original_generation_is_rejected(self):
        helper = ModuleType("run_pilots")
        helper.__file__ = str(self.earlier / "run_pilots.py")
        sys.modules["run_pilots"] = helper
        with self.assertRaisesRegex(ValueError, "Unexpected MK-801 producer module"):
            replay.load_verifier(self.case, self.reference, self.receipt(self.earlier))


class RetainedInputs(unittest.TestCase):
    def test_reconstruction_rejects_unreviewed_recordings(self):
        with self.assertRaises(FileNotFoundError):
            replay.replay_intermediate(Path("missing"), "20230419_05", "tracking.parquet", None)

    def test_pinned_reader_and_continuation_helper(self):
        # The recorded verifier hashes omit run_pilots. Check the independent
        # cutover checkpoint without importing historical code or opening data.
        data = Path(replay.DATA)
        if not (data / replay.INTERMEDIATE_RUN).is_dir():
            self.skipTest("Requires the retained MK-801 runs on the project PC")
        retirement = data / replay.INTERMEDIATE_RUN / "parquet-retirement.json"
        record = json.loads(retirement.read_bytes())
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["reader_after_sha256"],
                         "d04781623009b94911bb89b11601a599ff88effa66ca8155f85f667d177f0c3f")
        self.assertEqual(sha(Path(replay.__file__)),
                         "939649250ab436dbc7e1cff9ebe4791a435b134c0bbb7c62cf14452c96371e87")
        self.assertEqual(sha(Path(replay.__file__).with_name("verify_historical_trials.py")),
                         "5076685b235880919c903479928b367be2700954070011278071674f0ee52a48")
        earlier = data / replay.EARLIER_RUN
        continuation = earlier / CONTINUATION
        checkpoint = continuation / "checkpoint.json"
        self.assertEqual(
            sha(checkpoint), "c76428153204fdf7defccd406db59f3f24721ce822d88bca79441e78d46305b6"
        )
        pins = json.loads(checkpoint.read_bytes())
        for folder, generation in (
            (earlier, "original_producers"), (continuation, "successor_producers")
        ):
            for name in ("run_pilots.py", "verify_treated_case.py"):
                with self.subTest(generation=generation, name=name):
                    self.assertEqual(sha(folder / name), pins[generation][name])
