"""Guards for historical-only study replay and path translation."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.reviews import replay_historical_studies as study
from scripts.workflows import verify_historical_trials as trials


class HistoricalReaders(unittest.TestCase):
    def test_activity_replay_rejects_unrelated_or_unreviewed_paths(self):
        for rid in ("20221115_07", "20230419_10"):
            with self.assertRaises(FileNotFoundError):
                with trials.activity_input(Path("missing"), rid):
                    self.fail("unexpected replacement")

    def test_sentinel_replay_requires_both_file_identities(self):
        import pyarrow as pa

        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source = root / "retained.parquet"
            original = root / "historical.parquet"
            table = pa.table({"index": [0, 1, None]})
            change = {"source_path": "earlier"}
            trials.pq.write_table(table.replace_schema_metadata(change), original)
            trials.pq.write_table(table.replace_schema_metadata({"source_path": "current"}), source)
            live = hashlib.sha256(source.read_bytes()).hexdigest()
            prior = hashlib.sha256(original.read_bytes()).hexdigest()
            dest = root / "replay.parquet"
            trials.reconstruct(source, dest, change, live, prior)
            self.assertEqual(dest.read_bytes(), original.read_bytes())
            for name, a, b in (("bad-source", prior, prior), ("bad-target", live, live)):
                with self.assertRaises(ValueError):
                    trials.reconstruct(source, root / name, change, a, b)

    def test_only_historical_roots_translate(self):
        for old in (Path("F:/Digested Data"), trials.HOME / "Digested Data"):
            self.assertEqual(trials.recorded_path(old / "case/a"), trials.DATA / "case/a")
        for path in (Path("F:/Digested Data-other/file"), Path("D:/example.txt"), trials.DATA / "case/a"):
            self.assertEqual(trials.recorded_path(path), path)

    def test_different_bytes_fail(self):
        with TemporaryDirectory() as temp:
            path = Path(temp).resolve() / "member.csv"
            path.write_bytes(b"saved")
            expected = hashlib.sha256(b"saved").hexdigest()
            self.assertEqual(study.verified(path, expected), path)
            path.write_bytes(b"other")
            with self.assertRaises(ValueError):
                study.verified(path, expected)

    def test_missing_manifest_is_not_replaced_by_a_live_copy(self):
        with TemporaryDirectory() as temp:
            with patch.object(study, "REVIEW", Path(temp).resolve() / "missing.json"):
                with self.assertRaises(FileNotFoundError):
                    study.sources()

    def test_missing_historical_revision_fails_closed(self):
        with patch.object(trials.subprocess, "check_output", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                trials.load_reader()

    def test_stale_resolver_is_ignored_and_restored(self):
        name = "figure_01_archive_inputs"
        cached = ModuleType(name)
        cached.value = "stale"
        with TemporaryDirectory() as temp:
            resolver = Path(temp).resolve() / (name + ".py")
            replay = resolver.with_name("replay.py")
            resolver.write_bytes(b"value = 'verified'\n")
            replay.write_bytes(b"from figure_01_archive_inputs import value\n")
            with patch.dict(sys.modules, {name: cached}), patch.multiple(
                study, RESOLVER=resolver,
                RESOLVER_HASH=hashlib.sha256(resolver.read_bytes()).hexdigest(),
                REPLAY_HASH=hashlib.sha256(replay.read_bytes()).hexdigest(),
            ):
                with study.isolated_replay(replay) as module:
                    self.assertEqual(module.value, "verified")
                self.assertIs(sys.modules[name], cached)
                resolver.write_bytes(b"value = 'changed'\n")
                with self.assertRaises(ValueError), study.isolated_replay(replay):
                    self.fail("Changed source should not execute")

    def test_different_checkout_helper_fails_before_verification(self):
        with TemporaryDirectory() as temp:
            repo = Path(temp).resolve()
            path = repo / "src/classical_conditioning/artifacts.py"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"original\r\n")
            with patch.object(trials, "REPO", repo), patch.object(
                trials.importlib.util, "find_spec", return_value=SimpleNamespace(origin=str(path))
            ), patch.object(trials, "git_source", return_value=b"original\n") as git:
                trials.checked_helper("classical_conditioning.artifacts")
                git.assert_called_with(trials.HELPER_REVISION, "src/classical_conditioning/artifacts.py")
                path.write_bytes(b"changed\n")
                with self.assertRaises(ValueError):
                    trials.checked_helper("classical_conditioning.artifacts")
