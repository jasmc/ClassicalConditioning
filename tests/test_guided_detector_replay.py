"""Input checks for the guided detector's temporary replay directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.workflows.metrics.replay_guided_detector_review import _stage_arrays, sha256


class GuidedDetectorReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name) / 'stage'
        self.stage.mkdir()
        self.frozen = Path(tmp.name) / 'frozen'
        self.inventory = {}
        for member in ('block.npz', 'filtered-review/block.npz'):
            path = self.frozen / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member.encode())
            self.inventory[member] = sha256(path)
        self.sources = {**self.inventory, 'cases.json': 'unrelated'}

    def test_only_declared_arrays_are_supplied(self):
        _stage_arrays(self.stage, self.frozen, self.inventory, self.sources)
        self.assertFalse((self.stage / 'cases.json').exists())
        for member, expected in self.inventory.items():
            self.assertEqual(sha256(self.stage / member), expected)
            self.assertFalse((self.stage / member).samefile(self.frozen / member))

    def test_do_not_silently_replace_a_changed_local_input(self):
        local = self.stage / 'block.npz'
        local.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Staged detector array'):
            _stage_arrays(self.stage, self.frozen, self.inventory, self.sources)
        self.assertEqual(local.read_bytes(), b'changed')

    def test_reject_changed_frozen_input_before_copying(self):
        (self.frozen / 'block.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen detector array'):
            _stage_arrays(self.stage, self.frozen, self.inventory, self.sources)
        self.assertFalse((self.stage / 'block.npz').exists())

    def test_reject_unknown_locations_and_disagreeing_digests(self):
        for member in ('../escape.npz', 'other/block.npz', 'block.npz'):
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, 'binding'):
                _stage_arrays(self.stage, self.frozen, self.inventory, {member: 'wrong'})
