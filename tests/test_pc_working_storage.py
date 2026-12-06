import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from classical_conditioning import pc_working_storage as pc
from classical_conditioning.external_artifacts import (
    ResolutionSession, relocated_external_directory, resolve_artifact,
)


class PCWorkingStorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.home = self.root / 'internal'
        self.home.mkdir()
        self.old = self.root / 'portable'
        self.old.mkdir()
        self.role = 'ClassicalConditioning Outputs'
        self.portable_role = self.old / 'Analysis + Paper' / self.role
        self.portable_role.mkdir(parents=True)
        self.logical_role = pc.LOGICAL_HOME + self.role
        archive = self.root / 'records/repository-archive'
        archive.mkdir(parents=True)
        (archive / 'relocations.json').write_text(json.dumps({'external_directory_moves': {
            '/Volumes/JOAQUIM/' + self.role: self.logical_role}}), encoding='utf-8')
        for env in (
            patch.object(pc, 'PC_HOME', self.home), patch.object(pc, 'on_working_pc', return_value=True),
            patch.object(pc, '_volume_guid', return_value=pc.PC_VOLUME_GUID),
            patch.dict(os.environ, {'CLASSICAL_CONDITIONING_JOAQUIM_ROOT': str(self.old)}),
        ):
            env.start()
            self.addCleanup(env.stop)

    def activate(self, files=(), prefixes=(), existing_pc_files=()):
        raw = json.dumps({'schema': 1, 'files': files, 'prefixes': prefixes,
                          'existing_pc_files': existing_pc_files}).encode()
        (self.home / 'transfer.json').write_bytes(raw)
        pointer = {'schema': 1, 'source_volume_guid': pc.SOURCE_VOLUME_GUID,
                   'pc_volume_guid': pc.PC_VOLUME_GUID, 'manifest': 'transfer.json',
                   'sha256': hashlib.sha256(raw).hexdigest()}
        (self.home / pc.ACTIVATION).write_text(json.dumps(pointer), encoding='utf-8')

    def test_before_activation_reads_old_but_writes_stop(self):
        (self.portable_role / 'view.svg').write_bytes(b'old')
        self.assertEqual(resolve_artifact(self.logical_role + '/view.svg', repo=self.root),
                         self.portable_role / 'view.svg')
        with self.assertRaisesRegex(FileNotFoundError, 'no verified activation'):
            relocated_external_directory(self.logical_role + '/next', repo=self.root, for_write=True)

    def test_active_files_pinned_but_unmigrated_history_still_resolves(self):
        active = self.home / self.role / 'picked.svg'
        active.parent.mkdir()
        active.write_bytes(b'F bytes')
        (self.portable_role / 'picked.svg').write_bytes(b'J bytes')
        (self.portable_role / 'historical.svg').write_bytes(b'old only')
        digest = hashlib.sha256(active.read_bytes()).hexdigest()
        self.activate(files=[{'relative_path': f'{self.role}/picked.svg',
                              'bytes': active.stat().st_size, 'sha256': digest}])
        self.assertEqual(resolve_artifact(f'J:/{self.role}/picked.svg', repo=self.root,
                                          expected_sha256=digest), active)
        self.assertEqual(resolve_artifact(self.logical_role + '/historical.svg', repo=self.root),
                         self.portable_role / 'historical.svg')
        self.assertEqual(relocated_external_directory(self.logical_role, repo=self.root), active.parent)
        active.unlink()
        with self.assertRaises(FileNotFoundError):
            resolve_artifact(self.logical_role + '/picked.svg', repo=self.root)

    def test_prefix_pins_new_or_missing_names_and_does_not_enroll_maintenance(self):
        self.activate(prefixes=[f'{self.role}/figures/figure-02/current'])
        relative = f'{self.role}/figures/figure-02/current/next.svg'
        expected = self.home / relative
        expected.parent.mkdir(parents=True)
        self.assertEqual(relocated_external_directory(pc.LOGICAL_HOME + relative, repo=self.root,
                                                      for_write=True), expected)
        expected.write_bytes(b'new')
        self.assertEqual(resolve_artifact(pc.LOGICAL_HOME + relative, repo=self.root), expected)
        expected.unlink()
        stale = self.old / 'Analysis + Paper' / relative
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b'stale')
        with self.assertRaises(FileNotFoundError):
            resolve_artifact(pc.LOGICAL_HOME + relative, repo=self.root)
        with self.assertRaisesRegex(FileNotFoundError, 'role has no verified enrollment'):
            relocated_external_directory(pc.LOGICAL_HOME + 'Maintenance', repo=self.root, for_write=True)

    def test_malformed_manifest_or_wrong_volume_fails_closed(self):
        self.activate(prefixes=[self.role])
        with patch.object(pc, '_volume_guid', return_value='wrong-volume'):
            with self.assertRaisesRegex(ValueError, 'volume identity'):
                relocated_external_directory(self.logical_role, repo=self.root, for_write=True)
        (self.home / 'transfer.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'manifest SHA-256'):
            relocated_external_directory(self.logical_role, repo=self.root, for_write=True)

    def test_resolution_session_rejects_mutated_manifest(self):
        self.activate(prefixes=[self.role])
        with self.assertRaisesRegex(ValueError, 'metadata changed during operation'):
            with ResolutionSession():
                self.assertEqual(relocated_external_directory(self.logical_role, repo=self.root),
                                 self.home / self.role)
                (self.home / 'transfer.json').write_text('{}', encoding='utf-8')

    def test_exact_read_only_dependencies(self):
        relative = f'{pc.ARCHIVE}/support/legend.md'
        digested_relative = f'{pc.DIGESTED}/latest/results.parquet'
        archived = self.home / relative
        digested = self.home.parent / digested_relative
        for path in (archived, digested):
            path.parent.mkdir(parents=True)
            path.write_bytes(b'verified')
        digest = hashlib.sha256(b'verified').hexdigest()
        self.activate(files=[{'relative_path': relative, 'bytes': 8, 'sha256': digest}],
                      existing_pc_files=[{'relative_path': digested_relative, 'bytes': 8, 'sha256': digest}])
        for name, result in ((relative, archived), (digested_relative, digested)):
            self.assertEqual(resolve_artifact(pc.LOGICAL_HOME + name, repo=self.root,
                                              expected_sha256=digest), result)
            with self.assertRaisesRegex(ValueError, 'dependency is read-only'):
                relocated_external_directory(pc.LOGICAL_HOME + name, repo=self.root, for_write=True)
        old_history = self.old / 'Analysis + Paper' / pc.ARCHIVE / 'support' / 'historical.svg'
        old_history.parent.mkdir(parents=True)
        old_history.write_bytes(b'old only')
        self.assertEqual(resolve_artifact(pc.LOGICAL_HOME + f'{pc.ARCHIVE}/support/historical.svg',
                                          repo=self.root), old_history)
        digested.write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError, 'dependency SHA-256 mismatch'):
            resolve_artifact(pc.LOGICAL_HOME + digested_relative, repo=self.root)
