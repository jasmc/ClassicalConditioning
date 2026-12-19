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

    def activate(self, files=(), prefixes=(), existing_pc_files=(), retired_source_files=()):
        raw = json.dumps({'schema': 1, 'files': files, 'prefixes': prefixes,
                          'existing_pc_files': existing_pc_files,
                          'retired_source_files': retired_source_files}).encode()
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

    def test_technical_sibling_serves_old_scope_without_old_physical_path(self):
        technical = self.home / pc.TECHNICAL
        artwork = technical / 'figures/figure-01/panel.svg'
        artwork.parent.mkdir(parents=True)
        artwork.write_bytes(b'frozen svg')
        digest = hashlib.sha256(artwork.read_bytes()).hexdigest()
        self.assertFalse((self.home / pc.OUTPUTS).exists())
        self.activate(prefixes=[pc.TECHNICAL, pc.OUTPUTS])
        relative = 'figures/figure-01/panel.svg'
        for old in (self.logical_role + '/' + relative, self.home / pc.OUTPUTS / relative):
            self.assertEqual(resolve_artifact(old, repo=self.root, expected_sha256=digest), artwork)
        self.assertEqual(relocated_external_directory(self.logical_role, repo=self.root), technical)
        self.assertEqual(relocated_external_directory(self.home / pc.OUTPUTS, repo=self.root),
                         self.home / pc.OUTPUTS)
        self.assertEqual(relocated_external_directory(
            self.home / pc.OUTPUTS / 'figures/next', repo=self.root, for_write=True,
        ), technical / 'figures/next')
        self.assertEqual(pc.pc_destination(self.home / pc.OUTPUTS / 'all-paper-figures.html'),
                         self.home / pc.OUTPUTS / 'all-paper-figures.html')
        with self.assertRaises((FileNotFoundError, ValueError)):
            resolve_artifact(self.logical_role + '/' + relative, repo=self.root,
                             expected_sha256='0' * 64)

    def test_technical_route_preserves_exact_retired_version(self):
        relative = f'{pc.OUTPUTS}/figures/figure-01/view.svg'
        live = f'{pc.TECHNICAL}/figures/figure-01/view.svg'
        historic = f'{pc.ARCHIVE}/preserved/view.svg'
        for path, data in ((live, b'new'), (historic, b'old')):
            file = self.home / path
            file.parent.mkdir(parents=True)
            file.write_bytes(data)
        new_digest, old_digest = (hashlib.sha256(data).hexdigest() for data in (b'new', b'old'))
        self.activate(
            prefixes=[pc.TECHNICAL, pc.OUTPUTS],
            files=[{'relative_path': live, 'bytes': 3, 'sha256': new_digest}],
            retired_source_files=[{'relative_path': relative, 'target': historic,
                                   'bytes': 3, 'sha256': old_digest}],
        )
        reference = pc.LOGICAL_HOME + relative
        self.assertEqual(resolve_artifact(reference, repo=self.root), self.home / live)
        self.assertEqual(resolve_artifact(reference, repo=self.root, expected_sha256=old_digest),
                         self.home / historic)
        self.assertEqual(resolve_artifact(reference, repo=self.root, expected_sha256=new_digest),
                         self.home / live)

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

    def test_retired_source_selects_exact_archive_or_working_version(self):
        relative = f'{self.role}/previous/view.svg'
        variant = f'{pc.ARCHIVE}/preserved/view.svg'
        current, retained = (self.home / name for name in (relative, variant))
        for path, content in ((current, b'new'), (retained, b'old')):
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        current_hash, old_hash = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (current, retained))
        self.activate(files=[{'relative_path': relative, 'bytes': 3, 'sha256': current_hash}],
                      retired_source_files=[{'relative_path': relative, 'target': variant,
                                             'bytes': 3, 'sha256': old_hash}])
        logical = pc.LOGICAL_HOME + relative
        self.assertEqual(resolve_artifact(logical, repo=self.root), current)
        self.assertEqual(resolve_artifact(logical, repo=self.root, expected_sha256=old_hash), retained)
        self.assertEqual(resolve_artifact(logical, repo=self.root, expected_sha256=current_hash), current)

    def test_retired_digested_directory_and_files_resolve_without_joaquim(self):
        relative = f'{pc.DIGESTED}/prior/results.parquet'
        path = self.home / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(b'verified')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.activate(retired_source_files=[{'relative_path': relative, 'target': relative,
                                             'bytes': 8, 'sha256': digest}])
        logical = pc.LOGICAL_HOME + relative
        self.assertEqual(relocated_external_directory(logical.rsplit('/', 1)[0], repo=self.root), path.parent)
        self.assertEqual(resolve_artifact(logical, repo=self.root), path)
        path.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'dependency SHA-256 mismatch'):
            resolve_artifact(logical, repo=self.root)
