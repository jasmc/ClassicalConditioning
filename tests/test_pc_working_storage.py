import ctypes
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from classical_conditioning import pc_working_storage as pc
from classical_conditioning import protected_storage as guard
from classical_conditioning.external_artifacts import (
    ResolutionSession, relocated_external_directory, resolve_artifact,
)


class StorageGuardTests(unittest.TestCase):
    """Simulate Windows paths and volume queries without opening a drive."""

    def setUp(self):
        self.windows = SimpleNamespace(name='nt', stat=Mock())
        self.path = Mock()
        for attr, value in (('os', self.windows), ('sys', SimpleNamespace(platform='win32')),
                            ('Path', self.path)):
            stub = patch.object(guard, attr, value)
            stub.start()
            self.addCleanup(stub.stop)

    def test_junction_to_raw_name_stops_before_device_queries(self):
        for target in ('d:/mounted/data', guard.RAW_VOLUME + 'data'):
            self.path.return_value.resolve.return_value = target
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'read-only'):
                guard.require_writable_storage('F:/junction/data')
        self.windows.stat.assert_not_called()

    def test_uncreated_path_on_remounted_raw_volume_is_protected(self):
        child = self.path.return_value.resolve.return_value
        child.exists.return_value = False
        child.parent.drive = 'Q:'
        child.parent.exists.return_value = True
        child.parent.stat.return_value.st_dev = 23
        self.windows.stat.side_effect = [FileNotFoundError(), Mock(st_dev=23)]
        with self.assertRaisesRegex(ValueError, 'read-only'):
            guard.require_writable_storage('Q:/mount/new')
        child.parent.stat.assert_called_once_with()
        self.windows.stat.assert_called_with(guard.RAW_VOLUME)

    def test_known_raw_mount_is_rejected_even_when_other_names_are_offline(self):
        actual = self.path.return_value.resolve.return_value
        actual.drive = 'F:'
        actual.exists.return_value = True
        self.windows.stat.side_effect = FileNotFoundError()
        with (
            patch.object(ctypes, 'WinDLL', create=True),
            patch.object(guard, '_volume_guid', return_value=pc.RAW_VOLUME_GUID),
            self.assertRaisesRegex(ValueError, 'read-only'),
        ):
            guard.require_writable_storage('F:/mount/new')
        self.windows.stat.assert_not_called()

    def test_internal_mount_requires_both_volume_and_dos_identity(self):
        actual = self.path.return_value.resolve.return_value
        actual.drive = 'F:'
        actual.exists.return_value = True
        actual.stat.return_value.st_dev = 23
        self.windows.stat.return_value.st_dev = 23
        for volume, dos_device, trusted in (
            (pc.PC_VOLUME_GUID, 'raw', True),
            (pc.PC_VOLUME_GUID, 'remapped', False),
            (pc.RAW_VOLUME_GUID, 'raw', False),
        ):
            def device(name, dest, size):
                dest.value = dos_device if name == 'D:' else 'raw'
                return 1

            kernel = Mock(QueryDosDeviceW=device)
            kernel.GetVolumePathNameW.return_value = True
            with (
                self.subTest(volume=volume, device=dos_device),
                patch.object(ctypes, 'WinDLL', return_value=kernel, create=True),
                patch.object(guard, '_volume_guid', return_value=volume),
            ):
                if trusted:
                    self.assertIsNone(guard.require_writable_storage('F:/output'))
                    self.windows.stat.assert_not_called()
                else:
                    with self.assertRaisesRegex(ValueError, 'read-only'):
                        guard.require_writable_storage('F:/output')


class PCWorkingStorageTests(unittest.TestCase):
    def test_figure_inventory_reports_unmounted_roots_and_deduplicates_aliases(self):
        from scripts.paper.figure_02.assembly import build
        (self.home / 'figure-2.md').write_text('inventory fixture')
        roots = [self.old, self.home, self.home]
        with patch.object(build, 'relocated_external_directory',
                          side_effect=[FileNotFoundError('offline'), self.home, self.home]), \
                patch.object(build, 'joaquim_root', side_effect=FileNotFoundError('offline')):
            result = build.inventory(roots, self.root / 'out')
        self.assertEqual([r['status'] for r in result['roots']], ['unavailable', 'complete', 'unavailable'])
        self.assertEqual(len(result['candidates']), 1)
        with patch.object(build, 'relocated_external_directory', side_effect=ValueError('bad identity')):
            with self.assertRaisesRegex(ValueError, 'bad identity'):
                build.inventory(roots, self.root / 'out')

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
            patch('os.environ', dict(os.environ, CLASSICAL_CONDITIONING_JOAQUIM_ROOT=str(self.old))),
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

    def _index_pair(self):
        import copy
        row = dict(relative_path=pc.TECHNICAL + '/shared/example', bytes=3, sha256='a'*64)
        obsolete = dict(row, relative_path=pc.TECHNICAL + '/shared/old')
        old = pc.OUTPUTS + '/shared/old'
        self.activate(files=[row, obsolete], prefixes=[pc.TECHNICAL],
                      retired_source_files=[dict(row, relative_path=old, target=old)])
        full = (self.home / 'transfer.json').read_bytes()
        digest = hashlib.sha256(full).hexdigest()
        base = self.home / f'activation-{digest[:16]}.json'
        base.write_bytes(full)
        want = json.loads(full)
        want.update(files=[dict(row, bytes=4, sha256='b'*64)], retired_source_files=[])
        change = self.home / 'edit.json'
        change.write_bytes(pc.storage_update(base, digest, copy.deepcopy(want)))
        pointer = json.loads((self.home / pc.ACTIVATION).read_bytes())
        pointer.update(manifest=change.name, base_sha256=digest,
                       sha256=hashlib.sha256(change.read_bytes()).hexdigest())
        (self.home / pc.ACTIVATION).write_text(json.dumps(pointer), encoding='utf8')
        return base, change, pointer, want

    def test_scoped_storage_update_binds_both_files_and_preserves_every_other_field(self):
        base, change, pointer, want = self._index_pair()
        self.assertEqual(pc.read_storage_manifest(change, pointer), want)
        bound = {}
        active, _, _, _, retired, _ = pc.activation(bind_manifest=bound.setdefault)
        self.assertEqual(bound, {base: pointer['base_sha256'], change: pointer['sha256']})
        self.assertEqual(active, {(pc.TECHNICAL + '/shared/example').lower(): (4, 'b'*64)})
        self.assertFalse(retired)
        # A second publication still refers directly to the same full index.
        want['files'][0]['bytes'] = 7
        update = pc.storage_update(base, pointer['base_sha256'], want)
        change.write_bytes(update)
        pointer['sha256'] = hashlib.sha256(update).hexdigest()
        self.assertEqual(pc.read_storage_manifest(change, pointer), want)

    def test_storage_update_rejects_changed_or_missing_base_after_cache_hit(self):
        base, change, pointer, want = self._index_pair()
        pc.activation()
        base.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest SHA-256'):
            pc.activation()
        base.unlink()
        with self.assertRaises(FileNotFoundError):
            pc.activation()

    def test_storage_update_rejects_tampering_and_unsupported_edits(self):
        base, change, pointer, want = self._index_pair()
        change.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'manifest SHA-256'):
            pc.activation()
        for field in ('prefixes', 'existing_pc_files', 'files'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = {**want, field: [*want[field], dict(relative_path='unknown')]}
                pc.storage_update(base, pointer['base_sha256'], altered)

    def test_storage_update_cannot_drop_raw_or_redirected_entries(self):
        for role, target in [(pc.RAW, 'D:/data/held.txt'), (pc.OUTPUTS, pc.ARCHIVE + '/held')]:
            path = role + '/held'
            manifest = {'files': [], 'retired_source_files': [dict(relative_path=path, target=target)]}
            update = {'files': {}, 'retired_source_files': {path: None}}
            with self.assertRaisesRegex(ValueError, 'self-routes'):
                pc._apply_storage_update(manifest, update)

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

    def test_renamed_figure_roots_preserve_legacy_reference_routes(self):
        self.activate(prefixes=[pc.TECHNICAL, pc.OUTPUTS])
        pointer = self.home / pc.ACTIVATION
        info = json.loads(pointer.read_bytes())
        info['figure_roots'] = pc.FIGURE_ROOT_NAMES
        pointer.write_text(json.dumps(info), encoding='utf-8')
        shelf = self.home / 'Paper Figures'
        workspace = self.home / 'Figure Workspace'
        shelf.mkdir()
        (workspace / 'figures').mkdir(parents=True)
        self.assertFalse((self.home / pc.OUTPUTS).exists())
        self.assertFalse((self.home / pc.TECHNICAL).exists())
        self.assertEqual(pc.figure_root(pc.OUTPUTS), shelf)
        self.assertEqual(pc.figure_root(pc.TECHNICAL), workspace)
        self.assertEqual(pc.enrolled_relative(workspace / 'figures/view.svg').as_posix(),
                         pc.TECHNICAL + '/figures/view.svg')
        for ref in (self.logical_role + '/figures', self.home / pc.OUTPUTS / 'figures',
                    self.home / pc.TECHNICAL / 'figures', workspace / 'figures'):
            self.assertEqual(relocated_external_directory(ref, repo=self.root), workspace / 'figures')
        self.assertEqual(pc.pc_destination(shelf / 'all-paper-figures.html'), shelf / 'all-paper-figures.html')
        self.assertEqual(relocated_external_directory(shelf / 'figures', repo=self.root), shelf / 'figures')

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

    def test_renamed_data_roots_serve_enrolled_and_local_paths(self):
        data = self.home / 'Processed Data' / 'case' / 'result.json'
        archived = self.home / 'Archive' / 'case' / 'result.json'
        for path in (data, archived):
            path.parent.mkdir(parents=True)
            path.write_bytes(b'checked')
        digest = hashlib.sha256(b'checked').hexdigest()
        archive_key = f'{pc.ARCHIVE}/case/result.json'
        data_key = f'{pc.DIGESTED}/case/result.json'
        self.activate(files=[{'relative_path': archive_key, 'bytes': 7, 'sha256': digest}],
                      existing_pc_files=[{'relative_path': data_key, 'bytes': 7, 'sha256': digest}])
        pointer = self.home / pc.ACTIVATION
        info = json.loads(pointer.read_bytes())
        info['data_roots'] = pc.DATA_ROOT_NAMES
        pointer.write_text(json.dumps(info), encoding='utf-8')
        for ref, target in (
            (pc.LOGICAL_HOME + archive_key, archived),
            (pc.LOGICAL_HOME + data_key, data),
            (self.home / archive_key, archived),
            (self.home / data_key, data),
            (self.home.parent / data_key, data),
        ):
            self.assertEqual(resolve_artifact(ref, repo=self.root, expected_sha256=digest), target)
        self.assertEqual(pc.canonical_pc_reference(self.home.parent / data_key), data)
        bindings = {str(self.home / data_key): digest}
        self.assertEqual(pc.recorded_input_hash(bindings, data), digest)
        self.assertEqual(bindings, {str(self.home / data_key): digest})
        with self.assertRaises(ValueError):
            pc.recorded_input_hash(bindings, data.parent.parent / 'other' / data.name)
        with self.assertRaises(ValueError):
            pc.recorded_input_hash({**bindings, str(data): digest}, data)
        self.assertEqual(pc.data_root(pc.ARCHIVE), archived.parents[1])
        self.assertFalse((self.home / pc.ARCHIVE).exists())

    def test_pool_reader_preserves_recorded_keys_and_checks_exact_bindings(self):
        from scripts.paper.figure_03 import delay_score_inputs as scores
        self.activate()
        pointer = self.home / pc.ACTIVATION
        info = json.loads(pointer.read_bytes())
        info['data_roots'] = pc.DATA_ROOT_NAMES
        pointer.write_text(json.dumps(info))
        current = self.home / 'Processed Data' / 'case.csv'
        former = str(self.home.parent / pc.DIGESTED / current.name)
        row = dict(recording_id='fish', cs_bins=former)
        original = dict(cs_one_second_table=former)
        with patch.object(scores.pool, 'read_fish', return_value=('bins', 'trials', {str(current): 'sha'})) as reader:
            self.assertEqual(scores.read_pool_tables(row, original, {former: 'sha'}), ('bins', 'trials'))
            self.assertEqual(reader.call_args.args[0]['cs_bins'], str(current))
            self.assertEqual(reader.call_args.args[1]['cs_one_second_table'], str(current))
            self.assertEqual(row['cs_bins'], former)
            for wrong in ({}, {former: 'other'}, {former: 'sha', str(current): 'sha'}):
                with self.assertRaisesRegex(ValueError, 'source identities'):
                    scores.read_pool_tables(row, original, wrong)

    def test_stillness_rejects_missing_stale_and_wrong_generation_before_loading(self):
        from scripts.paper.figure_03 import delay_stillness as still
        shard = self.home / 'shard'
        shard.mkdir()
        with self.assertRaises(FileNotFoundError):
            still.observed_inputs(shard)
        record = shard / 'input-provenance.json'
        replay = self.home / 'shard-replay.json'
        record.write_text(json.dumps({'manifest_sha256': 'other-generation'}))
        replay.write_text(json.dumps({'verified_shard_sha256': still.digest(record)}))
        with self.assertRaisesRegex(ValueError, 'changed'):
            still.observed_inputs(shard)
        with patch.object(still, 'SOURCE_SHA', still.digest(record)), patch.object(still, 'REPLAY_SHA', still.digest(replay)):
            with self.assertRaisesRegex(ValueError, 'lineage'):
                still.observed_inputs(shard)

    def test_october_manifest_relocation_does_not_mask_an_altered_local_version(self):
        from scripts.paper.figure_03 import delay_direct_methods as direct
        versions = self.home / 'versions'
        versions.mkdir()
        missing = versions / direct.MAIN
        with patch.object(direct, 'resolve_artifact', side_effect=FileNotFoundError('unavailable')) as resolve:
            with self.assertRaisesRegex(FileNotFoundError, 'unavailable'):
                direct.historical(versions, None, None, {})
            self.assertIn(direct.MAIN, resolve.call_args.args[0])
            self.assertEqual(len(resolve.call_args.kwargs['expected_sha256']), 64)
            resolve.reset_mock()
            missing.mkdir()
            (missing / 'artifact-manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Digest mismatch'):
                direct.historical(versions, None, None, {})
            resolve.assert_not_called()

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
