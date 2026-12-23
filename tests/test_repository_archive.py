"""Archive transactions use small synthetic payloads, never real scientific data."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from classical_conditioning.external_artifacts import resolve_artifact, sha256, external_output

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('repository_archive', ROOT/'scripts/repository_archive.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root/'repo'; self.repo.mkdir()
        self.source = self.repo/'reviews/result.csv';self.source.parent.mkdir();self.source.write_bytes(b'fish,value\nA,1\n')
        self.dest = self.root/'project-storage/archive'
        self.manifest = dict(schema_version=1, archive_root=str(self.dest), files=[dict(path='reviews/result.csv',bytes=self.source.stat().st_size,sha256=sha256(self.source),action='archive_to_ssd',state='pending_transfer')])

    def transfer(self):
        return archive.transfer(self.manifest,self.repo,self.dest,check_mount=False)

    def test_missing_drive_changes_nothing(self):
        with patch('os.environ', dict(os.environ, CLASSICAL_CONDITIONING_JOAQUIM_ROOT='')), patch.object(archive.os.path,'ismount',return_value=False):
            with self.assertRaises(FileNotFoundError): archive.transfer(self.manifest,self.repo,self.dest)
        self.assertTrue(self.source.exists()); self.assertFalse(self.dest.parent.exists())

    def test_copy_verifies_but_does_not_prune(self):
        self.assertEqual(self.transfer(),1);self.assertTrue(self.source.exists())
        self.assertEqual(archive.verify_payload(self.manifest,self.dest),1)
        result=archive.prune(self.manifest,self.repo,self.dest,check_mount=False)
        self.assertEqual(result['removed_bytes'],self.manifest['files'][0]['bytes']);self.assertFalse(self.source.exists())

    def test_changed_source_before_transfer_is_rejected(self):
        self.source.write_text('different')
        with self.assertRaises(ValueError):self.transfer()
        self.assertFalse(self.dest.exists())

    def test_changed_source_after_copy_is_not_deleted(self):
        self.transfer();self.source.write_text('different')
        with self.assertRaises(ValueError):archive.prune(self.manifest,self.repo,self.dest,check_mount=False)
        self.assertTrue(self.source.exists())

    def test_archive_corruption_prevents_prune(self):
        self.transfer();(self.dest/'payload/reviews/result.csv').write_text('bad')
        with self.assertRaises(ValueError):archive.prune(self.manifest,self.repo,self.dest,check_mount=False)
        self.assertTrue(self.source.exists())

    def deletion_disposition(self):
        row = self.manifest['files'][0]
        return dict(status='complete', authorization='Author: delete this exact output', targets=[
            dict(path=str(self.dest/'payload'/row['path']), sha256=row['sha256'],
                 bytes=row['bytes'], deleted=True)])

    def test_read_only_audit_recognizes_exact_authorized_absence_but_prune_stays_strict(self):
        self.transfer()
        (self.dest/'payload/reviews/result.csv').unlink()
        result = archive.audit_payload(self.manifest, self.dest, dispositions=[self.deletion_disposition()])
        self.assertEqual(result['files'], 0)
        self.assertEqual(len(result['authorized_absences']), 1)
        with self.assertRaises(ValueError):
            archive.verify_payload(self.manifest, self.dest)
        with self.assertRaises(ValueError):
            archive.prune(self.manifest, self.repo, self.dest, check_mount=False)
        self.assertTrue(self.source.exists())

    def test_disposition_cannot_cover_other_bytes_or_missing_authorization(self):
        self.transfer()
        (self.dest/'payload/reviews/result.csv').unlink()
        for field, replacement in [('sha256', 'wrong'), ('bytes', 999), ('path', str(self.root/'other'))]:
            disposition = self.deletion_disposition()
            disposition['targets'][0][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                archive.audit_payload(self.manifest, self.dest, dispositions=[disposition])
        disposition = self.deletion_disposition()
        disposition['authorization'] = ''
        with self.assertRaises(ValueError):
            archive.audit_payload(self.manifest, self.dest, dispositions=[disposition])

    def test_disposition_does_not_hide_present_corruption(self):
        self.transfer()
        (self.dest/'payload/reviews/result.csv').write_text('corrupt')
        with self.assertRaises(ValueError):
            archive.audit_payload(self.manifest, self.dest, dispositions=[self.deletion_disposition()])

    def test_destination_collision_is_not_overwritten(self):
        self.dest.mkdir(parents=True);(self.dest/'keep').write_text('existing')
        with self.assertRaises(FileExistsError):self.transfer()
        self.assertEqual((self.dest/'keep').read_text(),'existing')

    def test_interrupted_copy_resumes(self):
        real_copy=archive.shutil.copyfile
        with patch.object(archive.shutil,'copyfile',side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):self.transfer()
        self.assertTrue(self.dest.with_name('archive.staging').exists())
        self.assertEqual(self.transfer(),1);self.assertTrue(self.source.exists())

    def test_changed_inventory_cannot_resume_staging(self):
        with patch.object(archive.shutil,'copyfile',side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):self.transfer()
        self.manifest['date']='changed'
        with self.assertRaises(ValueError):self.transfer()

    def test_parent_traversal_rejected(self):
        self.manifest['files'][0]['path']='../escape'
        with self.assertRaises(ValueError):self.transfer()

    def test_embedded_archive_hash_mismatch(self):
        html=self.root/'review.html';html.write_text('<script id="frozen-archive">'+json.dumps({'files':{'code.py':{'base64':base64.b64encode(b'exact').decode(),'sha256':'incorrect'}}})+'</script>')
        with self.assertRaises(ValueError):archive.embedded_checks(html)

    def test_historical_windows_reference_resolves_and_checks_hash(self):
        metadata=self.repo/'records/repository-archive';metadata.mkdir(parents=True)
        (metadata/'transfer-inventory.json').write_text(json.dumps(self.manifest))
        self.assertEqual(resolve_artifact(r'C:\Users\joaquim\Documents\ClassicalConditioning\reviews\result.csv',repo=self.repo),self.source)
        self.transfer();self.source.unlink()
        self.assertEqual(resolve_artifact('reviews/result.csv',repo=self.repo),self.dest/'payload/reviews/result.csv')
        (self.dest/'payload/reviews/result.csv').write_text('bad')
        with self.assertRaises(ValueError):resolve_artifact('reviews/result.csv',repo=self.repo)

    def test_followup_inventory_resolves_without_rewriting_original_checkpoint(self):
        metadata = self.repo/'records/repository-archive'
        metadata.mkdir(parents=True)
        original = metadata/'transfer-inventory.json'
        original.write_text(json.dumps(dict(archive_root='original-archive', files=[
            dict(path='reviews/result.csv', sha256='old-retained-version', action='retain')
        ])))
        original_bytes = original.read_bytes()
        followup = metadata/'scripts-cleanup-20261010'
        followup.mkdir()
        (followup/'transfer-inventory.json').write_text(json.dumps(self.manifest))
        self.transfer()
        self.source.unlink()
        resolved = resolve_artifact('reviews/result.csv', repo=self.repo)
        self.assertEqual(resolved, self.dest/'payload/reviews/result.csv')
        self.assertEqual(original.read_bytes(), original_bytes)
        resolved.write_text('corrupted follow-up')
        with self.assertRaises(ValueError):
            resolve_artifact('reviews/result.csv', repo=self.repo)

    def test_new_output_does_not_fabricate_volume(self):
        with patch('os.environ', {}), patch('os.path.ismount', return_value=False), \
                patch('classical_conditioning.pc_working_storage.on_working_pc', return_value=False), \
                patch('classical_conditioning.external_artifacts.on_working_pc', return_value=False):
            with self.assertRaises(FileNotFoundError):
                external_output('figures/figure-02/new.html')
            with self.assertRaisesRegex(ValueError, 'explicit figure/panel'):
                external_output('reviews/new.html')
        with patch('os.environ', dict(os.environ, CLASSICAL_CONDITIONING_ARTIFACT_ROOT=str(ROOT))):
            with self.assertRaises(ValueError):external_output('reviews/new.html')

    def test_chained_document_moves_allow_current_guidance_but_check_explicit_hash(self):
        metadata = self.repo/'records/repository-archive'
        metadata.mkdir(parents=True)
        guide = self.repo/'docs/decisions/current.md'
        guide.parent.mkdir(parents=True)
        guide.write_text('current guidance')
        (metadata/'relocations.json').write_text(json.dumps(dict(repository_moves={
            'Plans/decision.md': 'docs/decision.md',
            'docs/decision.md': 'docs/decisions/current.md',
        })))
        (metadata/'transfer-inventory.json').write_text(json.dumps(dict(files=[
            dict(path='Plans/decision.md', action='retain', sha256='dated-checkpoint')
        ])))
        self.assertEqual(resolve_artifact('Plans/decision.md', repo=self.repo), guide)
        with self.assertRaises(ValueError):
            resolve_artifact('Plans/decision.md', repo=self.repo, expected_sha256='dated-checkpoint')
        (metadata/'relocations.json').write_text(json.dumps(dict(repository_moves={
            'Plans/decision.md': 'docs/decision.md', 'docs/decision.md': 'Plans/decision.md'
        })))
        with self.assertRaisesRegex(ValueError, 'relocation cycle'):
            resolve_artifact('Plans/decision.md', repo=self.repo)

    def test_expected_hash_selects_verified_version_without_replacing_local_variant(self):
        metadata = self.repo/'records/repository-archive'
        metadata.mkdir(parents=True)
        exact = self.root/'project-storage/exact.csv'
        exact.parent.mkdir(parents=True)
        exact.write_bytes(b'fish,value\r\nA,1\r\n')
        expected = sha256(exact)
        (metadata/'verified-artifact-locations.json').write_text(json.dumps(dict(entries=[
            dict(references=['reviews/result.csv'], sha256=expected,
                 archive_root=str(exact.parent), relative_path=exact.name)
        ])))
        self.assertEqual(resolve_artifact(r'C:\Users\joaquim\Documents\ClassicalConditioning\reviews\result.csv',
                                         expected_sha256=expected, repo=self.repo), exact)
        self.assertEqual(resolve_artifact('reviews/result.csv', repo=self.repo), self.source)
        original = self.source.read_bytes()
        exact.write_bytes(b'corrupted')
        with self.assertRaises(ValueError):
            resolve_artifact('reviews/result.csv', expected_sha256=expected, repo=self.repo)
        exact.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Recorded location:'):
            resolve_artifact('reviews/result.csv', expected_sha256=expected, repo=self.repo)
        self.assertEqual(self.source.read_bytes(), original)

    def test_prune_without_publication_preserves_source(self):
        with self.assertRaises(FileNotFoundError):archive.prune(self.manifest,self.repo,self.dest,check_mount=False)
        self.assertTrue(self.source.exists())

    def test_consolidated_guide_keeps_exact_hash_addressed_original(self):
        metadata = self.repo/'records/repository-archive'
        metadata.mkdir(parents=True)
        guide = self.repo/'docs/paper/guide.md'
        guide.parent.mkdir(parents=True)
        guide.write_text('current guidance')
        original = self.repo/'records/history/original.md'
        original.parent.mkdir(parents=True)
        original.write_text('original scoped evidence')
        expected = sha256(original)
        (metadata/'relocations.json').write_text(json.dumps({'repository_moves': {
            'docs/old-guide.md': 'docs/paper/guide.md'}}))
        migration = self.repo/'records/repository-history/2026-10-13-paper-structure'
        migration.mkdir(parents=True)
        (migration/'migration.json').write_text(json.dumps({'dispositions': [{
            'original_path': 'docs/old-guide.md', 'canonical_path': 'docs/paper/guide.md',
            'sha256': expected, 'preserved_original': 'records/history/original.md'}]}))
        self.assertEqual(resolve_artifact('docs/old-guide.md', repo=self.repo), guide)
        self.assertEqual(resolve_artifact('docs/old-guide.md', expected_sha256=expected,
                                         repo=self.repo), original)
        original.write_text('corrupted original')
        with self.assertRaises(ValueError):
            resolve_artifact('docs/old-guide.md', expected_sha256=expected, repo=self.repo)


if __name__=='__main__':unittest.main()
