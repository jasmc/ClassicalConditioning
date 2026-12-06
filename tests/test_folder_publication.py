from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from scripts.reviews import folder_routes as routes, publication_hook as hook


class FolderPublicationTests(unittest.TestCase):
    def test_startup_routes_scientific_work_to_evidence_checklist(self):
        event = {'hook_event_name': 'SessionStart', 'session_id': 'reviewer'}
        context = hook.handle(event)['hookSpecificOutput']['additionalContext']
        self.assertIn('docs/running-analysis/outputs-and-provenance.md', context)

    def test_recovered_receipt_at_physical_path_survives_cutover_retry(self):
        from scripts.reviews import delay_inventory_publication as publication

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            ledger = root / 'receipts.sqlite'
            old = root / 'former' / 'manifest.json'
            physical = root / 'current' / 'manifest.json'
            with closing(sqlite3.connect(ledger)) as db, db:
                db.execute('create table receipts(chat,path,digest,operation)')
                db.execute('insert into receipts values(?,?,?,?)',
                           ('producer', str(physical), 'digest', 'created'))
            with patch.object(publication, 'canonical_pc_reference', return_value=physical):
                self.assertTrue(publication.has_publication_receipt(ledger, old, 'producer', 'digest'))
                self.assertFalse(publication.has_publication_receipt(ledger, old, 'other', 'digest'))
                self.assertFalse(publication.has_publication_receipt(ledger, old, 'producer', 'changed'))

    def test_existing_edit_and_changed_input_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source = root / 'originals'
            source.mkdir()
            original = source / 'legend.md'
            original.write_bytes(b'original')
            inventory = {original.name: {'sha256': routes.digest(b'original'), 'bytes': 8}}
            target = Path('versions/test')
            with (patch.object(routes, 'PREVIEW', source), patch.object(routes, 'PC_HOME', root),
                  patch.object(routes, 'pc_destination', side_effect=lambda path, write: path)):
                def publish():
                    return routes.publish_package(target, source, [original.name], inventory)
                expected = publish()
                self.assertEqual(publish(), expected)
                output = root / target / original.name
                output.write_bytes(b'manual edit')
                with self.assertRaises(ValueError):
                    publish()
                self.assertEqual(output.read_bytes(), b'manual edit')
                original.write_bytes(b'changed source')
                with self.assertRaises(ValueError):
                    publish()
                self.assertEqual(output.read_bytes(), b'manual edit')

    @unittest.skipUnless(hook.os.name == 'nt', 'PC publication callback')
    def test_receipt_recovery_requires_matching_session_and_committed_digest(self):
        from scripts.reviews import delay_inventory_publication as publication

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = root / 'manifest.json'
            raw = b'{"initiating_chat":"producer"}'
            path.write_bytes(raw)
            sha = routes.digest(raw)
            ledger = root / 'receipts.sqlite'
            db = sqlite3.connect(ledger)
            db.execute('create table receipts(chat,path,digest,operation)')
            db.close()
            event = dict(session_id='producer', hook_event_name='PostToolUse',
                         tool_response=f'Committed export manifest SHA-256 {sha}')
            with (patch.object(publication, 'EXPORT', root), patch.object(publication, 'STUDY', root/'absent'),
                  patch.object(publication, 'pc_destination', return_value=ledger),
                  patch.object(hook.subprocess, 'run') as recover):
                hook.handle(dict(event, session_id='different'))
                hook.handle(dict(event, tool_response='no committed digest'))
                recover.assert_not_called()
                self.assertIn(sha, hook.handle(dict(event, hook_event_name='Stop'))['systemMessage'])
                hook.handle(event)
                self.assertEqual(recover.call_args.args[0][-2:], ['--recover', sha])
                with closing(sqlite3.connect(ledger)) as db, db:
                    db.execute('insert into receipts values(?,?,?,?)', ('producer', str(path), sha, 'created'))
                db.close()
                self.assertEqual(hook.handle(event), {})
                recover.assert_called_once()
