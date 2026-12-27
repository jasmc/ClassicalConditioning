from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from scripts.reviews import folder_routes as routes, publication_hook as hook


class FolderPublicationTests(unittest.TestCase):
    def test_historical_routes_build_without_folder_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            for _, relative in routes.ROUTES:
                if routes.HISTORY in relative.parents:
                    continue
                target = home / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            with patch.object(routes, 'relocated_external_directory', side_effect=lambda path: path):
                page = routes.annotate(b'<nav></nav>', home)
                self.assertNotIn(b'Folder tree', page)
                self.assertNotIn(b'Delay inventory', page)
                self.assertNotIn(b'delay-inventory-', page)
                self.assertIn(b'historical 54-fish preview', page)
                self.assertEqual(routes.annotate(page, home), page)

    def test_startup_routes_scientific_work_to_evidence_checklist(self):
        event = {'hook_event_name': 'SessionStart', 'session_id': 'reviewer'}
        context = hook.handle(event)['hookSpecificOutput']['additionalContext']
        self.assertIn('docs/running-analysis/outputs-and-provenance.md', context)

    def test_scientific_routes_work_without_startup(self):
        root = Path(__file__).resolve().parents[1]
        entry = (root / "AGENTS.md").read_text(encoding="utf-8")
        for skill in ("scientific-analysis", "evidence-review"):
            route = f".agents/skills/{skill}/SKILL.md"
            self.assertIn(f"]({route})", entry)
            guide = (root / route).read_text(encoding="utf-8")
            self.assertIn(f"name: {skill}\n", guide)
            config = (root / route).parent / "agents/openai.yaml"
            self.assertIn("allow_implicit_invocation: true", config.read_text(encoding="utf-8"))
            self.assertNotRegex(guide, r"(?i)figure[- ]?\d|learner_pilot|December Delay|03\.1_FIGURE")
        self.assertIn("outputs-and-provenance.md#output-review-checklist", entry)

    def test_retrospective_is_suggested_without_automatic_invocation(self):
        root = Path(__file__).resolve().parents[1]
        entry = (root / "AGENTS.md").read_text(encoding="utf-8")
        skill = root / ".agents/skills/self-improvement"
        self.assertIn("suggest [self-improvement](.agents/skills/self-improvement/SKILL.md)", entry)
        self.assertTrue((skill / "SKILL.md").is_file())
        policy = (skill / "agents/openai.yaml").read_text(encoding="utf-8")
        self.assertIn("allow_implicit_invocation: false", policy)

    def test_comprehensive_review_routes_cover_each_level(self):
        root = Path(__file__).resolve().parents[1]
        route = ".agents/skills/paper-figures/SKILL.md"
        for owner in ("AGENTS.md", "docs/project-maintenance/analysis-and-paper.md"):
            self.assertIn(route + "#comprehensive-figure-and-panel-reviews",
                          (root / owner).read_text(encoding="utf-8"))
        guide = (root / route).read_text(encoding="utf-8")
        section = guide.split("## Comprehensive figure and panel reviews\n", 1)[1]
        levels = [line.split("|")[1].strip() for line in section.splitlines()
                  if line.startswith("| ") and not line.startswith("| Level |")]
        self.assertCountEqual(levels, ["Semantic", "Scientific", "Plot", "Graphical",
                                      "Compositional", "Provenance"])

    def test_startup_is_independent_of_study_and_producer(self):
        msg = hook.handle(dict(hook_event_name="SessionStart", session_id="fresh"))
        context = msg["hookSpecificOutput"]["additionalContext"]
        self.assertNotRegex(context, r"(?i)figure[- ]?\d|delay|learner_pilot|scripts\.")
        for item in ("structure.md", "receipt", "session ID"):
            self.assertIn(item, context)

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

    def test_receipt_lookup_resolves_both_sides_without_reusing_another_manifest(self):
        from scripts.reviews import delay_inventory_publication as publication

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            ledger = root / 'receipts.sqlite'
            study = root / 'old-study' / 'manifest.json'
            export = root / 'old-export' / 'manifest.json'
            current = root / 'new-study' / 'manifest.json'
            counts = root / 'new-export' / 'manifest.json'
            with closing(sqlite3.connect(ledger)) as db, db:
                db.execute('create table receipts(chat,path,digest,operation)')
                db.executemany('insert into receipts values(?,?,?,?)', [
                    ('producer', str(study), 'a', 'created'),
                    ('producer', str(export), 'b', 'created'),
                    ('producer', str(current), 'c', 'created'),
                    ('producer', str(study), 'd', 'modified'),
                ])
            with (patch.object(publication, 'STUDY', study.parent),
                  patch.object(publication, 'pc_destination', side_effect={study: current}.get),
                  patch.object(publication, 'canonical_pc_reference',
                               side_effect=lambda p: counts if p == export else p)):
                for path, digest in ((current, 'a'), (counts, 'b'), (study, 'c')):
                    self.assertTrue(publication.has_publication_receipt(ledger, path, 'producer', digest))
                for path, digest in ((current, 'b'), (current, 'd'), (counts, 'a')):
                    self.assertFalse(publication.has_publication_receipt(ledger, path, 'producer', digest))
                self.assertFalse(publication.has_publication_receipt(ledger, current, 'other', 'a'))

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
            line = f'Committed {root} manifest SHA-256 {sha}'
            event = dict(session_id='producer', hook_event_name='PostToolUse', tool_response=line)
            with (patch.object(publication, 'EXPORT', root), patch.object(publication, 'STUDY', root/'absent'),
                  patch.object(publication, 'pc_destination', return_value=ledger),
                  patch.object(hook.subprocess, 'run') as recover):
                for change in (
                    dict(session_id='different'),
                    dict(tool_response='no committed digest'),
                    dict(tool_response=f'Review manifest SHA-256 {sha}'),
                    dict(tool_response=line.replace(str(root), str(root / 'other'))),
                    dict(tool_response=line[:-1]),
                    dict(tool_response=line + '0'),
                    dict(tool_response={line: 'unrelated metadata key'}),
                ):
                    with self.subTest(change=change):
                        recover.reset_mock()
                        self.assertEqual(hook.handle(dict(event, **change)), {})
                        recover.assert_not_called()
                recover.reset_mock()
                self.assertIn(sha, hook.handle(dict(event, hook_event_name='Stop'))['systemMessage'])
                recover.assert_not_called()
                hook.handle(dict(event, tool_response={'content': [{'text': f'output\r\n{line}\r\n'}]}))
                recover.assert_called_once()
                self.assertEqual(recover.call_args.args[0][-2:], ['--recover', sha])
                with closing(sqlite3.connect(ledger)) as db, db:
                    db.execute('insert into receipts values(?,?,?,?)', ('producer', str(path), sha, 'created'))
                db.close()
                self.assertEqual(hook.handle(event), {})
                recover.assert_called_once()

    @unittest.skipUnless(hook.os.name == 'nt', 'PC publication callback')
    def test_only_the_named_publication_recovers_when_digests_coincide(self):
        from scripts.reviews import delay_inventory_publication as publication

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            export, study = root / 'export', root / 'shared study'
            raw = b'{"initiating_chat":"producer"}'
            sha = routes.digest(raw)
            for folder in (export, study):
                folder.mkdir()
                (folder / 'manifest.json').write_bytes(raw)
            with (patch.object(publication, 'EXPORT', export),
                  patch.object(publication, 'STUDY', study),
                  patch.object(publication, 'pc_destination',
                               side_effect=lambda p: study if p == study else root / 'missing.sqlite'),
                  patch.object(hook.subprocess, 'run') as recover):
                line = f'Committed {study} manifest SHA-256 {sha}'
                hook.handle(dict(session_id='producer', hook_event_name='PostToolUse',
                                 tool_response=f'{line}\n{line}\n'))
                recover.assert_called_once()
                self.assertEqual(recover.call_args.args[0][-3:], ['study', '--recover', sha])
