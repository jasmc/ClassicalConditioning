import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from html.parser import HTMLParser
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_library", ROOT / "scripts/review_library.py")
library = importlib.util.module_from_spec(spec)
spec.loader.exec_module(library)


class SharedStudyBindings(unittest.TestCase):
    def setUp(self):
        self.entries = [dict(id=panel, storage='archive', path='study.md', sha256='a' * 64)
                        for panel in 'ghi']
        self.catalogue = dict(groups=[dict(id=e['id'], entries=[e]) for e in self.entries])

    def test_three_panel_roles_can_share_one_study(self):
        with patch.object(Path, 'resolve', side_effect=AssertionError('offline storage probe')):
            result = library.check(self.catalogue, archive=ROOT)
        self.assertEqual(result['issues'], [])
        self.assertEqual(result['entries'], 3)

    def test_conflict_detected_even_offline(self):
        self.entries[-1]['sha256'] = 'b' * 64
        result = library.check(self.catalogue, archive=ROOT)
        self.assertEqual(result['issues'], ['i: conflicting reading hash with g: study.md'])

    def test_storage_and_generated_page_identities_are_separate(self):
        self.entries[1].update(storage='outputs', sha256='c' * 64)
        self.entries[2].update(kind='generated_navigation', sha256='d' * 64)
        result = library.check(self.catalogue, archive=ROOT, outputs=ROOT)
        self.assertEqual(result['issues'], [])

    def test_each_role_still_reports_a_missing_file(self):
        with patch.object(Path, 'is_file', return_value=False):
            result = library.check(self.catalogue, archive=ROOT, outputs=ROOT, external=True)
        self.assertEqual([msg.split(':')[0] for msg in result['issues']], list('ghi'))

    def test_conflict_does_not_mask_observed_hash_mismatch(self):
        self.entries[0]['sha256'] = library.digest(b'saved')
        self.catalogue['groups'] = self.catalogue['groups'][:2]
        with patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'read_bytes', return_value=b'saved'):
            result = library.check(self.catalogue, archive=ROOT, outputs=ROOT, external=True)
        self.assertEqual([row['id'] for row in result['checked']], ['g'])
        self.assertEqual(result['issues'], ['h: conflicting reading hash with g: study.md',
                                            f'h: Reading target changed: {ROOT / "study.md"}'])

    def test_generated_target_uses_only_its_own_published_digest(self):
        entry = self.entries[0]
        entry['kind'] = 'generated_navigation'
        self.catalogue['groups'] = self.catalogue['groups'][:1]
        for path in ('study.md', 'other.md'):
            saved = dict(generated_pages=[dict(path=path, sha256=library.digest(b'current'))])
            with self.subTest(path=path), patch.object(Path, 'is_file', return_value=True), \
                    patch.object(Path, 'read_bytes', side_effect=[b'current', library.packed(saved)]):
                result = library.check(self.catalogue, archive=ROOT, outputs=ROOT, external=True)
                self.assertEqual(len(result['checked']), int(path == 'study.md'))
                self.assertEqual(len(result['issues']), int(path != 'study.md'))

    def test_browser_reports_links_then_package_then_inventory(self):
        def verify(outputs, *, sources, historical_gaps):
            historical_gaps.append('declared')
            return ['package']

        model = dict(inventory=[dict(storage='repo', path='absent.md')])
        with patch('scripts.reviews.browser_links.check_links', return_value=dict(issues=['viewer'])), \
                patch('scripts.reviews.ordered_library.verify_package', side_effect=verify), \
                patch('scripts.reviews.versions.source_files', return_value=[]), \
                patch('classical_conditioning.external_artifacts.normalized_reference', return_value='absent.md'), \
                patch.object(Path, 'is_file', return_value=True), \
                patch.object(Path, 'read_bytes', return_value=library.packed(model)) as read:
            for sources in (False, True):
                result = library.check(dict(groups=[], version_browser=1), archive=ROOT, outputs=ROOT,
                                       external=True, check_browser_sources=sources)
                expected = ['viewer', 'package']
                if sources:
                    expected.append('Inventoried browser source missing: absent.md')
                self.assertEqual(result['issues'], expected)
                self.assertEqual(result['historical_gaps'], ['declared'])
            read.assert_called_once_with()

    def test_missing_classified_path_does_not_hide_inventory_errors(self):
        from scripts.reviews.library import _inventory_issues
        rows = [dict(classification='supporting'), dict(storage='repo', path='absent.md')]
        with patch('scripts.reviews.versions.source_files', return_value=[]), \
                patch('classical_conditioning.external_artifacts.normalized_reference', return_value='absent.md'):
            issues = _inventory_issues(rows, ROOT, ROOT, ROOT)
        self.assertIn('<missing path>', issues[0])
        self.assertEqual(issues[1:], ['Inventoried browser source missing: absent.md'])


class NavigationSummary(unittest.TestCase):
    def run_audit(self, report, *options):
        from scripts.reviews import library as implementation
        args = ["review_library.py", "audit-navigation", *options]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as stdout, \
                patch.object(Path, "read_text", return_value="{}"), \
                patch.object(implementation, "audit_navigation", return_value=report) as audit:
            if report["issues"]:
                with self.assertRaises(SystemExit) as failure:
                    implementation.main()
                self.assertEqual(failure.exception.code, 1)
            else:
                implementation.main()
            audit.assert_called_once()
            return json.loads(stdout.getvalue())

    def test_summary_preserves_counts_order_and_failure_without_paths(self):
        report = {
            "local": dict(entries=3, checked=[{"path": "private"}], issues=[]),
            "studies": dict(checked=[], issues=["private study"]),
            "targets": dict(entries=3, checked=[{}, {}], issues=["private route"]),
            "README.md": dict(links=3, issues=[]),
            "REVIEW-LIBRARY.md": dict(links=1, issues=[]),
            "retired_archive": dict(status="partial", summary=dict(unresolved_aliases=2), issues=[]),
            "viewers": dict(pages=2, versions=4, references=dict(href=8), issues=["private viewer"]),
            "issues": ["private study", "private route", "private viewer"],
        }
        short = self.run_audit(report, "--summary")
        self.assertNotIn("private", json.dumps(short))
        sections = short["sections"]
        self.assertEqual(list(sections), list(report)[:-1])
        self.assertEqual(short["issue_count"], 3)
        self.assertEqual(sections["local"], dict(entries=3, verified=1, issue_count=0))
        self.assertEqual(sections["studies"], dict(verified=0, issue_count=1))
        self.assertEqual(sections["targets"], dict(entries=3, verified=2, issue_count=1))
        self.assertEqual(sections["README.md"]["links"], 3)
        self.assertEqual(sections["retired_archive"], dict(status="partial", unresolved_aliases=2, issue_count=0))
        self.assertEqual(sections["viewers"], dict(pages=2, versions=4, references=dict(href=8), issue_count=1))
        self.assertEqual(self.run_audit(report), report)

    def test_empty_sections_and_inapplicable_archive_keep_success(self):
        report = dict(studies=dict(checked=[], issues=[]),
                      retired_archive=dict(status="not-applicable", summary={}, issues=[]), issues=[])
        short = self.run_audit(report, "--summary")
        self.assertEqual(short["issue_count"], 0)
        self.assertEqual(short["sections"]["studies"]["verified"], 0)
        self.assertEqual(short["sections"]["retired_archive"]["status"], "not-applicable")

    def test_non_audit_commands_reject_summary_before_reading_catalogue(self):
        for command in ("check", "build", "reconcile"):
            with self.subTest(command=command), patch("sys.argv", ["review_library.py", command, "--summary"]), \
                    patch("sys.stderr", new_callable=io.StringIO), \
                    patch.object(Path, "read_text", side_effect=AssertionError), self.assertRaises(SystemExit) as failure:
                library.main()
            self.assertEqual(failure.exception.code, 2)


class ReadingLibrary(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.repo, self.outputs, self.archive = [base / key for key in ("repo", "outputs", "archive")]
        for folder in (self.repo, self.outputs, self.archive):
            folder.mkdir()
        (self.repo / "notes.md").write_text("# Discussion\n\nA < B.\n")
        (self.outputs / "review.html").write_text("<h1>Original review</h1>")
        self.catalogue = {"reviewed": "2026-10-23", "purpose": "Review alternatives",
            "groups": [{"id": "figure-3", "title": "Figure 3", "context": "Unfrozen",
                "entries": [
                    {"id": "notes", "title": "Notes", "storage": "repo", "path": "notes.md",
                     "status": "Discussion", "description": "Saved discussion"},
                    {"id": "review", "title": "Review", "storage": "outputs", "path": "review.html",
                     "status": "Draft", "description": "Existing review", "sha256": library.digest((self.outputs / "review.html").read_bytes())}]}]}

    def build(self):
        return library.build(self.catalogue, self.outputs, self.archive, self.repo)

    def test_local_check_does_not_require_external_storage(self):
        (self.outputs / "review.html").unlink()
        self.assertEqual(library.check(self.catalogue, self.repo, self.outputs, self.archive)["issues"], [])
        self.assertTrue(library.check(self.catalogue, self.repo, self.outputs, self.archive, external=True)["issues"])

    def test_workspace_links_resolve_encoded_paths_and_check_reading_bookmarks(self):
        index = self.outputs / "REVIEW-LIBRARY.md"
        (self.outputs.parent / "Start Here.html").write_text('<section id="reading-good"></section>')
        index.write_text("[ok](<../Start Here.html#reading-good>)\n"
                         "[stale](../Start%20Here.html#reading-old)\n"
                         "[lost](missing.html)\n[web](https://example.org)")
        self.assertEqual(library.markdown_links(index), {
            "links": 3, "issues": ["Missing reading anchor: ../Start%20Here.html#reading-old",
                                     "Missing target: missing.html"]})

    def test_preview_checks_real_unique_bookmarks_without_rewriting_the_index(self):
        index = self.outputs / "REVIEW-LIBRARY.md"
        index.write_bytes(b"[saved](missing.html)\r\n")
        (self.outputs / "reader.html").write_text(
            '<!-- id="reading-comment" --><p data-id="reading-data"></p>'
            '<script>const text = \'id="reading-script"\';</script>'
            '<a ID = reading-good></a><i id="reading-twice"></i><b id=reading-twice></b>')
        proposed = "\n".join(f"[{name}](reader.html#reading-{name})"
                             for name in ("%67ood", "comment", "data", "script", "twice"))
        report = library.markdown_links(index, content=proposed)
        self.assertEqual(report["links"], 5)
        self.assertEqual(report["issues"], [
            "Missing reading anchor: reader.html#reading-comment",
            "Missing reading anchor: reader.html#reading-data",
            "Missing reading anchor: reader.html#reading-script",
            "Duplicate reading anchor: reader.html#reading-twice",
        ])
        self.assertEqual(index.read_bytes(), b"[saved](missing.html)\r\n")
        self.assertEqual(library.markdown_links(index)["issues"], ["Missing target: missing.html"])

    def test_bad_reader_encoding_does_not_hide_other_navigation_problems(self):
        index = self.outputs / "README.md"
        (self.outputs / "invalid.html").write_bytes(b"\xff")
        result = library.markdown_links(index, content="[bad](invalid.html#reading-a) [lost](lost)")
        self.assertTrue(result["issues"][0].startswith("Unreadable reading target:"))
        self.assertEqual(result["issues"][1], "Missing target: lost")
        self.assertFalse(index.exists())

    def test_navigation_audit_distinguishes_archived_source_from_stale_reader(self):
        folder = self.repo / "docs/paper"
        folder.mkdir(parents=True)
        original = self.archive / "original.md"
        original.write_text("Exact discussion")
        entry = dict(reference="notes.md", path=original.name, sha256=library.digest(original.read_bytes()))
        (folder / "study-sources.json").write_text(json.dumps(
            dict(root=str(self.archive), entries=[entry])))
        for name in ("README.md", "REVIEW-LIBRARY.md"):
            (self.outputs / name).write_text("[review](review.html)")
        (self.outputs / "review.html").write_text("Other version")
        with patch("scripts.reviews.browser_links.check_links", return_value={"issues": []}) as viewer_check:
            report = library.audit_navigation(self.catalogue, self.repo, self.outputs, self.archive)
            viewer_check.assert_called_once_with(self.outputs, static=True)
            self.assertEqual(report["local"]["issues"], [])
            self.assertEqual(report["studies"]["checked"][0]["path"], str(original))
            self.assertEqual(len(report["issues"]), 1)
            self.assertIn("Reading target changed", report["issues"][0])
            original.write_text("Wrong version")
            viewer_check.return_value = {"issues": ["Missing static target"]}
            report = library.audit_navigation(self.catalogue, self.repo, self.outputs, self.archive)
            self.assertIn("SHA-256 mismatch", report["studies"]["issues"][0])
            self.assertIn("viewers: Missing static target", report["issues"])

    def test_bad_inventory_path_is_reported_without_hiding_other_missing_sources(self):
        self.catalogue['version_browser'] = 1
        folder = self.outputs / 'review-library'
        folder.mkdir()
        moved = self.archive / 'moved.md'
        moved.write_text('retained')
        rows = [dict(storage='outputs', path=str(self.outputs / 'changed.md')),
                dict(storage='outputs', path=str(moved)),
                dict(storage='repo', path='other.md')]
        (folder / 'versions.json').write_text(json.dumps({'inventory': rows}))
        with patch('scripts.reviews.ordered_library.verify_package', return_value=[]), \
                patch('scripts.reviews.browser_links.check_links', return_value={'issues': []}), \
                patch('scripts.reviews.versions.source_files', return_value=[]), \
                patch.dict(library.check.__globals__, relocated_external_directory=self.fail_resolution):
            issues = library.check(self.catalogue, self.repo, self.outputs, self.archive, external=True)['issues']
        self.assertTrue(any('changed.md' in i and 'size mismatch' in i for i in issues), issues)
        self.assertIn('Inventoried browser source outside current outputs inventory: ' + moved.as_posix(), issues)
        self.assertIn('Inventoried browser source missing: other.md', issues)

    @staticmethod
    def fail_resolution(path, **kwargs):
        if Path(path).name == 'moved.md':
            return Path(path)
        raise ValueError('size mismatch')

    def test_figure_layout_does_not_promote_retired_transport_guidance(self):
        self.catalogue['storage_layout']='figure-panel-v1'
        target=self.outputs/'figures/figure-03/assembly/versions/review.html'
        target.parent.mkdir(parents=True);target.write_bytes((self.outputs/'review.html').read_bytes())
        self.catalogue['groups'][0]['entries'][1]['path']=target.relative_to(self.outputs).as_posix()
        stale=self.archive/'repository-history/retired/obsolete-handoff.md'
        stale.parent.mkdir(parents=True);stale.write_text('Obsolete instructions retained as history')
        report=self.build();page=(self.outputs/report['snapshot']/'ALL-REVIEWS.html').read_text()
        self.assertIn('figures/figure-03/assembly/versions/review.html',page)
        self.assertNotIn('obsolete-handoff.md',page)

    def test_changed_external_review_cannot_be_published(self):
        (self.outputs / "review.html").write_text("manual edit")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.build()
        self.assertFalse((self.outputs / "START-HERE.html").exists())

    def test_publication_keeps_source_bytes_and_all_generated_links_work(self):
        before = (self.outputs / "review.html").read_bytes()
        report = self.build()
        snapshot = self.outputs / report["snapshot"]
        self.assertEqual((snapshot / "reading/notes.md").read_bytes(), (self.repo / "notes.md").read_bytes())
        self.assertEqual((self.outputs / "review.html").read_bytes(), before)
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.targets = []
            def handle_starttag(self, tag, attrs):
                if tag == "a" and "href" in dict(attrs):
                    self.targets.append(dict(attrs)["href"])
        for page in [self.outputs / "START-HERE.html", *snapshot.rglob("*.html")]:
            parser = Links()
            parser.feed(page.read_text())
            for target in parser.targets:
                if target.startswith("#"):
                    continue
                self.assertTrue((page.parent / unquote(target)).is_file(), (page, target))

    def test_external_manuscript_has_readable_snapshot_and_canonical_link(self):
        source = self.outputs / 'study.md'
        source.write_text('# Editable study\n\nA < B.\n')
        self.catalogue['groups'][0]['entries'].append({
            'id': 'external-study', 'title': 'External study', 'storage': 'outputs',
            'path': 'study.md', 'sha256': library.digest(source.read_bytes()),
            'status': 'Discussion', 'description': 'Canonical external source'})
        result = self.build()
        snapshot = self.outputs / result['snapshot']
        self.assertEqual((snapshot / 'reading/outputs/study.md').read_bytes(), source.read_bytes())
        viewer = (snapshot / 'reading/outputs/study.md.html').read_text()
        self.assertIn('Canonical source', viewer)
        self.assertIn('A &lt; B.', viewer)
        self.assertIn('reading/outputs/study.md.html', (self.outputs / 'START-HERE.html').read_text())

    def test_master_publication_replaces_its_section_and_links_markdown(self):
        old_outputs = self.outputs
        self.outputs = old_outputs.parent / 'Paper Figures' / 'Workspace'
        self.outputs.mkdir(parents=True)
        (self.outputs / 'Review Library').mkdir()
        (self.outputs / 'review.html').write_bytes((old_outputs / 'review.html').read_bytes())
        master = old_outputs.parent / 'START-HERE.html'
        master.write_text(
            '<body><p>Author overview</p>'
            '<!-- workspace-guide-start --><p>Prior library</p><!-- workspace-guide-end -->'
            '</body>', encoding='utf-8')
        control = self.outputs / 'Review Library' / 'catalogue-publication.json'
        control.write_text(json.dumps({'html_sha256': library.digest(master.read_bytes())}))
        result = self.build()
        first = master.read_bytes()
        self.assertIn(b'Author overview', first)
        self.assertNotIn(b'Prior library', first)
        self.assertIn(b"id='workspace-guide-search'", first)
        self.assertIn(b'getElementById("workspace-guide-search")', first)
        self.assertIn(b'reading/notes.md', first)
        self.assertFalse((self.outputs / 'START-HERE.html').exists())
        self.assertFalse(list((self.outputs / result['snapshot']).rglob('*.md.html')))
        self.assertFalse((self.outputs / result['snapshot'] / 'ALL-REVIEWS.html').exists())
        self.assertEqual(self.build()['html_sha256'], result['html_sha256'])
        self.assertEqual(master.read_bytes(), first)

    def test_manual_navigation_edits_are_preserved(self):
        self.build()
        page = self.outputs / "START-HERE.html"
        page.write_text("Author annotation")
        with self.assertRaisesRegex(ValueError, "unrecorded edits"):
            self.build()
        self.assertEqual(page.read_text(), "Author annotation")

    def test_manual_reading_snapshot_edits_are_preserved(self):
        result = self.build()
        notes = self.outputs / result["snapshot"] / "reading/notes.md"
        notes.write_text("Author annotation")
        with self.assertRaisesRegex(ValueError, "snapshot differs"):
            self.build()
        self.assertEqual(notes.read_text(), "Author annotation")

    def test_manual_markdown_index_edits_are_preserved(self):
        self.build()
        path = self.outputs / "REVIEW-LIBRARY.md"
        path.write_text("Author annotation")
        with self.assertRaisesRegex(ValueError, "unrecorded edits"):
            self.build()
        self.assertEqual(path.read_text(), "Author annotation")

    def test_catalogue_cannot_escape_roots_or_omit_external_identity(self):
        entry = self.catalogue["groups"][0]["entries"][1]
        entry["sha256"] = ""
        self.assertTrue(library.check(self.catalogue, self.repo, self.outputs, self.archive)["issues"])
        entry.update(storage="repo", path="../outside.md")
        self.assertTrue(library.check(self.catalogue, self.repo, self.outputs, self.archive)["issues"])


if __name__ == "__main__":
    unittest.main()
