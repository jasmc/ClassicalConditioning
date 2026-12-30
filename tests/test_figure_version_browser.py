import base64
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.reviews import library
from scripts.reviews.versions import Catalogue, SavedHTML, natural, scope_key, panel_views, sha, packed, figure_page
from scripts.reviews.ordered_library import ordered_groups, verify_package, verify_previous_sources

SVG=b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10"><path d="M0 0L20 10"/></svg>'
PNG=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')

class SourceAudit(unittest.TestCase):
    def test_reference_order_and_path_only_archive_protection(self):
        from scripts.reviews.versions import version_references
        from scripts.reviews.ordered_library import _version_sources
        source = dict(path='a', sha256='old', recovered_path='copy')
        legend = dict(path='legend')
        binding = dict(path='a', sha256='new')
        version = dict(source=source, legend=legend, state=None, source_bindings=[binding])
        self.assertEqual(list(version_references(version)), [source, legend, binding])
        self.assertEqual(dict(_version_sources([version])), {('a', 'old'): source, ('a', 'new'): binding})
        version.update(legend=None, state=legend)
        self.assertEqual(list(version_references(version)), [source, legend, binding])

    def test_invalid_bindings_fail_closed(self):
        from scripts.reviews.versions import version_references
        for invalid in [{}, dict(source=None), dict(source={}, source_bindings={}),
                        dict(source={}, source_bindings=[None]), dict(source={}, legend=False)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(version_references(invalid))

    def test_identity_is_path_and_hash_with_ledger_precedence(self):
        from scripts.reviews.ordered_library import _source_index
        first = dict(path='a', sha256='same', bytes=3)
        other = dict(path='b', sha256='same')
        older = dict(path='a', sha256='old')
        state = dict(path='state', sha256='new')
        versions = [dict(source=dict(first, bytes=2), legend=older, state=state)] * 2
        summary = {}
        refs, groups = _source_index([first, other], versions, {('a', 'old')}, summary)
        self.assertEqual(refs, _source_index([first, other], versions, {('a', 'old')}, None)[0])
        self.assertEqual(list(refs.values()), [first, other, state])
        self.assertEqual(groups[('a', 'same')], 'both')
        self.assertEqual(groups[('b', 'same')], 'ledger_only')
        self.assertEqual(summary['version_only'], dict(registered=2, reconciled=1, checked=0, failed=0))

    def test_audit_never_treats_absent_publication_as_success(self):
        with patch.object(Path, 'is_file', return_value=False):
            self.assertIn('publication missing', library.audit_sources(Path.cwd())['issues'][0])
        with patch('scripts.reviews.ordered_library.verify_package', return_value=[]):
            self.assertEqual(library.audit_sources(Path.cwd())['issue_count'], 1)

    def test_command_keeps_errors_and_failing_exit(self):
        result = dict(issues=['missing original', 'missing recovery'], historical_gaps=[{'path': 'old'}])
        with patch('sys.argv', ['review_library.py', 'audit-sources']), \
                patch.object(library, 'audit_sources', return_value=result), \
                patch('sys.stdout', new_callable=io.StringIO) as stdout, self.assertRaises(SystemExit) as exit_:
            library.main()
        self.assertEqual(exit_.exception.code, 1)
        self.assertEqual(json.loads(stdout.getvalue()), result)

    def test_summary_separates_package_errors_and_gaps_without_changing_exit(self):
        result = dict(sources={'both': {'failed': 1}}, issue_count=2, issues=['source', 'recovery'],
                      historical_gaps=[{'path': 'old'}])
        with patch('sys.argv', ['review_library.py', 'audit-sources', '--summary']), \
                patch.object(library, 'audit_sources', return_value=result), \
                patch('sys.stdout', new_callable=io.StringIO) as stdout, self.assertRaises(SystemExit) as exit_:
            library.main()
        self.assertEqual(exit_.exception.code, 1)
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary['issue_count'], 2)
        self.assertEqual(summary['other_issues'], 1)
        self.assertEqual(summary['historical_gap_count'], 1)


class FigureVersions(unittest.TestCase):
    def test_retained_figure_packages_in_consolidation_history_are_inventoried(self):
        from scripts.reviews.versions import source_files
        history = self.archive / 'repository-history'
        expected = []
        for suffix in ('ef', 'fgh'):
            folder = history / ('storage-consolidation-20261214-figure-01-' + suffix) / 'package'
            folder.mkdir(parents=True)
            for name in ('panel.svg', 'measurements.csv'):
                path = folder / name
                path.write_bytes(b'fixture')
                expected.append(('archive', path))
        control = history / 'storage-consolidation-2026-10-26'
        control.mkdir()
        (control / 'manifest-v3.json').write_text('{}')
        self.assertCountEqual(source_files(self.outputs, self.archive), expected)

    def test_full_discovery_preserves_supporting_archive_member_identities(self):
        from scripts.reviews.ordered_library import carry_archived_support
        path='/Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning-Archive/pilot.zip'
        current=dict(path=path,storage='archive',sha256='zip-hash',bytes=500,role='supporting file')
        previous=[dict(current,archive_control_sha256='manifest-hash'),
                  dict(path='old/source',archive_path=path,archive_member='source',sha256='member-hash')]
        fresh=[dict(current)]
        carry_archived_support(fresh,previous)
        self.assertEqual(fresh,previous)
        for inventory in ([],[dict(current,sha256='other')]):
            with self.assertRaisesRegex(ValueError,'missing or changed'):
                carry_archived_support(inventory,previous)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        base=Path(self.temp.name);self.repo=base/'repo';self.outputs=base/'outputs';self.archive=base/'archive';self.stage=base/'stage'
        for p in [self.repo,self.outputs,self.archive,self.stage]:p.mkdir()
        self.scope=self.outputs/'figures/figure-01/assembly/versions/example';self.scope.mkdir(parents=True)
    def discover(self):return Catalogue(self.outputs,self.archive,self.repo,self.stage).discover()
    def catalogue(self):
        groups=[]
        for n in [4,2,1,3]:
            p=self.outputs/f'figures/figure-{n:02}/INDEX.html';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('Old navigation '+str(n))
            groups.append(dict(id=f'figure-{n:02}-folders',title=f'Figure {n}',context='',entries=[dict(id=f'fig{n}',title=f'Open Figure {n}',storage='outputs',path=p.relative_to(self.outputs).as_posix(),sha256=sha(p.read_bytes()),kind='generated_navigation',description='Folders',status='Navigation')]))
        return dict(schema_version=1,version_browser=1,purpose='Figures and versions',reviewed='2026-10-27',groups=groups)
    def test_natural_and_scope_order(self):
        self.assertEqual(sorted(['v10','v2','v1'],key=natural),['v1','v2','v10'])
        scopes=['panels-c-f-i','panel-i','panel-a','assembly','panels-a-b-c']
        self.assertEqual(sorted(scopes,key=scope_key),['assembly','panel-a','panel-i','panels-a-b-c','panels-c-f-i'])
        self.assertEqual(sorted([12,'v2','02'],key=natural),['02',12,'v2'])

    def test_scoped_panel_default_overrides_only_its_letters(self):
        from scripts.reviews.panel_defaults import panel_defaults
        from classical_conditioning.figure_workspace import Snapshot
        folder = self.repo / 'docs/paper/figures/figure-02'
        scoped = folder / 'panels-g-h-i'
        scoped.mkdir(parents=True)
        for directory in (folder, scoped):
            view = {}
            for role in ('review', 'working_svg', 'legend'):
                path = directory / (role + '.txt')
                path.write_bytes((directory.name + role).encode())
                view[role] = dict(path=str(path), sha256=sha(path.read_bytes()))
            (directory / 'current-state.json').write_text(json.dumps(dict(default_display='draft', draft=view)))
        guard = Snapshot([])
        page = panel_defaults(2, self.repo, str, guard.bind_hashes)
        self.assertEqual(page.count('G–I checkpoint'), 3)
        self.assertEqual(page.count('Full assembly'), 6)
        self.assertEqual(page.count('No scoped freeze'), 9)
        self.assertEqual(page.count('No active comparison recorded'), 9)
        self.assertIn(str(scoped / 'legend.txt'), page)
        guard.check()
        (scoped / 'legend.txt').write_text('new manual edit')
        with self.assertRaises(Exception):
            guard.check()
    def test_page_only_republication_guards_and_preserves_old_pages(self):
        from scripts.reviews.incremental import republish_pages
        review=self.outputs/'review-library';review.mkdir()
        model=review/'versions.json';model.write_text('{"versions": []}')
        rows=[]
        for number in [1,2,3,4,0]:
            target=self.outputs/(f'figures/figure-{number:02}/INDEX.html' if number else 'shared/INDEX.html')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_text('old '+str(number))
            rows.append(dict(path=target.relative_to(self.outputs).as_posix(),sha256=sha(target.read_bytes())))
        control=review/'catalogue-publication.json'
        home=self.outputs/'START-HERE.html';home.write_text('<main><h1>Figures</h1></main>')
        rows.append(dict(path='START-HERE.html',sha256=sha(home.read_bytes())))
        control.write_text(json.dumps(dict(html_sha256=sha(home.read_bytes()),versions=dict(path='review-library/versions.json',sha256=sha(model.read_bytes())),generated_pages=rows)))
        locations=self.repo/'records/repository-archive/verified-artifact-locations.json'
        locations.parent.mkdir(parents=True);locations.write_text('{"entries": []}')
        history=self.archive/'repository-history/incremental-browser/navigation-originals';history.mkdir(parents=True)
        with patch('scripts.reviews.incremental.figure_page',return_value=b'new viewer'):
            result=republish_pages(self.outputs,self.archive,self.repo)
        self.assertEqual(result['pages'],6)
        self.assertIn('figure-04/INDEX.html#current-panels',home.read_text())
        self.assertEqual(json.loads(control.read_text())['html_sha256'],sha(home.read_bytes()))
        self.assertEqual(len(json.loads(locations.read_text())['entries']),6)
        self.assertEqual(len(list(history.iterdir())),6)
        self.assertEqual(model.read_text(),'{"versions": []}')
        before=locations.read_bytes()
        with patch('scripts.reviews.incremental.figure_page',return_value=b'new viewer'):
            self.assertEqual(republish_pages(self.outputs,self.archive,self.repo)['status'],'unchanged')
        self.assertEqual(locations.read_bytes(),before)
        self.assertEqual(len(list(history.iterdir())),6)
        target.write_text('manual edit')
        with patch('scripts.reviews.incremental.figure_page',return_value=b'other'):
            with self.assertRaises(Exception):republish_pages(self.outputs,self.archive,self.repo)
        self.assertEqual(target.read_text(),'manual edit')

    def test_readable_browsing_preserves_original_identities_and_labels(self):
        (self.scope/'technical_version-1.svg').write_bytes(SVG)
        data=self.discover()
        original=deepcopy(data['versions'])
        page=figure_page(1,data,self.outputs).decode()
        model=json.loads(page.split('id="version-catalogue">',1)[1].split('</script>',1)[0])
        self.assertEqual(model['versions'][0]['id'],original[0]['id'])
        self.assertEqual(model['versions'][0]['label'],original[0]['label'])
        self.assertIn('Original label: ',page)
        self.assertIn('displayLabel(v.label)',page)
        self.assertIn('v.label+',page)
        self.assertNotIn('position:sticky',page)
        self.assertIn('v.selected?',page)

    def test_figure_page_maps_historical_external_links_to_current_project_home(self):
        (self.scope/'v1.svg').write_bytes(SVG)
        (self.scope/'legend.md').write_text('Saved legend')
        catalogue=self.discover()
        entry=catalogue['versions'][0]
        entry['source']['path']='/Volumes/JOAQUIM/ClassicalConditioning Outputs/old.svg'
        destination=self.outputs/'old.svg'
        with patch('scripts.reviews.versions.relocated_external_directory', return_value=destination) as relocate:
            page=figure_page(1,catalogue,self.outputs)
        relocate.assert_any_call('/Volumes/JOAQUIM/ClassicalConditioning Outputs/old.svg')
        self.assertIn(b'../../old.svg',page)

    def test_inventory_readers_are_scoped_to_their_own_page_and_bound(self):
        from scripts.reviews.versions import inventory_target
        from classical_conditioning.figure_workspace import Snapshot, StaleFigureState
        workbook = self.repo / 'retained workbook.xlsx'
        workbook.write_bytes(b'catalogue')
        expected = sha(workbook.read_bytes())
        original = self.outputs / 'figures/figure-01/old.xlsx'
        row = dict(path=str(original), relative_path='figures/figure-01/old.xlsx',
                   role='supporting file', sha256=expected,
                   reader_repair=dict(path=workbook.name, sha256=expected))
        snapshot = Snapshot([])
        self.assertEqual(inventory_target(row, repo=self.repo, bind=snapshot.bind_hashes), workbook)
        snapshot.check()
        workbook.write_bytes(b'different')
        with self.assertRaises(StaleFigureState):
            snapshot.check()
        with self.assertRaises(ValueError):
            inventory_target(row, repo=self.repo)

        model = self.discover()
        row['reader_repair'] = dict(path=str(workbook), sha256=sha(workbook.read_bytes()))
        unrelated = dict(row, path=str(self.outputs/'figures/figure-02/old.xlsx'),
                         reader_repair=dict(path=str(self.repo/'missing.xlsx'), sha256=expected))
        model['inventory'].extend([row, unrelated])
        bindings = {}
        page = figure_page(1, model, self.outputs, bind=bindings.update)
        self.assertIn(b'retained%20workbook.xlsx', page)
        self.assertEqual(bindings[str(workbook.resolve())], row['reader_repair']['sha256'])
        self.assertEqual(row['path'], str(original))
        with self.assertRaises((FileNotFoundError, ValueError)):
            figure_page(2, model, self.outputs)

    def test_inventory_gap_is_visible_and_does_not_disable_picker_or_other_links(self):
        model = self.discover()
        before = figure_page(1, model, self.outputs)
        ref = 'figures/figure-01/unavailable.html'
        row = dict(path=str(self.outputs / ref), relative_path=ref, role='version',
                   sha256='a'*64, inventory_gap=dict(decision='HOLD', sha256='a'*64))
        model['inventory'].append(row)
        page = figure_page(1, model, self.outputs)
        self.assertIn(b'<strong>Unavailable</strong>', page)
        self.assertIn(ref.encode(), page)
        self.assertIn(b'HOLD', page)
        self.assertNotIn(b'href="unavailable.html"', page)
        self.assertEqual(page.split(b'id="version-catalogue">')[1],
                         before.split(b'id="version-catalogue">')[1])
        row['inventory_gap']['sha256'] = 'b'*64
        with self.assertRaisesRegex(ValueError, 'inventory gap'):
            figure_page(1, model, self.outputs)
        row.pop('inventory_gap')
        self.assertIn(b'href="unavailable.html"', figure_page(1, model, self.outputs))

    def test_reader_repair_changes_source_link_without_changing_preview(self):
        (self.scope/'v1.svg').write_bytes(SVG)
        catalogue = self.discover()
        source = catalogue['versions'][0]['source']
        row = next(r for r in catalogue['inventory'] if r.get('path') == source['path'])
        reading = self.scope/'reading.html'
        reading.write_bytes(b'<html>Reading copy</html>')
        row['reader_repair'] = dict(path=str(reading), sha256=sha(reading.read_bytes()))
        page = figure_page(1, catalogue, self.outputs).decode()
        model = json.loads(page.split('id="version-catalogue">',1)[1].split('</script>',1)[0])
        entry = model['versions'][0]
        self.assertTrue(entry['url'].endswith('/v1.svg'))
        self.assertTrue(entry['source_url'].endswith('/reading.html'))
        self.assertEqual(entry['source'], source)

    def test_missing_historical_source_never_links_to_replacement(self):
        (self.scope/'v1.svg').write_bytes(SVG)
        (self.scope/'legend.md').write_text('Saved legend')
        catalogue=self.discover()
        catalogue['versions'][0]['source']['unavailable_reason']='Original HTML unavailable'
        page=figure_page(1,catalogue,self.outputs)
        self.assertIn(b'"source_url": null',page)
        self.assertIn(b'Original HTML unavailable',page)

    def test_classified_supporting_files_require_complete_exact_set(self):
        from scripts.reviews.incremental import classified_supporting_rows
        from classical_conditioning.figure_workspace import sha
        source=self.outputs/'study.csv';source.write_bytes(b'data')
        row=dict(path=str(source),size=4,sha256=sha(b'data'),classification='study data')
        result=classified_supporting_rows([row],self.outputs,self.archive,[('outputs',source)],[])
        self.assertEqual(result[0]['role'],'supporting file')
        self.assertEqual(result[0]['sha256'],sha(b'data'))
        with self.assertRaisesRegex(ValueError,'unclassified'):
            classified_supporting_rows([],self.outputs,self.archive,[('outputs',source)],[])
        source.write_bytes(b'else')
        with self.assertRaisesRegex(ValueError,'changed'):
            classified_supporting_rows([row],self.outputs,self.archive,[('outputs',source)],[])

    def test_historical_view_links_to_recovered_source_and_legend(self):
        (self.scope/'v1.svg').write_bytes(SVG)
        (self.scope/'legend.md').write_text('Saved legend')
        catalogue = self.discover()
        entry = catalogue['versions'][0]
        (self.scope/'history').mkdir()
        (self.scope/'history'/'saved.svg').write_bytes(SVG)
        (self.scope/'history'/'saved.md').write_text('Saved legend')
        entry['source']['recovered_path'] = str(self.scope/'history'/'saved.svg')
        entry['legend']['recovered_path'] = str(self.scope/'history'/'saved.md')
        entry['preview'] = entry['source']['path']
        embedded = deepcopy(entry)
        embedded.update(id='embedded', source={'path':str(self.scope/'wrapper.html'), 'sha256':sha(b'html')})
        catalogue['versions'].append(embedded)
        page = figure_page(1, catalogue, self.outputs).decode()
        model = json.loads(page.split('id="version-catalogue">',1)[1].split('</script>',1)[0])
        view = model['versions'][0]
        self.assertEqual(view['url'], view['source_url'])
        self.assertTrue(view['source_url'].endswith('/history/saved.svg'))
        self.assertTrue(view['legend_url'].endswith('/history/saved.md'))
        self.assertEqual(view['legend']['path'], entry['legend']['path'])
        self.assertEqual(model['versions'][-1]['url'], view['url'])
        self.assertTrue(model['versions'][-1]['source_url'].endswith('/wrapper.html'))

    def test_binding_reconciliation_preserves_identity_and_authenticates_recovery(self):
        from scripts.reviews.incremental import reconcile_version_bindings
        from classical_conditioning.figure_workspace import sha
        saved=self.outputs/'old-legend.md';saved.write_bytes(b'old')
        original=[dict(id='retained',source=dict(path='missing.html',sha256='1'*64),
                       legend=dict(path='legend.md',sha256=sha(b'old')))]
        transitions=[dict(kind='source',path='missing.html',sha256='1'*64,unavailable_reason='Exact source unavailable'),
                     dict(kind='legend',path='legend.md',sha256=sha(b'old'),recovered_path=str(saved))]
        updated,guards=reconcile_version_bindings(original,transitions)
        self.assertEqual(updated[0]['id'],'retained')
        self.assertEqual(updated[0]['source']['unavailable_reason'],'Exact source unavailable')
        self.assertEqual(Path(updated[0]['legend']['recovered_path']),saved.resolve())
        self.assertEqual(original[0]['legend'].get('recovered_path'),None)
        self.assertEqual(guards[0]['sha256'],sha(b'old'))
        saved.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
            reconcile_version_bindings(original,transitions)

    def test_logical_recovered_references_round_trip_through_resolver(self):
        from scripts.reviews.incremental import reconcile_version_bindings
        saved=self.scope/'recovered.svg';saved.write_bytes(SVG)
        logical='/Volumes/JOAQUIM/Analysis + Paper/Outputs/recovered.svg'
        original=[dict(id='retained',source=dict(path='old.svg',sha256=sha(SVG)),legend={})]
        transitions=[dict(kind='source',path='old.svg',sha256=sha(SVG),recovered_path=str(saved))]
        with patch('scripts.reviews.incremental.normalized_reference',return_value=logical):
            updated,guards=reconcile_version_bindings(original,transitions)
        self.assertEqual(updated[0]['source']['recovered_path'],logical)
        self.assertEqual(guards[0]['path'],str(saved.resolve()))
        catalogue={'inventory':[], 'documented_gaps':[], 'issues':[], 'versions':[{**updated[0], 'figures':[1], 'scope':'assembly', 'artifact_sha256':sha(SVG),
                    'preview':'old.svg', 'label':'old', 'family':'Saved artwork',
                    'status':'Retained', 'role':'artwork'}]}
        with patch('scripts.reviews.versions.resolve_artifact',return_value=saved) as resolve:
            page=figure_page(1,catalogue,self.outputs)
        self.assertTrue(resolve.call_count >= 1)
        resolve.assert_any_call(logical,expected_sha256=sha(SVG),allow_historical=False)
        self.assertIn(b'recovered.svg',page)

    def test_external_recovery_serializes_volume_reference_and_resolves_on_host(self):
        from scripts.reviews.incremental import reconcile_version_bindings
        saved=self.scope/'recovered.svg';saved.write_bytes(SVG)
        original=[dict(id='retained',source=dict(path='old.svg',sha256=sha(SVG)),legend={})]
        transitions=[dict(kind='source',path='old.svg',sha256=sha(SVG),recovered_path=str(saved))]
        with patch('os.environ', dict(os.environ, CLASSICAL_CONDITIONING_JOAQUIM_ROOT=self.temp.name)):
            updated,_=reconcile_version_bindings(original,transitions,repo=self.repo)
            logical=updated[0]['source']['recovered_path']
            self.assertTrue(logical.startswith('/Volumes/JOAQUIM/'))
            from classical_conditioning.external_artifacts import resolve_artifact
            self.assertEqual(resolve_artifact(logical,expected_sha256=sha(SVG),repo=self.repo),saved.resolve())

    def test_reconciled_history_checks_both_generations(self):
        from scripts.reviews.ordered_library import reconciled_history
        live = self.scope / 'mutable.html'
        live.write_bytes(b'current')
        old = dict(path=str(live), sha256=sha(b'prior'), bytes=5)
        def record(name, data):
            raw = json.dumps(data).encode()
            (self.outputs/name).write_bytes(raw)
            return sha(raw)
        receipt = dict(prior_ledger_path='old-ledger.json', prior_model_path='old-model.json',
                       transitions=[dict(old, kind='source', unavailable_reason='Historical wrapper unavailable')],
                       current_sources=[dict(path=str(live), sha256=sha(b'current'), bytes=7)])
        receipt['prior_ledger_sha256'] = record('old-ledger.json', [old])
        receipt['prior_model_sha256'] = record('old-model.json', {'versions':[]})
        publication = dict(reconciliation=dict(path='receipt.json',sha256=record('receipt.json',receipt)))
        self.assertEqual(reconciled_history(self.outputs, publication), {(str(live),sha(b'prior'))})
        live.write_bytes(b'manual edit')
        with self.assertRaises(ValueError):
            reconciled_history(self.outputs, publication)
        live.write_bytes(b'current')
        receipt['transitions'][0]['sha256'] = sha(b'other')
        publication['reconciliation']['sha256'] = record('receipt.json', receipt)
        with self.assertRaisesRegex(ValueError, 'both source generations'):
            reconciled_history(self.outputs, publication)

    def _reconciliation_fixture(self):
        library_dir = self.outputs / 'review-library'
        library_dir.mkdir()

        def record(name, value):
            raw = packed(value)
            (self.outputs / name).write_bytes(raw)
            return sha(raw)

        live = self.scope / 'mutable.html'
        live.write_bytes(b'current')
        current = dict(path=str(live), sha256=sha(b'current'), bytes=7)
        old = dict(path=str(live), sha256=sha(b'prior'))
        gap = dict(path=str(live), sha256=sha(b'older'), unavailable_reason='Recorded gap')
        recovery = self.archive / 'original.html'
        independent = self.scope / 'independent.svg'
        independent.write_bytes(b'changed')
        binding = dict(path=str(independent), sha256=sha(SVG))
        receipt = dict(
            prior_ledger_path='prior.json', prior_ledger_sha256=record('prior.json', [old, gap]),
            prior_model_path='model.json', prior_model_sha256=record('model.json', {'versions': []}),
            current_sources=[current],
            transitions=[dict(old, kind='source', recovered_path=str(recovery)),
                         dict(gap, kind='source')],
        )
        versions = [dict(id='retained', source=old, state=gap, source_bindings=[binding])]
        publication = dict(
            reconciliation=dict(path='receipt.json', sha256=record('receipt.json', receipt)),
            versions=dict(path='versions.json', sha256=record('versions.json', {'versions': versions})),
            source_guards=dict(path='guards.json', sha256=record('guards.json', [old, current])),
        )
        record('review-library/catalogue-publication.json', publication)
        return publication, recovery, independent, gap

    def test_new_recovery_requires_registered_path_and_exact_bytes(self):
        from scripts.reviews.ordered_library import reconciled_history
        publication, recovery, _, gap = self._reconciliation_fixture()
        recovery.write_bytes(b'prior')
        ledger = self.repo / 'records/repository-archive/verified-artifact-locations.json'
        ledger.parent.mkdir(parents=True)
        original = self.archive / 'original-state.json'
        original.write_bytes(b'older')
        record = dict(references=['another-path'], sha256=gap['sha256'],
                      archive_root=str(self.archive), relative_path=original.name)

        def check():
            ledger.write_bytes(packed(dict(entries=[record])))
            gaps = []
            reconciled_history(self.outputs, publication, repo=self.repo, historical_gaps=gaps)
            return gaps

        self.assertEqual(check(), [gap])
        record['references'] = [gap['path']]
        self.assertEqual(check(), [])
        original.write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            check()
        original.unlink()
        with self.assertRaises(FileNotFoundError):
            check()

    def test_missing_recovery_preserves_failure_gaps_and_independent_source_checks(self):
        from scripts.reviews.ordered_library import reconciled_history
        publication, recovery, independent, gap = self._reconciliation_fixture()
        with self.assertRaises(FileNotFoundError) as failure:
            reconciled_history(self.outputs, publication)
        self.assertIn(str(recovery), str(failure.exception))
        gaps = []
        issues = verify_package(self.outputs, historical_gaps=gaps)
        self.assertEqual(len(issues), 2)
        self.assertEqual(issues[0], 'Browser reconciliation verification failed: ' + str(failure.exception))
        self.assertIn('Browser source advanced: ' + str(independent), issues[1])
        self.assertEqual(gaps, [gap])

    def test_changed_recovery_stops_before_independent_source_reads(self):
        from scripts.reviews import ordered_library
        _, recovery, independent, _ = self._reconciliation_fixture()
        recovery.write_bytes(b'wrong')
        gaps = []
        with patch.object(ordered_library, 'resolve_artifact', wraps=ordered_library.resolve_artifact) as resolve:
            issues = verify_package(self.outputs, historical_gaps=gaps)
        self.assertEqual(len(issues), 1)
        self.assertIn('Browser reconciliation verification failed:', issues[0])
        self.assertIn(str(recovery), issues[0])
        self.assertNotIn(independent, [Path(call.args[0]) for call in resolve.call_args_list])
        self.assertEqual(gaps, [])

    def test_reconciled_history_checks_exact_embedded_svg(self):
        from scripts.reviews.ordered_library import reconciled_history
        svg = self.scope / 'retired.svg'
        wrapper = svg.with_suffix('.html')
        wrapper.write_bytes(b'<body>' + SVG + b'</body>')
        old = dict(path=str(svg), sha256=sha(b'prior'), bytes=5)

        def record(name, value):
            data = json.dumps(value).encode()
            (self.outputs / name).write_bytes(data)
            return sha(data)

        receipt = dict(prior_ledger_path='old-ledger.json', prior_model_path='old-model.json',
                       transitions=[dict(old, kind='source', unavailable_reason='Recorded gap')],
                       current_sources=[
                           dict(path=str(svg), sha256=sha(SVG), bytes=len(SVG)),
                           dict(path=str(wrapper), sha256=sha(wrapper.read_bytes()),
                                bytes=wrapper.stat().st_size),
                       ])
        receipt['prior_ledger_sha256'] = record('old-ledger.json', [old])
        receipt['prior_model_sha256'] = record('old-model.json', {'versions': []})
        publication = dict(
            reconciliation=dict(path='receipt.json', sha256=record('receipt.json', receipt)),
            retained_reconciliation_sources={str(svg): {'embedded_in': str(wrapper)}},
        )
        self.assertEqual(reconciled_history(self.outputs, publication),
                         {(str(svg), sha(b'prior')), (str(svg), sha(SVG))})
        wrapper.write_bytes(b'<body>' + SVG.replace(b'20 10', b'30 10') + b'</body>')
        with self.assertRaises(ValueError):
            reconciled_history(self.outputs, publication)
        self.assertFalse(svg.exists())

    def test_guarded_reconciliation_preserves_prior_version_ids(self):
        from scripts.reviews.incremental import reconcile_browser
        image=self.scope/'v1.svg';image.write_bytes(SVG);(self.scope/'legend.md').write_text('Saved legend')
        cat=self.catalogue();library.build(cat,self.outputs,self.archive,self.repo)
        publication=json.loads((self.outputs/'review-library/catalogue-publication.json').read_bytes())
        prior_path=self.outputs/publication['versions']['path'];prior_raw=prior_path.read_bytes()
        prior=json.loads(prior_raw);original={v['id'] for v in prior['versions']}
        preserved=self.outputs/'review-library/prior-model.json';preserved.write_bytes(prior_raw)
        history=self.archive/'repository-history/incremental-browser/navigation-originals';history.mkdir(parents=True)
        registry=self.repo/'records/repository-archive/verified-artifact-locations.json';registry.parent.mkdir(parents=True);registry.write_text('{"entries":[]}')
        classification=self.repo/'classification.json';classification.write_text('{"entries":[]}')
        fresh=self.scope/'fresh.html';fresh.write_bytes(b'<figure>'+SVG+b'<figcaption>Fresh caption</figcaption></figure>')
        extra=[dict(path=str(fresh),size=fresh.stat().st_size,sha256=sha(fresh.read_bytes()),classification='retained view')]
        result=reconcile_browser(self.outputs,self.archive,self.repo,extra,[],[],preserved,[image,fresh],classification_source=classification)
        self.assertEqual(result['status'],'published')
        model=json.loads(prior_path.read_bytes())
        self.assertTrue(original.issubset({v['id'] for v in model['versions']}))
        self.assertEqual(preserved.read_bytes(),prior_raw)
        self.assertEqual(verify_package(self.outputs),[])

    def test_html_parser_handles_nested_svg_and_ignores_script_markup(self):
        d=SavedHTML('<h2>V2</h2><script id="fake">const x="<img src=\'bad\'>";</script><svg><svg><path/></svg></svg><figure><img src="x.png"><figcaption>Exact caption</figcaption></figure>')
        self.assertEqual(len(d.visuals),2);self.assertEqual(d.visuals[0]['raw'],b'<svg><svg><path/></svg></svg>')
        self.assertEqual(d.visuals[1]['caption'],'Exact caption')
    def test_same_picture_with_distinct_source_context_is_not_merged(self):
        for name in ['v2.svg','v10.svg']:(self.scope/name).write_bytes(SVG)
        (self.scope/'legend.md').write_text('Saved bundle legend')
        d=self.discover();rows=[r for r in d['versions'] if r['role']=='version']
        self.assertEqual(len(rows),2);self.assertNotEqual(rows[0]['id'],rows[1]['id'])
        self.assertEqual(rows[0]['artifact_sha256'],rows[1]['artifact_sha256']);self.assertEqual(rows[0]['legend']['binding'],'bundle legend')
    def test_html_data_images_zip_and_embedded_archive_are_accounted(self):
        data=base64.b64encode(PNG).decode();archive={'files':{'frozen.svg':{'base64':base64.b64encode(SVG).decode(),'sha256':sha(SVG)}}}
        (self.scope/'review.html').write_text('<h2>V2</h2><figure><img src="data:image/png;base64,'+data+'"><figcaption>Legend V2</figcaption></figure><script id="archive">'+json.dumps(archive)+'</script>')
        with zipfile.ZipFile(self.scope/'saved.zip','w') as z:z.writestr('v1.svg',SVG)
        d=self.discover();self.assertEqual(len(d['versions']),3)
        self.assertTrue(any(r['legend']['text']=='Legend V2' for r in d['versions']))
        self.assertTrue(any(r.get('role')=='archive artwork' for r in d['inventory']))
    def test_embedded_legend_and_explicit_image_context_are_retained(self):
        (self.scope/'figure.svg').write_bytes(SVG)
        (self.scope/'figure.html').write_text('<article><h2>Version one</h2><img src="figure.svg"><div class="legend"><p>Exact saved associated legend with source definitions.</p></div></article>')
        d=self.discover();rows=[r for r in d['versions'] if r['source']['path'].endswith('figure.svg')]
        self.assertEqual(rows[0]['legend']['text'],'Exact saved associated legend with source definitions.')
        self.assertIn('context_source',rows[0]['legend'])

    def test_legend_edits_are_detected_by_external_check(self):
        (self.scope/'v2.svg').write_bytes(SVG);legend=self.scope/'legend.md';legend.write_text('Saved legend')
        cat=self.catalogue();library.build(cat,self.outputs,self.archive,self.repo);legend.write_text('Changed legend')
        self.assertTrue(any(str(legend) in issue for issue in library.check(cat,self.repo,self.outputs,self.archive,external=True)['issues']))

    def test_native_svg_companion_uses_exact_embedded_svg_and_saved_legend(self):
        (self.scope/'figure-01-v11-editing.svg').write_bytes(b'<?xml version="1.0"?>'+SVG)
        (self.scope/'figure-01-v11-editing.html').write_text(SVG.decode()+'<div class="legend">Saved native SVG companion legend.</div>')
        d=self.discover();native=next(r for r in d['versions'] if r['source']['path'].endswith('figure-01-v11-editing.svg'))
        self.assertEqual(native['family'],'Presentation drafts');self.assertEqual(native['legend']['text'],'Saved native SVG companion legend.')

    def test_combined_historical_page_assigns_each_explicit_figure_heading(self):
        (self.scope/'combined.html').write_text('<h2>Figure 1 candidate</h2>'+SVG.decode()+'<h2>Figure 2 original</h2>'+SVG.decode())
        data=self.discover();self.assertEqual([r['figures'] for r in data['versions']],[[1],[2]])
        self.assertEqual(len({r['id'] for r in data['versions']}),2)

    def test_selected_preview_does_not_follow_subsequent_working_edits(self):
        art=self.scope/'working.svg';art.write_bytes(SVG);legend=self.scope/'legend.md';legend.write_text('Selected legend')
        state=self.repo/'docs/paper/figures/figure-01/current-state.json';state.parent.mkdir(parents=True)
        state.write_text(json.dumps(dict(figure_id='fig1',default_display='draft',draft=dict(working_svg=dict(path=str(art),sha256=sha(SVG)),legend=dict(path=str(legend),sha256=sha(legend.read_bytes()))))))
        d=self.discover();e=next(v for v in d['versions'] if v['selected'])
        self.assertTrue(e['snapshot_preview']);self.assertTrue(e['preview'].startswith('version-assets/'))
        art.write_bytes(b'manual working change');self.assertEqual((self.stage/e['preview']).read_bytes(),SVG)

    def test_corruption_of_prepared_preview_prevents_publication(self):
        from scripts.reviews import ordered_library
        (self.scope/'image.html').write_text('<img src="data:image/png;base64,'+base64.b64encode(PNG).decode()+'">')
        cat=self.catalogue();publish=ordered_library.publish_controls
        def corrupt(plan):
            payload=next((self.outputs/'review-library/version-assets').glob('*'));payload.write_bytes(b'concurrent edit')
            return publish(plan)
        with patch.object(ordered_library,'publish_controls',side_effect=corrupt):
            with self.assertRaisesRegex(ValueError,'advanced'):library.build(cat,self.outputs,self.archive,self.repo)
        self.assertFalse((self.outputs/'START-HERE.html').exists())

    def test_new_retained_version_requires_and_survives_catalogue_refresh(self):
        (self.scope/'v1.svg').write_bytes(SVG);cat=self.catalogue();library.build(cat,self.outputs,self.archive,self.repo)
        new=self.scope/'v2.svg';new.write_bytes(SVG)
        self.assertTrue(any('Uninventoried' in issue and new.as_posix() in issue for issue in library.check(cat,self.repo,self.outputs,self.archive,external=True)['issues']))
        library.build(cat,self.outputs,self.archive,self.repo)
        self.assertEqual(library.check(cat,self.repo,self.outputs,self.archive,external=True)['issues'],[])

    def test_corrupt_embedded_payload_fails(self):
        (self.scope/'bad.html').write_text('<script id="archive">'+json.dumps({'files':{'x.svg':{'base64':base64.b64encode(SVG).decode(),'sha256':'0'*64}}})+'</script>')
        with self.assertRaisesRegex(ValueError,'Corrupt embedded'):self.discover()
    def test_missing_legend_and_unavailable_image_are_visible_exceptions(self):
        (self.scope/'x.svg').write_bytes(SVG);(self.scope/'review.html').write_text('<img src="missing.png">')
        d=self.discover();self.assertEqual({r['reason'] for r in d['issues']},{'No saved legend association','Missing local image'})
        self.assertNotEqual(d['coverage']['status'],'complete')
    def test_explicit_panel_groups_are_isolated_without_other_panel_artwork(self):
        spec=dict(final_size_mm=[20,10],allocations=[dict(id='A',kind='panel',box_mm=[0,0,10,10],group_ids=['owned-A']),dict(id='B',kind='panel',box_mm=[10,0,10,10],group_ids=['owned-B'])])
        raw=('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10"><metadata id="layout-frames">'+json.dumps(spec)+'</metadata><defs><clipPath id="clip"><rect width="10" height="10"/></clipPath></defs><g transform="translate(1 0)"><g id="owned-A"><path id="a" d="M0 0L1 1"/></g><g id="owned-B"><path id="b"/></g></g></svg>').encode()
        views=panel_views(raw);self.assertEqual(len(views),2);self.assertIn(b'owned-A',views[0]['raw']);self.assertNotIn(b'owned-B',views[0]['raw']);self.assertIn(b'translate(1 0)',views[0]['raw']);self.assertIn(b'clipPath',views[0]['raw'])
        self.assertEqual(panel_views(SVG),[])
    def test_one_figure_section_and_panel_sort(self):
        cat=self.catalogue();cat['groups'].append(dict(id='figure-2-g',title='G',context='',entries=[dict(id='g',title='G guide',storage='outputs',path='figures/figure-02/panel-g/study.md',status='Study',description='Guide')]))
        groups=ordered_groups(cat);self.assertEqual([g['figure'] for g in groups],[1,2,3,4]);self.assertEqual(len(groups[1]['entries']),2)
    def test_guarded_build_preserves_art_and_uses_one_browser_per_figure(self):
        (self.scope/'v2.svg').write_bytes(SVG);(self.scope/'legend.md').write_text('Saved legend')
        cat=self.catalogue();report=library.build(cat,self.outputs,self.archive,self.repo)
        home=(self.outputs/'START-HERE.html').read_text(encoding='utf-8');self.assertEqual([home.index('<h2>Figure '+str(n)+'</h2>') for n in [1,2,3,4]],sorted(home.index('<h2>Figure '+str(n)+'</h2>') for n in [1,2,3,4]))
        self.assertNotIn('href="shared/INDEX.html"', home)
        self.assertIn('ALL-REVIEWS.html', home)
        self.assertTrue((self.outputs/'shared/INDEX.html').is_file())
        self.assertEqual((self.scope/'v2.svg').read_bytes(),SVG)
        page=(self.outputs/'figures/figure-01/INDEX.html').read_text(encoding='utf-8');self.assertIn('version-catalogue',page);self.assertIn('art.replaceChildren()',page);self.assertNotIn('localStorage',page)
        self.assertEqual(library.check(cat,self.repo,self.outputs,self.archive,external=True)['issues'],[])
        (self.scope/'v2.svg').write_bytes(SVG.replace(b'20 10',b'30 10'))
        with self.assertRaisesRegex(ValueError,'Historical browser source changed'):library.build(cat,self.outputs,self.archive,self.repo)
    def test_layout_and_study_updates_reuse_verified_reading_links(self):
        from scripts.reviews import ordered_library
        catalogue = self.catalogue()
        # Seed the generated navigation inventory before introducing study inputs.
        library.build(catalogue, self.outputs, self.archive, self.repo)
        for name in ['notes', 'comparison']:
            (self.repo / (name + '.md')).write_text(name)
            catalogue['groups'][0]['entries'].append(dict(
                id=name, title=name, storage='repo', path=name+'.md',
                status='Study', description='Saved notes',
            ))
        def publish():
            return library.build(catalogue, self.outputs, self.archive, self.repo)

        first = publish()
        review = self.outputs / 'review-library'
        original = self.outputs / first['snapshot']
        publish_controls = ordered_library.publish_controls
        with patch.object(ordered_library, 'publish_controls', wraps=publish_controls) as commit:
            self.assertEqual(publish(), first)
            self.assertEqual(commit.call_args.args[0]['controls'], [])
        render = ordered_library.figure_page
        with patch.object(ordered_library, 'figure_page', side_effect=lambda *a, **kw: render(*a, **kw) + b'\n'):
            self.assertEqual(publish()['snapshot'], first['snapshot'])
        self.assertEqual(len([p for p in review.iterdir() if p.is_dir()]), 2)
        (self.repo / 'notes.md').write_text('Updated discussion')
        changed = publish()
        current = self.outputs / changed['snapshot']
        self.assertEqual((current / 'reading/notes.md').read_text(), 'Updated discussion')
        self.assertEqual((original / 'reading/notes.md').read_text(), 'notes')
        self.assertFalse((current / 'reading/comparison.md').exists())
        index = (self.outputs / 'REVIEW-LIBRARY.md').read_bytes()
        self.assertIn((first['snapshot'] + '/reading/comparison.md.html').encode(), index)
        self.assertIn((changed['snapshot'] + '/reading/notes.md.html').encode(), index)
        self.assertEqual(publish(), changed)
        self.assertEqual(verify_package(self.outputs, sources=False), [])
        (self.repo / 'notes.md').write_text('notes')
        self.assertEqual(publish(), first)
        (self.repo / 'notes.md').write_text('Updated discussion')
        self.assertEqual(publish(), changed)
        (original / 'reading/comparison.md').write_text('unrecorded edit')
        self.assertTrue(any('reading member changed' in err for err in verify_package(self.outputs, sources=False)))
        with self.assertRaisesRegex(ValueError, 'reading member changed'):
            publish()

    def test_ordered_master_rebuild_keeps_one_html_landing(self):
        base = self.outputs.parent
        self.outputs = base / 'Paper Figures' / 'Workspace'
        self.scope = self.outputs / 'figures/figure-01/assembly/versions/example'
        self.scope.mkdir(parents=True)
        (self.scope / 'v1.svg').write_bytes(SVG)
        review = self.outputs / 'Review Library'
        review.mkdir()
        note = self.repo / 'notes.md'
        note.write_text('The saved comparison.')
        catalogue = self.catalogue()
        catalogue['groups'][0]['entries'].append(dict(
            id='notes', title='Notes', storage='repo', path='notes.md',
            status='Discussion', description='Saved notes',
        ))
        initial = library.build(catalogue, self.outputs, self.archive, self.repo)
        from scripts.reviews.figure_shelf import merge_workspace_guide
        master = base / 'START-HERE.html'
        prior_landing = self.outputs / 'START-HERE.html'
        master.write_bytes(merge_workspace_guide(
            b'<body><p>Project introduction</p></body>', prior_landing.read_bytes(), master, prior_landing,
        ))
        initial['html_sha256'] = sha(master.read_bytes())
        for row in initial['generated_pages']:
            if row['path'] == 'START-HERE.html':
                row.update(path='../../START-HERE.html', sha256=initial['html_sha256'])
        (review / 'catalogue-publication.json').write_text(json.dumps(initial))
        prior_landing.unlink()

        publication = library.build(catalogue, self.outputs, self.archive, self.repo)
        page = master.read_bytes()
        self.assertIn(b'Project introduction', page)
        self.assertNotIn(b'Shared%20Studies/INDEX.html', page)
        self.assertNotIn(b'versions.json', page)
        self.assertIn(b'<!--compact-figure-navigation-->', page)
        self.assertIn(b'workspace-guide-topic-results" hidden', page)
        self.assertIn(b'figure-01/INDEX.html#current-panels', page)
        viewer = self.outputs / 'figures/figure-01/INDEX.html'
        self.assertIn(b'href="../../../../START-HERE.html"', viewer.read_bytes())
        self.assertNotIn(b'Shared inventory and recovery', page)
        self.assertTrue((review / 'versions.json').is_file())
        self.assertTrue((self.outputs/'Shared Studies/INDEX.html').is_file())
        self.assertIn(b'reading/notes.md', page)
        self.assertEqual(publication['html_sha256'], sha(page))
        self.assertIn('../../START-HERE.html', [row['path'] for row in publication['generated_pages']])
        self.assertFalse((self.outputs / 'START-HERE.html').exists())
        snapshot = self.outputs / publication['snapshot']
        self.assertFalse((snapshot / 'ALL-REVIEWS.html').exists())
        self.assertFalse(list(snapshot.rglob('*.md.html')))
        self.assertEqual(verify_package(self.outputs, sources=False), [])
        self.assertNotIn(b'@SNAPSHOT@', page)
        from urllib.parse import quote
        self.assertIn(quote(initial['snapshot'] + '/reading/notes.md').encode(), page)
        self.assertFalse((snapshot/'reading/notes.md').exists())
        manifest_bytes = (snapshot/'manifest.json').read_bytes()
        active = 'manifest-current-' + sha(manifest_bytes)[:16] + '.json'
        (snapshot/active).write_bytes(manifest_bytes)
        publication['snapshot_manifest'] = active
        (review/'catalogue-publication.json').write_bytes(packed(publication))
        self.assertEqual(library.build(catalogue, self.outputs, self.archive, self.repo), publication)

    def test_compact_master_preserves_aliases_and_validates_guide_on_refresh(self):
        from scripts.reviews.figure_shelf import compact_navigation, publish_landing, refresh_landing
        master = self.outputs.parent / 'START-HERE.html'
        outputs = master.parent / 'Paper Figures' / 'Workspace'
        review = outputs / 'Review Library'
        review.mkdir(parents=True)
        legend = outputs / 'legend.md'
        legend.write_text('reviewed')
        (review / 'guide-00.json').write_text(json.dumps({
            'figure': 0, 'html': 'obsolete guide', 'files': {'legend.md': sha(legend.read_bytes())},
        }))
        # Guide cards and old checkpoint bookmarks belong to the author page.
        # Both full publication and pages-only refresh must preserve them.
        cards = (b'<article id="figure-3"><a href="Analysis/docs/paper/figures/figure-03/README.md">'
                 b'Figure 3 guide</a></article><article id="figure-4">'
                 b'<a href="Analysis/docs/paper/figures/figure-04/README.md">Figure 4 guide</a></article>')
        bookmarks = (b'<a id="reading-old"></a><a class="reading-bookmark" id="current-panel-a" '
                     b'href="viewer.html#figure-03-frozen-december">December checkpoint</a>')
        old = (b'<body>' + cards + b'<!-- workspace-guide-start --><!-- workspace-guide-end -->'
               + bookmarks + b'</body>')
        master.write_bytes(old)
        topics = [(2, '#reading-old', 'G & H', 'Review', word) for word in ('early', 'late')]
        nav = compact_navigation(outputs, [1, 2, 3, 4], topics, {2: ['figure-2-g']})
        page = publish_landing(outputs, nav, old)
        self.assertEqual(publish_landing(outputs, nav, page), page)
        self.assertEqual(page.count(b'href="#reading-old"'), 1)
        self.assertIn(b'G &amp; H', page)
        self.assertIn(b'Review early late', page)
        self.assertIn(b'id="workspace-guide-figure-2-g"', page)
        self.assertIn(b'getElementById("workspace-guide-search")', page)
        self.assertEqual(page.count(b'INDEX.html#current-panels'), 4)
        self.assertNotIn(b'obsolete guide', page)
        self.assertEqual(page.split(b'<!-- workspace-guide-start -->')[0], b'<body>' + cards)
        self.assertEqual(page.split(b'<!-- workspace-guide-end -->')[1], bookmarks + b'</body>')
        self.assertEqual(page.count(b'<article'), 2)
        self.assertNotIn(b'<table', page)
        guards = {}
        self.assertEqual(refresh_landing(outputs, page, guards.update), page)
        self.assertEqual(guards[str(legend.resolve())], sha(legend.read_bytes()))
        with self.assertRaisesRegex(ValueError, 'ordered publisher'):
            publish_landing(outputs, b'<body>legacy</body>', page)
        legend.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Changed file'):
            refresh_landing(outputs, page, None)

    def test_manual_navigation_and_payload_edits_are_preserved(self):
        (self.scope/'a.html').write_text('<img src="data:image/png;base64,'+base64.b64encode(PNG).decode()+'">')
        cat=self.catalogue();report=library.build(cat,self.outputs,self.archive,self.repo)
        payload=self.outputs/report['payloads'][0]['path'];payload.write_bytes(b'edited')
        with self.assertRaisesRegex(ValueError,'payload changed'):library.build(cat,self.outputs,self.archive,self.repo)
        self.assertEqual(payload.read_bytes(),b'edited')
    def test_authenticated_current_collection_can_advance_but_other_bytes_cannot(self):
        wrapper=self.outputs/'shared/main-paper-figures.html';wrapper.parent.mkdir()
        wrapper.write_bytes(SVG+b'<figcaption>Old collection</figcaption>')
        cat=self.catalogue();library.build(cat,self.outputs,self.archive,self.repo)
        state=self.repo/'docs/paper/figures/main-paper-current-state.json'
        state.parent.mkdir(parents=True,exist_ok=True);state.write_text('{}')
        wrapper.write_bytes(SVG+b'<figcaption>New collection</figcaption>')
        selected={'html':{'path':str(wrapper),'sha256':sha(wrapper.read_bytes())}}
        with patch('scripts.paper.shared.collection.display_target',return_value=selected) as authenticate:
            verify_previous_sources(self.outputs,cat,self.repo)
            authenticate.assert_called_once_with(state)
            wrapper.write_bytes(b'manual change after selected publication')
            with self.assertRaises(ValueError):verify_previous_sources(self.outputs,cat,self.repo)
        with patch('scripts.paper.shared.collection.display_target',side_effect=ValueError('Stale collection evidence')):
            with self.assertRaisesRegex(ValueError,'Stale collection evidence'):
                verify_previous_sources(self.outputs,cat,self.repo)
    def test_direct_file_urls_and_joint_scope_links(self):
        p=self.outputs/'figures/figure-02/panels-b-e-h/versions/v2.svg';p.parent.mkdir(parents=True);p.write_bytes(SVG)
        data=self.discover();page=figure_page(2,data,self.outputs).decode();d=json.loads(page.split('id="version-catalogue">',1)[1].split('</script>',1)[0])
        self.assertTrue(any(s['id']=='panel-h' and s['related']==['panels-b-e-h'] for s in d['scopes']))
        self.assertFalse(d['versions'][0]['url'].startswith('/'));self.assertIn('panels-b-e-h',d['versions'][0]['url'])
    def test_unavailable_storage_and_source_symlink_fail(self):
        with self.assertRaisesRegex(ValueError,'Unavailable storage'):Catalogue(self.outputs,self.archive/'absent',self.repo,self.stage).discover()
        try:
            (self.scope/'bad.svg').symlink_to(self.repo/'missing')
        except OSError as error:
            if getattr(error, 'winerror', None) == 1314:
                self.skipTest('Windows account lacks symlink creation privilege')
            raise
        with self.assertRaisesRegex(ValueError,'symlink'):self.discover()

if __name__=='__main__':unittest.main()
