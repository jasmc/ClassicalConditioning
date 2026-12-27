import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reviews.browser_links import _local_target, check_links


class BrowserLinks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.library = self.root / 'Review Library'
        self.library.mkdir()
        self.art = self.root / 'saved image.svg'
        self.art.touch()
        self.publish()

    def publish(self, malformed=False, anchors=''):
        pages = []
        for n in range(5):
            page = self.root / (f'Figures/figure-{n:02}/INDEX.html' if n else 'Shared Studies/INDEX.html')
            page.parent.mkdir(parents=True, exist_ok=True)
            href = ('../../' if n else '../') + 'saved%20image.svg?view=1#detail'
            row = dict(id='historical', url=href, source_url=href, legend_url=href, selected=False)
            data = json.dumps(dict(figure=n, versions=[row]))
            raw = ('<script id="version-catalogue">' + data + '</script>' + anchors).encode()
            if malformed and n == 3:
                raw = b'<html></html>'
            page.write_bytes(raw)
            pages.append(dict(path=page.relative_to(self.root).as_posix(),
                              sha256=hashlib.sha256(raw).hexdigest()))
        (self.library / 'catalogue-publication.json').write_text(json.dumps(dict(generated_pages=pages)))

    def test_removed_unselected_target_fails_even_when_viewers_are_unchanged(self):
        self.assertEqual(check_links(self.root)['issues'], [])
        self.art.unlink()
        issues = check_links(self.root)['issues']
        self.assertEqual(len(issues), 15)
        for field in ('url', 'source_url', 'legend_url'):
            self.assertTrue(any(f'historical {field}: missing' in issue for issue in issues))

    def test_missing_embedded_model_fails_even_with_matching_page_hash(self):
        self.publish(malformed=True)
        self.assertIn('version-catalogue', check_links(self.root)['issues'][0])

    def test_static_only_loss_is_reported_once_per_page_with_valid_picker(self):
        missing = self.root / 'missing legend.md'
        self.publish(anchors=f'<a href="{missing.as_uri()}">A</a>'
                             f'<a href="{missing.as_uri()}?view=1#notes">B</a>')
        default = check_links(self.root)
        self.assertEqual(default['issues'], [])
        self.assertNotIn('static_paths', default)
        self.assertNotIn('href', default['references'])
        report = check_links(self.root, static=True)
        self.assertEqual(report['versions'], 5)
        self.assertEqual(report['references']['href'], 5)
        self.assertEqual(len(report['static_paths']), 5)
        self.assertEqual(set(report['static_paths'].values()), {1})
        self.assertCountEqual(report['issues'], [
            f'{Path(page)} href: missing {missing}' for page in report['static_paths']
        ])

    def test_static_local_links_decode_and_deduplicate_without_following_remote_links(self):
        self.publish(anchors=f'''
            <a href="INDEX.html?sort=1#local">Local</a>
            <A HREF='./%49NDEX.html'>Same page</A>
            <a href="{self.art.as_uri()}">Art</a>
            <a href="{self.art.as_uri().replace('file:///', 'file://localhost/')}">Same art</a>
            <a href="#bookmark">Here</a><a href="https://example.org/a">Web</a>
            <!-- <a href="gone.txt">Old</a> -->
            <script>const text = '<a href="gone.txt">';</script>
        ''')
        report = check_links(self.root, static=True)
        self.assertEqual(report['issues'], [])
        self.assertEqual(report['references']['href'], 10)
        self.assertEqual(set(report['static_paths'].values()), {2})

    def test_directory_and_file_checks_cannot_mask_one_another(self):
        for path in (self.library, self.art):
            file_link = f'<a href="{path.as_uri()}">File</a>'
            folder_link = (f'<a href="{path.as_uri()}/?view=1#notes">Directory</a>'
                           f'<a href="{path.as_uri()}%2F">Same directory</a>')
            for anchors in (file_link + folder_link, folder_link + file_link):
                with self.subTest(path=path, anchors=anchors):
                    self.publish(anchors=anchors)
                    report = check_links(self.root, static=True)
                    self.assertEqual(report['references']['href'], 10)
                    kind = 'directory ' if path == self.art else ''
                    self.assertCountEqual(report['issues'], [
                        f'{Path(page)} href: missing {kind}{path}' for page in report['static_paths']
                    ])

    def test_unc_and_drive_relative_links_are_never_probed(self):
        page = self.root / 'INDEX.html'
        for href in ('//server/share', 'file://server/share', 'file:////server/share',
                     r'\\server\share', '%5C%5Cserver%5Cshare', 'file:///%2Fserver/share'):
            self.assertIsNone(_local_target(page, href), href)
        for href in ('X:folder', 'X%3Afolder', 'file:///X%3Afolder'):
            with self.assertRaisesRegex(ValueError, 'drive-relative'):
                _local_target(page, href)

    def test_invalid_static_path_does_not_interrupt_valid_checks(self):
        self.publish(anchors='<a href="bad%00path">NUL</a><a href="INDEX.html">OK</a>')
        report = check_links(self.root, static=True)
        self.assertEqual(report['references']['href'], 5)
        self.assertEqual(len(report['issues']), 5)
        self.assertTrue(all('bad%00path' in issue for issue in report['issues']))

    def test_static_mode_still_authenticates_the_page(self):
        page = self.root / 'Figures/figure-02/INDEX.html'
        page.write_bytes(page.read_bytes() + b'<a href="INDEX.html">Local</a>')
        report = check_links(self.root, static=True)
        self.assertEqual(report['issues'], [f'Viewer missing from publication or changed: {page}'])
