import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reviews.browser_links import check_links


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

    def publish(self, malformed=False):
        pages = []
        for n in range(5):
            page = self.root / (f'Figures/figure-{n:02}/INDEX.html' if n else 'Shared Studies/INDEX.html')
            page.parent.mkdir(parents=True, exist_ok=True)
            href = ('../../' if n else '../') + 'saved%20image.svg?view=1#detail'
            row = dict(id='historical', url=href, source_url=href, legend_url=href, selected=False)
            data = json.dumps(dict(figure=n, versions=[row]))
            raw = ('<script id="version-catalogue">' + data + '</script>').encode()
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
