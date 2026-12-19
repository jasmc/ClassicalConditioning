import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

from scripts.reviews.reconstruct_pc_review import reconstruct


class ReconstructReviewTest(unittest.TestCase):
    def test_mixed_review_uses_enrolled_pc_bytes_and_reports_other_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pc = root/'pc'; old = root/'old'; pc.mkdir(); old.mkdir()
            (pc/'Maintenance/repository-history/2026-12-06-pc-working-storage').mkdir(parents=True)
            (old/'review').mkdir(); (pc/'review').mkdir()
            (old/'review/index.html').write_text('<a href="data.txt">data</a><a href="other.html">other</a>', encoding='utf-8')
            (pc/'review/data.txt').write_bytes(b'current')
            (old/'review/data.txt').write_bytes(b'stale')
            rows = [{'relative_path': 'review/data.txt', 'bytes': 7,
                     'sha256': hashlib.sha256(b'current').hexdigest()}]
            raw = json.dumps({'files': rows}).encode(); (pc/'manifest.json').write_bytes(raw)
            (pc/'.pc-working-storage.json').write_text(json.dumps({'manifest': 'manifest.json',
                'sha256': hashlib.sha256(raw).hexdigest()}), encoding='utf-8')
            with patch('scripts.reviews.reconstruct_pc_review.activation', return_value=({},)):
                output, receipt = reconstruct(pc, old, 'review/index.html', ['review/data.txt'])
            self.assertEqual((output/'review/data.txt').read_bytes(), b'current')
            self.assertEqual((old/'review/data.txt').read_bytes(), b'stale')
            self.assertEqual([x['href'] for x in receipt['unresolved_navigation']], ['other.html'])

    def test_parent_traversal_is_rejected(self):
        from scripts.reviews.reconstruct_pc_review import relative_path
        for value in ('../outside', 'review/./data', 'review//data'):
            with self.assertRaises(ValueError):
                relative_path(value)

    def test_complete_package_requires_historical_scope(self):
        from scripts.reviews.reconstruct_pc_review import package_members
        from pathlib import PurePosixPath
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pc = root/'pc'; old = root/'old'; (pc/'review').mkdir(parents=True); old.mkdir()
            with self.assertRaises(FileNotFoundError):
                package_members(pc, old, PurePosixPath('review'), {})

    def test_complete_package_rejects_conflicting_copies(self):
        from scripts.reviews.reconstruct_pc_review import package_members
        from pathlib import PurePosixPath
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pc = root/'pc'; old = root/'old'; (pc/'review').mkdir(parents=True); (old/'review').mkdir(parents=True)
            (pc/'review/data.txt').write_bytes(b'new')
            (old/'review/data.txt').write_bytes(b'old')
            with self.assertRaisesRegex(ValueError, 'Conflicting package members'):
                package_members(pc, old, PurePosixPath('review'), {'review/data.txt': {}})

    def test_local_union_serves_relative_mixed_package(self):
        from scripts.reviews.pc_union_reader import make_handler
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pc = root/'pc'; old = root/'old'; (pc/'review').mkdir(parents=True); (old/'review').mkdir(parents=True)
            (old/'review/index.html').write_bytes(b'<a href="data.txt">data</a>')
            (old/'review/data.txt').write_bytes(b'old')
            (pc/'review/data.txt').write_bytes(b'new')
            technical = pc / 'ClassicalConditioning Technical' / 'figures'
            technical.mkdir(parents=True)
            (technical / 'frozen.txt').write_bytes(b'new')
            rows = [{'relative_path': 'review/data.txt', 'bytes': 3,
                     'sha256': hashlib.sha256(b'new').hexdigest()},
                    {'relative_path': 'ClassicalConditioning Technical/figures/frozen.txt',
                     'bytes': 3, 'sha256': hashlib.sha256(b'new').hexdigest()}]
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(pc, old, rows))
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}/review/'
                self.assertIn(b'data.txt', urlopen(base+'index.html').read())
                self.assertEqual(urlopen(base+'data.txt').read(), b'new')
                legacy = f'http://127.0.0.1:{server.server_port}/ClassicalConditioning%20Outputs/figures/frozen.txt'
                self.assertEqual(urlopen(legacy).read(), b'new')
                (pc/'review/data.txt').write_bytes(b'bad')
                from urllib.error import HTTPError
                with self.assertRaises(HTTPError):
                    urlopen(base+'data.txt')
            finally:
                server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':
    unittest.main()
