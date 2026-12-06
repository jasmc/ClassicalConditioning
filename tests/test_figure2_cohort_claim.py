import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reviews.check_figure2_cohort_claim import VERSION, check


class CohortClaimTests(unittest.TestCase):
    def test_independent_units_contradiction_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b'fish_id,assay\na,delay\na,trace\nb,delay\n'
            roster = root / 'roster.csv'
            roster.write_bytes(data)
            dispositions = b'recording_id,accepted\na,True\nb,True\nc,False\n'
            (root / 'provenance').mkdir()
            (root / 'provenance/fish-dispositions.csv').write_bytes(dispositions)
            members = {'roster.csv': data, 'provenance/fish-dispositions.csv': dispositions}
            bindings = {name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                        for name, raw in members.items()}
            lock = json.dumps(dict(version=VERSION, files_relative_to_package=bindings)).encode()
            (root / 'version-lock.json').write_bytes(lock)
            digest = hashlib.sha256(lock).hexdigest()
            review = root / 'review.md'
            for count, outcome in ((2, 'supported'), (3, 'contradicted')):
                review.write_text(f'The selected figure uses {count} unique fish and 3 assay memberships.\n'
                                  f'Selected figure lock SHA-256 `{digest}`.')
                self.assertEqual(check(review, root)['status'], outcome)
            roster.write_bytes(data.replace(b'b,delay', b'c,delay'))
            with self.assertRaisesRegex(ValueError, 'roster.csv differs'):
                check(review, root)
            (root / 'version-lock.json').write_bytes(lock + b' ')
            with self.assertRaisesRegex(ValueError, 'lock differs'):
                check(review, root)
