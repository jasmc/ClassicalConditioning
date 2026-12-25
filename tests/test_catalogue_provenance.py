"""Protect the publisher recorded in fish-experiment-memberships-20261224-v1."""
from hashlib import sha256
from pathlib import Path
import unittest


class CatalogueProvenanceTests(unittest.TestCase):
    def test_december_publisher_matches_manifest(self):
        root = Path(__file__).resolve().parents[1]
        publisher = root / "scripts/reviews/fish_catalogue_current_figures.py"
        # producer_sha256 in the saved membership run's manifest.json.
        self.assertEqual(
            sha256(publisher.read_bytes()).hexdigest(),
            "f0f5a583e7c2220b99b024ffe0c0945dd44ce9ceed1c331e4183dba713a88c70",
        )
