"""Unit tests for the CA8 image and recording review. No external data required."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.reviews.imaging_visit_comparison import Search, corr, crop
from scripts.reviews import imaging_recording_atlas as atlas


class TestVisitComparison(unittest.TestCase):
    def test_shift_sign_and_valid_overlap(self):
        target = np.random.default_rng(42).standard_normal((43, 26))
        for dy, dx in ((0, 0), (3, -2), (-4, 4), (4, -4)):
            with self.subTest(dy=dy, dx=dx):
                query = np.full_like(target, 7.)
                crop(query, dy, dx, margin=4)[:] = 2*crop(target, margin=4) + 10
                score, i, j = Search(query, margin=4).peak(target)
                self.assertEqual((i,j),(dy,dx))
                self.assertAlmostEqual(score,1.)

    def test_translation_matches_brute_force(self):
        a,b = np.random.default_rng(10).normal(size=(2,27,19))
        scores = [(corr(crop(a,y,x,3),crop(b,margin=3)),y,x)
                  for y in range(-3,4) for x in range(-3,4)]
        self.assertEqual(Search(a,margin=3).peak(b),max(scores))

    def test_bad_queries(self):
        with self.assertRaises(ValueError):
            crop(np.ones((21,21)),dx=5,margin=4)
        with self.assertRaises(ValueError):
            Search(np.zeros((21,21)),margin=2)

    def test_saved_index_converted_once(self):
        records = [{"cs":"49","all_clear_raw_index":"83"},{"cs":"50","all_clear_raw_index":"82"}]
        cues = [{"cs":"49","alternate":"80"},{"cs":"50","alternate":"79"}]
        with patch.object(atlas,"rows",side_effect=[records,cues]):
            self.assertEqual(atlas.prior_depths(["49","50"]),("83 and 82","80 and 79"))
        with patch.object(atlas,"rows",side_effect=[records,[dict(cues[0],alternate="77")]]):
            with self.assertRaises(AssertionError):
                atlas.prior_depths(["49"])

    def test_source_links_and_missing_values(self):
        self.assertEqual(atlas.href("Page",Path("ca8/fish.md"),Path("top")),"[Page](<../ca8/fish.md>)")
        self.assertIn(r"A \| B",atlas.grid(["Name"],[("A | B",)]))
        self.assertEqual(atlas.fmt(0),"0")
        self.assertEqual(atlas.fmt(""),"—")


if __name__ == "__main__":
    unittest.main()
