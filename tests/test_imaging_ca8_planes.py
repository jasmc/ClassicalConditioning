"""Synthetic tests of the CA8 reconstruction. No raw-data access."""
import unittest

import numpy as np

from scripts.reviews.imaging_ca8_planes import (
    corr_map, grouping, nearest_change, slot_id, stable_indices, transition,
)


class PlaneTests(unittest.TestCase):
    def test_positions_are_not_cue_ids(self):
        groups = grouping()
        self.assertEqual(groups[0]["positional"], [5, 6, 45, 46])
        self.assertEqual(groups[0]["march"], [30, 31])
        self.assertEqual(groups[-1]["positional"], [33, 34, 73, 74])
        intended = {cs: g["slot"] for g in groups for cs in g["positional"]}
        bug = {cs: g["slot"] for g in groups for cs in g["march"]}
        self.assertEqual(len(intended), 60)
        self.assertEqual(set(intended)-set(bug), set(range(60, 75)))
        self.assertFalse(any(intended[cs] == bug[cs] for cs in bug))
        for cs in range(1, 75):
            self.assertEqual(slot_id(cs)[1], intended.get(cs))

    def test_online_reverse_window_uses_oldest_stable_run(self):
        x = np.ones((79, 2, 2))
        np.testing.assert_array_equal(stable_indices(x), np.arange(35, 75))
        x[39] = 1.5
        with self.assertRaises(ValueError):
            stable_indices(x)

    def test_normalized_correlation(self):
        r = np.random.default_rng(7)
        a = r.normal(size=(100, 80))
        b = a*2+10
        corr = corr_map(a, b)
        self.assertEqual(np.unravel_index(corr.argmax(), corr.shape), (30, 17))
        self.assertAlmostEqual(corr.max(), 1)
        self.assertAlmostEqual(corr[0, 0], np.corrcoef(a[:40, :46].ravel(), b[30:-30, 17:-17].ravel())[0, 1])

    def test_boundary_and_missing_windows(self):
        x = np.full(220, np.nan)
        self.assertEqual(nearest_change(x, 100, 110), (None, None))
        x[109] = .9
        self.assertEqual(nearest_change(x, 100, 110), (110, .9))
        starts = np.arange(1, 212, 6)
        data = {"change": x, "starts": starts, "best": np.where(starts < 110, 30, 25)}
        self.assertTrue(transition({}, data, 108, 5, False)["sign_agrees"])
        self.assertFalse(transition({}, data, 108, -5, False)["sign_agrees"])


if __name__ == "__main__":
    unittest.main()
