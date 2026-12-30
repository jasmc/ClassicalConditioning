"""Regression cases for clear pre-pulse intervals and spatial comparisons."""
import unittest
import numpy as np

from classical_conditioning.reviews.imaging_cue_pair import before, shared_interval, binned, capped
from classical_conditioning.reviews.imaging_cue_trace import archived_pages
from scripts.reviews.imaging_visit_comparison import Search


class CuePair(unittest.TestCase):
    def test_complete_before_pulse(self):
        a = np.arange(-1., 5.)
        self.assertEqual(before([1, 2, 4, 5], a, a+1, 3), [2, 4])
        self.assertEqual(before([1, 2, 4, 5], a, a+1, 2.99), [2])
        for bad in ([2, 2], [4, 2], [0, 1], [1, 7]):
            with self.assertRaises(ValueError):
                before(bad, a, a+1, 3)

    def test_shared_time(self):
        self.assertEqual(shared_interval([[3, 5], [2, 4], [1, 6], [0, 9]]), [3, 4])
        for times in ([[3, 5], [2, 3]], [[0, np.nan]], []):
            with self.assertRaises(ValueError):
                shared_interval(times)

    def test_pixels(self):
        x = np.arange(6.)[:, None, None] * np.ones((6, 398, 625))
        x[:, -2:] = 900
        x[:, :, -1] = 900
        np.testing.assert_array_equal(binned(x)[:, 0, 0], [4, 16])
        self.assertEqual(binned(x).max(), 16)
        np.testing.assert_array_equal(capped(x).shape, x.shape)

    def test_shift_sign(self):
        ref = np.random.default_rng(42).standard_normal((74, 84))
        query = np.roll(ref, (3, -6), axis=(0, 1))
        score, dy, dx = Search(query, margin=8).peak(ref)
        self.assertEqual((dy, dx), (3, -6))
        self.assertAlmostEqual(score, 1.)

    def test_archive_precision(self):
        x = np.arange(1800000., 1800004.)
        with self.assertRaises(ValueError):
            archived_pages(np.nextafter(x, 0), x)
