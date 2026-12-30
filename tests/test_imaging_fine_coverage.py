import unittest

import numpy as np

from classical_conditioning.reviews.imaging_fine_coverage import (
    StackSearch, bounds, closest, constrained,
)


class CoverageTests(unittest.TestCase):
    def test_depth_bounds(self):
        self.assertEqual(bounds([], 153), (3, 150))
        self.assertEqual(bounds([3, 4], 153), (3, 20))
        self.assertEqual(bounds([149, 149], 153), (133, 150))
        self.assertEqual(bounds([66, 67], 153), (56, 76))
        a = np.zeros((4, 153))
        a[0, 66] = a[1, 67] = a[2, 76] = a[3, 56] = 2
        a[2, 75] = 1
        self.assertEqual(constrained(a)[2:], [(56, 76, 75), (56, 76, 56)])
        with self.assertRaises(ValueError):
            constrained(a[:3])

    def test_ties(self):
        self.assertEqual(closest([10, 0, -10], [50, 60, 70], 55), ([10, 0], 5.0))
        with self.assertRaises(ValueError):
            closest([10, 0], [1, np.nan], 4)

    def test_stack_orientation(self):
        rng = np.random.default_rng(23)
        a = rng.normal(size=(3, 37, 51))
        b = a[1].copy()
        b[4:-4, 5:-5] = a[2, 7:-1, 3:-7]*2 + 19
        profile = StackSearch(a, (4, 5)).score(b)
        for k, (score, dy, dx) in enumerate(profile):
            direct = np.array([[np.corrcoef(b[4:-4, 5:-5].ravel(),
                                          a[k, i:i+29, j:j+41].ravel())[0, 1]
                                for j in range(11)] for i in range(9)])
            self.assertAlmostEqual(score, direct.max())
            self.assertEqual((dy+4, dx+5), np.unravel_index(direct.argmax(), direct.shape))
        np.testing.assert_allclose(profile[2], [1, 3, -2])
