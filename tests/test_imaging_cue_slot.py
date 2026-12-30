"""Regression checks for the four-trial acquisition comparison."""
import unittest
import numpy as np
from classical_conditioning.reviews.imaging_cue_pair import before
from classical_conditioning.reviews.imaging_cue_slot import historical_start, contained, dark_rows


class Slot(unittest.TestCase):
    def test_strict_boundaries(self):
        x = [0, 1, 8999, 9000, 9999]
        self.assertEqual(historical_start(x, [0, 9999])[0].tolist(), [False, True, True, False, False])
        mask, end = historical_start(x, [0, 8999, 9101, 9999])
        self.assertEqual(mask.tolist(), [False, True, False, False, False])
        self.assertEqual(end, 8999)
        for edges in ([0], [1, 2, 3], [0, 9101, 8999, 9999], [0, 500]):
            with self.assertRaises(ValueError):
                historical_start(x, edges)

    def test_boundary_sensitivity(self):
        start, stop = np.array([8500.]), np.array([8999.299])
        self.assertEqual(before([1], start, stop, 8999), [])
        self.assertEqual(before([1], start, stop, 9000), [1])

    def test_shared_time(self):
        windows = [([0, 1, 2], [1, 2, 3]), ([-1, 0, 1], [0, 1, 2])]
        self.assertEqual(contained([3, 4, 5], windows, (0, 2)), [4])
        self.assertEqual(contained([3, 4, 5], windows, (0.01, 2)), [])
        with self.assertRaises(ValueError):
            contained([3, 4, 5], [([0, 1, 2], [2, 2, 3])], (0, 4))

    def test_merged_rows(self):
        a = dark_rows([7, 8, 9, 10], [(7+342/398, 9+8/398, True)])
        self.assertEqual(list(a), [56, 398, 8, 0])
        with self.assertRaises(ValueError):
            dark_rows([1, 2], [(1., 1.8, True), (1.7, 2., True)])
