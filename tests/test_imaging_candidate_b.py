"""Regression checks for the crowded, previously selected Visit 1 landmark."""
import unittest

import numpy as np

from scripts.reviews import imaging_candidate_b as b


class CandidateBTests(unittest.TestCase):
    def test_mask_is_excluded_before_filtering(self):
        ref = np.random.default_rng(42).normal(size=(614,350))
        query = ref.copy()
        query[455:527] = 10000.
        for mode in b.MODES:
            for x,y in zip(b.prepare(ref,mode),b.prepare(query,mode),strict=True):
                np.testing.assert_array_equal(x,y)
        self.assertEqual([x.shape[0]-80 for x in b.prepare(ref,"all")],[106,7])

    def test_crowding_does_not_change_selected_peak(self):
        actual = np.array([[465,225],[460,216]])
        result = b.compare(actual,np.array([-26,25]),np.array([[491,193],[492,203]]))
        self.assertEqual(result["fixed_miss"],7)
        self.assertTrue(result["other_closer"])
        self.assertAlmostEqual(result["next_peak"],np.sqrt(29))
        self.assertIsNone(result["observed_miss"])
        self.assertEqual(result["nearby10"],2)

    def test_predicted_and_measured_coordinates_are_distinct(self):
        result = b.compare(np.array([[478,207]]),np.array([-14,12]),np.array([[492,195]]))
        self.assertAlmostEqual(result["fixed_miss"],np.sqrt(5))
        self.assertEqual(result["observed_miss"],0)
        self.assertIsNone(result["next_peak"])

    def test_stack_crop_and_counts(self):
        x = np.zeros((2,614,350),dtype=float)
        x[:,491,193] = [113,226]
        np.testing.assert_array_equal(b.crop(x,b.CENTER,60)[:,60,60],[113,226])
        np.testing.assert_array_equal(b.disk(x)[2],[1,2])
        with self.assertRaises(ValueError):
            b.crop(x,(610,190),60)

    def test_split_support(self):
        for fit,test in b.SPLITS.values():
            for n in (16,20,21):
                self.assertFalse(set(range(n)[fit]) & set(range(n)[test]))
