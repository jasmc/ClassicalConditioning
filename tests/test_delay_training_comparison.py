import unittest

import numpy as np
import pandas as pd

from scripts.paper.figure_03.delay_training_comparison import (
    IDS, METHODS, TrainingFits, evaluate, score_summary, serial_simulations, tail,
)


class DelayTrainingComparisonTests(unittest.TestCase):
    def setUp(self):
        names = [f"control{i}" for i in range(12)] + ["paired"]
        self.inv = pd.DataFrame({
            "fish": names, "day": ["a", "a", *map(str, range(10)), "a"],
            "condition": ["Control"]*12 + ["Delay"], "stratum": ["one"]*13,
        }).set_index("fish")
        self.raw = {i: np.zeros((len(IDS), 1)) for i in names}
        for arr in self.raw.values():
            arr[IDS == 15] = np.nan
        self.raw["paired"][(IDS >= 25) & (IDS < 40)] = -.4

    def test_day_exclusion_and_simultaneous_localization(self):
        fits = TrainingFits(self.raw, METHODS)
        seen = False
        for row in evaluate(self.inv, fits, METHODS, ["day"]):
            if row["fish"] != "paired":
                continue
            seen = True
            self.assertEqual(row["reference_n"][0], 10)
            self.assertEqual(row["reference_ids"].split("|"), [f"control{i}" for i in range(2, 12)])
            self.assertTrue(row["training_flag"][0])
            if row["method"] == "block":
                np.testing.assert_array_equal(np.flatnonzero(row["supported"][:,0]), [2,3,4])
                self.assertAlmostEqual(row["recovery"][0], .4)
        self.assertTrue(seen)

    def test_reference_resolution_and_missing_block(self):
        self.raw["paired"][(IDS >= 25) & (IDS <= 27)] = np.nan
        fits = TrainingFits(self.raw, ["block"])
        row = next(r for r in evaluate(self.inv, fits, ["block"], ["day"], excluded_day="0")
                   if r["fish"] == "paired")
        self.assertEqual(row["reference_n"][0], 9)
        self.assertTrue(np.isnan(row["curve"][2,0]))
        self.assertFalse(row["supported"][2,0])
        p, n = tail(np.array([1.,np.nan]), [np.array([1.,0.]), np.array([0.,np.nan])])
        self.assertAlmostEqual(p[0], 2/3)
        self.assertTrue(np.isnan(p[1]))
        self.assertEqual(list(n), [2,1])

    def test_unobserved_remission_indistinguishable(self):
        data, labels = serial_simulations(self.raw, self.inv, 4, gap=True)
        self.assertEqual(labels, ["null_gap", "sustained_gap", "interrupted_gap"])
        np.testing.assert_equal(data["paired"][:,4:8], data["paired"][:,8:12])
        _, recovery = score_summary(np.array([[.4], [np.nan], [.4]]))
        self.assertEqual(recovery[0], 0.)


if __name__ == "__main__":
    unittest.main()
