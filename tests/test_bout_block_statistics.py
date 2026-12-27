import unittest
import numpy as np
import pandas as pd
from scipy.stats import binomtest, brunnermunzel
from classical_conditioning.analysis.bout_block_statistics import exact_sign, independent_test, corrected_b_statistics, VALUE


class BoutBlockStatisticsTests(unittest.TestCase):
    def test_reserved_comparisons_keep_full_holm_family(self):
        from scripts.paper.figure_02.trace10.trace10_panel_statistics import separate_tests

        rng = np.random.default_rng(42)
        data = pd.DataFrame([
            {"condition_id": arm, "fish_id": f"{arm}{i}", VALUE: rng.normal(),
             "Selected block order": phase, "Eligible": True}
            for arm in ("control", "delay") for i in range(11) for phase in range(3)
        ])
        strict, _ = separate_tests("D", data)
        study, _ = separate_tests("D", data, reserve_underpowered=True)
        pd.testing.assert_frame_equal(strict, study)
        # Ten observations per phase, but only nine complete PT/LT pairs.
        data.loc[[33, 38], "Eligible"] = False
        with self.assertRaisesRegex(ValueError, "10 fish"):
            separate_tests("D", data)
        result, _ = separate_tests("D", data, reserve_underpowered=True)
        held = result[result.p_raw.isna()]
        self.assertEqual(list(zip(held.family, held.left, held.right)), [("change", 0, 2)])
        self.assertTrue(held.p_holm18.isna().all())
        self.assertEqual(held.stars.item(), "unavailable")
        known = result.dropna(subset=["p_raw"]).sort_values("p_raw")
        expected = np.minimum(1, np.maximum.accumulate(known.p_raw.values * np.arange(18, 1, -1)))
        np.testing.assert_allclose(known.p_holm18, expected)

    def test_sign_test_ignores_magnitude_and_handles_zero_pairs(self):
        result = exact_sign([-1000., -.01, -.1, -.2, 0., 1.])
        self.assertAlmostEqual(result["p_raw"], binomtest(1,5,.5).pvalue)
        self.assertEqual(result["zero_differences"], 1)
        self.assertEqual(exact_sign([0.,0.])["p_raw"], 1.)

    def test_independent_test_has_heterogeneous_shapes_and_reverses_effect(self):
        t = np.linspace(-1,1,20)**3 - .4
        c = np.linspace(-.2,.3,18)
        result = independent_test(t,c)
        self.assertAlmostEqual(result["p_raw"], brunnermunzel(t,c,distribution="t").pvalue)
        self.assertAlmostEqual(result["rank_biserial"], -independent_test(c,t)["rank_biserial"])

    def test_family_has_36_tests_and_rejects_duplicate_fish(self):
        rng = np.random.default_rng(17)
        panels = {}
        for panel, condition in [("D","delay"),("E","trace")]:
            rows = []
            for c in (condition,"control"):
                for fish in range(16):
                    base = rng.normal(0,.1)
                    for block in range(3):
                        rows.append(dict(condition_id=c,fish_id=f"{c}{fish}", **{"Selected block order":block,VALUE:base+rng.normal(0,.05)-(0.1 if block==1 and c==condition else 0),"Eligible":True}))
            panels[panel] = pd.DataFrame(rows)
        tests, changes = corrected_b_statistics(panels)
        self.assertEqual(len(tests),36)
        self.assertTrue(tests.p_holm36.ge(tests.p_raw-1e-12).all())
        self.assertEqual(len(changes),192)
        panels["D"] = pd.concat([panels["D"],panels["D"].iloc[[0]]])
        with self.assertRaisesRegex(ValueError,"pseudoreplicate"):
            corrected_b_statistics(panels)
