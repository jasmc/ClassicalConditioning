"""Biological direction, negative and missing histories, and day isolation."""
import unittest
import numpy as np
from scripts.paper.figure_03 import nine_study as study, nine_rules as rules, nine_simple


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(411).normal(0, .065, (30, 90))
        self.y[0] = 0.
        self.se = np.full_like(self.y,.07)
        self.ids = np.arange(1,30)

    def call(self, six=False):
        s = rules.Sample(self.y, self.se, np.zeros(len(self.y)))
        z = nine_simple.fit(self.y[0], self.se[0])
        return rules.assess(s,0,self.ids,z,six=six)

    def test_strong_and_single(self):
        self.y[0,50:65] = -.32
        self.assertEqual(self.call()['walk']['joint'],'Convincing')
        self.y[0,61:65] = 0
        r = self.call()['walk']
        self.assertEqual((r['rapid'],r['joint']), ('Convincing','Convincing'))
        self.assertNotIn(r['test'],rules.POS)
        self.y[0,60] = np.nan
        self.assertNotIn(self.call()['walk']['joint'], rules.POS)

    def test_no_late_rescue(self):
        self.y[0,10:40] = -.40
        self.y[0,65:] = -.35
        self.assertEqual(self.call()['walk']['joint'],'Below')
        self.y[0,60:65] = np.nan
        self.assertEqual(self.call()['walk']['joint'],'Unknown')

    def test_five_measured(self):
        self.y[0,50:65] = -.30
        self.y[0,50:60:2] = np.nan
        self.assertEqual(self.call()['walk']['joint'],'Convincing')
        self.assertEqual(self.call(True)['walk']['joint'],'Unknown')
        self.assertEqual(self.call()['walk']['train_hits'],5)

    def test_phase_isolation(self):
        self.y[0,60:63] = -.26
        before = self.call()
        self.y[:,10:60] *= -4
        self.y[:,65:] += .25
        after = self.call()
        for k,r in before.items():
            self.assertEqual(after[k]['test'],r['test'])
            self.assertAlmostEqual(after[k]['test_tail'],r['test_tail'])

    def test_reject_self(self):
        self.ids[0]=0
        with self.assertRaises(AssertionError):
            self.call()

    def test_no_control_data(self):
        self.y[1:,50:60] = np.nan
        self.assertEqual(self.call()['fixed']['training'],'Unknown')

    def test_noise_and_gaps(self):
        self.y[0,10:60] = np.nan
        self.y[0,60] = -.25
        a = nine_simple.fit(self.y[0],self.se[0],check=True)
        for v,sd in a.values():
            self.assertTrue(np.isnan(v[10:60]).all())
            self.assertTrue(np.isnan(sd[10:60]).all())

    def test_control_center_is_segment_specific(self):
        yr = np.arange(30)%2
        before = study.shifted(self.y,yr,0)
        self.y[:,10:60] -= .20
        after = study.shifted(self.y,yr,0)
        np.testing.assert_array_equal(before[:,60:65],after[:,60:65])

