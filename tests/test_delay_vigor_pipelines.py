"""Synthetic edge checks for the fixed-period reader, independent of stored outcomes."""
import unittest
import numpy as np
import pandas as pd

from scripts.paper.figure_03 import delay_vigor_pipelines as s


class Screen(unittest.TestCase):
    def setUp(self):
        self.inv = pd.DataFrame(dict(condition=['Control']*8,day=range(8),series=[2022]*8,
                                    schedule=[s.r.pooled.STD]*8),index=list('abcdefgh'))
        self.y = np.zeros((8,90))
        self.y[0,60:63] = -.2

    def screen(self,late=False):
        fits = np.repeat(self.y[:,None,:],6,1)
        return s.period(self.inv,self.y,np.full_like(self.y,.05),fits,late,False).loc[('a','Walk')]

    def test_self_exclusion_and_symmetry(self):
        ctrl = self.screen()
        self.assertTrue(ctrl.flag)
        self.assertEqual(ctrl.peers,7)
        self.assertNotIn('a',ctrl.peers_list)
        self.inv.loc['a','condition']='Delay'
        pd.testing.assert_series_equal(ctrl,self.screen())

    def test_no_training_or_later_leak(self):
        before = self.screen()
        self.y[:,10:60] = np.nan
        self.y[:,65:] = -1
        pd.testing.assert_series_equal(before,self.screen())
        self.assertFalse(self.screen(True).eligible)

    def test_repetition(self):
        self.y[0,61:63] = 0
        self.assertFalse(self.screen().flag)
        self.y[0,61:63] = np.nan
        self.assertFalse(self.screen().eligible)

    def test_missing_pre(self):
        self.y[0,5:8] = np.nan
        self.assertFalse(self.screen().eligible)

    def test_no_promotion(self):
        gate = pd.Series(s.p.CATS)
        v = pd.DataFrame(dict(eligible=[True]*4,flag=[True]*4))
        out = s.combine(gate,v,v)
        self.assertEqual(list(out.priority),[True,False,False,False])
        v2 = v.copy()
        v2[['flag','eligible']] = False
        self.assertTrue(out.result.equals(s.combine(gate,v,v2).result))

    def test_ties(self):
        self.assertEqual(s.rank(0.,np.zeros(9)),1.)
        self.assertEqual(s.rank(-1.,np.zeros(9)),.1)


if __name__=='__main__':
    unittest.main()
