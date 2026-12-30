"""Sensitivity and guard checks for comparing two top recordings."""
import unittest
import numpy as np
import pandas as pd
from classical_conditioning.reviews.imaging_top_transfer import (
    alternatives, compare_masks, pair_by_offset, check_scenarios,
)


class TopTransfer(unittest.TestCase):
    def test_permutation_does_not_replace_local(self):
        r=alternatives([[.5,.51],[.1,.7]],[-10,0])
        self.assertEqual(list(r["local"]),[2,2])
        self.assertEqual(list(r["joint"]),[1,2])
        self.assertEqual(list(r["local_change"]),[10,0])
        self.assertEqual(list(r["intended_rank"]),[2,1])
        with self.assertRaises(ValueError):
            alternatives([[0,1],[0,np.nan]],[1,2])

    def test_pairing(self):
        df=pd.DataFrame(dict(slot=[1,2],planned_um=[0,-10],z_first=[4,5],z_second=[5,6],
                            best_1=[1,2],best_2=[2,2],transfer=[.6,.6],before=[.2,.3]))
        other=df.assign(planned_um=[-10,0])
        self.assertEqual(pair_by_offset(df,other).slot_02.tolist(),[2,1])
        with self.assertRaises(ValueError):
            pair_by_offset(df,other.assign(planned_um=[0,0]))
        with self.assertRaises(ValueError):
            pair_by_offset(df,other.assign(best_2=[3,1]))

    def test_zero_median(self):
        flags=compare_masks(pd.DataFrame(dict(CS=[1,1,1,2,2,2],stored_mean=[0,0,50,4,4,6])))
        self.assertFalse(flags.defined.iloc[:3].any())
        self.assertTrue(flags.drop_only.iloc[-1])
        self.assertFalse(flags.absolute.iloc[-1])

    def test_unmatched_and_changed_edges(self):
        x=pd.DataFrame(dict(type=["Cycle"]*2,event=[1,1],edge=["onset","end"],grid_id=[10,20]))
        y=pd.DataFrame(dict(CS=[1],grid_n=[10]))
        self.assertEqual(check_scenarios(x,y,x.assign(CS=1)),10)
        with self.assertRaises(ValueError):
            check_scenarios(x,y,x.assign(CS=np.nan))
        with self.assertRaises(AssertionError):
            check_scenarios(x,y,x.assign(CS=1,grid_id=[11,21]))
