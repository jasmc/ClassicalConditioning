import unittest

import numpy as np
from classical_conditioning.reviews.imaging_drift import (
    Profiles, coefficient, peak, request_um, split, stable_mask,
)


class TestDrift(unittest.TestCase):
    def test_mask_is_oldest_in_history(self):
        for variant,n in [("current",119),("earlier",79)]:
            x=np.ones((n,6,9))
            use=stable_mask(x,variant)
            lag=np.flatnonzero(use)+1
            self.assertEqual(len(lag),40)
            self.assertEqual((lag[0],lag[-1]),(77,116) if n==119 else (36,75))
            self.assertFalse(stable_mask(x*0,variant).any())

    def test_reject_edge_changes(self):
        x=np.ones((119,120,120))*500
        x[100,:50]+=20
        self.assertFalse(stable_mask(x)[100])
        with self.assertRaises(ValueError):
            stable_mask(x[:41])

    def test_correlation_and_xy(self):
        x=np.random.default_rng(42).standard_normal((29,32))
        y=x[4:24,5:27]
        score=coefficient(x,y)
        self.assertEqual(np.unravel_index(score.argmax(),score.shape),(4,5))
        self.assertAlmostEqual(score.max(),1)
        with self.assertRaises(ValueError):
            coefficient(x,0*y)
        f=Profiles({2:x,3:-x},3)
        score=f.score(np.roll(x,(-2,1),axis=(0,1)))
        self.assertAlmostEqual(score[0,0],1)
        self.assertEqual(tuple(score[0,1:]),(-2,1))
        self.assertTrue(peak(f.z,score)["edge"])

    def test_position(self):
        out=peak([12,13,14],np.array([[.4,0,0],[.7,0,0],[.6,0,0]]))
        self.assertAlmostEqual(out["pos"],13.25)
        self.assertEqual([request_um(k,23) for k in (21,22,23,24,25)],[-5,-3,0,3,5])

    def test_split(self):
        t=np.arange(-12,34)
        y=np.where(t<8,22.,22.5)
        self.assertEqual(split(t,y)["first"],8)
        self.assertEqual(split(t,y)["change"],.5)
        self.assertLess(split(t,t)["line_rmse"],split(t,t)["step_rmse"])
        with self.assertRaises(ValueError):
            split(t[:6],t[:6])
