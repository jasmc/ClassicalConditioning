"""Synthetic controls for visit 1. Do not rely on the raw disk."""
import unittest
import numpy as np
from scripts.reviews.imaging_visit_one import (PARAM, DEPTH, CUES, closed, motion, peaks,
                                                reciprocal, stack_check)


class VisitOne(unittest.TestCase):
    def test_constant_and_compact(self):
        y,x=np.ogrid[:70,:80]
        flat=np.ones((70,80))*100
        self.assertEqual(len(peaks(flat)[0]),0)
        spot=flat+400*np.exp(-((y-28)**2+(x-40)**2)/24)
        np.testing.assert_array_equal(peaks(spot)[0],[[28,40]])

    def test_global_shift(self):
        image=np.random.default_rng(128).normal(size=(208,162))
        d,r=motion(image,np.roll(image,(8,-4),axis=(0,1)))
        np.testing.assert_array_equal(d,[8,-4])
        self.assertGreater(r,.99)

    def test_ambiguity_and_reciprocity(self):
        a,b=np.array([[12,15],[50,19]]),np.array([[11,17],[14,17],[48,21]])
        self.assertEqual(list(reciprocal(a,b,(-2,2))),[1])
        self.assertFalse(reciprocal(b,a,(2,-2),gap=9).get(0))

    def test_loop_must_close(self):
        links={k:{0:dict(target=0)} for k in [(5,6),(45,46),(5,45),(6,46)]}
        self.assertIsNotNone(closed(links,0))
        links[6,46][0]["target"]=1
        self.assertIsNone(closed(links,0))

    def test_unique_peak_through_depth(self):
        ids={k:0 for k in CUES}
        off={(k,-z):np.array([3,-4]) for k in CUES for z in DEPTH}
        pts={k:np.array([[53,46]]) for k in CUES}
        anatomy={z:np.array([[50,50]]) for z in DEPTH}
        self.assertTrue(stack_check(ids,pts,off,anatomy,PARAM)[0])
        for failure in (np.array([[50,55],[50,45]]),np.empty((0,2)),np.array([[56,50]])):
            anatomy[62]=failure
            self.assertFalse(stack_check(ids,pts,off,anatomy,PARAM)[0])


if __name__=="__main__":
    unittest.main()
