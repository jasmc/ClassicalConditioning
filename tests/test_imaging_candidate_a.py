"""Candidate A checks on synthetic crops without raw files."""
import unittest
import numpy as np
from scripts.reviews.imaging_candidate_a import strips, Matcher, disk_values, CENTER, corr


class CandidateChecks(unittest.TestCase):
    def test_withheld_band_has_no_effect(self):
        image=np.random.default_rng(39).normal(size=(345,180))
        changed=image.copy()
        changed[136:208]=9e6
        for a,b in zip(strips(image),strips(changed)):
            np.testing.assert_array_equal(a,b)

    def test_predict_offset_in_both_bands(self):
        image=np.random.default_rng(38).normal(size=(345,180))
        other=np.roll(image,(8,-4),axis=(0,1))
        other[136:208]=9e6
        delta,r=Matcher(strips(other)).fit(strips(image))
        np.testing.assert_array_equal(delta,[8,-4])
        self.assertGreater(r,.99)

    def test_raw_matches_direct(self):
        x,y=np.random.default_rng(96).normal(size=(2,2,20,19))
        scores={(i,j):corr(x[:,3:-3,3:-3].ravel(),y[:,3+i:17+i,3+j:16+j].ravel())
                for i in range(-3,4) for j in range(-3,4)}
        d,r=Matcher(list(y),3).fit(list(x))
        self.assertEqual(tuple(d),max(scores,key=scores.get))
        self.assertAlmostEqual(r,max(scores.values()))

    def test_constant_rejected(self):
        x=[np.zeros((20,20))]
        with self.assertRaises(ValueError):
            Matcher(x,4).fit(x)

    def test_fixed_column_and_median(self):
        v=np.full((2,250,250),25.)
        y,x=np.ogrid[:250,:250]
        d=(y-CENTER[0])**2+(x-CENTER[1])**2
        v[0,d<=36]+=100
        v[1,d<=36]+=300
        v[:,CENTER[0]+16,CENTER[1]]=5000
        center,bg,c=disk_values(v)
        np.testing.assert_array_equal(c,[100.,300.])
        np.testing.assert_array_equal(bg,[25.,25.])
        np.testing.assert_array_equal(center,[125.,325.])


if __name__=="__main__":
    unittest.main()
