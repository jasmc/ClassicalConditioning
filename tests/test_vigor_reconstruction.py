"""Phase isolation and support tests on synthetic data."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_03 import vigor_reconstruction as r


class Reconstruction(unittest.TestCase):
    def setUp(self):
        self.y=np.random.default_rng(42).normal(0,.1,90)
        self.s=np.repeat(.04,90)

    def test_isolation(self):
        y=self.y.copy()
        orig=r.reconstruct(y,self.s)[0]
        y[10:60]=np.nan
        y[65:]=3
        new=r.reconstruct(y,self.s)[0]
        np.testing.assert_allclose(orig[:,60:65],new[:,60:65])
        y=self.y.copy()
        y[60:]=np.nan
        np.testing.assert_allclose(orig[:,:60],r.reconstruct(y,self.s)[0][:,:60])

    def test_gap(self):
        self.y[61:64]=np.nan
        c=r.reconstruct(self.y,self.s)[0]
        self.assertTrue(np.isnan(c[:,61:64]).all())
        self.assertTrue(np.isnan(c[1:3,60:65]).all())
        self.assertFalse(r.candidates('Test',c[None],self.s[None])[2].any())

    def test_lag_and_floor(self):
        a=pd.DataFrame(dict(raw=[0.,0.,0.],se=.1,phase=['Training','Early','Early'],lag_s=[20,0,20],
                            baseline_fraction=[.1,.1,.09],response_fraction=[.1,.1,.6]))
        self.assertEqual(r.mask(a,floor=True)[0].notna().tolist(),[False,True,False])
        a.lag_s=100
        self.assertEqual(r.mask(a,floor=True)[0].notna().tolist(),[True,True,False])

    def test_one_sided_knot(self):
        y=self.y[:50].copy()
        y[:30]=np.nan
        est,edf,_=r.spline(y,self.s[:50],False)
        self.assertEqual(edf,4)
        self.assertEqual(np.isfinite(est).sum(),20)

    def test_linear(self):
        y=np.linspace(.09,-.2,50)
        est,edf,lam=r.spline(y,self.s[:50],True)
        np.testing.assert_allclose(est,y,atol=1.e-10)
        self.assertEqual(edf,2)

    def test_no_late_only(self):
        inv=pd.DataFrame(dict(condition=['Control']*9,series=2022,day=list('abcdefghi'),schedule=r.pooled.STD),
                         index=list('ABCDEFGHI'))
        c=np.zeros((9,6,90))
        c[0,:,63:]=-1.
        dec=[]
        r.episode_rank('Test',c,np.ones((9,90))*.04,inv,'Main','Pooled',dec,{},[])
        self.assertTrue(all(d['category']==r.CATS[2] for d in dec if d['fish']=='A'))
        for d in dec:
            self.assertNotIn(d['fish'],d['controls'].split('|'))

    def test_joint_retains_one(self):
        y=self.y.copy()
        y[61:]=np.nan
        c=r.reconstruct(y,self.s)[0]
        self.assertTrue(r.candidates('Joint',c[None],self.s[None])[2][0,0,0])
        self.assertFalse(r.candidates('Test',c[None],self.s[None])[2].any())
