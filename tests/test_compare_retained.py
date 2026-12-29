"""Control-only reference, sign, temporal separation and missingness checks."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_03 import compare_retained as m


class MethodTests(unittest.TestCase):
    def test_roll(self):
        y = m.roll(np.array([1.,2.,np.nan,20.,4.,5.]))
        np.testing.assert_allclose(y,[1.,2.,np.nan,4.5,5.,5.],equal_nan=True)

    def test_phase_boundaries_and_test_blinding(self):
        t = pd.DataFrame({'trial':np.arange(5,95),'label':'U01','fish':'fish',
            'phase':np.repeat(['Pre','Training','Early','Later'],[10,50,5,25]),
            'use':np.linspace(-1,.5,90),'walk':np.linspace(-1,.5,90),'error':.12})
        _,a=m.summarize(t)
        t.loc[t.phase.isin(['Training','Later']),['use','walk']]=99.
        _,b=m.summarize(t)
        pd.testing.assert_frame_equal(a.filter(regex='^(Test|Pre|First)'),b.filter(regex='^(Test|Pre|First)'))

    def test_joint_only(self):
        self.assertEqual(m.overall('Below','Below','Strong','Below'),'Strong')
        self.assertEqual(m.overall('Below','Strong','Below','Potential'),'Potential')
        self.assertEqual(m.overall('Strong','Unknown','Unknown','Unknown'),'Unknown')
        self.assertEqual(m.overall('Strong','Potential','Below','Below'),'Strong')
        self.assertEqual(m.overall('Below','Below','Below','Below'),'Below')

    def test_grade(self):
        self.assertEqual(m.grade(.01,2,False),'Below')
        self.assertEqual(m.grade(.05,1.645,True),'Strong')
        self.assertEqual(m.grade(.1,1,True),'Potential')
        self.assertEqual(m.grade(np.nan,42,True),'Unknown')

    def test_precision(self):
        self.assertAlmostEqual(m.period(np.array([.2,.2]),np.array([.5,.5]))[1],.125)
        self.assertAlmostEqual(m.period(np.array([-1.,1.]),np.array([.1,.1]))[1],1.)
        self.assertTrue(np.isnan(m.period(np.array([np.nan]),np.array([.5]))[0]))

    def test_individual_prediction(self):
        x=np.ones((5,1))
        mu,sd,h=m.predict(x,np.arange(5.),np.array([1.]))
        np.testing.assert_allclose([mu,sd,h],[2,np.sqrt(3),.2])
        self.assertTrue(np.isnan(m.predict(np.ones((5,2)),np.arange(5.),np.ones(2))[0]))

    def test_repetition_needs_observation(self):
        a=pd.DataFrame(dict(PreMean=[0]),index=['d'])
        x=pd.DataFrame(0.,index=['d','a','b','c'],columns=range(5,95))
        x.loc['d',[65,66,67]]=[-.4,np.nan,.2]
        s=m.support(a,x,'d',['a','b','c'])
        self.assertEqual(s['test_hits'],1)
        self.assertEqual(s['test_comparable'],2)
        self.assertTrue(s['first_hit'])
