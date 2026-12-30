"""Trace controls, phase isolation, exposure and exact Strict late checks."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_03 import trace_walk as t


class Transfer(unittest.TestCase):
    def test_strict_boundary(self):
        row=dict(grade='Below',repeated=True,below_both=True,tail=.15,z=1.04)
        self.assertEqual(t.s.phase_call(row,'Adjusted',15,False),'Potential')
        self.assertEqual(t.s.phase_call(dict(row,tail=.150001),'Adjusted',15,False),'Below')
        self.assertEqual(t.s.phase_call(dict(row,tail=.04,z=2),'Adjusted',15,True),'Potential')

    def test_no_rescue(self):
        grades=dict(Training='Below',Test='Strong',Together='Below',Rapid='Below')
        d=t.w.combine(grades,'Potential','Late','No clear return')
        self.assertEqual((d['Overall'],d['Supported'],d['Training']),('Unknown','Below','Below'))

    def test_clock(self):
        w=t.I.win
        self.assertEqual(w.resolve_endpoint(15000,25001,13000,28010),28010)
        self.assertEqual(w.event_windows(15000,28010,100),((0,14900),(15100,27910)))
        with self.assertRaises(ValueError):
            w.resolve_endpoint(15000,25001,13000,24001)
        self.assertEqual(w.overlap_ids([(16000,16100)],(15100,27900)),[1])

    def test_training_lag(self):
        x=pd.DataFrame(dict(raw=[-.3]*3,se=[.1]*3,phase=['Training','Training','Early'],lag_s=[29.99,30,29]))
        y,_=t.b.saved.r.mask(x)
        self.assertEqual(y.isna().tolist(),[True,False,False])

    def test_control_selection(self):
        rows=pd.DataFrame(dict(fish=['a','b','c','d','e','f','g'],series=[2023]*5+[2025]*2,
             Training=True,preok=True,cap=False,PreMean=0.,PreWalk=0.,TrainingWalk=-.2))
        a=rows.set_index('fish')
        r=t.assess(a,'f',a.index.drop('f'),{},'Training',False,[2023,2025])
        self.assertEqual(r['reason'],'Too few reference controls')
        self.assertNotIn('f',r['members'])

    def test_day_separation(self):
        raw=pd.DataFrame(np.zeros((5,90)),index=list('abcde'),columns=range(5,95))
        raw.loc['a',65:67]=-.3
        a=pd.DataFrame(dict(PreMean=0.),index=raw.index)
        self.assertEqual(t.old.support(a,raw,'a',list('bcd'))['test_hits'],3)
        self.assertEqual(t.old.support(a,raw,'a',list('bc'))['test_comparable'],0)

    def test_test_is_independent(self):
        x=pd.DataFrame(dict(fish='x',trial=range(5,95),phase=np.repeat(list(t.b.saved.STAGES),[10,50,5,25]),
                       use=np.linspace(-.2,.1,90),error=.12))
        x.loc[x.trial.eq(67),'use']=np.nan
        first=t.P.reconstruct(x)
        x.loc[x.phase.isin(['Training','Later']),'use']+=.9
        second=t.P.reconstruct(x)
        pd.testing.assert_series_equal(first.walk[60:65],second.walk[60:65])
        self.assertTrue(np.isnan(first.walk[62]))
