"""Synthetic edge cases for decisions, masks, support and sensitivity."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import walk_evidence as w


class WalkTests(unittest.TestCase):
    def setUp(self):
        self.case = SimpleNamespace(PreWalk=0., PreMean=0., PreVar=.001)
        self.grades = dict(Training='Below',Test='Potential',Together='Below',Rapid='Below')

    def test_pre_stays_sparse_or_drifting(self):
        a = pd.DataFrame(dict(PreN=[2,4,5],slope=[0,.081,.02],walk_var=.1,PreVar=.2,preok=False))
        self.assertFalse(w.pre_table(a,'Fixed').preok.any())
        for method in ('Open','Walk'):
            f = w.pre_table(a,method)
            self.assertEqual(f.preok.tolist(),[False,False,True])
            self.assertTrue(f.PreVar.eq(.1 if method=='Walk' else .2).all())

    def test_pre_uses_correlated_mean(self):
        y = np.linspace(-.12,.06,10)
        se = np.repeat(.1,10)
        p,m,v = w.mix.posterior(y,se,np.arange(5,10),144)
        a = pd.DataFrame([dict(fish='f',PreWalk=p@m,PreMean=0.,lastMean=0.,lastN=1)]).set_index('fish')
        t = pd.DataFrame(dict(trial=np.arange(5,15),fish='f',use=y,error=se,walk=y,low_motion=False))
        row = w.pre_features(t,a).loc['f']
        self.assertAlmostEqual(row.walk_var,p@(v+m*m)-(p@m)**2,places=12)
        self.assertGreater(row.hi,row.lo)

    def test_ordinary_and_missing(self):
        raw = np.zeros(50)
        trials = w.windows(np.ones(50,bool))
        self.assertEqual(len(trials),8)
        self.assertEqual(w.peak((raw,raw,raw),self.case,trials)['score'],0.)
        self.assertIsNone(w.peak((raw,raw,raw),self.case,[]))
        gap = np.zeros(50,bool)
        gap[:10] = True
        self.assertFalse(w.windows(gap))
        gap[13:15] = True
        self.assertEqual(len(w.windows(gap)),1)

    def test_mask_cannot_create_repetitions(self):
        y = np.full(50,np.nan)
        y[:15] = np.tile([-.3,-.3,.01,.01,.01],3)
        curves = (y,np.full(50,.05),np.full(50,-.15))
        full = w.peak(curves,self.case,w.windows(np.isfinite(y)))
        shared = np.isfinite(y)&(np.arange(50)%5<3)
        restricted = w.peak(curves,self.case,w.windows(shared))
        self.assertEqual(full['score'],0.)
        self.assertGreater(restricted['score'],0.)
        self.assertFalse(w.pair_win(restricted,full,full,full))
        self.assertFalse(w.pair_win(restricted,restricted,restricted,restricted))

    def test_weight_and_existing_suppression(self):
        x = np.full(50,-.18)
        curves = (x,np.full(50,.05),x)
        ops = w.windows(np.isfinite(x))
        self.assertEqual(w.peak(curves,self.case,ops)['end'],50)
        self.case.PreWalk = -.2
        self.assertEqual(w.peak(curves,self.case,ops)['score'],0.)

    def test_ranks_and_support(self):
        rows = [dict(peer=str(i),series=i%2,wins=i!=0,near=True) for i in range(9)]
        self.assertEqual(w.episode_grade(rows,0)['Episode'],'Potential')
        self.assertEqual(w.episode_grade(rows[:8],0)['Episode'],'Below')
        self.assertEqual(w.episode_grade(rows[:5],0)['Episode'],'Unknown')
        self.assertEqual(w.episode_grade([dict(r,series=0) for r in rows],0)['Episode'],'Unknown')

    def test_support_guard_not_best_of_two(self):
        row = dict(grade='Strong',reason='Supported',outside=True,rank=.3,series_ok=True,
                   series_tail=.01,z=3.,repeated=True,below_both=True)
        self.assertEqual(w.decision(row,'Guarded')[0],'Below')
        self.assertEqual(w.decision(row,'Series')[0],'Potential')
        row['outside'] = False
        self.assertEqual(w.decision(row,'Guarded')[0],'Strong')
        row.update(grade='Below',rank=.1)
        self.assertEqual(w.decision(row,'Guarded')[0],'Below')

    def test_interruption_and_sparse_late_are_distinct(self):
        grades = self.grades
        for ending,tier in [('Returned','Below'),('Sparse','Unknown'),('No clear return','Potential')]:
            strict = w.combine(grades,'Potential','Continuity',ending)
            broad = w.combine(grades,'Potential','Scan',ending)
            self.assertEqual(strict['Training'],tier)
            self.assertEqual(strict['Test'],broad['Test'])
            self.assertEqual(broad['Overall'],'Potential')
            self.assertEqual(strict['Overall'],'Potential' if tier=='Potential' else 'Unknown')
            self.assertEqual(w.combine(grades,'Potential','Late',ending)['Overall'],'Unknown')

    def test_episode_alone_never_confirms_test_or_overall(self):
        for test in ('Below','Unknown','Strong'):
            result = w.combine(dict(self.grades,Test=test),'Potential','Scan','Returned')
            self.assertEqual(result['Test'],test)
            self.assertEqual(result['Overall'],'Potential' if test=='Strong' else 'Unknown')
            self.assertEqual(result['corroborated'], test=='Strong')

    def test_triggered_rapid_stays_strict(self):
        for timing in w.TIMINGS:
            result = w.combine(dict(self.grades,Training='Strong',Test='Below',Rapid='Potential'),
                               'Below',timing,'No clear return')
            self.assertEqual(result['Overall'],'Potential')
            self.assertEqual(result['Supported'],'Below')
