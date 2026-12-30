"""Day-exclusion, optimization and candidate-rule tests."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_03 import walk_selection as s


class SelectionTests(unittest.TestCase):
    def test_equal_nonwins(self):
        grades = dict(Test='Potential',Training='Below',Rapid='Below',Together='Below')
        for n in (7,10):
            ep = dict(peers=n,wins=n-1,same_n=3,same_wins=2,Episode='Below' if n==7 else 'Potential')
            self.assertEqual(s.timing_call(grades,ep,'OneMiss','Returned')['Overall'],'Potential')
            self.assertEqual(s.timing_call(grades,ep,'Sweep','Returned')['Overall'],'Unknown')
            ep.update(Episode='Unknown')
            self.assertEqual(s.timing_call(grades,ep,'OneMiss','Returned')['Overall'],'Unknown')

    def test_thresholds_and_cap(self):
        x = dict(grade='Below',outside=False,tail=.24,z=.7,below_both=True,repeated=True)
        self.assertEqual(s.phase_call(x,'Adjusted',20,False),'Below')
        self.assertEqual(s.phase_call(x,'Adjusted',25,False),'Potential')
        x.update(z=3,tail=.01)
        self.assertEqual(s.phase_call(x,'Adjusted',20,True),'Potential')
        x.update(repeated=False)
        self.assertEqual(s.phase_call(x,'Adjusted',25,False),'Below')

    def test_outcome_tuning_cannot_use_id_or_hide_controls(self):
        rows = []
        for m in s.RULES:
            for i,condition in enumerate(['Delay','Delay','Control','Control']):
                flag = i==0 or (i==1 and m.endswith('25'))
                lost = m.endswith('25') and i==2
                rows.append(dict(fish=str(i),condition=condition,method=m,corroborated=flag,
                    both_assessed=not lost,Training='Potential' if flag else 'Below',
                    Test='Unknown' if lost else 'Potential' if flag else 'Below',
                    Overall='Unknown' if lost else 'Potential' if flag else 'Below'))
        table = pd.DataFrame(rows)
        orig = s.ranking(table)
        self.assertFalse(orig.loc[orig.index.str.endswith('25'),'eligible'].any())
        self.assertTrue(orig.loc[s.BASE,'eligible'])
        pd.testing.assert_frame_equal(orig,s.ranking(table.assign(fish='anon'+table.fish).iloc[::-1]))

    def test_drift_uncertainty_and_anchor(self):
        a = pd.DataFrame(dict(PreN=[3,3,2],PreMean=-.03,PreWalk=.01,walk_var=.01,
                              PreVar=.02,slope=.16,label=['a','b','c']),index=['a','b','c'])
        t = pd.DataFrame([dict(fish=k,trial=i,use=.16*(i-13),error=se)
                          for k,se in [('a',.1),('b',.001),('c',.1)]
                          for i in range(12,14 if k=='c' else 15)])
        f,x = s.drift(a,t)
        self.assertTrue(f.at['a','preok'])
        self.assertFalse(f.at['b','preok'])
        self.assertFalse(f.at['c','preok'])
        self.assertEqual(x.at['a','anchor'],-.03)
        self.assertEqual(x.at['a','variance'],.02)

    def test_development_fish_exclude_held_day(self):
        # A development set lacks its held-out day in all pools before any strategy ranking.
        import json
        root = s.DATA
        if not (root/'manifest.json').exists():
            self.assertEqual(len(set(s.RULES)),240)
            return
        meta = json.loads((root/'manifest.json').read_bytes())
        def read(k):
            path = root/(k+'.csv')
            self.assertEqual(s.v.sha(path),meta['files'][path.name])
            return pd.read_csv(path,keep_default_na=False)
        a = read('decisions').drop_duplicates('fish').set_index('fish').day
        for row in read('folds').itertuples():
            self.assertEqual(set(row.development.split('|')),set(a.index[a!=row.removed]))
            self.assertEqual(set(row.held_out.split('|')),set(a.index[a==row.removed]))
        for row in read('evidence').itertuples():
            for col in ('slot_pool','members','episode_members'):
                ids = getattr(row,col).split('|') if getattr(row,col) else []
                self.assertNotIn(row.fish,ids)
                self.assertTrue(all(a.at[k]!=row.removed for k in ids))
