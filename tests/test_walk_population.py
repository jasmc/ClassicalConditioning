"""Coverage, self-exclusion and phase boundaries for the expanded exploratory comparison."""
import unittest

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import walk_population as r


def inventory():
    x = pd.DataFrame(dict(label=['D01','U01','U02','D02','U03'],scope=[
        r.b.STANDARD,r.b.STANDARD,r.b.STANDARD,r.b.NONSTD,r.b.HOLD],
        either=[False,False,True,False,False],retained=[True,True,False,False,False],
        day=[1,1,2,2,2],series=2022,condition=['Delay','Control','Control','Delay','Control'],
        schedule=r.b.STD),index=pd.Index(list('ABCDE'),name='fish'))
    x['Fish key'] = x.index
    return x


class TestWholeReview(unittest.TestCase):
    def test_scopes_and_historical_flags(self):
        for scope,n in zip(r.b.COHORTS,[3,2,2]):
            x = inventory()
            p = r.Pool(x,scope)
            self.assertEqual(len(p.rows),n)
            for bad in [['A'],['D'],['E'],['B','B']]:
                with self.assertRaises(ValueError):
                    p.require_controls('A',bad)
            with self.assertRaises(ValueError):
                p.require_controls('B',['B'])
            with self.assertRaises(ValueError):
                p.require_controls('E',[])
        with self.assertRaises(ValueError):
            r.Pool(inventory(),'primary')
        r.Pool(inventory(),'Comparable').require_controls('B',['C'])

    def test_identity_change(self):
        p = r.Pool(inventory(),'Comparable')
        wrong = p.rows.copy()
        wrong.loc['A','Fish key'] = 'Z'
        with self.assertRaises(ValueError):
            p.check(wrong)

    def test_no_invented_points(self):
        x = pd.DataFrame(dict(fish='A',phase='Early',trial=range(65,70),
                              use=[-.18,np.nan,np.nan,np.nan,np.nan],error=[.02]+[np.nan]*4))
        a = r.reconstruct(x)
        self.assertEqual(a.singleton.sum(),1)
        self.assertEqual(a.use.count(),1)
        self.assertFalse(a.walk.notna().any())
        x.loc[4,['use','error']] = [.11,.03]
        b = r.reconstruct(x)
        self.assertEqual(b.walk.notna().tolist(),[True,False,False,False,True])

    def test_test_alone(self):
        x = pd.DataFrame(dict(fish='A',phase=np.repeat(list(r.b.saved.STAGES),[10,50,5,25]),
            trial=range(5,95),use=np.linspace(-.2,.2,90),error=.06))
        original = r.reconstruct(x)
        x.loc[(x.phase=='Training')|(x.phase=='Later'),'use'] = -.9
        altered = r.reconstruct(x)
        ix = original.phase=='Early'
        pd.testing.assert_series_equal(original.loc[ix,'walk'],altered.loc[ix,'walk'])

    def test_partial_phases_respect_guard(self):
        row = dict(grade='Strong',outside=True,series_ok=True,rank=.04,tail=.02,z=2.2,
                   repeated=True,below_both=True)
        self.assertEqual(r.grade(row,'Adjusted',15,False),'Strong')
        self.assertEqual(r.grade(row,'Guarded',15,False),'Potential')
        self.assertEqual(r.grade(row,'Adjusted',15,True),'Potential')
        self.assertEqual(r.grade({'grade':'Unknown'},'Guarded',15,False),'Unknown')

    def test_excluded_rows_never_count_as_below(self):
        x = inventory()
        z = x.loc[['A','B','C'],['condition','label','day']].reset_index()
        z[r.w.FIELDS] = 'Below'
        z = z.assign(screen='Original',method=r.s.BASE,omit=False,cohort='Comparable',
                     both_assessed=True,corroborated=False)
        out = r.complete(z,x)
        self.assertEqual((out.cohort=='Inventory').sum(),5)
        self.assertEqual(out.Overall.eq('Unknown').sum(),2)
        self.assertTrue(out.loc[out.Overall.eq('Unknown'),'fish'].isin(['D','E']).all())


if __name__=='__main__':
    unittest.main()
