"""Guard the common clocks, phase support and assignment boundaries."""
import unittest
import numpy as np
import pandas as pd
from scripts.workflows.delay.untreated_intake import schedule
from scripts.workflows.delay.untreated_summary import paired, SIZES, summarize


class CommonDelayTests(unittest.TestCase):
    def test_intersection(self):
        self.assertNotIn(('D','control'),SIZES)
        self.assertEqual(SIZES[('G','control')],4)
        self.assertEqual(schedule('G','control',1),{})
        for group,arm in SIZES:
            if group=='E': continue
            if arm=='delay':
                self.assertEqual(set(range(15,65))-schedule(group,arm,1).keys(),{30,39,50,59})
            self.assertEqual(min(schedule(group,arm,2)),31)
        self.assertEqual(max(schedule('G','control',2)),50)
        self.assertEqual(max(schedule('G','delay',2)),70)
        self.assertEqual(max(schedule('D','delay',2)),60)

    def test_individual_missingness(self):
        records=[]
        ledger={'blocks':{}}
        for i in range(4):
            rid=f'test{i}'
            values=np.full(90,.05)
            values[5:10]=i+.01
            values[60:65]=i+.02
            values[85:90]=i+.03
            values[60:62+i]=np.nan
            records.append(pd.DataFrame(dict(recording_id=rid,display=np.arange(90),
                log_median_difference=values,log_median_difference_zero_margin=values,
                baseline_other_us=0,response_other_us=0,baseline_other_us_zero_margin=0,
                response_other_us_zero_margin=0)))
            ledger['blocks'][rid+'/B1']=dict(phase_summary=dict(baseline=dict(defined=5,median=i+.01)))
            ledger['blocks'][rid+'/B2']=dict(phase_summary=dict(
                retention_early=dict(defined=3-i,median=i+.02 if i==0 else None),
                retention_late=dict(defined=5,median=i+.03)))
        fish,curves=summarize('G','control',pd.concat(records,ignore_index=True),ledger,
                              np.random.default_rng(10))
        t=paired(fish).query('margin==100')
        self.assertEqual(t.early_minus_pre.count(),1)
        self.assertEqual(t.late_minus_pre.count(),4)
        self.assertAlmostEqual(t.early_minus_pre.dropna().item(),.01)
        self.assertTrue(curves.query('display==60')['median'].isna().all())
        self.assertEqual(curves.query('display==64 and margin==100').n.item(),3)
        self.assertEqual(curves.query('block==2').cs.max(),30)
