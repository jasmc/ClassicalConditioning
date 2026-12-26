"""Fixture checks for the G17 block resampling and simultaneous family."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_02.panel_g import run_delay_gamm_band as band


class BandChecks(unittest.TestCase):
    def test_duplicates_are_distinct_fish_with_intact_scheduled_gaps(self):
        frame=pd.DataFrame({'condition_id':['control']*3+['delay']*2,
                            'fish_id':['a','a','b','c','c'],'trial_number':[5,8,7,10,12]})
        band.setup(frame)
        draw=band.resample([0,0,2])
        self.assertEqual(draw.trial_number.tolist(), [5,8,5,8,10,12])
        self.assertEqual(draw.fish_key.tolist(), [0,0,1,1,2,2])
        self.assertEqual(draw.fish_id.tolist(), ['a','a','a','a','c','c'])

    def test_joint_critical_value_uses_only_complete_draws(self):
        rng=np.random.default_rng(42)
        estimate=np.arange(180)/1000
        draws=rng.normal(size=(999,180))+estimate
        draws[:49,179]=np.nan
        draws[49:,179]+=4
        low,high,c=band.simultaneous(estimate,draws)
        self.assertGreater(c,5)
        np.testing.assert_allclose((low+high)/2,estimate,atol=1e-14)
        np.testing.assert_allclose((high-low)/2,c*draws[49:].std(axis=0,ddof=1))
        draws[49,5]=np.nan
        with self.assertRaisesRegex(ValueError,'950'):
            band.simultaneous(estimate,draws)

    def test_zero_standard_error_blocks_publication(self):
        with self.assertRaisesRegex(ValueError,'Degenerate'):
            band.simultaneous(np.zeros(180),np.zeros((999,180)))
