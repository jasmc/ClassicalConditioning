"""Small deterministic tests without reading fish data or writing lab records."""
import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure_03.delay_dynamics import models, support, comparison, trajectory, forecast

class DelayDynamics(unittest.TestCase):
    def test_test_period_and_sensitivity_both_survive_export(self):
        periods=['early','middle','late','test','later']
        values=np.asarray([[0.,.11,.12,.23,.04]])
        tags=dict(cohort='primary',kind='vigor',test='floor')
        table=comparison.period_table(values,periods,['fish_a'],tags)
        np.testing.assert_allclose(table[periods],values)
        self.assertEqual(table.sensitivity.iloc[0],'floor')

    def test_exact_cluster_medians(self):
        x=np.array([.1,.2,.3,.4,.7,.8,.9])
        bout=np.array([0,0,1,1,1,2,2])
        w=np.array([[3,0,0],[1,1,1],[0,2,1],[0,0,0]],dtype=np.int32)
        got=support.resampled(x,bout,w)
        expected=[np.median(np.repeat(x,count[bout])) for count in w[:-1]]
        np.testing.assert_allclose(got,[*expected,np.nan],equal_nan=True)
        self.assertTrue(np.isnan(support.bootstrap(x,bout*0,w)).all())
    def test_no_extrapolation(self):
        y=np.array([[np.nan,1.,2.,np.nan,1.,0.,np.nan],[np.nan]*7])
        for method in models.BASIC+models.EXTRA['vigor']+models.EXTRA['still']:
            a,b=models.fit(y,method,.17,np.ones_like(y)*.12)
            self.assertTrue(np.isnan(a[:,[0,-1]]).all())
            self.assertTrue(np.isnan(a[1]).all())
            self.assertTrue(np.isfinite(a[0,3]))
    def test_split_and_silence(self):
        y=np.zeros((3,90))
        y[0,11:60]=.25
        y[1,:9]=np.nan
        y[2,11:60]=np.nan
        for method in models.BASIC:
            data={'vigor':y.copy(),'still':np.zeros_like(y)}
            _,a,_,_=models.curves(data,'vigor',method)
            self.assertTrue(np.isnan(a[1]).all())
            self.assertTrue(np.isnan(a[2,11:60]).all())
            self.assertTrue(np.isfinite(models.curves(data,'still',method)[1][2]).all())
            self.assertGreater(a[0,35],.2)
            data['vigor'][:,60:]=100
            np.testing.assert_allclose(models.curves(data,'vigor',method)[1][:,:60],a[:,:60],equal_nan=True)
    def test_same_day_is_never_reference(self):
        ro=pd.DataFrame(dict(day=[1,1,2,2,3,4],stratum=['a']*5+['b'],condition=['Delay']+['Control']*5))
        x=np.array([1.,99.,1.,3.,4.,100.])[:,None]
        reference,n,days=trajectory.reference(x,ro)
        self.assertEqual((reference[0,0],n[0,0],days[0,0]),(3.,3,2))
        self.assertTrue(np.isnan(reference[-1,0]))
    def test_equal_day_contrasts(self):
        ro=pd.DataFrame(dict(day=[1,1,1,2,2,3],stratum=['a']*6,
                condition=['Delay','Delay','Control','Delay','Control','Delay']))
        x=np.array([[1.,np.nan],[3.,1.],[1.,1.],[4.,2.],[1.,np.nan],[100.,100.]])
        a,b=comparison.matched(ro,x,np.random.default_rng(42))
        np.testing.assert_allclose(a.difference,[2.,0.])
        np.testing.assert_array_equal(a.days,[2,1])
        np.testing.assert_allclose(b[0],[3.,1.])
    def test_test_target_does_not_change_train_features(self):
        rng=np.random.default_rng(1024)
        data={k:rng.normal(size=(5,90)) for k in ['vigor','still','bout']}
        f=lambda:forecast.features(data,'vigor',slice(0,5),slice(5,10))
        y,*before=f()
        data['vigor'][:,60:]+=12
        z,*after=f()
        np.testing.assert_allclose(z-y,12)
        for a,b in zip(before,after):np.testing.assert_allclose(a,b)
if __name__=='__main__':unittest.main()
