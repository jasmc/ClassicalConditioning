"""Synthetic edge checks for the exploratory Pre and Test rule."""
import numpy as np
from scripts.paper.figure_03.test_vigor_methods import CATS, decide, episode, walk


def example(seq):
    x = np.array(seq,dtype=float)
    return dict(pre=0,pre_err=.03,npre=4,ntest=np.isfinite(x).sum(),early=True,
                Direct=np.array([x,np.full(5,.04)]),smooth=np.array([[-.6]*5,[.01]*5]))


def test_single_outlier_and_gap():
    u = example([-.8,0,0,np.nan,0])
    assert episode(u,'smooth',.1)['score']==0
    v = example([-.45,np.nan,-.4,0,0])
    assert episode(v,'smooth',.1)['supported']==2
    assert episode(v,'Direct',.1)['winner']=='1|3'
    assert episode(example([-.4,0,0,-.4,0]),'Direct',.1)['score']==0


def test_early_and_late():
    late = example([0,0,0,-.5,-.4])
    e = episode(late,'Direct',.1)
    assert e['score']==0 and e['repeated']
    assert decide(late,10,4,e,1,3)[0]==CATS[3]
    early = example([-.5,-.4,0,0,0])
    e = episode(early,'Direct',.1)
    assert np.isclose(e['score'],.7)
    assert decide(early,10,4,e,.10,3)[0]==CATS[1]


def test_categories_and_resolution():
    u = example([-.5,-.4,-.3,0,0])
    e = episode(u,'Direct',.1)
    assert e['supported']==3
    assert decide(u,9,3,e,.1,3)[0]==CATS[0]
    assert decide(u,5,3,e,1/6,3)[0]==CATS[1]
    assert decide(u,9,3,e,.3,3)[0]==CATS[2]
    assert decide(u,4,3,e,.2,3)[0]==CATS[3]
    u['pre_err']=1.
    assert episode(u,'Direct',.1)['score']==0


def test_no_borrowing_across_fish_or_missing_repetitions():
    f=example([-.4,np.nan,np.nan,np.nan,-.1])
    y=f['Direct'][0]
    se=np.where(np.isfinite(y),.1,np.nan)
    f['walk']=walk(y,se)
    assert np.all(f['walk'][1]>0)
    assert f['walk'][1,2]>f['walk'][1,0]
    assert episode(f,'walk',.08)['score']==0
    mu,_,lo,hi=walk(np.zeros(5),np.full(5,.1))
    np.testing.assert_allclose(mu,0)
    np.testing.assert_allclose(lo,-hi,atol=1e-8)
