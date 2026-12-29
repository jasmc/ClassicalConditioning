"""Synthetic tests for the pooled Test-vigor screen. No real fish or group labels."""
import numpy as np
import pandas as pd
from scipy import optimize
from scripts.paper.figure_03 import test_vigor_pooled as p


def test_holdout_and_day():
    r=pd.DataFrame(dict(fish=list("abbcde"),day=[1,1,1,2,3,3],series=[0,0,0,0,1,1],
                        condition=['Control']*5+['Delay']))
    assert list(p.reference_rows(r,'b',1,0,False,False).fish)==list("acd")
    assert list(p.reference_rows(r,'b',1,0,True,True).fish)==['c']


def test_reml_gradient():
    idx=np.tile(np.arange(8),6)
    K=p.components(np.arange(48)//8,np.arange(48)//16,idx>=5)
    X=p.design(idx,np.repeat([2022,2024],24),False,False)
    y=np.random.default_rng(42).normal(size=len(idx))*.15
    a=np.full(5,.6)
    args=(np.eye(len(idx))*.004,K,X,y)
    g=optimize.check_grad(lambda z:p.reml(z,*args)[0],lambda z:p.reml(z,*args)[1],a,epsilon=1e-6)
    assert g<.0002


def test_conditional_prediction():
    m=np.zeros(8)
    A=np.eye(8)*.04+.01
    pi=np.array([0,2,3])
    pred,U=p.conditional(m,A,pi,np.array([.1,.2,.3]))
    np.testing.assert_allclose(pred,.006/.07)
    np.testing.assert_allclose(U,A[5:,5:]-.0003/.07)


def trial(test,pre=None,err=None):
    v=np.array([.001,.001,.002,.003,.003])
    K=p.components(np.zeros(8),np.zeros(8),np.arange(8)>=5)
    return p.score(np.r_[np.zeros(5) if pre is None else pre,test],
                   np.r_[np.full(5,.015),[.02]*3 if err is None else err],
                   np.zeros(8),np.einsum('k,kij->ij',v,K),v,15)[0]


def test_repeat_gap_and_reversal():
    strong=trial([-.34,-.32,-.33])
    assert strong['category']==p.C[0] and strong['repeats']==3
    assert trial([-.34,np.nan,-.33])['repeats']==2
    assert trial([np.nan,np.nan,-.33])['category']==p.C[3]
    assert trial([.05,-.8,.01])['category']==p.C[2]
    assert trial([-.34,.8,-.33])['test']>0
    assert trial([-.34,-.32,-.33],[.4]*5)['category']==p.C[3]
    assert trial([-.34,-.32,-.33],[-.4,.4,0,.4,-.4])['category']==p.C[3]
    assert trial([-.34,-.32,-.33],err=[.02,np.nan,np.nan])['category']==p.C[3]


def test_categories_and_weights():
    assert p.decide(4,3,False,True,3,.001,4)[0]==p.C[3]
    assert p.decide(4,3,True,True,2,.07,2)[0]==p.C[1]
    assert p.decide(4,3,True,True,2,.03,.5)[0]==p.C[3]
    assert trial([-.25,.25,-.25],err=[.01,.5,.01])['test']<-.20


def test_peer_support():
    x=trial([-.34,-.32,-.33])
    x.update(category=p.C[2])
    peers=[(0,np.zeros(8))]*6
    p.observed_support(x,peers,np.full(8,.03),np.eye(8)*.04)
    assert x['exception'] and x['category']==p.C[1]
    p.observed_support(x,peers[:2],np.full(8,.03),np.eye(8)*.04)
    assert x['category']==p.C[3]


def test_pointwise_range():
    s=p.prediction_sd(np.eye(8)*.04,np.eye(3)*.07,np.array([0,.1,np.nan,.2,0]))
    np.testing.assert_allclose(s[5:10]**2,[.04,.05,.04,.08,.04])
    np.testing.assert_allclose(s[10:13]**2,.07)
    assert np.isnan(s[:5]).all() and np.isnan(s[13:]).all()


if __name__=='__main__':
    for name,check in list(globals().items()):
        if name.startswith('test_'):
            check()
            print(name,'passed')
