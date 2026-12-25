"""Early Test prediction within arm. Fixed penalty and fold-local mixture."""
from .models import *
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
def mixture(train,new):
    # Three fixed starts. Choose by training density. Stabilize small samples.
    mu=train.mean(0);sd=train.std(0).clip(1e-6)
    x=(train-mu)/sd;z=(new-mu)/sd
    def lp(a,w,m,v):
        return np.log(w)-.5*(np.log(2*np.pi*v)+(a[:,None]-m)**2/v).sum(2)
    best=-np.inf
    for direction in (x.mean(1),x[:,0],x[:,-1]-x[:,0]):
        g=direction>np.median(direction)
        r=np.column_stack([~g,g])*.86+.07
        for _ in range(35):
            n=r.sum(0)+1e-8
            w=n/n.sum()
            m=r.T@x/n[:,None]
            v=((r.T@(x*x))/n[:,None]-m*m+1/(n[:,None]+1)).clip(.25)
            ll=lp(x,w,m,v)
            r=np.exp(ll-logsumexp(ll,axis=1,keepdims=True))
        score=logsumexp(ll,axis=1).sum()
        if score>best:
            best=score;ix=m.mean(1).argmax()
            test=lp(z,w,m,v)
            p=np.exp(test-logsumexp(test,axis=1,keepdims=True))
            result=r[:,ix],p[:,ix],logsumexp(test,axis=1)-lp(z,np.ones(1),np.zeros((1,x.shape[1])),np.ones((1,x.shape[1])))[:,0]
    return result

def ridge(x,y,a):
    mean=x.mean(0);sd=x.std(0).clip(1e-6)
    xx=(x-mean)/sd
    return y.mean()+(a-mean)/sd@np.linalg.solve(xx.T@xx+np.eye(x.shape[1])*10,xx.T@(y-y.mean()))
def features(data,kind,pre,other):
    y=data[kind];base=med(y[:,pre],3)
    target=med(y[:,60:65],3)-med(y[:,other],3)
    def triplet(label,method):
        yy=data[label][:,TR]
        z=data[method][:,TR] if method in EXTRA[label] else None
        a,_=fit(yy,method,SCALE[label],z)
        return np.stack([np.where(np.isfinite(yy[:,i:i+10]).sum(1)>=3,med(a[:,i:i+10]),np.nan)
                         for i in [0,19,39]],1)-med(data[label][:,pre],3)[:,None]
    return target,base,med(y[:,50:60],3)-base,triplet(kind,'robust'),triplet(kind,EXTRA[kind][-1 if kind=='still' else 1]),triplet('still' if kind=='vigor' else 'vigor','robust')

def outputs(data,ro,kind,reverse):
    i,j=slice(0,5),slice(5,10)
    y,base,late,t,p,other=features(data,kind,*( (j,i) if reverse else (i,j)))
    X=np.column_stack([ro.series==2024,base,np.isfinite(data['vigor'][:,TR]).mean(1),med(data['still'][:,TR]) if kind=='vigor' else np.isfinite(data['still'][:,TR]).mean(1)])
    # Keep movement out of the single-channel vigor benchmark.
    if kind=='vigor':X=X[:,:3]
    designs={'nuisance':X,'late':np.column_stack([X,late]),'trajectory':np.column_stack([X,t]),
             'precision':np.column_stack([X,p]),'joint':np.column_stack([X,t,other])}
    rows=[];stability=[]
    for arm in ['Delay','Control']:
        eligible=(ro.condition==arm).to_numpy()&np.isfinite(y)
        common=eligible&np.isfinite(designs['joint']).all(1)&np.isfinite(late)&np.isfinite(p).all(1)
        for analysis in ['matched','available']:
            subsets=['trajectory'] if analysis=='matched' else list(designs)
            for family in subsets:
                valid=common if analysis=='matched' else eligible&np.isfinite(designs[family]).all(1)
                for split in ['day','series']:
                    for k in ro.loc[valid,split].unique():
                        test=valid&(ro[split]==k).to_numpy()
                        train=valid&~test
                        if train.sum()<7:continue
                        models=designs.copy() if analysis=='matched' else {family:designs[family]}
                        if analysis=='matched':
                            prob,held,gain=mixture(t[train],t[test])
                            q=np.zeros(len(y));q[train]=prob;q[test]=held
                            cat=np.column_stack([q<.20,q>.80])
                            models.update(category=np.column_stack([X,cat]),
                                augmented=np.column_stack([models['trajectory'],cat]))
                            stability.append(pd.DataFrame(dict(fish=ro.index[test],split=split,prob=held,
                                         log_gain=gain,training_n=train.sum())))
                        for name,a in models.items():
                            pred=ridge(a[train],y[train],a[test])
                            rows.append(pd.DataFrame(dict(fish=ro.index[test],model=name,target=y[test],
                                prediction=pred,analysis=analysis,split=split,n_fit=train.sum())))
    return pd.concat(rows),pd.concat(stability)

def resample(t,rng):
    # Matched errors, resampled by recording day.
    a=t.assign(loss=abs(t.prediction-t.target))
    b=a.pivot(index=['day','fish'],columns='model',values='loss')
    out=[]
    for key in b:
        v=b[key].dropna()
        d=v.groupby('day').mean()
        r=dict(model=key,fish=len(v),days=len(d),mae=d.mean())
        if a.analysis.iloc[0]=='matched':
            gain=(b.trajectory-b[key]).groupby('day').mean().to_numpy()
            ci=np.percentile(rng.choice(gain,size=(5000,len(gain))).mean(1),[2.5,97.5])
            r.update(improvement=gain.mean(),low=ci[0],high=ci[1])
        out.append(r)
    return pd.DataFrame(out)
def main():
    for path in [OBS,PREC,CAL]:verify(path)
    with stage('forecast',['models','forecast'],[p/'manifest.json' for p in (OBS,PREC,CAL)]+[STILL]) as out:
        rng=np.random.default_rng(SEED)
        records=[];mix=[];stab=[]
        for cohort in ['primary','broad']:
            ro,_,data=load_data(cohort)
            for kind in SCALE:
                for reverse in [False,True]:
                    tags=dict(cohort=cohort,kind=kind,reverse=reverse)
                    a,b=outputs(data,ro,kind,reverse)
                    records.append(a.assign(**tags).join(ro[['day','series','condition']],on='fish'))
                    mix.append(b.assign(**tags).join(ro[['day','series','condition']],on='fish'))
                    if reverse:continue
                    features0=features(data,kind,slice(0,5),slice(5,10))[3]
                    for arm in ['Delay','Control']:
                        use=(ro.condition==arm).to_numpy()&np.isfinite(features0).all(1)
                        x=features0[use];days=ro.day.to_numpy()[use]
                        u=np.unique(days)
                        probs=[]
                        for _ in range(200):
                            idx=np.concatenate([np.flatnonzero(days==k) for k in rng.choice(u,len(u))])
                            probs.append(mixture(x[idx],x)[1])
                        P=np.array(probs)
                        stab.append(pd.DataFrame(dict(fish=ro.index[use],condition=arm,pr_low=(P<.2).mean(0),
                            pr_open=((P>=.2)&(P<=.8)).mean(0),pr_high=(P>.8).mean(0))).assign(**tags))
        df=pd.concat(records)
        df.to_csv(out/'predictions.csv',index=False)
        keys=['cohort','kind','condition','reverse','split','analysis']
        df.groupby(keys).apply(lambda g:resample(g,rng),include_groups=True).reset_index().drop(columns='level_6').to_csv(out/'errors.csv',index=False)
        pd.concat(mix).to_csv(out/'mixtures.csv',index=False)
        pd.concat(stab).to_csv(out/'stability.csv',index=False)
        dump(out/'scope.json',dict(target='Early Test median vs separate Pre half, at least three each. Focal training, other training and initial Pre half only for features. Within arm, no hyperparameter search. Reverse is sensitivity.',
          scores='Day means. Improvement is trajectory MAE minus alternative MAE, same fish. Day bootstrap of held-out errors, conditional on fits. Series folds with fewer than seven training fish skipped.',
          mixture='Two diagonal normals vs standardized normal on three training summaries. High component by mean. Uncertain assigned to neither. 200 day resamples. No biological classification.'))
if __name__=='__main__':main()
