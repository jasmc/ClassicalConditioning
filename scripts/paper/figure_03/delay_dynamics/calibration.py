"""Calibrate disagreement with disjoint same-window bout subsets. No treatment predictors."""
from .common import *
from .support import OBS,features,bootstrap,stats,qse
PREC=OUT/'precision'
SPEC={'duration':['nf'],'bouts':['nb'],'both':['nf','nb'],'imbalance':['nf','nb','dom','eff'],
      'dispersion':['nf','nb','dom','eff','mad','iqr','between','lag','adjacent']}
def design(x):
    a=x[list(SPEC['dispersion'])].copy().astype(float)
    for k in ('nf','nb','eff','mad','iqr','between'):
        a[k]=np.log(a[k].clip(lower=.001))
    a['response']=(x.window=='response').astype(float)
    return a.fillna(0.)
def fit(x,y,wt):
    mu=x.mean(0);sd=x.std(0).clip(.05)
    X=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    coef=np.linalg.solve((X.T*wt)@X+np.eye(X.shape[1])*.1,(X.T*wt)@np.log(abs(y)+.002))
    def loc(v):
        return np.exp(np.clip(np.column_stack([np.ones(len(v)),(v-mu)/sd])@coef,-8,1))
    ratio=abs(y)/loc(x)
    factors=np.quantile(ratio,[.5,.9,.95])
    return lambda v:loc(v)[:,None]*factors
def calibration(sub,w,ro,arm):
    sub=sub[sub.fish.isin(ro.index)].reset_index(drop=True)
    wt=1/sub.groupby('fish').fish.transform('size').to_numpy()
    wt/=wt.mean()
    X=design(sub);W=design(w);y=sub.error.to_numpy()
    day=sub.fish.map(ro.day).to_numpy()
    wd=w.fish.map(ro.day).to_numpy()
    eligible=sub.trial.between(16,64).to_numpy()
    results=[]; pred=np.full((len(w),3),np.nan)
    for name,cols in SPEC.items():
        keys=cols+['response']; xx=X[keys].to_numpy();ww=W[keys].to_numpy()
        hold=np.full((len(sub),3),np.nan)
        for k in ro.day.unique():
            tr=(day!=k)&eligible
            f=fit(xx[tr],y[tr],wt[tr]);hold[day==k]=f(xx[day==k])
            if name=='dispersion':
                mask=(wd==k)&(w.nb.to_numpy()>0)
                for side in ['baseline','response']:
                    for size in (1,2,4,8,16):
                        base=tr&(sub.nb.to_numpy()==size)&(sub.window.to_numpy()==side)
                        if base.sum()<20: continue
                        # Interpolate in bout count only within attained training support.
                        lower=1 if size==1 else size//2+1
                        use=mask&w.nb.between(lower,size).to_numpy()&(w.window.to_numpy()==side)
                        n=w.nf.to_numpy()/w.nb.clip(lower=1).to_numpy()
                        observed=sub.nf.to_numpy()[base]/size
                        use&=(n>=observed.min())&(n<=observed.max())
                        if use.any():pred[use]=f(ww[use])
        a=abs(y);err=a-hold[:,1]
        z=sub[['fish','trial','window','size']].copy()
        z['period']=pd.cut(z.trial,[4,14,64,69,94],labels=['Pre','Train','Test1–5','Later'])
        z['mae']=a;z['bias']=y;z['mse']=y*y
        z['loss90']=np.maximum(.9*err,-.1*err);z['q90']=hold[:,1]
        z['coverage90']=err<=0;z['coverage95']=a<=hold[:,2]
        z['series']=sub.fish.map(ro.series)
        values=['bias','mae','mse','loss90','q90','coverage90','coverage95']
        for fields in [['fish'],['fish','period','window','size','series']]:
            agg=z.groupby(fields,observed=True)[values].mean().reset_index()
            if len(fields)==1:
                result=pd.DataFrame([dict(agg[values].mean(),fish=len(agg),period='All')])
            else:
                g=agg.groupby(fields[1:],observed=True)
                result=g[values].mean().join(g.size().rename('fish')).reset_index()
            results.append(result.assign(model=name,cohort=arm))
    return pd.concat(results),pred

def stress():
    # Known zero marginal frame median under symmetric innovations. Window-level validation.
    rng=np.random.default_rng(SEED+7); rows=[]
    for label,lens,rho,serial in [('one',[500],.8,0),('two',[250]*2,.8,0),('five',[100]*5,.8,0),
            ('ten',[50]*10,.8,0),('short',[10]*10,.8,0),('dominant',[410]+[10]*9,.8,0),
            ('independent',[50]*10,0,0),('serial',[50]*10,.8,.65),('skew',[50]*10,.8,0),
            ('ties',[50]*10,.8,0)]:
        n=len(lens);idx=np.repeat(np.arange(n),lens);N=len(idx); res=[]
        for _ in range(1000):
            b=rng.normal(size=n)
            for i in range(1,n): b[i]=serial*b[i-1]+np.sqrt(1-serial**2)*b[i]
            x=.16*(np.sqrt(rho)*b[idx]+np.sqrt(1-rho)*rng.normal(size=N))
            if label=='skew':x=np.exp(x)-1
            if label=='ties':x=np.round(x,1)
            w=rng.multinomial(n,[1/n]*n,500).astype(np.int32)
            sample=bootstrap(x,idx,w)
            _,se,lo,hi=stats(sample)
            ok=np.isfinite(se)
            res.append(dict(estimate=np.median(x),se=se,qse=qse(x,idx),valid=ok,
                     inside=float(lo<=0<=hi) if ok else np.nan,width=hi-lo))
        a=pd.DataFrame(res)
        rows.append(dict(scenario=label,n=len(a),nf=N,nb=n,icc=rho,between=serial,bias=a.estimate.mean(),
                    rmse=np.sqrt((a.estimate**2).mean()),coverage=a.inside.mean(),valid=a.valid.mean(),
                    width=a.width.mean(),mean_se=a.se.mean(),mean_qse=a.qse.mean(),
                    mean_ess=N**2/np.sum(np.array(lens)*(1+rho*(np.array(lens)-1)))))
    return pd.DataFrame(rows)

def main():
    verify(PREC); verify(OBS)
    with stage('calibration',['calibration','support'],[PREC/'manifest.json',OBS/'manifest.json']) as out:
        inv=pd.read_csv(OBS/'inventory.csv').set_index('fish')
        t=pd.read_parquet(OBS/'scheduled.parquet').set_index(['fish','trial'])
        sub=pd.read_parquet(PREC/'disjoint.parquet')
        usable=t.index[t.raw.notna()]
        sub=sub[pd.MultiIndex.from_frame(sub[['fish','trial']]).isin(usable)]
        windows=pd.read_parquet(PREC/'windows.parquet')
        summary=[]; forecasts=[]
        for arm in ['primary','broad']:
            ro=inv.loc[inv[arm]]
            w=windows[windows.fish.isin(ro.index)].copy()
            cv,pred=calibration(sub,w,ro,arm)
            w[['q50','q90','q95']]=pred
            summary.append(cv)
            forecasts.append(w[['fish','trial','window','q50','q90','q95']].assign(cohort=arm))
            print(cv[cv.period=='All'].to_string(index=False),flush=True)
        pd.concat(summary).to_csv(out/'calibration.csv',index=False)
        pd.concat(forecasts).to_parquet(out/'reference-error.parquet',index=False)
        stress().to_csv(out/'median-coverage.csv',index=False)
        dump(out/'scope.json',dict(target='Absolute disagreement with disjoint same-window bouts. Reference error included.',
             calibration='Training only. Held-out recording day, same-fish subsets never split. No arm inputs. Omit unsupported duration per bout or number of bouts.',
             simulation='1000 windows per scenario, 500 bootstrap draws each. Mean ESS only illustrative. Unavailable intervals excluded from coverage and counted separately.'))
if __name__=='__main__':main()
