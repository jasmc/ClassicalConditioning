"""Paired intact-bout resampling. Exact medians via ordered cluster counts."""
from .common import *
from concurrent.futures import ProcessPoolExecutor
OBS=OUT/'observations'
B=5000

def resampled(x,id,w):
    # w[r,k] is multiplicity of physical bout k in replicate r.
    if len(x)==0: return np.full(len(w),np.nan)
    order=x.argsort()
    cumulative=np.cumsum(np.eye(w.shape[1],dtype=np.int32)[id[order]],axis=0,dtype=np.int32)
    n=w@cumulative[-1]
    def kth(k):
        left=np.zeros(len(w),np.int32)
        right=np.full(len(w),len(order)-1,np.int32)
        for _ in range((len(order)-1).bit_length()):
            mid=(left+right)//2
            more=np.einsum('ij,ij->i',w,cumulative[mid])<=k
            left=np.where(more,mid+1,left)
            right=np.where(more,right,mid)
        return x[order[np.minimum(left,len(order)-1)]]
    return np.where(n>0,(kth(n//2)+kth((n-1)//2))/2,np.nan)

def corr(a,b):
    if len(a)<3 or not np.ptp(a) or not np.ptp(b): return np.nan
    return np.corrcoef(a,b)[0,1]

def features(x,id,pos):
    fields='nf nb dom eff mad iqr between lag adjacent'.split()
    if not len(x):return dict(zip(fields,[0,0]+[np.nan]*7))
    u,counts=np.unique(id,return_counts=True)
    med=np.array([np.median(x[id==k]) for k in u])
    keep=(np.diff(pos)==1)&(np.diff(id)==0)
    return dict(zip(fields,[len(x),len(u),counts.max()/len(x),len(x)**2/np.sum(counts**2),
        np.median(abs(x-np.median(x))),np.ptp(np.percentile(x,[25,75])),
        np.median(abs(med-np.median(med))) if len(med)>1 else np.nan,
        corr(x[:-1][keep],x[1:][keep]),corr(med[:-1],med[1:])]))

def qse(x,idx):
    # First-order median influence approximation, quartile spacing density.
    if not len(x) or len(np.unique(idx))<2:return np.nan
    _,b=np.unique(idx,return_inverse=True)
    score=np.bincount(b,weights=(x<=np.median(x)).astype(float)-.5)
    spacing=np.ptp(np.percentile(x,[40,60]))
    return np.std(score,ddof=1)*np.sqrt(len(score))/len(x)*spacing/.2 if spacing>0 else np.nan

def bootstrap(x,idx,w):
    if len(np.unique(idx))<2:return np.full(len(w),np.nan)
    return resampled(x,idx,w)

def stats(x):
    a=x[np.isfinite(x)]
    if len(a)<2 or np.ptp(a)==0:return [len(a)/len(x)]+[np.nan]*3
    return [len(a)/len(x),np.std(a,ddof=1),*np.percentile(a,[2.5,97.5])]

def runfish(fish):
    rng=np.random.default_rng([SEED,int(fish.replace('_',''))])
    with np.load(OBS/'samples'/(fish+'.npz')) as file:
        pos,logs,bout,off=[file[k] for k in ['pos','logs','bout','off']]
    windows=[]; trials=[]; subsets=[]
    for t,(_,__,a,b,c,d) in enumerate(off,5):
        sides=[slice(a,b),slice(c,d)]
        ids=np.unique(np.r_[bout[a:b],bout[c:d]])
        K=len(ids)
        # Shared multinomial draws for a crossing bout. Otherwise stratify by window.
        used=[np.unique(bout[s]) for s in sides]
        shared=len(np.intersect1d(*used))
        w=np.zeros((B,K),np.int32); block=np.zeros((1000,K),np.int32)
        for keys in ([ids] if shared else used):
            n=len(keys)
            if not n:continue
            columns=np.searchsorted(ids,keys)
            w[:,columns]=rng.multinomial(n,np.full(n,1/n),size=B)
            # Moving consecutive pairs, truncated final block. No wrap across phases.
            starts=rng.integers(0,max(n-1,1),(len(block),(n+1)//2))
            draw=np.stack((starts,np.minimum(starts+1,n-1)),axis=2).reshape(len(block),-1)[:,:n]
            for k,col in enumerate(columns):block[:,col]=(draw==k).sum(1)
        leave=np.ones((K,K),np.int32)-np.eye(K,dtype=np.int32)
        z=[];zb=[];delvals=[];centers=[]
        for side,s,keys in zip(['baseline','response'],sides,used):
            x=logs[s]; idx=np.searchsorted(ids,bout[s]); p=pos[s]
            orig=np.median(x) if len(x) else np.nan
            f=features(x,idx,p)
            r=dict(fish=fish,trial=t,window=side,median=orig,**f,qse=qse(x,idx),shared=shared)
            dd=resampled(x,idx,leave) if K else np.array([])
            delta=abs(dd-orig); local=np.searchsorted(ids,keys)
            if len(keys)>1:
                k=local[np.argmax(delta[local])]
                r.update(delete_max=delta[k],delete_median=np.median(delta[local]),influential=int(ids[k]),
                         influential_seconds=(idx==k).sum()/700,delete_low=min(dd),delete_high=max(dd))
            r['delete_invalid']=int(np.isnan(dd[local]).sum())
            z.append(bootstrap(x,idx,w));zb.append(bootstrap(x,idx,block))
            r.update(zip(['valid','se','low','high'],stats(z[-1])))
            r['block_se']=stats(zb[-1])[1]
            centers.append(orig);delvals.append(dd);windows.append(r)
            # Subsets and references are disjoint at the bout level, never separate folds.
            if len(keys)>=4:
                for size in (1,2,4,8,16):
                    if size>len(keys)//2: break
                    for repeat in range(3):
                        sel=np.isin(idx,rng.permutation(local)[:size])
                        err=np.median(x[sel])-np.median(x[~sel])
                        subsets.append(dict(fish=fish,trial=t,window=side,size=size,rep=repeat,
                            ref_bouts=len(keys)-size,error=err,**features(x[sel],idx[sel],p[sel])))
        diff=centers[1]-centers[0]; deletion=delvals[1]-delvals[0]
        good=deletion[np.isfinite(deletion)]
        rec=dict(fish=fish,trial=t,shared=shared,observed=diff,
                 sign_flip=np.any(np.sign(good)!=np.sign(diff)) if len(good) else None,
                 invalid_delete=K-len(good),max_change=max(abs(good-diff)) if len(good) else np.nan)
        rec.update(zip(['valid','se','low','high'],stats(z[1]-z[0])))
        rec['block_se']=stats(zb[1]-zb[0])[1]
        trials.append(rec)
    return pd.DataFrame(windows),pd.DataFrame(trials),pd.DataFrame(subsets)

def main():
    verify(OBS)
    with stage('precision',['support'],[OBS/'manifest.json',OLD/'precision-windows.csv']) as path:
        inv=pd.read_csv(OBS/'inventory.csv')
        bundles=[]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i,result in enumerate(pool.map(runfish,inv.loc[inv.broad,'fish'])):
                print(i+1,result[0].fish.iloc[0],flush=True);bundles.append(result)
        win,tr,sub=[pd.concat(a,ignore_index=True) for a in zip(*bundles)]
        t=pd.read_parquet(OBS/'scheduled.parquet').set_index(['fish','trial'])
        ix=pd.MultiIndex.from_frame(win[['fish','trial']])
        for side in ['valid','moving']:
            win[side+'_s']=np.where(win.window=='baseline',t.loc[ix,'baseline_'+side+'_nodes_100ms'],t.loc[ix,'response_'+side+'_nodes_100ms'])/700
        win['eligible_s']=win.nf/700
        win['moving_fraction']=win.moving_s/win.valid_s
        old=pd.read_csv(OLD/'precision-windows.csv')
        cmp=old.merge(win,on=['fish','trial','window'],validate='one_to_one')
        assert len(cmp)==len(old)
        for a,b in [('log_median','median'),('positive_nodes','nf'),('contributing_bouts','nb'),
                    ('largest_bout_fraction','dom'),('max_abs_delete_bout_change','delete_max')]:
            np.testing.assert_allclose(cmp[a],cmp[b],equal_nan=True,atol=1e-10)
        for name,tab in [('windows',win),('trial-precision',tr),('disjoint',sub)]:
            tab.to_parquet(path/(name+'.parquet'),index=False)
        dump(path/'check.json',dict(verified_earlier_windows=len(cmp),window_count=len(win),trials=len(tr),disjoint=len(sub),
            bootstrap=B,successive_pairs=1000,one_bout_unassessable=True,units='ln rad/ms. Diagnostic intervals pending validation.'))
if __name__=='__main__':main()
