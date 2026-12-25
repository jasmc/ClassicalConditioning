"""Paired sensitivity analyses and recomputation of the full heatmap normalization."""
from .comparison import *
from concurrent.futures import ProcessPoolExecutor
from classical_conditioning.figures.baseline_robust import normalize_baseline_rows
def leave_out(arg):
    fish,bins=arg
    with np.load(OBS/'samples'/(fish+'.npz')) as file:
        pos,logs,bout,off=[file[k] for k in ['pos','logs','bout','off']]
    base=bins.bin_log_vigor.to_numpy().reshape(90,40)
    expected=bins.robust_z.to_numpy().reshape(90,40)
    times=np.arange(-20,20)
    np.testing.assert_allclose(normalize_baseline_rows(base,times)[0],expected,atol=1e-10,equal_nan=True)
    records=[]
    for i,(l,h,*_) in enumerate(off):
        keys=np.unique(bout[l:h])
        mat=np.tile(base[i],(max(1,len(keys)),1))
        cols=pos[l:h]//700
        for b in np.unique(cols):
            k=bout[l:h][cols==b];v=logs[l:h][cols==b]
            for u in np.unique(k):
                keep=k!=u
                mat[np.searchsorted(keys,u),b]=np.median(v[keep]) if keep.any() else np.nan
        repl=normalize_baseline_rows(mat,times)[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            records.append(np.column_stack([np.nanmax(abs(mat-base[i]),axis=0),
                       np.nanmax(abs(repl-expected[i]),axis=0),
                       (np.isfinite(expected[i])&~np.isfinite(repl)).sum(0)]))
    a=bins[['fish','trial','bin_start_s']].copy()
    a[['max_log_change','max_z_change','invalid_z_deletions']]=np.vstack(records)
    return a
def validation(out):
    x=pd.read_parquet(CUR/'held-out.parquet')
    scores=pd.read_csv(CUR/'scores.csv')
    rows=[];rng=np.random.default_rng(SEED+22)
    for (cohort,kind),g in x[x.common].groupby(['cohort','kind']):
        y=g.groupby(['day','fish','method']).mae.mean().unstack().groupby('day').mean()
        model=y.mean().idxmin();threshold=y.mean()[model]+y[model].sem()
        for k in BASIC+EXTRA[kind]:
            v=(y.robust-y[k]).to_numpy()
            ci=np.percentile(rng.choice(v,(5000,len(v))).mean(1),[2.5,97.5])
            rows.append(dict(kind=kind,cohort=cohort,method=k,min_method=model,day_mae=y[k].mean(),threshold=threshold,
                       within_one_se=y[k].mean()<=threshold,vs_robust=v.mean(),low=ci[0],high=ci[1]))
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df.day_mae,df.merge(scores.query("subset=='common' & gap.isna() & series.isna()"),
            on=['kind','cohort','method'],validate='one_to_one').mae)
    df.to_csv(out/'paired.csv',index=False)
    # Bootstrap adjacent pairs inside each epoch, independent Pre and target epoch.
    rows=[];blocks=[];differences=[]
    for cohort in ['primary','broad']:
        ro,t,data=load_data(cohort)
        for k in ['vigor','still']:
            y=data[k]
            def sample(a):
                m=a.shape[1];i=rng.integers(0,m-1,(len(a),2000,(m+1)//2))
                ix=np.stack([i,i+1],axis=3).reshape(len(a),2000,-1)[:,:,:m]
                w=a[np.arange(len(a))[:,None,None],ix]
                return med(w.reshape(-1,m),3).reshape(len(a),-1)
            pre=sample(y[:,:10])
            raw=direct(y,slice(0,10))
            for j,(a,b) in enumerate([(11,21),(30,40),(50,60),(60,65),(80,90)]):
                v=sample(y[:,a:b])-pre
                ok=np.isfinite(raw[:,j])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    lo,hi=np.nanpercentile(v,[2.5,97.5],axis=1)
                rows.append(pd.DataFrame(dict(fish=ro.index,kind=k,cohort=cohort,first_cs=a+5,
                    estimate=raw[:,j],valid_fraction=np.isfinite(v).mean(1),low=np.where(ok,lo,np.nan),high=np.where(ok,hi,np.nan))))
            for tag,z in [('complete',np.where(np.isfinite(raw).all(1)[:,None],raw,np.nan)),
                          ('paired_change',raw[:,[2,3,3]]-raw[:,[0,2,4]])]:
                a,_=matched(ro,z,rng)
                blocks.append(a.assign(kind=k,cohort=cohort,sample=tag,contrast=(['early','middle','late','test','later'] if tag=='complete' else ['late-early','test-late','test-later'])))
        # Evidence quantity vs signal shown only as descriptive stratification.
        w=pd.read_parquet(PREC/'windows.parquet')
        w=w[w.fish.isin(ro.index)].merge(t[['fish','trial','raw','condition','segment']],on=['fish','trial'])
        w=w[w.raw.notna()].copy()
        w['seconds']=pd.cut(w.moving_s,[0,.25,.5,1,2,20],include_lowest=True)
        s=w.groupby(['condition','window','seconds'],observed=True).agg(windows=('trial','size'),fish=('fish','nunique'),
            bouts=('nb','median'),dominance=('dom','median'),median_se=('se','median'),
            valid_se=('se','count'),median_influence=('delete_max','median'))
        differences.append(s.reset_index().assign(cohort=cohort))
    pd.concat(differences).to_csv(out/'duration.csv',index=False)
    pd.concat(blocks).to_csv(out/'paired-change.csv',index=False)
    pd.concat(rows).to_csv(out/'fish-intervals.csv',index=False)
def main():
    for path in [OBS,PREC,CAL,CUR]:verify(path)
    with stage('robustness',['robustness','comparison','models'],[p/'manifest.json' for p in (OBS,PREC,CAL,CUR)]+
            [STILL,ROOT/'src/classical_conditioning/figures/baseline_robust.py']) as out:
        bins=pd.read_parquet(OBS/'bins.parquet').sort_values(['fish','trial','bin_start_s'])
        with ProcessPoolExecutor(max_workers=5) as pool:
            jobs=pool.map(leave_out,bins.groupby('fish',observed=True))
            z=pd.concat(jobs)
        assert len(z)==len(bins)
        z.to_parquet(out/'deletion.parquet',index=False)
        validation(out)
        dump(out/'scope.json',dict(heatmap='Delete one physical bout at a time across every affected bin in that trial, recompute center and scale. Count loss of defined robust z separately.',
            intervals='Descriptive 2000 adjacent-pair resamples of scheduled trials in Pre and each period. Require 3 measurements in each replicate and in original. Endpoints underrepresented. Not confidence bounds on individual learning.',
            paired='5000 draws of matched day errors conditional on fitted models. One-SE error screen only.'))
if __name__=='__main__':main()
