"""Independent recomputations from the scheduled register and comparison to correlated continuity."""
from .forecast import *
from scipy.stats import multivariate_normal
STAGES=['observations','precision','calibration','trajectories','forecast','simulation','comparison','robustness']
def correlated_null(ro,data,k,rev,forecast):
    i,j=slice(0,5),slice(5,10)
    z=features(data,k,*( (j,i) if rev else (i,j)))[3]
    rows=[]
    for arm,g in forecast.groupby('condition'):
        for day,h in g.groupby('day'):
            ix=ro.index.get_indexer(g[g.day!=day].fish)
            use=ro.index.get_indexer(h.fish)
            x=z[ix]
            assert len(ix)>=7 and len(ix)==h.training_n.iloc[0] and (ix>=0).all() and (use>=0).all()
            a=(z[use]-x.mean(0))/x.std(0)
            corr=np.corrcoef(x,rowvar=False)
            diag=multivariate_normal.logpdf(a,cov=np.eye(3))
            full=multivariate_normal.logpdf(a,cov=.8*corr+.2*np.eye(3))
            rows.append(h.assign(gain_vs_correlated=h.log_gain-(full-diag)))
    return pd.concat(rows)
def main():
    for name in STAGES:verify(OUT/name)
    with stage('audit',['audit','models','forecast'],[OUT/name/'manifest.json' for name in STAGES]+[STILL]) as out:
        inv=pd.read_csv(OBS/'inventory.csv').set_index('fish')
        t=pd.read_parquet(OBS/'scheduled.parquet')
        contrasts=pd.read_csv(OUT/'comparison/contrasts.csv')
        mix=pd.read_csv(OUT/'forecast/mixtures.csv').query("split=='day'")
        rule=pd.read_csv(OUT/'comparison/legacy.csv')
        all_rows=[];agree=[];pair=[]
        for cohort in ['primary','broad']:
            ro,s,data=load_data(cohort)
            for k,field in [('vigor','raw'),('still','movement')]:
                for rev in [False,True]:
                    subset=mix[(mix.kind==k)&(mix.cohort==cohort)&(mix.reverse==rev)]
                    all_rows.append(correlated_null(ro,data,k,rev,subset))
                def center(a,b):
                    m=s.loc[s.trial.between(a,b)].groupby('fish')[field]
                    return m.median().where(m.count()>=3)
                for period,a,b in [('early',16,25),('middle',35,44),('late',55,64),('test',65,69),('later',85,94)]:
                    u=ro.join((center(5,14)-center(a,b)).rename('value')).dropna(subset=['value'])
                    g=u.groupby(['day','stratum','condition']).value.agg(['mean','size']).unstack().dropna()
                    delta=g['mean'].Delay-g['mean'].Control
                    saved=contrasts.query("cohort==@cohort & kind==@k & period==@period & test=='primary'").iloc[0]
                    np.testing.assert_allclose([delta.mean(),len(g),g['size'].Control.sum(),g['size'].Delay.sum()],
                                               [saved.difference,saved.days,saved.control,saved.delay])
                    agree.append(dict(cohort=cohort,kind=k,period=period,mean=delta.mean(),days=len(g)))
                    for series,w in delta.groupby(delta.index.get_level_values(0)//10000):
                        pair.append(dict(cohort=cohort,kind=k,period=period,series=series,mean=w.mean(),days=len(w)))
            for row in rule[rule.cohort==cohort].itertuples():
                refs=str(row.reference_ids).split('|') if row.n_reference else []
                assert all(i in ro.index and ro.at[i,'condition']=='Control' and ro.at[i,'stratum']==ro.at[row.fish,'stratum']
                           and ro.at[i,'day']!=ro.at[row.fish,'day'] for i in refs)
                assert len(refs)==row.n_reference
        pd.DataFrame(agree).to_csv(out/'independent.csv',index=False)
        pd.DataFrame(pair).to_csv(out/'by-series.csv',index=False)
        pd.concat(all_rows).to_csv(out/'correlated.csv',index=False)
        preds=pd.read_csv(OUT/'forecast/predictions.csv')
        keys=['cohort','kind','condition','reverse','split','analysis','model']
        calc=(preds.prediction-preds.target).abs().groupby([preds[k] for k in keys+['day']]).mean().groupby(level=list(range(7))).mean()
        errors=pd.read_csv(OUT/'forecast/errors.csv').set_index(keys)
        np.testing.assert_allclose(calc,errors.loc[calc.index,'mae'])
        dump(out/'checks.json',dict(contrasts=len(agree),forecasts=len(calc),reference_rows=len(rule),stages=STAGES,
            correlation='Same standardized Train features and eligible day folds as mixture. Single continuous Gaussian with 20 percent covariance shrinkage to identity. Gain in natural log predictive density.'))
if __name__=='__main__':main()
