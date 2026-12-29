"""One early Test comparison per fish, using a control-only predictive distribution.

Exploratory. No downstream classifications or changes to the earlier screen.
Run as a module from the Analysis checkout. Read rule.txt for the exact scope.
"""
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import os
import secrets
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import linalg, optimize, stats
from PIL import Image
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import test_vigor_methods as prev


RUN = 'test-vigor-pooled-20261229-v01'
DATA = prev.db / RUN
STUDY = prev.study.parent / RUN
CHECK = prev.root / 'tests/test_figure3_test_vigor_pooled.py'
C = prev.CATS
STD = 'standard 94 CS/79 US'
RULE = """Exploratory Test vigor • 29 December 2026 • set before scoring this revision.
Question: does an individual show unusually low cue vigor early in Test and a repeated decline from its own late Pre?
Population: unchanged 28 December primary Delay roster. The corrected schedule without compatible unpaired peers stays in the denominator as unclassified. No Training responses, post-US filter or later Test information.
Main window: late Pre CS 10–14, Tests 1–3 (65–67). Show Pre 5–14 and Tests 1–5. No sliding search or selection of the lowest trials. Include measured interruptions.
Observation: median log positive moving vigor during cue minus immediate baseline. Keep the existing 100 ms margins, tracking, shock and whole-bout SE rules. Stops have no cue vigor. Do not bridge gaps.
Use every usable observation in the reference windows from compatible controls including partial records, same day allowed. Exclude the whole focal fish. Fit the reference before scoring. No previous label is a predictor.
Gaussian working model: shared trial levels and a separate 2024 offset in each phase. Random intercepts for day, fish and fish within phase. Phase-specific residual variances plus squared resampling SE. Estimate variance components by REML. Predict one fish, including fixed effect estimation error. Condition early Test predictions on that fish's observed late Pre. No Training. Model concerns measured vigor, conditional on being observable.
Require at least three usable late Pre responses and two in the early window. Flag unsupported Pre if its level or linear trend differs from the control prediction by over 1.96 predictive SDs, or if its centered scatter exceeds the model's upper 95% limit. These are exploratory support screens. Unsupported or insufficient records are unclassified.
Use normalized weights inversely proportional to residual plus measurement variance within each phase. At least two measured early responses must each fall below both the fish's late Pre average and the corresponding control prediction. Do not replace missing repetitions with predictions. Keep the uncertainty of the weighted average distinct from persistence.
Calculate one lower-tail probability per fish for the weighted early response conditional on its observed late Pre and positions, using the full predictive covariance and a working Student reference with number of contributing days minus number of series degrees of freedom. This is a conservative-tail convention relative to a Gaussian for the same scale, not an exact small-sample test. Its error rate is unverified. For own change require the weighted drop divided by its within-fish SE (residual plus measurement variance, with each phase SE at least its delete-one SE).
Very convincing screen: repeated and lower-tail <=.05 and own drop >=1.645 SE. Additional potential: repeated and lower-tail <=.20 and own drop >=.84 SE. Weaker repeated reductions with low tail but imprecise own change remain unclassified. Otherwise no convincing evidence. The two tiers are disjoint. No individual trial needs significance. A same-day count has no veto.
Before scoring, add an observed support check: at least three other controls with >=3 late Pre measurements, a weighted late Pre average within one predictive SD of the focal Pre average, and at least one shared early position. The reference fit still uses partial records. Keep any fish with fewer neighbors unclassified.
For strong repeated drops below every such peer on the same positions, record an additional candidate if the own drop is at least 1.645 SE and 5–18 peers cover the exact early positions used. This small-sample exception is descriptive and cannot supply an upper-tier label. Check the dependence on this definition separately.
Report all four categories by arm, common cases and changes versus the three earlier methods. Show a Bonferroni check across the full roster as context. Nominal tiers are exploratory, not multiplicity-controlled discoveries. Control flags are potential errors. Development used earlier views of these fish.
Check series compatibility from trial summaries, experiment differences, separate series fits, a day-by-phase effect in place of shared day and changes on common fish. Repeat with the whole day withheld, equal weights, provisional SE 0.35 log units on measurable trials without SE, alternate Pre support, Tests 1–2 and Tests 1–5. Do not pool through protocol differences silently. If series differences, day sensitivity, unstable fits or control flags matter, withhold adoption. No choosing cutoffs by yield. Prefer direct early observations for this comparison. Smooth curves are optional.
"""
PRE = np.arange(10, 15)
TEST = np.arange(65, 70)
SCENARIOS = {
    'Pooled': {}, 'Day out': {'day_out': True}, 'Separate': {'split': True},
    'Equal weight': {'equal': True}, 'Include single bouts': {'single': True},
    'Pre 90%': {'pre_alpha': .1}, 'Pre 99%': {'pre_alpha': .01},
    'Tests 1-2': {'end': 2}, 'Tests 1-5': {'end': 5},
    'Day by phase': {'by_phase': True}, 'Year by trial': {'interact': True}, 'Upper .025': {'upper': .025},
    'Potential .10': {'lower': .10},
}


def verified_data():
    """Rebuild and compare the log outcomes and SEs, without scoring past labels."""
    man = prev.dest/'manifest.json'
    assert prev.sha(man) == '60a8454a3970cbd9e367a6ec145026bb4d30cb545067e09edccab074d4d58ee8'
    rec = prev.get(man)
    assert rec['status']=='complete' and rec['revision']==prev.RUN
    assert prev.sha(prev.__file__)==prev.sha(prev.dest/'producer.py')==rec['files'][str(prev.dest/'producer.py')]
    inv,t,r,_,paths,inputs=prev.load_and_verify()
    for path in set(paths):
        assert prev.sha(path)==rec['input_sha256'][str(path)]
    paths.append(man)
    for name in ['decisions.csv','trial-inputs.csv','coverage.csv','summary.csv','roster.csv','producer.py']:
        path=prev.dest/name
        assert prev.sha(path)==rec['files'][str(path)]
        paths.append(path)
    old=pd.read_csv(prev.dest/'trial-inputs.csv').set_index(['fish','trial'],verify_integrity=True).sort_index()
    assert t.index.equals(old.index) and inv.index.is_unique
    for series in (t.raw,r.se,r.low,r.high):
        np.testing.assert_allclose(series,old[series.name],equal_nan=True,atol=1e-12)
    verify=pd.read_csv(prev.dest/'roster.csv',dtype={'day':str}).set_index('fish').loc[inv.index]
    assert verify[['condition','series','day','stratum']].equals(inv[['condition','series','day','stratum']])
    assert inv[inv.condition.eq('Control')].schedule.eq(STD).all()
    assert set(inv.loc[inv.series.eq(2024),'resolved_dose'])=={0}
    assert inv.loc[inv.series.eq(2022),'resolved_dose'].isna().all()
    assert inv[inv.schedule.eq(STD)].groupby('series').stratum.nunique().eq(1).all()
    assert (r.se.dropna()>=0).all() and (r.se.isna()|t.raw.notna()).all()
    allobs=old.join(inv[['condition','day','series','schedule']],on='fish').reset_index()
    return inv,allobs,paths,inputs


def components(fish,day,phase):
    """Random effects covariance bases, shared by training and prediction rows."""
    same_f = np.equal.outer(fish,fish)
    return np.asarray([np.equal.outer(day,day),same_f,same_f & np.equal.outer(phase,phase),
                       np.diag(~phase),np.diag(phase)],float)


def design(idx,year,split,interact):
    # Rows for all positions even when a target misses some.
    onehot=np.eye(idx.max()+1)[idx]
    if split:
        return onehot
    two=(year==2024)[:,None]
    return np.column_stack([onehot,two*(onehot if interact else np.eye(2)[(idx>=5).astype(int)])])


def reml(theta,base,kernels,X,y,details=False):
    """Restricted Gaussian likelihood. theta is in units of .01 log-ratio variance."""
    V=base + np.einsum('k,kij->ij',.01*theta,kernels)
    L=linalg.cho_factor(V,lower=True,check_finite=False)
    A=linalg.cho_solve(L,X,check_finite=False)
    G=X.T@A
    B=linalg.inv(G,check_finite=False)
    beta=B@(A.T@y)
    V_inv=linalg.cho_solve(L,np.eye(len(y)),check_finite=False)
    P=V_inv-A@B@A.T
    z=P@y
    loss=np.log(np.diag(L[0])).sum()+.5*(np.linalg.slogdet(G)[1]+y@z)
    if details:
        return beta,B,z,P,A,loss
    grad=.005*np.einsum('kij,ij->k',kernels,P-np.outer(z,z))
    return loss,grad


def fit(rows,split,interact,by_phase=False):
    idx=rows.pos.to_numpy()
    X=design(idx,rows.series.to_numpy(),split,interact)
    assert np.linalg.matrix_rank(X)==X.shape[1], 'no support for complete trial design'
    K=components(rows.fish.to_numpy(),rows.day.to_numpy(),idx>=5)
    if by_phase:
        K[0]*=np.equal.outer(idx>=5,idx>=5)
    y=rows.raw.to_numpy()
    args=np.diag(rows.error.to_numpy()**2),K,X,y
    bounds=[(0,None)]*3+[(1.e-5,None)]*2
    attempts=[]
    for seed in ([.2,.3,.5,1.5,1.5],[1.,1.,1.,4.,4.]):
        res=optimize.minimize(reml,seed,args=args,jac=True,bounds=bounds,method='L-BFGS-B',
                              options={'ftol':1.e-11,'gtol':1.e-6,'maxiter':250,'maxls':50})
        pg=res.jac.copy()
        for j,(lo,_) in enumerate(bounds):
            if res.x[j]<=lo+1.e-8 and pg[j]>0:
                pg[j]=0
        attempts.append([str(res.message),float(np.abs(pg).max()),float(res.fun)])
        if res.success and attempts[-1][1]<.002:
            break
    else:
        raise ArithmeticError(attempts)
    beta,B,z,P,A,loss=reml(res.x,*args,details=True)
    var=res.x*.01
    nday=rows.day.nunique()
    df=nday-rows.series.nunique()
    assert df>1
    meta=dict(n=len(y),n_fish=rows.fish.nunique(),days=nday,df=df,restricted_loss=loss,
              attempts=json.dumps(attempts),beta=json.dumps(beta.tolist()),
              v_day=var[0],v_fish=var[1],v_phase=var[2],v_pre=var[3],v_test=var[4],
              contributors='|'.join(sorted(rows.fish.unique())))
    return dict(by_phase=by_phase,phase=idx>=5,var=var,beta=beta,B=B,z=z,P=P,A=A,day=rows.day.to_numpy(),meta=meta)


def predict(model,day,year,end,split=False,interact=False):
    """Universal kriging for a new fish. Include uncertainty in estimated fixed effects."""
    m=5+end
    X=design(np.arange(m),np.repeat(year,m),split,interact)
    var=model['var']
    K=components(np.zeros(m),np.zeros(m),np.arange(m)>=5)
    cross=var[0]*np.broadcast_to(model['day']==day,(m,len(model['day'])))
    if model['by_phase']:
        K[0]*=np.equal.outer(np.arange(m)>=5,np.arange(m)>=5)
        cross*=np.equal.outer(np.arange(m)>=5,model['phase'])
    V=np.einsum('k,kij->ij',var,K)
    mu=X@model['beta']+cross@model['z']
    R=X@model['B']@model['A'].T
    cov=V+X@model['B']@X.T-cross@model['P']@cross.T-R@cross.T-cross@R.T
    np.linalg.cholesky(cov)
    return mu,cov


def conditional(mu,cov,pi,p):
    """Condition a prediction on the observed Pre values only."""
    a=np.linalg.solve(cov[np.ix_(pi,pi)],cov[pi,5:]).T
    return mu[5:]+a@(p-mu[pi]),cov[5:,5:]-a@cov[pi,5:]


def average(x,var,equal=False):
    w=np.ones(len(x)) if equal else 1/var
    w=w/w.sum()
    delete=(w@x-w*x)/(1-w)
    jack=np.sqrt((len(x)-1)*np.mean((delete-delete.mean())**2))
    return w,w@x,max(np.sqrt((w*w)@var),jack)


def support(mu,V,p,pi):
    """Level and slope checks relative to the predicted Pre profile, plus residual scatter."""
    u=p-mu[pi]
    S=V[np.ix_(pi,pi)]
    G=np.column_stack([np.ones(len(p)),pi-pi.mean()])
    W=np.linalg.inv(S)
    B=np.linalg.inv(G.T@W@G)
    coeff=B@G.T@W@u
    level=(W@u).sum()/np.sqrt(W.sum())
    r=u-(W@u).sum()/W.sum()
    return level,coeff[1]/np.sqrt(B[1,1]),stats.chi2.sf(r@W@r,len(p)-1)


def decide(npre,ntest,compatible,pre_ok,repeats,prob,drop_z,upper=.05,lower=.2):
    if not compatible:
        return C[3],'schedule'
    if npre<3 or ntest<2:
        return C[3],('both sparse' if npre<3 and ntest<2 else 'sparse Pre' if npre<3 else 'sparse Test')
    if not pre_ok:
        return C[3],'Pre support'
    if repeats<2:
        return C[2],'no repetition'
    if prob<=upper and drop_z>=1.645:
        return C[0],'strong'
    if prob<=lower:
        return (C[1],'potential') if drop_z>=.84 else (C[3],'own change uncertain')
    return C[2],'within reference'


def score(y,se,mu,cov,var,df,compatible=True,equal=False,pre_alpha=.05,upper=.05,lower=.2):
    """All arrays preserve scheduled slots, gaps and measured reversals."""
    use=np.isfinite(y)&np.isfinite(se)
    pi=np.flatnonzero(use[:5])
    ti=np.flatnonzero(use[5:])
    n,m=len(pi),len(ti)
    V=cov+np.diag(np.where(use,se**2,0))
    p=y[pi]
    pred,U=conditional(mu,V,pi,p) if n else (mu[5:],V[5:,5:])
    details=dict(npre=n,ntest=m,pre_mask=''.join(map(str,use[:5].astype(int))),
                 test_mask=''.join(map(str,use[5:].astype(int))))
    pre_ok=False
    repeats=0
    prob=drop=np.nan
    if n>=3:
        level,slope,scatter=support(mu,V,p,pi)
        pre_ok=max(abs(level),abs(slope))<=stats.norm.isf(pre_alpha/2) and scatter>=pre_alpha
        wp,P,pe=average(p,var[-2]+se[pi]**2,equal)
        details.update(level=level,slope=slope,scatter_tail=scatter,pre_ok=pre_ok,pre=P,
                       pre_se=pe,pre_weights=json.dumps(wp.tolist()))
        if m>=2:
            yy=y[5+ti]
            wt,T,te=average(yy,var[-1]+se[5+ti]**2,equal)
            expected=wt@pred[ti]
            sd=np.sqrt(wt@U[np.ix_(ti,ti)]@wt)
            repeats=int(((yy<P)&(yy<pred[ti])).sum())
            z=(T-expected)/sd
            prob=stats.t.cdf(z,df)
            drop=(P-T)/np.hypot(te,pe)
            details.update(test=T,test_se=te,test_weights=json.dumps(wt.tolist()),predicted=expected,
                           pred_sd=sd,df=df,z=z,tail=prob,drop_z=drop,repeats=repeats,
                           lower05=expected+stats.t.ppf(.05,df)*sd)
    cat,reason=decide(n,m,compatible,pre_ok,repeats,prob,drop,upper,lower)
    details.update(category=cat,reason=reason)
    return details,pred,U

def reference_rows(rows,fish,day,series,split,day_out):
    keep=rows.condition.eq('Control') & rows.fish.ne(fish)
    if split:
        keep &= rows.series.eq(series)
    if day_out:
        keep &= rows.day.ne(day)
    return rows.loc[keep]


def observed_support(record,controls,se,V):
    """Check empirical support independently of model tail probabilities."""
    if record['reason'] in ('sparse Pre','sparse Test','both sparse','schedule'):
        return
    wp=np.array(json.loads(record['pre_weights']))
    wt=np.array(json.loads(record['test_weights']))
    pi=np.flatnonzero([i=='1' for i in record['pre_mask']])
    ti=5+np.flatnonzero([i=='1' for i in record['test_mask']])
    S=V[np.ix_(pi,pi)]+np.diag(se[pi]**2)
    span=np.sqrt(wp@S@wp)
    neighbors=[row for baseline,row in controls if abs(record['pre']-baseline)<=span
               and np.isfinite(row[ti]).any()]
    full=[row[ti]@wt for row in neighbors if np.isfinite(row[ti]).all()]
    record.update(neighbors=len(neighbors),span=span,same_positions=len(full),
                  peer_min=min(full) if full else np.nan,exception=False)
    if len(neighbors)<3 and record['pre_ok']:
        record.update(reason='sparse neighbors',category=C[3])
    elif (record['pre_ok'] and record['repeats']>=2 and record['drop_z']>=1.645
          and 5<=len(full)<=18 and record['test']<min(full)):
        record['below_all']=True
        if record['category'] not in C[:2]:
            record.update(reason='below all peers',category=C[1],exception=True)


def analyze(inv,obs):
    fits={}
    records=[]
    traces={}
    diag=[]
    coefficients=[]
    for label,settings in SCENARIOS.items():
        opts=settings.copy()
        end=opts.pop('end',3)
        single=opts.pop('single',False)
        day_out=opts.pop('day_out',False)
        split=opts.pop('split',False)
        by_phase=opts.pop('by_phase',False)
        interact=opts.pop('interact',False)
        positions=np.r_[PRE,TEST[:end]]
        rows=obs[obs.trial.isin(positions)].copy()
        rows['error']=rows.se.fillna(.35) if single else rows.se
        rows['pos']=rows.trial.map({a:j for j,a in enumerate(positions)})
        valid=rows[rows.error.notna()&rows.raw.notna()]
        by=rows.set_index(['fish','trial']).sort_index()
        peers={}
        for i in inv.index[inv.condition.eq('Control')]:
            frame=by.loc[i].loc[positions]
            peer=frame.raw.where(frame.error.notna()).to_numpy()
            good=np.flatnonzero(np.isfinite(peer[:5]))
            if len(good)>=3:
                peers[i]=(peer,good,frame.error.to_numpy()[good]**2)
        for i,r in inv.iterrows():
            pool=reference_rows(valid,i,r.day,r.series,split,day_out)
            key=(end,single,split,interact,by_phase,tuple(pool.index))
            if key not in fits:
                model=fit(pool,split,interact,by_phase)
                model['id']=len(fits)
                fits[key]=model
                diag.append(dict(fit=model['id'],first_use=label,**model['meta']))
                if set(pool.fish)==set(valid[valid.condition.eq('Control')].fish) and label in ('Pooled','Year by trial'):
                    for j in range(len(model['beta'])):
                        coefficients.append(dict(scenario=label,term=j,coef=model['beta'][j],
                                                 se=np.sqrt(model['B'][j,j])))
            model=fits[key]
            assert i not in model['meta']['contributors'].split('|')
            mu,cov=predict(model,r.day,r.series,end,split,interact)
            dat=by.loc[i].loc[positions]
            d,pred,U=score(dat.raw.to_numpy(),dat.error.to_numpy(),mu,cov,model['var'],
                           model['meta']['df'],compatible=r.schedule==STD,**opts)
            others=[]
            for j in model['meta']['contributors'].split('|'):
                if j in peers:
                    peer,good,err=peers[j]
                    _,baseline,_=average(peer[good],model['var'][-2]+err,opts.get('equal',False))
                    others.append((baseline,peer))
            observed_support(d,others,dat.error.to_numpy(),cov)
            records.append(dict(scenario=label,fish=i,group=r.condition,series=r.series,
                                day=r.day,fit=model['id'],**d))
            if label=='Pooled':
                traces[i]=(mu,cov,pred,U)
    return pd.DataFrame(records),traces,pd.DataFrame(diag),pd.DataFrame(coefficients)


def summarize(sc,inv,obs,diag):
    old=pd.read_csv(prev.dest/'decisions.csv')
    old=old[old.scenario.eq('A')]
    main=sc[sc.scenario=='Pooled'].set_index('fish').loc[inv.index]
    assert main.group.equals(inv.condition)
    comparisons,summary,shifts=[],[],[]
    def report(scenario,x):
        positive=x.category.isin(C[:2])
        for group,idx in x.groupby('group').groups.items():
            a=x.loc[idx]
            b=main.loc[idx]
            assert a.group.equals(b.group)
            ok=a.category.ne(C[3])
            prior=b.category.ne(C[3])
            yes=positive.loc[idx]
            now=b.category.isin(C[:2])
            assert len(a)==len(inv[inv.condition==group])
            summary.append(dict(scenario=scenario,group=group,total=len(a),assessed=ok.sum(),
                                **a.category.value_counts().reindex(C,fill_value=0).to_dict(),
                                any_candidate=yes.sum()))
            if scenario=='Pooled':
                continue
            comparisons.append(dict(other=scenario,group=group,both_assessed=(ok&prior).sum(),
                 both_candidate=(yes&now).sum(),other_only_on_common=(yes&~now&prior).sum(),
                 pooled_only_on_common=(now&~yes&ok).sum(),changed_tier=(yes&now&a.category.ne(b.category)).sum(),
                 unclassified_to_assessed=(~ok&prior).sum(),assessed_to_unclassified=(ok&~prior).sum(),
                 unclassified_to_candidate=(~ok&now).sum(),candidate_to_unclassified=(yes&~prior).sum(),
                 different_label=a.category.ne(b.category).sum(),different_candidate=(yes!=now).sum()))
            for (p,q),n in pd.DataFrame(dict(other=a.category,pooled=b.category)).value_counts().items():
                shifts.append(dict(other=scenario,group=group,before=p,pooled=q,n=n))
    for label,a in sc.groupby('scenario',sort=False):
        report(label,a.set_index('fish').loc[inv.index])
    for label,a in old.groupby('method'):
        report('Previous '+label,a.set_index('fish').loc[inv.index])
    main['bonferroni']=np.minimum(1,main['tail']*len(inv))
    checks=[]
    for (g,yr),a in main.groupby(['group','series']):
        supported=a[a.reason.isin(['strong','potential','below all peers','no repetition','own change uncertain','within reference'])]
        checks.append(dict(group=g,series=yr,total=len(a),eligible=len(supported),days=a.day.nunique(),
                    mean_z=supported.z.mean(),sd_z=supported.z.std(),nominal_below_05=supported['tail'].le(.05).sum(),
                    adjusted_below_05=supported.bonferroni.le(.05).sum(),
                    adjusted_strong=(supported.bonferroni.le(.05)&supported.category.eq(C[0])).sum(),
                    **a.category.value_counts().reindex(C,fill_value=0).to_dict()))
    control=obs[obs.condition.eq('Control')].copy()
    control['value']=control.raw.where(control.se.notna())
    control['daymean']=control.groupby(['day','trial']).value.transform('mean')
    ctrl=[]
    for (series,j),a in control.groupby(['series','trial']):
        days=a.drop_duplicates('day').daymean.dropna()
        ctrl.append(dict(series=series,trial=j,n_fish=a.value.count(),n_days=len(days),
                    mean_log=a.value.mean(),median_log=a.value.median(),day_mean_log=days.mean(),
                    day_se=days.sem(),n_scheduled=len(a),no_baseline=a.baseline_moving_nodes_100ms.eq(0).sum(),
                    stopped=(a.baseline_moving_nodes_100ms.gt(0)&a.response_moving_nodes_100ms.eq(0)).sum(),
                    single=(a.raw.notna()&a.se.isna()).sum()))
    # Verify a full fish holdout even when the focal fish contributes few or no rows.
    for a in sc.itertuples():
        args=SCENARIOS[a.scenario]
        pos=np.r_[PRE,TEST[:args.get('end',3)]]
        refs=control[control.trial.isin(pos)&(control.raw if args.get('single') else control.value).notna()]
        if args.get('day_out'):
            refs=refs[refs.day!=a.day]
        if args.get('split'):
            refs=refs[refs.series==a.series]
        refs=refs[refs.fish!=a.fish]
        meta=diag.iloc[a.fit]
        assert meta.fit==a.fit and set(meta.contributors.split('|'))==set(refs.fish) and len(refs)==meta.n
        assert np.isclose(meta.df,refs.day.nunique()-refs.series.nunique())
    why=main.groupby(['group','reason']).size().unstack(fill_value=0).reset_index()
    return main,old,dict(summary=pd.DataFrame(summary),comparison=pd.DataFrame(comparisons),
          transitions=pd.DataFrame(shifts),checks=pd.DataFrame(checks),reasons=why,
          control_coverage=pd.DataFrame(ctrl),decisions=sc,fits=diag)


def blind_cases(main,old,obs,traces):
    """Shuffle within changed and stable sets without looking at the assignment."""
    earlier=old.pivot(index='fish',columns='method',values='category').loc[main.index]
    switch=earlier.isin(C[:2]).ne(main.category.isin(C[:2]),axis=0).any(axis=1)
    enough=main.npre.ge(3)&main.ntest.ge(2)
    order=[]
    rng=secrets.SystemRandom()
    for ok in (switch&enough,~switch&enough,~enough):
        part=list(main.index[ok])
        rng.shuffle(part)
        order+=part
    key={f'P{j:02}':k for j,k in enumerate(order,1)}
    cards=[]
    for code,i in key.items():
        a=obs[obs.fish.eq(i)].sort_values('trial')
        mu,cov,pred,U=traces[i]
        z=a[['trial','raw','se','low','high']].copy()
        z['case']=code
        z['pre']=main.at[i,'pre']
        z['control']=np.r_[np.full(5,np.nan),mu[:5],pred,np.nan,np.nan]
        # Distribution of observations at the focal precision. Gaps use no added measurement SE.
        sd=prediction_sd(cov,U,a.se.to_numpy()[5:10])
        z['ctrl_low']=z.control-1.96*sd
        z['ctrl_high']=z.control+1.96*sd
        z['gap']=np.select([a.baseline_moving_nodes_100ms.eq(0),a.response_moving_nodes_100ms.eq(0),
                           a.raw.isna(),a.se.isna()],['baseline','stop','missing','single'],default='measured')
        cards.append(z)
    return key,pd.concat(cards,ignore_index=True),int((switch&enough).sum())


def plot(case,z,lim):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ink,muted,green,blue='#152934','#475D6C','#057549','#255E9C'
    fig=plt.figure(figsize=(184/25.4,94/25.4),dpi=210,facecolor='white')
    def text(x,y,s,fs=7.4,c=ink,bold=False):
        fig.text(x,y,s,fontsize=fs,color=c,weight='bold' if bold else 'normal',
                 va='center',family='Arial')
    text(.033,.94,'Fish '+case,11,bold=True)
    text(.205,.938,'Vigor during the cue',9,bold=True)
    text(.654,.936,'Change from immediate baseline',7.4,muted)
    ticks=np.array([-90,-80,-70,-60,-50,-40,-20,0,25,50,100,150,200,300,400,600,900])
    ticks=ticks[(np.log1p(ticks/100)>lim[0])&(np.log1p(ticks/100)<lim[1])]
    for k,(label,rows,left,width) in enumerate([('Pre',z.iloc[:10],.09,.526),('Test',z.iloc[10:],.664,.308)]):
        ax=fig.add_axes([left,.275,width,.495])
        n=len(rows)
        x=np.arange(1,n+1)
        ax.set_ylim(*lim)
        ax.set_xlim(.43,n+.57)
        ax.set_title(label,fontsize=8.5,loc='left',pad=6,color=ink,fontweight='bold')
        ax.set_facecolor('#F6F8F9')
        ax.axvspan(5.5 if k==0 else .43,10.57 if k==0 else 3.5,color='#E6EEF6',lw=0)
        ax.set_xticks(x,labels=rows.trial.astype(str).to_list() if not k else x)
        ax.set_yticks(np.log1p(ticks/100),labels=[f'{a:+}%' if a else '0%' for a in ticks])
        ax.tick_params(labelsize=7.2,colors=muted,length=2,pad=3,width=.55,labelleft=not k,
                       left=not k,top=False,right=False,direction='out')
        ax.grid(axis='y',color='white',linewidth=.65)
        for loc,spine in ax.spines.items():
            spine.set_visible(loc=='bottom' or (loc=='left' and not k))
            spine.set_color('#809195')
            spine.set_linewidth(.5)
        ax.fill_between(x,rows.ctrl_low.to_numpy(),rows.ctrl_high.to_numpy(),color='#ACCBE9',lw=0,alpha=.72)
        ax.axhline(0,color='#879CA9',lw=.7,zorder=1.5)
        ax.plot(x,rows.control,color=blue,lw=1.1,marker='.',ms=3,zorder=2)
        if np.isfinite(rows.pre.iloc[0]):
            ax.hlines(rows.pre.iloc[0],.43 if k else 5.5,n+.57,colors=ink,lw=.95,ls=(0,(3,2)),zorder=3)
        for j,r in zip(x,rows.itertuples()):
            if not np.isfinite(r.raw):
                ax.text(j,.055,'S' if r.gap=='stop' else '×',transform=ax.get_xaxis_transform(),
                        color=muted,ha='center',va='center',size=7.2)
                continue
            use=np.isfinite(r.se)
            if use:
                ax.vlines(j,r.low,r.high,color=green,lw=.85,zorder=4)
                ax.hlines([r.low,r.high],j-.075,j+.075,color=green,lw=.8,zorder=4)
            ax.plot(j,r.raw,'o',ms=4.6,mfc=green if use else 'white',mec='white' if use else green,
                    mew=.6 if use else .95,zorder=5)
    keys=[Line2D([],[],marker='o',ms=4,color=green,lw=0,label='Fish'),
          Line2D([],[],ls='--',color=ink,lw=.9,label='Late Pre average'),
          Line2D([],[],color=blue,lw=1,label='Expected control'),
          Patch(fc='#ACCBE9',label='Individual control range')]
    fig.legend(handles=keys,loc='center',bbox_to_anchor=(.515,.16),ncol=4,frameon=False,
               fontsize=7.3,labelcolor=ink,handlelength=1.6,columnspacing=1.6,handletextpad=.45)
    text(.032,.091,'Bars show 95% bout resampling ranges. Blue shows the model’s approximate 95% range per trial.',7.1,muted)
    text(.032,.043,'Open dot = no error estimate.    × = unavailable vigor.    S = complete stop.    Tests 4–5 give context only.',7.1,muted)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=210,metadata={'Title':'Masked Test vigor '+case})
    plt.close(fig)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        im.verify()
    return buf.getvalue()

def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1).encode('utf-8')


def now():
    return datetime.now(timezone.utc).isoformat()


def prediction_sd(cov,U,pre_errors):
    # Test U already contains focal measurement variance, unlike pre-conditioning cov.
    pre=cov.diagonal()[:5]+np.nan_to_num(pre_errors,nan=0.)**2
    return np.sqrt(np.r_[np.full(5,np.nan),pre,U.diagonal(),np.nan,np.nan])


def render(cases,review):
    chosen=review[review.case.isin(cases)]
    ext=chosen[['raw','low','high','ctrl_low','ctrl_high']].to_numpy()
    lim=(min(-.58,np.nanmin(ext)-.06),max(.43,np.nanmax(ext)+.06))
    imgs={'fish-'+case+'.png':plot(case,review[review.case==case],lim) for case in cases}
    html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Early Test vigor · blind review</title>
<style>body {font:16px/1.5 Arial,sans-serif;color:#142c39;margin:2em auto;padding:0 1em;max-width:980px}
img{display:block;width:100%;margin:1em 0;border:1px solid #dae1ec}a{color:#285d96;padding-right:.8em}</style>
<h1>Early Test vigor</h1>
<p>Read one fish at a time. Compare the observed cue response with late Pre and with the blue control reference.
The vertical scale shows percent change from the immediate baseline on a log ratio axis. The dashed line is the
precision-weighted late Pre average. Blue bands show pointwise prediction ranges for individual controls.
They include the focal measurement SE where available. The Test reference uses this fish’s observed late Pre.
A range at one position does not test the episode. Open dots have no usable precision estimate.
The first cases are shuffled disagreements, including changes in coverage. Assignments and decisions stay hidden.</p>"""
    html+='<nav>'+''.join(f'<a href="#{c}">{c}</a>' for c in cases)+'</nav>'
    html+=''.join(f'<article id="{c}"><img src="fish-{c}.png" alt="Pre and Test, {c}"></article>' for c in cases)
    imgs['index.html']=html.encode('utf-8')
    return imgs,lim


def corrected_reader():
    """Rebuild only the masked display from immutable v01 predictions, preserving blind order."""
    import matplotlib
    begin=now()
    assert __debug__ and Path.cwd()==prev.root and prev.root.resolve()==prev.root
    revision='test-vigor-pooled-20261229-v02'
    dest,viewer=DATA.with_name(revision),STUDY.with_name(revision)
    for target in (dest,viewer):
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    parent=DATA/'manifest.json'
    assert prev.sha(parent)=='fe9892150f9f08a00ab4cf1c89088a166b39d407cd67afd3d301d4a11cde39b9'
    old=prev.get(parent)
    assert old['status']=='complete' and old['method']==RULE
    assert all(prev.sha(f)==v for f,v in old['files'].items())
    assert all(prev.sha(f)==v for f,v in old['input_sha256'].items())
    paths=[parent,DATA/'predictive.csv',DATA/'review.csv',DATA/'private-key.json',DATA/'summary.csv',DATA/'decisions.csv']
    refs,measures=prev.style_review(paths)
    inputs={str(path):prev.sha(path) for path in paths}
    prog=Path(__file__).resolve()
    src={str(f.relative_to(prev.root)):prev.sha(f) for f in [prog,CHECK,Path(prev.__file__),prev.root/'uv.lock']}
    key=prev.get(DATA/'private-key.json')['order']
    cases=list(key)[:old['review_size']]
    pred=pd.read_csv(DATA/'predictive.csv').set_index('fish')
    review=pd.read_csv(DATA/'review.csv')
    check=review.copy()
    for c,i in key.items():
        mask=review.case.eq(c)
        r=pred.loc[i]
        V=np.array(json.loads(r['cov']))
        U=np.array(json.loads(r['conditional_cov']))
        err=review.loc[mask,'se'].to_numpy()[5:10]
        sd=prediction_sd(V,U,err)
        review.loc[mask,'ctrl_low']=review.loc[mask,'control']-1.96*sd
        review.loc[mask,'ctrl_high']=review.loc[mask,'control']+1.96*sd
    for side in ['ctrl_low','ctrl_high']:
        delta=review[side]-check[side]
        np.testing.assert_allclose(delta[~review.trial.between(10,14)].dropna(),0,atol=1.e-10)
    imgs,lim=render(cases,review)
    for raw in imgs.values():
        assert not any(i.encode() in raw for i in key.values())
    assets={'review.csv':review.to_csv(index=False).encode('utf-8'),'producer.py':prog.read_bytes()}
    assert all(prev.sha(f)==v for f,v in {**inputs,**src}.items())
    rec=dict(revision=revision,started_utc=begin,chat=os.environ.get('CODEX_THREAD_ID'),
        command=sys.orig_argv,head=prev.git('rev-parse','HEAD'),input_sha256=inputs,source_sha256=src,
        versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__),
        style_refs=refs,reference_measurements=measures,style=old['style'],axis_log=lim,
        review_size=len(cases),status='complete',parent=RUN,fit_count=0,
        change='Corrected the pointwise Pre prediction band to include measurement SE when available. No change to Test bands, observations, classification, or reference fits. Original numerical evidence remains v01.')
    encode(rec)
    for target,files in [(dest,assets),(viewer,imgs)]:
        target.mkdir()
        for name,raw in files.items():
            with (target/name).open('xb') as f:
                f.write(raw)
            assert (target/name).read_bytes()==raw
    rec['files']={str(p):prev.sha(p) for target in [dest,viewer] for p in target.iterdir()}
    rec['completed_utc']=now()
    with (dest/'manifest.json').open('xb') as f:
        f.write(encode(rec))
    assert prev.get(dest/'manifest.json')==json.loads(encode(rec))
    print('Saved reader only',len(cases),prev.sha(dest/'manifest.json'))


def main():
    started=now()
    assert __debug__ and Path.cwd()==prev.root and prev.root.resolve()==prev.root
    for target in [DATA,STUDY]:
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    import matplotlib
    script=Path(__file__).resolve()
    head=prev.git('rev-parse','HEAD')
    inv,obs,paths,inputs=verified_data()
    styles,measured=prev.style_review(paths)
    inputs.update({str(f.relative_to(prev.root)):prev.sha(f) for f in [script,CHECK,Path(prev.__file__)]})
    bindings={str(f):prev.sha(f) for f in set(paths)}
    print('Bound inputs and sources',len(bindings),inputs[str(script.relative_to(prev.root))],flush=True)
    with threadpool_limits(limits=1):
        sc,traces,fits,coeff=analyze(inv,obs)
        mainrows,old,tables=summarize(sc,inv,obs,fits)
    key,review,n=blind_cases(mainrows,old,obs,traces)
    tables.update(coefficients=coeff,review=review)
    # Predictive distributions permit independent arithmetic checks without refitting.
    tables['predictive']=pd.DataFrame([dict(fish=i,mu=json.dumps(mu.tolist()),cov=json.dumps(cov.tolist()),
                            conditional=json.dumps(pred.tolist()),conditional_cov=json.dumps(U.tolist()))
                            for i,(mu,cov,pred,U) in traces.items()])
    cases=list(key)[:max(5,n)]
    imgs,lim=render(cases,review)
    data={'private-key.json':encode(dict(order=key,changed=n)),'rule.txt':RULE.encode('utf-8'),
          'producer.py':script.read_bytes(),'checks.py':CHECK.read_bytes()}
    for name,v in tables.items():
        data[name+'.csv']=v.to_csv(index=False).encode('utf-8')
    for raw in imgs.values():
        assert not any(i.encode() in raw for i in inv.index)
    rec=dict(revision=RUN,started_utc=started,chat=os.environ.get('CODEX_THREAD_ID'),head=head,
             command=sys.orig_argv,source_sha256=inputs,input_sha256=bindings,method=RULE,
             versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,
                           scipy=scipy.__version__,matplotlib=matplotlib.__version__),
             style_refs=styles,reference_measurements=measured,axis_log=lim,
             style='Nature main with the previous blinded study layout. Green masks arm, blue is a pointwise control prediction, wider study text. No publication or changes to frozen artwork.',
             checks='Bound roster, source receipts, bout log medians, scheduled windows, old trial inputs, SE, full-fish exclusions and reference contributors. Numerical acceptance requires optimizer success and projected gradient <0.002.',
             review_size=len(cases),changed=n,variants=SCENARIOS,fit_count=len(fits))
    encode(rec)
    assert all(prev.sha(f)==h for f,h in {**bindings,**inputs}.items())
    assert head==prev.git('rev-parse','HEAD')
    for target,files in [(DATA,data),(STUDY,imgs)]:
        target.mkdir()
        for name,raw in files.items():
            with (target/name).open('xb') as f:
                f.write(raw)
            assert (target/name).read_bytes()==raw
    rec['files']={str(path):prev.sha(path) for target in [DATA,STUDY] for path in target.iterdir()}
    rec.update(completed_utc=now(),status='complete')
    with (DATA/'manifest.json').open('xb') as f:
        f.write(encode(rec))
    assert prev.get(DATA/'manifest.json')==json.loads(encode(rec))
    print('Saved',len(fits),'fits and',len(cases),'masked plots',prev.sha(DATA/'manifest.json'))
    print(tables['summary'].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1:]==['--corrected-reader']:
        corrected_reader()
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit('Expected no options or --corrected-reader')
