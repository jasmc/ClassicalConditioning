"""Exploratory Delay vigor reconstruction, independent of all masked case keys."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import linalg, optimize
from threadpoolctl import threadpool_limits

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from classical_conditioning.pc_working_storage import canonical_pc_reference
from scripts.paper.figure_03 import p01_vigor_dynamics as walk
from scripts.paper.figure_03 import test_vigor_pooled as pooled

v = pooled.prev
RUN = 'delay-vigor-reconstructions-20261229-v01'
DATA, STUDY = v.db/RUN, v.study.parent/RUN
EXAMPLES = ['20221115_07', '20240610_07', '20221117_10']
PHASES = {'Pre': (0,10), 'Training': (10,60), 'Early': (60,65), 'Later': (65,90)}
METHODS = ['Observed', 'Blocks', 'Rolling', 'Walk', 'Spline', 'Adaptive']
CATS = v.CATS
START = lambda: datetime.now(timezone.utc).isoformat()
RULE = """Development comparison. No enrollment, selection or classifier changes.
CS5-94. Signed difference in medians of log positive moving vigor, cue minus immediate
baseline. 100 ms margins, tracking >=90%, movement both sides, no unrelated overlap.
Require finite paired bout resampling SE. Training only: prior US onset >=30 s before CS.
Sensitivity: 0/45 s, >=10% of valid time moving per side, include single-bout records
with provisional SE .35, and require 10% after allowing those records. No Test lag filter.
Four independent sections: Pre, Training, Tests 1-5, Tests 6-30. Measured slots only
for all summaries. Raw reference Pre = mean log contrast over CS10-14, >=3 observed,
SD <=.20 and absolute linear slope <=.08 per trial. No borrowing between fish.
Blocks and centered rolling medians need >=3 measured in five scheduled positions
(truncate at boundaries). Gaussian walk reuses the P01 step .04, marginal scatter.
Spline uses fixed basis, linear Pre, cubic with one central knot in long phases,
quadratic on five Tests, line for sparse fits. When observations occupy only one
side of the central knot, retain one cubic (4 df) because the extra column is
unidentifiable. The first 10% run stopped at the rank check. Adaptive is an individual Gaussian
additive mixed model with an unpenalized line and random nonlinear natural cubic
spline coefficients, variance estimated by REML, including zero. Both spline models
use SE^2 + .05^2 residual variance. The optional linked walk joins Training & Test 1-5
only for display. No extrapolation or imputed repetitions.
Controls: standard schedule, focal fish omitted throughout. Same-day allowed, also
leave-day-out and same-series. For each phase align series by difference of medians
of other control fish's observed phase means (>=2 records, >=3 fish per series).
Match late Pre means within .10 after alignment. Reference at each measured position:
median and middle half across other matched control histories with measured evidence.
Search anchored Test prefixes 1-2, 1-3 and 1-5, including reversals. Training windows
of 5/10/20/40, starting at Training 2 or later. Require >=60% measured, >=2 and two
in Tests 1-3 for Test alone, three in late Training and at least one of Tests 1-2
for joint. A separate joint scan averages last five Training and each of Test 1,
1-3, 1-5 with equal phase weights. It requires direct reductions in both phases.
For each search rank both low level and own decline multiplied by sqrt(observed n)
(joint uses equal phase weights without sqrt). Compare the same search maxima in
each individual peer, without sign restrictions on their maxima. Require both tails
for the same window. Ties count against the focal fish. Ranks are descriptive, with
one added to numerator and denominator. Neither rank is an exact p-value.
Biology gate: >=2 observed below both own Pre and control median, in Tests 1-3
for early evidence. Joint needs two late Training and one early Test such observation.
Require positive phase mean drops, including measured interruptions. Use conservative
raw own-change SE (max of empirical and propagated measurement SE per phase, shared
Pre once). Development tiers at maximum rank fractions <=.05 and <=.20 and raw own
change >=1.645 and .84 SE respectively. Sparse, incompatible, unstable Pre, <5 peers
or imprecise unusual drops stay unclassified. No tier is confirmatory significance.
No adjustment across methods, fish or endpoints. Day bootstrap conditional on fixed
decisions does not account for re-estimation, selection or shared reference error.
"""
def read_data():
    inv, old, paths, sources = pooled.verified_data()
    def bind(p, digest):
        assert p.resolve().is_relative_to(v.root.parent) and v.sha(p)==digest, p
        paths.append(p)
        return p
    for folder,h in [(walk.V,'fe9892150f9f08a00ab4cf1c89088a166b39d407cd67afd3d301d4a11cde39b9'),
                     (walk.R,'c635f18399f9d2b0f1e9b871667ca49d3fa72643b971ca39621aa8a31e7ca92b'),
                     (walk.DATA,'254536342404589a2af73d92fbf5676279fca504c55b9f6ffc1b0a324a112da2')]:
        man=v.get(bind(folder/'manifest.json',h))
        assert man['status']=='complete'
        for name in ['producer.py']+(['decisions.csv','fits.csv'] if folder==walk.V else []):
            bind(folder/name,man['files'][str(folder/name)])
        if folder!=walk.V:
            assert v.sha(walk.__file__ if folder==walk.DATA else pooled.__file__)==v.sha(folder/'producer.py')
    for f in [Path(walk.__file__), Path(pooled.__file__), Path(v.__file__),Path(walk.models.__file__),
              Path(__file__),v.root/'uv.lock',v.root/'tests/test_vigor_reconstruction.py']:
        sources[str(f.relative_to(v.root))]=v.sha(f)
    traj=v.get(bind(v.src/'trajectories/manifest.json','908387335579e548be8ee8e2acbc2a63706545323d07333065013bc198595aac'))
    assert v.sha(walk.models.__file__)==traj['files']['sources/models.py']
    screen=v.get(bind(walk.US/'manifest.json','c9393ea2c46bfe6f5a8234a6ec6242c285e7f0f5dfb6a73640ec0150d5355972'))
    spec=v.db/'cs-us-event-windows-20261207-v1/window-inputs.json'
    events=v.get(bind(spec,screen['inputs'][str(spec)]))['inputs']
    assert list(inv.loc[EXAMPLES].condition)==['Delay','Delay','Control']
    assert inv.index.is_unique and inv.current_rule_eligible.all()
    index=pd.MultiIndex.from_product([inv.index,range(5,95)],names=['fish','trial'])
    def aligned(p):
        return pd.read_parquet(p).set_index(['fish','trial'],verify_integrity=True).loc[index]
    t=aligned(v.o/'scheduled.parquet')
    se=aligned(v.q/'trial-precision.parquet')
    win=bind(v.q/'windows.parquet',v.get(v.q/'manifest.json')['files']['windows.parquet'])
    w=pd.read_parquet(win).set_index(['fish','trial','window'],verify_integrity=True)
    overlap=t.shock_overlap_100ms.astype(bool)
    np.testing.assert_allclose(se.observed.mask(overlap),t.raw,equal_nan=True)
    a=t[['raw','condition','series','day','cue_ms','shock_overlap_100ms','baseline_vigor_log_median_100ms',
         'response_vigor_log_median_100ms','movement_difference_100ms','paired_us_ordinal']].join(se[['se','low','high']])
    a.loc[overlap,['se','low','high']]=np.nan
    clean=~overlap
    wins=[event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,100) for r in t.itertuples()]
    for j,key in enumerate(['baseline','response']):
        exp=np.array([np.diff(grid_edges(epoch,u[j]))[0] if pd.notna(epoch)
            else np.ceil((u[j][1]-u[j][0])*.7) for epoch,u in zip(t.capture_epoch_ms,wins)])
        valid=t[key+'_valid_nodes_100ms']
        move=t[key+'_moving_nodes_100ms']
        clean=clean & (valid>=.9*exp)&(move>0)
        b=w.xs(key,level='window').loc[index]
        np.testing.assert_allclose(b.moving_fraction,move/valid,equal_nan=True)
        a[key+'_fraction']=move/valid
        a[key+'_bouts']=b.nb
        a[key+'_seconds']=b.eligible_s
    np.testing.assert_allclose((a.response_vigor_log_median_100ms-a.baseline_vigor_log_median_100ms).where(clean),
                               a.raw,equal_nan=True)
    lags=[]
    for f in inv.index:
        assert t.loc[f].condition.eq(inv.at[f,'condition']).all()
        file,h=next((k,h) for k,h in events[f].items() if k.replace('stimulus_events','stimulus-events').endswith('stimulus-events.parquet'))
        event=pd.read_parquet(bind(canonical_pc_reference(Path(file)),h))
        us=np.sort(event.loc[event.Type=='Reinforcer','Beg'].to_numpy())
        cs=np.sort(event.loc[event.Type=='Cycle','Beg'].to_numpy())[4:94]
        np.testing.assert_array_equal(cs,t.loc[f].cue_ms)
        ix=us.searchsorted(cs,'left')-1
        assert ix.min()>=0
        lags.extend((cs-us[ix])/1000)
        raw=a.loc[f].raw.to_numpy()
        with np.load(v.o/'samples'/(f+'.npz')) as s:
            vals=s['logs']
            check=[np.median(vals[c:d])-np.median(vals[u:b]) if np.isfinite(r) else np.nan
                   for r,(_,__,u,b,c,d) in zip(raw,s['off'],strict=True)]
            np.testing.assert_allclose(check,raw,atol=1.e-9,equal_nan=True)
    a['lag_s']=lags
    a['trial']=a.index.get_level_values('trial')
    a['phase']=np.tile(np.repeat(list(PHASES),[10,50,5,25]),len(inv))
    a['schedule']=a.index.get_level_values('fish').map(inv.schedule)
    return inv,a,paths,sources


def mask(a,lag=30,floor=False,single=False):
    se=a.se.copy()
    if single:
        one=a.baseline_bouts.eq(1)|a.response_bouts.eq(1)
        se=se.mask(one & se.isna() & a.raw.notna(),.35)
    ok=a.raw.notna()&se.notna()&(~a.phase.eq('Training')|a.lag_s.ge(lag))
    if floor:
        ok &= a.baseline_fraction.ge(.10)&a.response_fraction.ge(.10)
    return a.raw.where(ok),se.where(ok)


def spline(y,se,adaptive,pre=False):
    """Gaussian natural-spline mixed model or weighted fixed regression spline."""
    ok=np.isfinite(y)
    t=np.linspace(0,1,len(y))
    n=ok.sum()
    if n<2:
        return np.full_like(y,np.nan),np.nan,np.nan
    X=np.column_stack([np.ones(len(t)),t])
    sd=np.hypot(.05,se[ok])
    lam=0.
    if adaptive and n>=3:
        # Integrated Wiener covariance = integral of (s-u)+ (t-u)+ du.
        a=np.minimum.outer(t,t)
        K=a*a*(3*np.maximum.outer(t,t)-a)/6
        Q=linalg.null_space((X[ok]/sd[:,None]).T)
        d,U=np.linalg.eigh(Q.T@(K[np.ix_(ok,ok)]/np.outer(sd,sd))@Q)
        d=np.maximum(d,0)
        z=U.T@Q.T@(y[ok]/sd)
        def nll(loglam):
            w=np.exp(loglam)*d
            return np.sum(np.log1p(w)+z*z/(1+w))
        grid=np.linspace(-22,22,45)
        i=np.argmin([nll(u) for u in grid])
        r=optimize.minimize_scalar(nll,bounds=(grid[max(0,i-1)],grid[min(i+1,44)]),method='bounded')
        assert r.success and r.x<21.99
        if r.fun < z@z-1e-8:
            lam=np.exp(r.x)
        edf=2+np.sum(lam*d/(1+lam*d))
    else:
        K=np.zeros((len(t),len(t)))
        if not adaptive and not pre:
            if len(t)>5 and n>=7:
                X=np.column_stack([X,t**2,t**3])
                if t[ok].min()<.5<t[ok].max():
                    X=np.column_stack([X,np.maximum(t-.5,0)**3])
            elif n>=4:
                X=np.column_stack([X,t**2])
        edf=X.shape[1]
    V=np.diag(sd**2)+lam*K[np.ix_(ok,ok)]
    L=np.linalg.cholesky(V)
    beta,_,rank,_=np.linalg.lstsq(np.linalg.solve(L,X[ok]),np.linalg.solve(L,y[ok]),rcond=None)
    assert rank==X.shape[1]
    fit=X@beta+lam*K[:,ok]@np.linalg.solve(V,y[ok]-X[ok]@beta)
    fit[~ok]=np.nan
    return fit,edf,lam


def reconstruct(y,se,band=False):
    out=np.full((6,len(y)),np.nan)
    out[0]=y
    b=np.full((len(y),2),np.nan)
    diag=[]
    for phase,(i,j) in PHASES.items():
        yy,ss=y[i:j],se[i:j]
        ix=np.flatnonzero(np.isfinite(yy))
        for k in ix:
            for m,lo,hi in [(1,k//5*5,k//5*5+5),(2,max(0,k-2),k+3)]:
                w=yy[lo:hi]
                if np.isfinite(w).sum()>=3:
                    out[m,i+k]=np.nanmedian(w)
        rw=walk.smooth(yy,ss,interval=band)
        out[3,i+ix]=rw[ix,1]
        b[i+ix]=rw[ix][:,[0,2]]
        for m in (4,5):
            out[m,i:j],edf,lam=spline(yy,ss,m==5,phase=='Pre')
            diag.append(dict(phase=phase,method=METHODS[m],n=len(ix),edf=edf,variance=lam))
    assert np.isnan(out[:,~np.isfinite(y)]).all()
    return out,b,diag

def windows(kind):
    if kind=='Training':
        return [(i,i+k) for k in (5,10,20,40) for i in range(11,61-k)]
    if kind=='Test':
        return [(60,60+k) for k in (2,3,5)]
    return [(55,60+k) for k in (1,3,5)]


def moments(Y,SE):
    finite=np.isfinite(Y)
    n=finite.sum(-1)
    mean=np.nansum(Y,-1)/np.maximum(1,n)
    emp=np.nansum((Y-mean[...,None])**2,-1)/np.maximum(n-1,1)
    obs=np.nansum(np.where(finite,SE**2,0),-1)/np.maximum(n,1)
    return np.where(n,mean,np.nan),np.sqrt(np.maximum(emp,obs)/np.maximum(1,n)),n


def candidates(kind,curves,se):
    # Dimensions: fish, reconstruction, search window, scheduled trial.
    pairs=np.array(windows(kind))
    pos=np.arange(90)
    sl=(pos>=pairs[:,0,None])&(pos<pairs[:,1,None])
    fits=np.where(sl,curves[:,:,None,:],np.nan)
    ok=np.isfinite(fits)
    yy=np.where(ok,curves[:,0,None,None,:],np.nan)
    ss=se[:,None,None,:]
    if kind=='Joint':
        A,B,na=moments(fits[...,:60],ss[...,:60])
        C,D,nb=moments(fits[...,60:],ss[...,60:])
        r1,e1,_=moments(yy[...,:60],ss[...,:60])
        r2,e2,_=moments(yy[...,60:],ss[...,60:])
        eligible=(na>=3)&(nb>=np.ceil(.6*(pairs[:,1]-60)))&ok[...,60:62].any(-1)
        return pairs,ok,eligible,(A+C)/2,np.ones_like(A),(r1+r2)/2,np.hypot(e1,e2)/2,r1,r2
    mean,err,n=moments(fits,ss)
    raw,rawse,_=moments(yy,ss)
    eligible=n>=np.ceil(.6*sl.sum(1))
    if kind=='Test':
        eligible &= ok[...,60:63].sum(-1)>=2
    return pairs,ok,eligible,mean,np.sqrt(n),raw,rawse,raw,raw


def center(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(x,axis=0)


def precheck(y,se):
    p=y[:,5:10]
    P,E,n=moments(p,se[:,5:10])
    sd=np.full(len(p),np.nan)
    slope=sd.copy()
    for i in np.flatnonzero(n>=3):
        slots=np.flatnonzero(np.isfinite(p[i]))
        sd[i]=np.nanstd(p[i],ddof=1)
        slope[i]=np.polyfit(slots,p[i,slots],1)[0]
    return P,E,n,sd,slope,(n>=3)&(sd<=.2)&(abs(slope)<=.08)


def episode_rank(kind,curves,se,inv,scenario,mode,records,display,peerlog):
    pairs,ok,eligible,mean,scale,raw,rawse,r1,r2=candidates(kind,curves,se)
    y=curves[:,0]
    P,E,n,sd,slope,good=precheck(y,se)
    year=inv.series.to_numpy()
    days=inv.day.to_numpy()
    ctrl=inv.condition.eq('Control').to_numpy()
    summaries=[]
    for i,j in [(5,10),(10,60),(60,65),(65,90)]:
        avg,_,num=moments(y[:,i:j],se[:,i:j])
        summaries.append(np.where(num>=2,avg,np.nan))
    for f,name in enumerate(inv.index):
        pool=ctrl.copy()
        pool[f]=False
        if mode=='Day out':
            pool &= days!=days[f]
        elif mode=='Same series':
            pool &= year==year[f]
        # Shift the other series onto this fish's scale. No focal data in offsets.
        shifts=[]
        for vals in summaries:
            a=vals[pool&(year==year[f])]
            b=vals[pool&(year!=year[f])]
            delta=center(a)-center(b) if min(np.isfinite(a).sum(),np.isfinite(b).sum())>=3 else np.nan
            shifts.append(np.where(year==year[f],0.,delta))
        shifts=np.array(shifts).T
        peers=pool&good&(abs(P+shifts[:,0]-P[f])<=.10)
        assert not peers[f]
        if mode=='Day out':
            assert not (days[peers]==days[f]).any()
        if scenario=='Main' and mode=='Pooled' and kind=='Test':
            for j in np.flatnonzero(pool):
                peerlog.append(dict(fish=name,control=inv.index[j],matched=peers[j],
                    year=year[j],day=days[j],pre=P[j],pre_shift=shifts[j,0],
                    train_shift=shifts[j,1],early_shift=shifts[j,2],later_shift=shifts[j,3]))
            if name in display:
                # For a fish with unsupported Pre show only unconditioned context.
                group=peers if good[f] else pool
                shifted=curves[group]+np.repeat(shifts[group],[10,50,5,25],axis=1)[:,None,:]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    ref=np.nanpercentile(shifted,[25,50,75],axis=0)
                count=np.isfinite(shifted).sum(0)
                ref[:,count<3]=np.nan
                display[name].update(ref=ref,count=count,matched=bool(good[f]),pool=int(group.sum()))
        shift=shifts[:,1] if kind=='Training' else shifts[:,2]
        if kind=='Joint':
            shift=(shifts[:,1]+shifts[:,2])/2
        amount=mean+shift[:,None,None]
        level=-amount*scale
        decline=(P[:,None,None]+shifts[:,0,None,None]-amount)*scale
        for m,method in enumerate(METHODS):
            use=eligible[:,m]&np.isfinite(level[:,m])
            active=peers&use.any(1)
            idx=np.flatnonzero(active)
            N=len(idx)
            record=dict(scenario=scenario,reference=mode,endpoint=kind,fish=name,
                        group=inv.condition.iloc[f],day=days[f],series=year[f],method=method,
                        npre=n[f],pre=P[f],pre_sd=sd[f],slope=slope[f],pre_se=E[f],
                        comparable_pre=bool(good[f]),similar=int(peers.sum()),peers=N,
                        peer_days=len(set(days[idx])),same_day=int((days[idx]==days[f]).sum()),
                        opportunities=int(use[f].sum()),median_peer_opportunities=np.median(use[idx].sum(1)) if N else np.nan,
                        controls='|'.join(inv.index[idx]),category=CATS[3])
            records.append(record)
            if inv.schedule.iloc[f]!=pooled.STD:
                record.update(reason='incompatible schedule')
                continue
            if not good[f]:
                record.update(reason='sparse Pre' if n[f]<3 else 'Pre scatter or slope')
                continue
            if not use[f].any() or N<5:
                record.update(reason='sparse observations' if not use[f].any() else 'few comparable controls')
                continue
            maxima=lambda scores: np.where(use[idx],scores[idx,m],-np.inf).max(1)
            lmax,dmax=maxima(level),maxima(decline)
            lr=(1+(lmax[:,None]>=level[f,m]-1e-12).sum(0))/(N+1)
            dr=(1+(dmax[:,None]>=decline[f,m]-1e-12).sum(0))/(N+1)
            other=y[peers]+np.repeat(shifts[peers],[10,50,5,25],axis=1)
            ref=center(other)
            ref[np.isfinite(other).sum(0)<3]=np.nan
            lower=ok[f,m]&(y[f]<P[f])&(y[f]<ref)
            if kind=='Joint':
                reps=(lower[:,:60].sum(1)>=2)&lower[:,60:62].any(1)
            elif kind=='Test':
                reps=lower[:,60:63].sum(1)>=2
            else:
                reps=lower.sum(1)>=2
            enough=ok[f,m]&np.isfinite(ref)
            supported=(enough.sum(1)>=np.ceil(.6*ok[f,m].sum(1)))&use[f]
            if not supported.any():
                record.update(reason='no supported reference')
                continue
            bio=supported&reps&(r1[f,m]<P[f])&(r2[f,m]<P[f])
            z=(P[f]-raw[f,m])/np.maximum(1.e-9,np.hypot(E[f],rawse[f,m]))
            rank=np.maximum(lr,dr)
            # Both scores are compared with the maximum over the entire search.
            # Resolve equal ranks by the strength of the weaker signal.
            score=np.minimum(level[f,m],decline[f,m])
            sel=np.flatnonzero(bio if bio.any() else supported)
            k=sel[np.lexsort((-score[sel],rank[sel]))[0]]
            cat,why=CATS[2],'no repeated early change' if kind!='Training' else 'no repeated change'
            if bio[k]:
                if rank[k]<=.05 and z[k]>=1.645:
                    cat,why=CATS[0],'upper descriptive screen'
                elif rank[k]<=.20:
                    cat,why=(CATS[1],'lower descriptive screen') if z[k]>=.84 else (CATS[3],'own change imprecise')
                else:
                    why='within control range or rank resolution'
            matched=(ok[idx,m].sum(2)>=ok[f,m,k].sum())&use[idx]
            record.update(category=cat,reason=why,first_cs=pairs[k,0]+5,last_cs=pairs[k,1]+4,
                observed=int(ok[f,m,k].sum()),repeated=int(lower[k].sum()),biology=bool(bio[k]),
                fitted=mean[f,m,k],measured=raw[f,m,k],drop_se_units=z[k],
                low_rank=lr[k],drop_rank=dr[k],both_rank=rank[k],
                at_least_as_many=int(matched.any(1).sum()),
                same_window_support=int((use[idx,k]&(ok[idx,m,k].sum(1)>=ok[f,m,k].sum())).sum()),
                comparable_opportunities=int((use[idx].sum(1)>=use[f].sum()).sum()))


def summarize(dec):
    rows=[]
    for key,frame in dec.groupby(['scenario','reference','group','endpoint','method']):
        sc,ref,arm,endpoint,method=key
        direct=dec[(dec.scenario==sc)&(dec.reference==ref)&(dec.group==arm)&
                   (dec.endpoint==endpoint)&dec.method.eq('Observed')].set_index('fish').category
        z=frame.set_index('fish')
        a=z.category
        b=direct.reindex(z.index)
        common=(a!=CATS[-1])&(b!=CATS[-1])
        valid=a.ne(CATS[-1])
        flag=a.isin(CATS[:2])
        byday=pd.DataFrame(dict(valid=valid,flag=flag)).groupby(z.day).sum().to_numpy()
        sample=np.random.default_rng(20261229).integers(0,len(byday),(4000,len(byday)))
        den,num=byday[sample].sum(1).T
        boot=num[den>0]/den[den>0]
        ci=np.quantile(boot,[.025,.975]) if len(boot) else [np.nan,np.nan]
        rows.append(dict(scenario=sc,reference=ref,group=arm,endpoint=endpoint,method=method,
            total=len(a),assessed=valid.sum(),flag=flag.sum(),**a.value_counts().reindex(CATS,fill_value=0).to_dict(),
            common=common.sum(),changed=((a!=b)&common).sum(),changed_flag=((flag!=b.isin(CATS[:2]))&common).sum(),
            gained=(valid&~common).sum(),lost=(~valid&b.ne(CATS[-1])).sum(),days_flagged=z[flag].day.nunique(),
            lower_fixed=ci[0],upper_fixed=ci[1]))
    return pd.DataFrame(rows)


def corroboration(dec):
    by=dec.pivot(index=['scenario','reference','fish','group','day','method'],columns='endpoint',values='category').reset_index()
    for col in ['Training','Test','Joint']:
        by[col+'_flag']=by[col].isin(CATS[:2])
    by['both']=by.Training_flag&by.Test_flag
    by['training_only']=by.Training_flag&by.Test.eq(CATS[2])
    by['training_test_unresolved']=by.Training_flag&by.Test.eq(CATS[3])
    by['joint_only']=by.Joint_flag&~by.Test_flag&~by.Training_flag
    return by

def main():
    start=START()
    assert __debug__ and Path.cwd()==v.root and not DATA.exists() and DATA.parent.resolve(strict=True)==DATA.parent
    inv,a,paths,sources=read_data()
    styles,measures=v.style_review(paths)
    inputs={str(p):v.sha(p) for p in set(paths)}
    print('Authenticated inputs and style',len(inputs),flush=True)
    records,diagnostics,peerlog,draw,coverage=[],[],[],[],[]
    tables=[]
    scenarios={'Main':{},'10 percent':dict(floor=True),'Overlap only':dict(lag=0),
               '45 s':dict(lag=45),'Single':dict(single=True),'Single and 10 percent':dict(single=True,floor=True)}
    for sc,params in scenarios.items():
        y,se=mask(a,**params)
        table=a.copy()
        table['included']=y.notna()
        table['error']=se
        table['scenario']=sc
        Y=y.to_numpy().reshape(len(inv),90)
        S=se.to_numpy().reshape(len(inv),90)
        C=np.empty((len(inv),6,90))
        if sc=='Main':
            ok=precheck(Y,S)[-1]&inv.condition.eq('Control').to_numpy()
            ok &= (np.isfinite(Y[:,60:65]).sum(1)==5)
            choices=np.flatnonzero(ok)
            order=sorted(choices,key=lambda j:(-np.isfinite(Y[j,:65]).sum(),np.nanmedian(S[j,:65]),inv.index[j]))
            example=inv.index[order[0]]
            display={i:{} for i in [*EXAMPLES,example]}
        for i,name in enumerate(inv.index):
            band=name in display and sc=='Main'
            C[i],b,diag=reconstruct(Y[i],S[i],band)
            diagnostics.extend(dict(fish=name,scenario=sc,**d) for d in diag)
            if band:
                linked=walk.smooth(Y[i,10:65],S[i,10:65],interval=False)[:,1]
                display[name].update(b=b,linked=np.r_[np.full(10,np.nan),linked,np.full(25,np.nan)])
        table[METHODS]=C.transpose(0,2,1).reshape(-1,6)
        tables.append(table.reset_index(level='fish').reset_index(drop=True))
        for mode in (['Pooled','Day out','Same series'] if sc=='Main' else ['Pooled']):
            for kind in ['Test','Training','Joint']:
                episode_rank(kind,C,S,inv,sc,mode,records,display,peerlog)
        if sc=='Main':
            for name,d in display.items():
                j=inv.index.get_loc(name)
                for k,method in enumerate(METHODS):
                    frame=table.loc[name].copy()
                    frame['fish']=name
                    frame['method']=method
                    frame['estimate']=C[j,k]
                    frame['trend_low'],frame['trend_high']=d['b'].T
                    frame['linked']=d['linked']
                    frame[['q25','reference','q75']]=d['ref'][:,k].T
                    frame['reference_n']=d['count'][k]
                    frame['pre_matched']=d['matched']
                    frame['pool']=d['pool']
                    draw.append(frame.reset_index(drop=True))
            # Restrict scoring to slots covered by every method, with unchanged fits.
            shared=np.where(np.isfinite(C).all(1)[:,None,:],C,np.nan)
            for kind in ['Test','Training','Joint']:
                episode_rank(kind,shared,S,inv,'Shared slots','Pooled',records,{},peerlog)
        for (arm,phase),g in table.groupby(['condition','phase']):
            coverage.append(dict(scenario=sc,group=arm,phase=phase,scheduled=len(g),
                overlap=g.shock_overlap_100ms.sum(),measured=g.raw.notna().sum(),
                no_se=(g.raw.notna()&g.se.isna()).sum(),used=g.included.sum(),
                zero_cue=g.response_fraction.eq(0).sum(),zero_baseline=g.baseline_fraction.eq(0).sum(),
                single=(g.raw.notna()&(g.baseline_bouts.eq(1)|g.response_bouts.eq(1))).sum()))
        print(sc,'complete',flush=True)
    dec=pd.DataFrame(records)
    assert not dec.duplicated(['scenario','reference','endpoint','method','fish']).any()
    assert len(dec)==9*len(inv)*6*3
    for sc in ['45 s','Overlap only']:
        cols=['fish','method','category','reason','both_rank','peers','controls']
        early=dec[dec.reference.eq('Pooled')&dec.endpoint.eq('Test')]
        pd.testing.assert_frame_equal(*(early[early.scenario.eq(k)][cols].reset_index(drop=True) for k in ('Main',sc)))
    summary=summarize(dec)
    plots=pd.concat(draw,ignore_index=True)
    obs=pd.concat(tables,ignore_index=True)
    assert not plots.duplicated(['fish','trial','method']).any()
    assert all(v.sha(f)==h for f,h in sources.items())
    assert all(v.sha(f)==h for f,h in inputs.items())
    DATA.mkdir()
    files={}
    for stem,frame in [('trials',obs),('decisions',dec),('summary',summary),('diagnostics',pd.DataFrame(diagnostics)),
                       ('examples',plots),('coverage',pd.DataFrame(coverage)),('controls',pd.DataFrame(peerlog)),
                       ('corroboration',corroboration(dec))]:
        path=DATA/(stem+'.csv')
        frame.to_csv(path,index=False)
        files[str(path)]=v.sha(path)
    for name,payload in [('producer.py',Path(__file__).read_bytes()),('rule.txt',RULE.encode())]:
        path=DATA/name
        path.write_bytes(payload)
        files[str(path)]=v.sha(path)
    meta=dict(revision=RUN,command=sys.orig_argv,head=v.git('rev-parse','HEAD'),chat=os.environ.get('CODEX_THREAD_ID'),
              started_utc=start,status='complete',completed_utc=START(),input_sha256=inputs,source_sha256=sources,
              versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__),
              fixed_examples=EXAMPLES,control_example=example,files=files,style_refs=styles,reference_measurements=measures,
              control_choice='Among standard controls with supported late Pre and complete early Test, maximize measured CS5-69 then minimize median SE then acquisition ID.',
              scope='Exploratory Figure 3 only, provisional Delay roster. Conditional on measurable vigor. No label adoption.')
    (DATA/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(RUN,example,v.sha(DATA/'manifest.json'),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
