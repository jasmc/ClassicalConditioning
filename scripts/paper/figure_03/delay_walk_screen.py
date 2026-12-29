"""One exploratory curve-based screen, with fixed windows, no tuning or search."""
import io
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import flagged_control_curves as f
from scripts.paper.figure_03 import delay_vigor_pipelines as fixed

r,v=f.r,f.v
RUN='delay-vigor-walk-20261229-v01'
DATA,STUDY=v.db/RUN,v.study.parent/RUN
TEST=v.root/'tests/test_delay_walk_screen.py'
CASES={'Fish 7':'20221115_07','Control A':'20221117_04','Control B':'20221122_11'}
TIER=['Very convincing','Additional potential','No convincing evidence','Unclassified']
PERIODS={'Pre':(0,10,5,10),'Training':(10,60,55,60),'Test':(60,65,60,65),'Late':(65,90,80,90)}
RULE="""One exploratory Delay vigor screen, using the Main measurements and independent per-fish
Gaussian walks of delay-vigor-reconstructions-20261229-v01. No threshold tuning, joint rescue,
timing scan or other outcome. All decisions use reconstructed cue minus immediate baseline
median log vigor, displayed as 100*expm1 of the fitted log ratio. The roster remains provisional.
100 ms margins, tracking >=90%, movement both sides, no unrelated shock overlap, finite paired
whole-bout SE. No additional 10% floor. Training only, at least 30 s from prior US onset to CS.
Separate Pre, Training, Tests 1-5 and Tests 6-30. Initial SD 1.7, step SD .04 log unit per trial,
extra scatter half-normal scale .05 integrated separately per phase. No group trajectory pooling.
Mean fitted log ratio on observed positions only. Late Pre CS10-14, Training 46-50, Test 1-5,
Test 21-30. At least 60% observed per window. For early Test require >=2 supported positions
in the first three. Late Pre raw SD <=.20 and absolute slope <=.08 log units/trial, standard schedule.
Exclude focal fish from its reference. Use the fixed-period reader's control-only series median
alignment on fitted window means. Pool 2022 and 2024 where both have >=3 supported records for
each required period, otherwise same series. At least five matched, observable peers, fitted Pre
within .10 log units. Main allows same day. Repeat excluding the entire day as a diagnostic only.
Compare fitted level with that of an individual control via a working normal predictive t
distribution (sample SD times sqrt(1+1/n), n-1 df). Compare own fitted change via posterior
integration of the complete covariance within each phase, allowing distinct extra scatter.
Require at least two measured slots in Test 1-3 (or late Training 46-50 for training support)
where the curve is below the fitted Pre and matched curve median with >=3 contributors.
Very convincing = probability of a decrease >=.95 and control lower tail <=.05.
Additional potential = >=.80 and <=.20, excluding very convincing. Otherwise no convincing
evidence when assessable. Missing support stays unclassified. No imputed repetition.
Test is definitive for the first count. Both = Test candidates with either tier of independent
Training support. Report by original Test tier. Same Pre, not independent replication.
Late Test is descriptive only. Track a rise from early Test with posterior probability >=.95
among Test candidates. This does not establish extinction. Selection, shared reference, day
dependence and model uncertainty make these development screens, not validated discoveries.
"""
def verify():
    f.ch.verify()
    files={}
    for folder,h in [(f.DATA,'a26f0f387911bc2c00b2243ed7c6f99de71ac4897eadda6758afac5cdabcdb18'),
                     (fixed.DATA,'77e5fa3341642116c20bc1d1819d78eacf044eae6986ef23de1af95f0244af51')]:
        man=folder/'manifest.json'
        assert v.sha(man)==h
        files[str(man)]=h
        m=v.get(man)
        assert m['status']=='complete' and m['revision']==folder.name
        for key,digest in m['files'].items():
            path=folder/key
            if path.name in ('producer.py','rule.txt','windows.csv','changes.csv'):
                assert v.sha(path)==digest
                files[str(path)]=digest
    assert v.sha(fixed.DATA/'producer.py')==v.sha(fixed.__file__)
    assert v.sha(f.__file__)=='cfe7f8579dcbe26d47b6a677970c66baa9ee5a1e195de377b4930a1dd34f6a84'
    for k,h in zip(f.ch.SOURCES,f.ch.DIGESTS):
        files[str(k)]=h
    paths=[Path(__file__),Path(f.__file__),Path(fixed.__file__),Path(r.__file__),Path(r.walk.__file__),
           Path(f.ch.__file__),Path(f.art.__file__),TEST,v.root/'uv.lock']
    return files,{str(k):v.sha(k) for k in paths}


def rebuild():
    obs=pd.read_csv(r.DATA/'trials.csv',dtype={'day':str}).query("scenario=='Main'").sort_values(['fish','trial'])
    inv=obs[['fish','condition','series','day','schedule']].drop_duplicates().set_index('fish',verify_integrity=True)
    roster=pd.read_csv(v.o/'inventory.csv',dtype={'day':str}).query('primary').set_index('fish').sort_index()
    pd.testing.assert_frame_equal(inv,roster[inv.columns])
    n=len(inv)
    np.testing.assert_array_equal(obs.trial,np.tile(np.arange(5,95),n))
    raw,err=r.mask(obs)
    assert raw.notna().equals(obs.included)
    np.testing.assert_allclose(raw,obs.Observed,equal_nan=True)
    y=raw.to_numpy().reshape(n,90)
    se=err.to_numpy().reshape(n,90)
    curves=np.full_like(y,np.nan)
    models={}
    results=[]
    for i,name in enumerate(inv.index):
        for label,(left,right,lo,hi) in PERIODS.items():
            yy,ss=y[i,left:right],se[i,left:right]
            fit=r.walk.smooth(yy,ss,interval=False)[:,1]
            curves[i,left:right]=np.where(np.isfinite(yy),fit,np.nan)
            count=int(np.isfinite(y[i,lo:hi]).sum())
            row=dict(fish=name,period=label,count=count,scheduled=hi-lo)
            results.append(row)
            if count>=.6*(hi-lo):
                model=f.posterior(yy,ss,np.arange(lo-left,hi-left))
                models[i,label]=model
                q=f.summarize(model)
                np.testing.assert_allclose(q['estimate'],np.nanmean(curves[i,lo:hi]),atol=2e-9)
                row.update(q)
    np.testing.assert_allclose(curves.ravel(),obs.Walk,equal_nan=True,atol=2e-9)
    obs=obs[['fish','trial','condition','phase','included','Observed','error','Walk']].copy()
    obs['refit']=curves.ravel()
    return inv,obs,y,se,curves,models,pd.DataFrame(results)


def decision(prob,tail,repeats):
    if repeats<2:
        return TIER[2],'insufficient early direction'
    if prob>=.95 and tail<=.05:
        return TIER[0],'both strong'
    if prob>=.8 and tail<=.2:
        return TIER[1],'both at least potential'
    return TIER[2],'own change' if prob<.80 else 'control comparison'


def endpoint(inv,y,se,curves,models,phase,day_out=False):
    """Only late Pre and the selected phase enter screening or reference calculations."""
    assert phase in ('Training','Test')
    lo,hi=PERIODS[phase][2:]
    pos=slice(lo,lo+3 if phase=='Test' else hi)
    P=fixed.average(curves[:,5:10],3)
    level=fixed.average(curves[:,lo:hi],3)
    pre,pre_error,n,sd,slope,support=r.precheck(y[:,:10],se[:,:10])
    enough=np.isfinite(curves[:,pos]).sum(1)>=2
    valid=np.isfinite(level)&enough
    year=inv.series.to_numpy()
    days=inv.day.to_numpy()
    std=inv.schedule.eq(r.pooled.STD).to_numpy()
    ctrl=inv.condition.eq('Control').to_numpy()
    out=[]
    for i,name in enumerate(inv.index):
        pool=ctrl&std&(np.arange(len(inv))!=i)
        if day_out:
            pool &= days!=days[i]
        ps=fixed.align(i,pool&support,year,P)
        es=fixed.align(i,pool&support&valid,year,level)
        eligible=pool&support&valid&(np.abs(P+ps-P[i])<=.10)&np.isfinite(es)
        assert not eligible[i] and (not day_out or not (eligible&(days==days[i])).any())
        k=int(eligible.sum())
        row=dict(fish=name,group=inv.condition.iloc[i],series=year[i],day=days[i],phase=phase,
                 reference='Day out' if day_out else 'Main',pre_n=n[i],pre_sd=sd[i],pre_slope=slope[i],
                 pre=P[i],level=level[i],n=int(np.isfinite(y[i,lo:hi]).sum()),early_slots=int(np.isfinite(y[i,pos]).sum()),
                 peers=k,peer_days=len(set(days[eligible])),same_day=int((eligible&(days==days[i])).sum()),
                 members='|'.join(inv.index[eligible]),category=TIER[3])
        out.append(row)
        if (i,'Pre') in models and (i,phase) in models:
            change=f.summarize(models[i,'Pre'],models[i,phase])
            row.update(delta=change['estimate'],lower=change['low'],upper=change['high'],prob=change['prob_below_zero'])
        if not std[i]:
            row.update(reason='schedule')
        elif not support[i]:
            row.update(reason='sparse Pre' if n[i]<3 else 'Pre scatter or slope')
        elif not valid[i]:
            row.update(reason='sparse phase')
        elif k<5:
            row.update(reason='few matched controls')
        else:
            reference=curves[eligible,pos]+es[eligible,None]
            med=r.center(reference)
            med[np.isfinite(reference).sum(0)<3]=np.nan
            slots=np.isfinite(curves[i,pos])&np.isfinite(med)
            other=level[eligible]+es[eligible]
            spread=other.std(ddof=1)*np.sqrt(1+1/k)
            if slots.sum()<2 or not spread>1.e-10:
                row.update(reason='unsupported comparison')
                continue
            reps=int((slots&(curves[i,pos]<P[i])&(curves[i,pos]<med)).sum())
            tail=stats.t.cdf((level[i]-other.mean())/spread,k-1)
            label,why=decision(row['prob'],tail,reps)
            row.update(peer_mean=other.mean(),prediction_scale=spread,tail=tail,as_low=int((other<=level[i]).sum()),
                       repeats=reps,category=label,reason=why)
    return pd.DataFrame(out).set_index('fish')


def combine(inv,test,train,models):
    out=inv[['condition','day','series']].copy()
    out['test']=test.category
    out['training']=train.category
    a=out.test.isin(TIER[:2])
    b=out.training.isin(TIER[:2])
    out['both']=a&b
    out['training_only']=b&out.test.eq(TIER[2])
    out['training_test_unclassified']=b&out.test.eq(TIER[3])
    out['recovery']='Unavailable'
    for i,name in enumerate(inv.index):
        if (i,'Test') in models and (i,'Late') in models:
            change=f.summarize(models[i,'Test'],models[i,'Late'])
            out.loc[name,['late_change','low','high','rise_prob']]=[change['estimate'],change['low'],change['high'],1-change['prob_below_zero']]
            out.loc[name,'recovery']='Rise supported' if change['prob_below_zero']<=.05 else 'Rise uncertain'
    return out


def counts(result,label):
    rows=[]
    for arm,q in result.groupby('condition'):
        for category in TIER:
            z=q[q.test==category]
            rows.append(dict(reference=label,group=arm,category=category,total=len(q),test=len(z),
                  training_strong=z.training.eq(TIER[0]).sum(),training_potential=z.training.eq(TIER[1]).sum(),
                  training_below=z.training.eq(TIER[2]).sum(),training_unknown=z.training.eq(TIER[3]).sum(),
                  both=z.both.sum(),late_rise=z.recovery.eq('Rise supported').sum(),
                  late_available=z.recovery.ne('Unavailable').sum()))
    return rows

def picture(periods):
    import matplotlib.pyplot as plt
    art=f.art
    fig=plt.figure(figsize=(7.85,3.20),facecolor='white')
    art.tex(fig,.03,.925,'Reconstructed cue vigor',11,bold=True)
    art.tex(fig,.97,.925,'Change from immediate baseline',8,art.MUTED,align='right')
    labels=['Late Pre','Late Training','Early Test','Late Test']
    sample=periods.set_index(['fish','period'])
    for j,key in enumerate(PERIODS):
        a=fig.add_axes([.165+.207*j,.222,.185,.537],facecolor='#E7F4EE' if j==2 else art.BG)
        a.set_xlim(-.39,.33)
        a.set_ylim(-.45,2.52)
        a.set_xticks(np.log1p([-.25,0,.25]),labels=['−25%','0','+25%'])
        a.set_yticks([2,1,0],labels=list(CASES))
        a.tick_params(length=0,labelleft=j==0,labelsize=7.6,colors=art.NAVY,pad=4)
        a.axvline(0,color='#8799A3',lw=.72)
        a.set_title(labels[j],fontsize=8.1,pad=6,weight='bold',color=art.NAVY)
        for sp in a.spines.values():
            sp.set_visible(False)
        for i,name in enumerate(CASES.values()):
            d=sample.loc[(name,key)]
            assert d.low>-.39 and d.high<.33
            color=art.GREEN if i==0 else art.BLUE
            y=1.88-i
            a.plot([d.low,d.high],[y,y],color=color,lw=1.2)
            a.scatter(d.estimate,y,s=18,facecolor=color,edgecolor='white',linewidth=.55,zorder=3)
            a.text(d.estimate,y+.165,f'{100*np.expm1(d.estimate):+.1f}%',ha='center',va='bottom',fontsize=7.1,color=color)
    art.tex(fig,.03,.065,'Dots show fitted window means. Lines show 95% credible intervals for each mean. Test decisions use the change from Pre.',6.9,art.MUTED)
    return art.export(fig)


def main():
    start=r.START()
    assert __debug__ and Path.cwd()==v.root
    for target in [DATA,STUDY]:
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    sources,code=verify()
    styles,measures=v.style_review([])
    inv,obs,y,se,curves,models,periods=rebuild()
    endpoints=[]
    full=[]
    summary=[]
    for day_out,label in [(False,'Main'),(True,'Day out')]:
        test=endpoint(inv,y,se,curves,models,'Test',day_out)
        train=endpoint(inv,y,se,curves,models,'Training',day_out)
        for phase,before in [('Test',test),('Training',train)]:
            # Remove every outcome outside the requested endpoint and Pre.
            use=np.zeros(90,dtype=bool)
            use[:10]=True
            lo,hi=PERIODS[phase][:2]
            use[lo:hi]=True
            after=endpoint(inv,*[np.where(use,u,np.nan) for u in (y,se,curves)],
                           {k:m for k,m in models.items() if k[1] in ('Pre',phase)},phase,day_out)
            pd.testing.assert_frame_equal(before,after)
        out=combine(inv,test,train,models)
        out['reference']=label
        summary.extend(counts(out,label))
        endpoints.extend([test.reset_index(),train.reset_index()])
        full.append(out.reset_index())
    checks=pd.read_csv(f.DATA/'windows.csv')
    for tag in ('A','B'):
        for old,new in zip(['Late Pre','Late Training','Early Test','Late Test'],PERIODS):
            expected=checks[(checks.case==tag)&(checks.period==old)].iloc[0]
            actual=periods[(periods.fish==CASES['Control '+tag])&(periods.period==new)].iloc[0]
            np.testing.assert_allclose(actual[['estimate','low','high']].astype(float),
                expected[['estimate','low','high']].astype(float),atol=2e-8)
    image=picture(periods)
    records=pd.concat(endpoints,ignore_index=True)
    results=pd.concat(full,ignore_index=True)
    assert not results.duplicated(['fish','reference']).any() and len(results)==2*len(inv)
    assert len(records)==4*len(inv)
    payload={'producer.py':Path(__file__).read_bytes(),'tests.py':TEST.read_bytes(),'rule.txt':RULE.encode()}
    for stem,frame in [('trials',obs),('windows',periods),('evidence',records),('decisions',results),('summary',pd.DataFrame(summary))]:
        payload[stem+'.csv']=frame.to_csv(index=False).encode()
    assert all(v.sha(k)==h for k,h in {**sources,**code}.items())
    meta=dict(revision=RUN,started_utc=start,status='complete',head=v.git('rev-parse','HEAD'),
              command=sys.orig_argv,chat=os.environ.get('CODEX_THREAD_ID'),source_sha256=code,
              input_sha256=sources,versions=v.get(r.DATA/'manifest.json')['versions'],
              supported_fits=len(models),cases=CASES,method=RULE,
              checks='Rebuilt all walks from authenticated Main trial records. Checked masked estimates against saved walks and both prior control interval calculations. Rechecked endpoint decisions and references after withholding other phases.')
    for folder,files in [(DATA,payload),(STUDY,{'four-windows.png':image})]:
        folder.mkdir()
        for name,content in files.items():
            (folder/name).write_bytes(content)
        if folder==STUDY:
            meta.update(numerical_source={str(DATA/'manifest.json'):v.sha(DATA/'manifest.json')},
                        style_refs=styles,reference_measurements=measures,
                        legend='Three previously disclosed examples, provisional Delay analysis. Fitted means at measured positions in Pre CS10-14, Training 46-50, Test 1-5 and Test 21-30. Bars are 95% marginal credible intervals for window means. The contrast distribution and held-out control assessment are computed separately.')
        meta.update(completed_utc=r.START(),files={str(folder/k):v.sha(folder/k) for k in files})
        (folder/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        print(folder,v.sha(folder/'manifest.json'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
