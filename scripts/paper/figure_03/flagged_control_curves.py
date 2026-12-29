"""Audit of the original two held-out controls and curve-based period comparisons."""
from pathlib import Path
import io
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special
from threadpoolctl import threadpool_limits

from scripts.paper.figure_03 import vigor_reconstruction as r
from scripts.paper.figure_03 import vigor_reconstruction_checks as ch
from scripts.paper.figure_03 import show_vigor_reconstruction as art

v=r.v
RUN='delay-vigor-flagged-controls-20261229-v01'
DATA,STUDY=v.db/RUN,v.study.parent/RUN
# Summary intervals are CS numbers, inclusive. Use the existing independent fits.
PERIODS={'Late Pre':(10,14),'Late Training':(60,64),'Early Test':(65,69),
         'Late Test':(85,94),'Final five':(90,94)}
COMPARISONS=[('Late Pre','Late Training'),('Late Pre','Early Test'),
             ('Early Test','Late Test'),('Early Test','Final five')]
SHIFTS=['pre_shift','train_shift','early_shift','later_shift','later_shift']
RULE="""Selected the two unpaired controls with an Observed flag in the v01 Main Pooled early Test screen.
A is the method disagreement. B is the consensus candidate. They were selected on the same measurements.
Use the verified Main masks, year-adjusted control pool excluding each entire focal fish,
Pre match and four separate fits from v01. The original screen used a raw Pre and raw repetition
and precision gates with ranks from each method. Audit those separately before assessing curve evidence.
Use means of the individual log walk at measured positions in each period. Require at least 60%
of scheduled responses. Intervals are central 95% model-conditional credible intervals from the
whole Gaussian walk covariance, marginalized over independent extra scatter per phase. Compute
contrasts of period means using posterior convolution. Report 100*expm1(log effect), so the change
is relative to the preceding comparison ratio, not a difference in percentage points.
The displayed fits use CS 5-14, Training 1-50, Test 1-5 and Test 6-30 as independent sections.
The last ten Test trials follow the earlier Delay extinction comparison. Also check the last five.
Compare fixed-window changes with other individual controls on the same measured slots within
each pair using their original fitted curves. Require >=60% shared per period. Year offsets and
Pre match held at v01 values. Ranks are descriptive. No observed repetition is inferred from a fit.
Dropping a Test observation is a sensitivity, not a new exclusion. No inference corrected for selection,
multiple comparisons, calibration or uncertainty in shared control matching. No classifier adoption."""
def posterior(y,se,take,order=96):
    """Mixture for a linear functional of the walk on supported slots."""
    use=np.flatnonzero(np.isfinite(y)&np.isfinite(se))
    x=use+1
    K=1.7**2+.04**2*np.minimum.outer(x,x)
    nodes,quad=special.roots_legendre(order)
    tau=(nodes+1)*.25
    cov=K[None]+np.eye(len(use))*(se[use]**2+tau[:,None,None]**2)
    a=np.linalg.solve(cov,np.broadcast_to(y[use,None],(order,len(use),1)))[:,:,0]
    logp=np.log(quad)-.5*((tau/.05)**2+np.linalg.slogdet(cov)[1]+a@y[use])
    prob=special.softmax(logp)
    coeff=np.isin(use,take).astype(float)
    assert coeff.sum()>=.6*len(take)
    coeff/=coeff.sum()
    g=K@coeff
    means=a@g
    term=np.linalg.solve(cov,np.broadcast_to(g[:,None],(order,len(use),1)))[:,:,0]
    variance=coeff@g-term@g
    assert (variance>0).all()
    return prob,means,variance


def summarize(one,two=None):
    p,x,var=one
    if two is not None:
        w,y,V=two
        p=np.outer(p,w).ravel()
        x=(y[None,:]-x[:,None]).ravel()
        var=np.add.outer(var,V).ravel()
    sd=np.sqrt(var)
    cdf=lambda a: p@special.ndtr((a-x)/sd)
    quant=lambda q: optimize.brentq(lambda a:cdf(a)-q,(x-10*sd).min(),(x+10*sd).max())
    return dict(estimate=p@x,low=quant(.025),high=quant(.975),prob_below_zero=cdf(0.))


def periods(frame,tag,period_rows,contrast_rows,omit):
    models={}
    for k,(label,(lo,hi)) in enumerate(PERIODS.items()):
        left,right=list(r.PHASES.values())[min(k,3)]
        sl=frame.loc[left+5:right+4]
        y=sl.Observed.to_numpy()
        se=sl.error.to_numpy()
        slots=np.arange(lo,hi+1)-(left+5)
        period=frame.loc[lo:hi]
        models[label]=posterior(y,se,slots)
        summary=summarize(models[label])
        np.testing.assert_allclose(summary['estimate'],period.Walk.mean(),atol=2e-10)
        refined=summarize(posterior(y,se,slots,144))
        np.testing.assert_allclose(list(summary.values()),list(refined.values()),atol=2e-8)
        row=dict(case=tag,period=label,count=int(period.included.sum()),scheduled=len(period),
                 observed=period.Observed.mean(),rolling=period.Rolling.mean(),
                 baseline_log=period.baseline_vigor_log_median_100ms.where(period.included).mean(),
                 cue_log=period.response_vigor_log_median_100ms.where(period.included).mean(),**summary)
        period_rows.append(row)
    for start,end in COMPARISONS:
        contrast_rows.append(dict(case=tag,start=start,end=end,**summarize(models[start],models[end])))
    for n in range(5):
        e=frame.loc[65:69].copy()
        e.loc[65+n,['Observed','error']]=np.nan
        model=posterior(e.Observed.to_numpy(),e.error.to_numpy(),np.arange(5))
        omit.append(dict(case=tag,omitted_test=n+1,early=summarize(model)['estimate'],
                         **summarize(models['Late Pre'],model)))


def paired(tag,frame,peers,allfish):
    rows=[]
    for j in peers.itertuples():
        vals={}
        for (label,(lo,hi)),col in zip(PERIODS.items(),SHIFTS):
            a=frame.loc[lo:hi].Walk.to_numpy()
            b=allfish[j.control].loc[lo:hi].Walk.to_numpy()+getattr(j,col)
            both=np.isfinite(a)&np.isfinite(b)
            if both.mean()>=.6:
                vals[label]=(a[both].mean(),b[both].mean(),both.sum())
        for start,end in COMPARISONS:
            if start in vals and end in vals:
                x,y,n=vals[start]
                u,w,k=vals[end]
                sign=1 if start=='Late Pre' else -1
                rows.append(dict(case=tag,peer=j.control,day=j.day,start=start,end=end,
                     common_start=n,common_end=k,focal_change=u-x,peer_change=w-y,
                     as_extreme=int(sign*(w-y)<=sign*(u-x)),as_low_end=int(w<=u)))
    return rows


def original_rank(tag,name,group,allfish,decisions):
    """Independent early search replay. Repeat also on the intersection of contributing peers."""
    out=[]
    raw=allfish[name]
    P=raw.loc[10:14].Observed.mean()
    peers={}
    scores={}
    for method in r.METHODS:
        ref={}
        for j in group.itertuples():
            z=allfish[j.control]
            p=z.loc[10:14].Observed.mean()+j.pre_shift
            x=z.loc[65:69,method].to_numpy()+j.early_shift
            valid=[x[:n] for n in [2,3,5] if np.isfinite(x[:n]).mean()>=.6 and np.isfinite(x[:min(n,3)]).sum()>=2]
            if valid:
                ref[j.control]=np.max([np.array([-np.nanmean(q),p-np.nanmean(q)])*np.sqrt(np.isfinite(q).sum()) for q in valid],axis=0)
        peers[method]=ref
        d=decisions.loc[method]
        n=int(d.last_cs)-64
        level=raw.loc[65:64+n,method].mean()
        scores[method]=np.array([-level,P-level])*np.sqrt(n)
        assert set(d.controls.split('|'))==set(ref)
    common=set.intersection(*(set(g) for g in peers.values()))
    for method,ref in peers.items():
        d=decisions.loc[method]
        for mode,ids in [('Original',sorted(ref)),('Same controls',sorted(common))]:
            counts=(np.array([ref[j] for j in ids])>=scores[method]-1e-12).sum(0)
            lr,dr=(1+counts)/(1+len(ids))
            if mode=='Original':
                np.testing.assert_allclose([lr,dr],[d.low_rank,d.drop_rank])
            out.append(dict(case=tag,method=method,comparison=mode,n=len(ids),end=int(d.last_cs)-64,
                    mean=d.fitted,pre=P,as_low=counts[0],as_large_drop=counts[1],low_rank=lr,drop_rank=dr,
                    raw_change_in_se=d.drop_se_units,original_category=d.category))
    return out


def series_frame(tag,name,allfish,peers):
    frame=allfish[name].copy()
    assert frame.condition.eq('Control').all() and name not in peers.control.values
    assert frame.schedule.eq(r.pooled.STD).all()
    assert frame.trial.tolist()==list(range(5,95))
    Y=frame.Observed.to_numpy()
    S=frame.error.to_numpy()
    C,band,_=r.reconstruct(Y,S,True)
    np.testing.assert_allclose(C.T,frame[r.METHODS],atol=1.e-10,equal_nan=True)
    with np.load(v.o/'samples'/(name+'.npz')) as file:
        vals=file['logs']
        check=[np.median(vals[c:d])-np.median(vals[a:b]) if np.isfinite(t) else np.nan
               for t,(_,__,a,b,c,d) in zip(frame.raw,file['off'],strict=True)]
        np.testing.assert_allclose(check,frame.raw,equal_nan=True,atol=1e-9)
    frame['band_low'],frame['band_high']=band.T
    for method in r.METHODS:
        aligned=np.array([allfish[j.control][method].to_numpy()+np.repeat(
                     [getattr(j,k) for k in SHIFTS[:-1]],[10,50,5,25]) for j in peers.itertuples()])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            estimate=np.nanmedian(aligned,axis=0)
        count=np.isfinite(aligned).sum(0)
        frame[method+'_reference']=np.where(count>=3,estimate,np.nan)
        frame[method+'_n']=count
    frame['below_both']=(frame.Observed<frame.loc[10:14].Observed.mean())&(frame.Observed<frame.Observed_reference)
    frame['case']=tag
    return frame

def picture(tag,frame,table,count):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig=plt.figure(figsize=(211/25.4,128/25.4),facecolor='white')
    tex=art.tex
    navy,green,dark,blue,gray=art.NAVY,art.GREEN,art.INK,art.BLUE,art.MUTED
    orange='#B6551E'
    tex(fig,.024,.955,'Control '+tag,11.4,bold=True)
    tex(fig,.226,.955,'Cue vigor relative to immediate baseline',8.4,bold=True)
    tex(fig,.978,.955,'Unpaired   /   held out',7.9,gray,align='right')
    def axis(lo,hi,x,w,title,first,close=False):
        y,h=(.189,.23) if close else (.55,.307)
        a=fig.add_axes([x,y,w,h],facecolor=art.BG)
        d=frame.loc[lo:hi]
        axis=d.trial.to_numpy()
        lim=(-.78,.71)
        a.set_xlim(lo-.59,hi+.59)
        a.set_ylim(lim)
        ticks=[-50,-40,-30,-20,-10,0,10,25,50] if not close else [-50,-40,-25,-10,0,15,35,60]
        a.set_yticks(np.log1p(np.array(ticks)/100),labels=[f'{u:+}%' if u else '0%' for u in ticks])
        if close:
            ti=axis if len(axis)==5 else [85,87,89,91,94]
        elif lo==5: ti=[5,7,9,11,14]
        elif lo==15: ti=[15,19,24,29,34,39,44,49,54,59,64]
        else: ti=[65,69,74,79,84,89,94]
        a.set_xticks(ti,labels=[str(k-(0 if k<=14 else 14 if k<=64 else 64)) for k in ti])
        a.tick_params(labelsize=6.9,length=2.1,width=.5,pad=2.5,left=first,labelleft=first,colors=gray)
        a.set_title(title,fontsize=7.8,pad=5,loc='left',fontweight='bold',color=navy)
        if close:
            s=next(row for row in table if row['case']==tag and row['period']==title)
            a.set_title(f"{np.expm1(s['estimate'])*100:+.1f}%",fontsize=8.4,pad=5,loc='right',fontweight='bold',color=green)
        for k,sp in a.spines.items():
            sp.set_visible(k=='bottom' or (first and k=='left'))
            sp.set_linewidth(.5)
            sp.set_color('#78919E')
        a.set_axisbelow(True)
        a.grid(axis='y',color='white',linewidth=.75)
        if not close:
            for start,end in list(PERIODS.values())[:4]:
                if lo<=start<=hi:
                    a.axvspan(start-.5,end+.5,color='#DFE8ED',alpha=.8,lw=0,zorder=0)
        a.axhline(0,color='#8799A3',lw=.72)
        selected=d.included.to_numpy()
        for sel,c in [(selected,dark),(~selected,'#7A8A95')]:
            a.vlines(axis[sel],d.low[sel],d.high[sel],colors=c,lw=.67,alpha=.72,zorder=2)
        # Separate segments at Test 5, with no line through a missing measurement.
        for _,q in d.groupby('phase',sort=False):
            t=q.trial.to_numpy()
            a.fill_between(t,q.band_low,q.band_high,facecolor='#9ED9BD',lw=0,alpha=.67)
            a.plot(t,q.Walk_reference,color=blue,lw=1.08,zorder=3)
            a.plot(t,q.Walk,color=green,lw=1.56,marker='.',markersize=2.3,zorder=4)
            if close:
                a.plot(t,q.Rolling,color=orange,lw=1.21,ls=(0,(3,1.8)),marker='.',markersize=2.5,zorder=5)
        if lo==65 and hi==94:
            a.axvline(69.5,color=gray,ls=':',lw=.7)
        a.scatter(axis[selected],d.raw[selected],s=13 if close else 9.5,c=dark,edgecolors='white',lw=.5,zorder=6)
        hollow=~selected&d.raw.notna().to_numpy()
        a.scatter(axis[hollow],d.raw[hollow],s=12,facecolor='white',edgecolors='#657783',lw=.74,zorder=6)
        gaps=d.raw.isna().to_numpy()
        a.scatter(axis[gaps],np.repeat(-.737,gaps.sum()),s=9,marker='x',color=gray,lw=.75,zorder=6)
        vals=d[['raw','low','high','band_low','band_high','Walk_reference','Rolling']].values
        assert np.nanmin(vals)>lim[0] and np.nanmax(vals)<lim[1],(title,np.nanmin(vals),np.nanmax(vals))
    for j,(lo,hi,x,w,label) in enumerate(art.FULL):
        axis(lo,hi,x,w,label,j==0)
    for j,(label,(lo,hi)) in enumerate(list(PERIODS.items())[:4]):
        axis(lo,hi,[.079,.294,.509,.724][j],.199 if j<3 else .253,label,j==0,True)
    legend=[Line2D([],[],marker='o',ms=4,color=dark,lw=0,label='Measured'),
            Line2D([],[],color=green,lw=1.6,label='Random walk'),
            Patch(facecolor='#BCE6D1',label='95% trend interval'),
            Line2D([],[],color=blue,lw=1.1,label='Other controls'),
            Line2D([],[],color=orange,lw=1.2,ls='--',label='Rolling median')]
    fig.legend(handles=legend,ncol=5,loc='center',bbox_to_anchor=(.515,.108),
               fontsize=7.2,handlelength=1.6,handletextpad=.45,columnspacing=1.35,frameon=False,labelcolor=navy)
    tex(fig,.026,.067,f'Blue shows the median of up to {count} matched controls. Green percentages average the fitted log ratios on measured trials.',6.95,gray)
    tex(fig,.026,.033,'Bars show 95% bout ranges. Open circles fail timing or precision checks. Crosses mark unavailable responses.',6.95,gray)
    return art.export(fig)


def redisplay():
    """Correct the visual key without re-estimating or moving any observations."""
    start=r.START()
    output=STUDY.with_name(RUN.replace('v01','v02'))
    assert __debug__ and Path.cwd()==v.root and not output.exists()
    assert output.parent.resolve(strict=True)==output.parent
    expected={DATA:'a26f0f387911bc2c00b2243ed7c6f99de71ac4897eadda6758afac5cdabcdb18',
              STUDY:'dc80a0ae3be851d7507995fa83e4468658b2d5b04fee4c866e27f278c7525d20'}
    ch.verify()
    for folder,h in expected.items():
        assert v.sha(folder/'manifest.json')==h
        meta=v.get(folder/'manifest.json')
        assert meta['status']=='complete'
        assert all(v.sha(f)==d for f,d in meta['files'].items())
        assert meta['source_sha256'][str(Path(__file__))]==v.sha(DATA/'producer.py')
    styles,measures=v.style_review([])
    assert styles==meta['style_refs']
    frames=pd.read_csv(DATA/'trials.csv')
    table=pd.read_csv(DATA/'windows.csv').to_dict('records')
    controls=pd.read_csv(r.DATA/'controls.csv')
    files={'renderer.py':Path(__file__).read_bytes()}
    for tag,name in meta['cases'].items():
        g=frames[frames.case==tag].set_index('trial',drop=False)
        assert g.fish.eq(name).all() and len(g)==90
        omitted=g[g.raw.notna()&~g.included]
        assert ((omitted.lag_s<30)|omitted.se.isna()).all()
        count=int((controls.matched&controls.fish.eq(name)).sum())
        files['control-'+tag.lower()+'.png']=picture(tag,g,table,count)
    output.mkdir()
    for f,b in files.items():
        (output/f).write_bytes(b)
    rec=dict(revision=output.name,started_utc=start,completed_utc=r.START(),status='complete',fit_count=0,
             chat=os.environ.get('CODEX_THREAD_ID'),head=v.git('rev-parse','HEAD'),command=sys.orig_argv,
             source_sha256={str(Path(__file__)):v.sha(__file__)},versions=meta['versions'],
             parent_sha256={str(k/'manifest.json'):h for k,h in expected.items()},
             files={str(output/f):v.sha(output/f) for f in files},style_refs=styles,reference_measurements=measures,
             legend=meta['legend']+' Open circles include timing or precision exclusions. Control B Training 41 has a single response bout and no paired SE. All data and fits are v01.')
    (output/'manifest.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    print(output,v.sha(output/'manifest.json'))


def main():
    start=r.START()
    assert __debug__ and Path.cwd()==v.root
    for target in [DATA,STUDY]:
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    parent=ch.verify()
    styles,measures=v.style_review([])
    assert styles==parent['style_refs']
    src=[Path(__file__),Path(ch.__file__),Path(r.__file__),Path(art.__file__)]
    source={str(f):v.sha(f) for f in src}
    dec=pd.read_csv(r.DATA/'decisions.csv')
    raw=pd.read_csv(r.DATA/'trials.csv').query("scenario=='Main'")
    peers=pd.read_csv(r.DATA/'controls.csv')
    early=dec.query("scenario=='Main' and reference=='Pooled' and group=='Control' and endpoint=='Test'")
    names=early.query("method=='Observed' and category=='Additional potential'").fish.tolist()
    names.sort(key=lambda i:early[early.fish==i].category.nunique(),reverse=True)
    assert names==['20221117_04','20221122_11']
    cases=dict(zip('AB',names))
    allfish={i:g.sort_values('trial').set_index('trial',drop=False) for i,g in raw.groupby('fish')}
    rows,con,omit,pair,rank,frames=[],[],[],[],[],[]
    images={}
    for tag,name in cases.items():
        group=peers[peers.fish.eq(name)&peers.matched]
        g=series_frame(tag,name,allfish,group)
        frames.append(g)
        periods(g,tag,rows,con,omit)
        pair.extend(paired(tag,g,group,allfish))
        rank.extend(original_rank(tag,name,group,allfish,early[early.fish==name].set_index('method')))
        images['control-'+tag.lower()+'.png']=picture(tag,g,rows,len(group))
    table=pd.DataFrame(pair)
    comparison=table.groupby(['case','start','end']).agg(peers=('peer','size'),days=('day','nunique'),
         matched_change=('as_extreme','sum'),matched_low=('as_low_end','sum')).reset_index()
    files={'producer.py':Path(__file__).read_bytes(),'rule.txt':RULE.encode()}
    for stem,frame in [('trials',pd.concat(frames)),('old-search',rank),('windows',rows),('changes',con),
             ('pairs',pair),('comparison',comparison),('omissions',omit)]:
        files[stem+'.csv']=pd.DataFrame(frame).to_csv(index=False).encode()
    assert all(v.sha(f)==h for f,h in source.items())
    assert all(v.sha(f)==h for f,h in zip(ch.SOURCES,ch.DIGESTS))
    rec=dict(revision=RUN,command=sys.orig_argv,head=v.git('rev-parse','HEAD'),chat=os.environ.get('CODEX_THREAD_ID'),
             parent_sha256={str(k):h for k,h in zip(ch.SOURCES,ch.DIGESTS)},source_sha256=source,
             versions=parent['versions'],started_utc=start,status='complete',cases=cases,method=RULE)
    for folder,payload in [(DATA,files),(STUDY,images)]:
        if folder==STUDY:
            rec.update(numerical_source={str(DATA/'manifest.json'):v.sha(DATA/'manifest.json')},
               style_refs=styles,reference_measurements=measures,
               legend='Green is the individual Gaussian walk with pointwise posterior 95% intervals. Percentage labels are fitted window means on the log scale, converted to percent from immediate baseline. Orange compares a centered rolling median of five. Blue is the median walk of other comparable unpaired fish with data at that position, at least three. Grey regions above correspond to magnified windows. CS is acquisition number in Pre. Training and Test restart at one. Both controls were selected by the previous early Test screen.')
        folder.mkdir()
        for k,b in payload.items():
            (folder/k).write_bytes(b)
        rec.update(files={str(folder/k):v.sha(folder/k) for k in payload},completed_utc=r.START())
        (folder/'manifest.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
        print(folder,v.sha(folder/'manifest.json'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1:]==['--redisplay']:
            redisplay()
        elif not sys.argv[1:]:
            main()
        else:
            raise SystemExit('Only --redisplay is supported')
