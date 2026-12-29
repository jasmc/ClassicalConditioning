"""Blinded P01 study. No labels or classifier updates. Execute from the Analysis root."""
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import special
from PIL import Image
from scripts.paper.figure_03 import test_vigor_methods as prev
from scripts.paper.figure_03.delay_dynamics import models
from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from classical_conditioning.pc_working_storage import canonical_pc_reference

RUN='p01-vigor-dynamics-20261229-v01'
DATA=prev.db/RUN
STUDY=prev.study.parent/RUN
V=prev.db/'test-vigor-pooled-20261229-v01'
R=V.with_name('test-vigor-pooled-20261229-v02')
US=prev.db/'control-us-screen-20261227-v01'
FISH5=prev.db/'fish-05-training-option-a-20261228-v01'
SLICES=[(5,14),(15,64),(65,69),(70,94)]
sha,get=prev.sha,prev.get


def load():
    inv,_,_,_,paths,inputs=prev.load_and_verify()
    def bind(p,digest):
        assert p.resolve().is_relative_to(prev.root.parent) and sha(p)==digest
        paths.append(p)
        return p
    v=get(bind(V/'manifest.json','fe9892150f9f08a00ab4cf1c89088a166b39d407cd67afd3d301d4a11cde39b9'))
    rev=get(bind(R/'manifest.json','c635f18399f9d2b0f1e9b871667ca49d3fa72643b971ca39621aa8a31e7ca92b'))
    assert v['status']==rev['status']=='complete' and rev['fit_count']==0
    assert all(sha(p)==v['input_sha256'][str(p)] for p in paths[:-2])
    def bound(p):
        return bind(p,(v if p.parent==V else rev)['files'][str(p)])
    focal=get(bound(V/'private-key.json'))['order']['P01']
    old=pd.read_csv(bound(R/'review.csv')).query("case=='P01'").set_index('trial')
    primary=pd.read_csv(bound(V/'decisions.csv')).query("scenario=='Pooled'").set_index('fish').loc[focal]
    meta=pd.read_csv(bound(V/'fits.csv')).set_index('fit').loc[primary.fit]
    refs=set(inv.index[inv.condition.eq('Control')])-{focal}
    assert set(meta.contributors.split('|'))<=refs and focal not in refs
    assert inv.loc[sorted(refs|{focal}),'schedule'].eq('standard 94 CS/79 US').all()
    opt=get(bind(FISH5/'manifest.json','d6fc109a9aa2d39a6e675af3e97f050ad8c4abd6957772d0fedb367f1e2d9a42'))
    assert opt['settings']['log_A']['step']==.04
    traj=get(bind(prev.src/'trajectories/manifest.json','908387335579e548be8ee8e2acbc2a63706545323d07333065013bc198595aac'))
    for f in [Path(models.__file__),Path(prev.__file__),Path(__file__),Path(models.__file__).with_name('common.py')]:
        inputs[str(f.relative_to(prev.root))]=sha(f)
    assert sha(models.__file__)==traj['files']['sources/models.py']
    screen=get(bind(US/'manifest.json','c9393ea2c46bfe6f5a8234a6ec6242c285e7f0f5dfb6a73640ec0150d5355972'))
    lagpath=bind(US/'scheduled.parquet',screen['files']['scheduled.parquet'])
    w=pd.read_parquet(lagpath).query("assay=='Delay' and figure3 and margin_ms==100")
    w=w.set_index(['fish_id','acquisition_cs'],verify_integrity=True)
    spec=prev.db/'cs-us-event-windows-20261207-v1/window-inputs.json'
    events=get(bind(spec,screen['inputs'][str(spec)]))['inputs']
    samples=[focal]+sorted(refs)
    index=pd.MultiIndex.from_product([samples,range(5,95)],names=['fish','trial'])
    def aligned(f):
        return pd.read_parquet(f).set_index(['fish','trial'],verify_integrity=True).loc[index].copy()
    tr=aligned(prev.o/'scheduled.parquet')
    se=aligned(prev.q/'trial-precision.parquet')
    overlap=tr.shock_overlap_100ms.astype(bool)
    assert tr.loc[overlap,'raw'].isna().all()
    np.testing.assert_allclose(tr.raw,se.observed.mask(overlap),equal_nan=True)
    np.testing.assert_allclose(tr.loc[focal].loc[old.index].raw,old.raw,equal_nan=True)
    np.testing.assert_allclose(se.loc[focal].loc[old.index].se,old.se,equal_nan=True)
    assert np.isclose(old.pre.iloc[0],primary.pre)
    t=tr[['cue_ms','endpoint_relative_ms','shock_overlap_100ms','raw',
          'baseline_moving_nodes_100ms','response_moving_nodes_100ms']].join(se[['se','low','high']])
    t=t.loc[index].copy()
    assert t.index.equals(index)
    wins=[event_windows(a.cue_ms,a.cue_ms+a.endpoint_relative_ms,100) for a in t.itertuples()]
    eligible=~overlap
    for j,key in enumerate(['baseline','response']):
        exp=np.array([np.diff(grid_edges(epoch,v[j]))[0] if pd.notna(epoch)
            else np.ceil((v[j][1]-v[j][0])*.7) for epoch,v in zip(tr.capture_epoch_ms,wins)])
        eligible &= tr[key+'_valid_nodes_100ms'].ge(.9*exp)&tr[key+'_moving_nodes_100ms'].gt(0)
    y=(tr.response_vigor_log_median_100ms-tr.baseline_vigor_log_median_100ms).where(eligible)
    np.testing.assert_allclose(y,t.raw,atol=1.e-10,equal_nan=True)
    lags=[]
    for f in samples:
        file,digest=next((k,h) for k,h in events[f].items() if k.replace('stimulus_events','stimulus-events').endswith('stimulus-events.parquet'))
        event=pd.read_parquet(bind(canonical_pc_reference(Path(file)),digest))
        us=np.sort(event.loc[event.Type=='Reinforcer','Beg'].to_numpy())
        cs=np.sort(event.loc[event.Type=='Cycle','Beg'].to_numpy())[4:94]
        np.testing.assert_array_equal(cs,t.loc[f].cue_ms)
        ix=us.searchsorted(cs,'left')-1
        assert ix.min()>=0
        dt=cs-us[ix]
        if f in refs:
            np.testing.assert_allclose(dt,w.loc[f].sort_index().lag_ms)
        lags.extend(dt)
        # Reconstruct the signed log vigor contrast from the saved moving samples.
        with np.load(prev.o/'samples'/(f+'.npz')) as s:
            vals=s['logs']
            for row,(_,__,a,b,c,d) in zip(t.loc[f].itertuples(),s['off'],strict=True):
                if np.isfinite(row.raw):
                    assert b>a and d>c
                    np.testing.assert_allclose(np.median(vals[c:d])-np.median(vals[a:b]),row.raw,atol=1.e-9)
    t.loc[t.raw.isna(),['se','low','high']]=np.nan
    t['lag']=lags
    t['usable']=t.raw.notna()&t.se.notna()
    t['trial']=t.index.get_level_values('trial')
    t['x']=t.raw.where(t.usable)
    def pre(f):
        a=t.loc[f].loc[10:14].dropna(subset=['x'])
        if len(a)<3:
            return np.nan
        return np.average(a.x,weights=1/(meta.v_pre+a.se**2))
    peers=[f for f in samples[1:] if abs(pre(f)-primary.pre)<=primary.span
           and (t.loc[f].loc[65:67].usable & t.loc[focal].loc[65:67].usable).any()]
    assert len(peers)==primary.neighbors and np.isclose(pre(focal),primary.pre)
    return t,samples,peers,primary.pre,paths,inputs

def smooth(y,se,step=.04,n=96,interval=True):
    """Gaussian random walk, using the Fish 5 log_A settings and marginalizing scatter."""
    ok=np.isfinite(y)&np.isfinite(se)
    if ok.sum()<2:
        return np.full((len(y),3),np.nan)
    nodes,quad=special.roots_legendre(n)
    tau=(nodes+1)*.25
    R=np.where(ok,se,0.)[None,:]**2+tau[:,None]**2
    logw=np.log(quad)-.5*(tau/.05)**2
    m=np.zeros(n)
    s=np.full(n,1.7**2)
    for j in range(len(y)):
        s+=step**2
        if ok[j]:
            S=s+R[:,j]
            logw-=.5*(np.log(S)+(y[j]-m)**2/S)
            m+=(y[j]-m)*s/S
            s*=R[:,j]/S
    w=special.softmax(logw)
    assert w[-1]<1.e-10
    mu,V=models.rts(np.broadcast_to(np.where(ok,y,np.nan),R.shape),R,np.full(R.shape,step**2),1.7)
    assert (V>0).all()
    result=np.full((len(y),3),np.nan)
    result[:,1]=w@mu
    if interval:
        sd=np.sqrt(V)
        for col,prob in [(0,.025),(2,.975)]:
            lo=(mu-9*sd).min(axis=0)
            hi=(mu+9*sd).max(axis=0)
            for _ in range(43):
                x=(lo+hi)/2
                small=(w@special.ndtr((x-mu)/sd))<prob
                lo=np.where(small,x,lo)
                hi=np.where(small,hi,x)
            result[:,col]=(hi+lo)/2
    result[~(np.maximum.accumulate(ok)&np.maximum.accumulate(ok[::-1])[::-1])]=np.nan
    return result


def estimate(frame,step=.04,join=False,n=96,interval=True):
    sections=SLICES if not join else [(5,14),(15,69),(70,94)]
    return np.vstack([smooth(frame.x.loc[l:h].to_numpy(),frame.se.loc[l:h].to_numpy(),
                             step,n,interval) for l,h in sections])


def runs(mask):
    change=np.diff(np.r_[0,np.array(mask,dtype=int),0])
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(change==1),np.flatnonzero(change==-1))]


def longest(mask):
    return max([b-a for a,b in runs(mask)],default=0)


def analyze(t,samples,peers,base):
    out=[]
    overview=[]
    coverage=[]
    gaps=[]
    for threshold in (30,0,45):
        masked=t.copy()
        bad=masked.trial.between(15,64)&masked.lag.lt(threshold*1000)
        masked.loc[bad,'x']=np.nan
        test=masked.loc[samples[0]].copy()
        r=test[['trial','x','low','high','se']].copy()
        r.loc[r.x.isna(),['low','high','se']]=np.nan
        r['prior_us_screen_s']=threshold
        r['phase']=np.repeat(['Pre','Training','Test'],[10,50,30])
        r['phase_trial']=np.r_[1:11,1:51,1:31]
        r['pre']=base
        r[['lower','center','upper']]=estimate(test)
        np.testing.assert_allclose(r[['lower','center','upper']],estimate(test,n=192),
                                   atol=1e-8,rtol=0,equal_nan=True)
        r['connected']=estimate(test,join=True,interval=False)[:,1]
        r['responsive']=estimate(test,step=.102,interval=False)[:,1]
        cs=np.arange(16,65)
        hits=r.loc[cs,'x'].lt(0)
        best=max(runs(hits),key=lambda v:v[1]-v[0])
        L=best[1]-best[0]
        blocks=[('pre',5,14),('late Pre',10,14),('first post-pairing run',cs[best[0]],cs[best[1]-1]),
                ('first 24 after first pairing opportunity',16,39),('remaining 25',40,64),
                ('last 10 Train',55,64),('last 5 Train',60,64),('Test 1-3',65,67),('Test 1-5',65,69),
                ('Test 6-30',70,94)]
        for label,l,h in blocks:
            b=r.loc[l:h]
            overview.append(dict(screen_s=threshold,segment=label,first_cs=l,last_cs=h,measured=b.x.count(),
                  lower_than_baseline=b.x.lt(0).sum(),lower_than_pre=b.x.lt(base).sum(),
                  median_pct=prev.pct(b.x.median()),mean_log=b.x.mean(),
                  intervals_below_zero=b.high.lt(0).sum()))
        ref=[]
        for f in peers:
            g=masked.loc[f]
            curve=estimate(g,interval=False)[:,1]
            # Each control counts once at positions with direct trial support.
            ref.append(np.where(g.x.notna(),curve,np.nan))
        ref=pd.DataFrame(np.stack(ref),columns=r.index)
        r['n_controls']=ref.count()
        for name,q in [('ctrl',.5),('q1',.25),('q3',.75)]:
            r[name]=ref.quantile(q).where(ref.count()>=3)
        for name,ids in [('similar Pre',peers),('all other controls',samples[1:])]:
            direct=np.stack([masked.loc[f].loc[16:64,'x'].to_numpy() for f in ids])
            observed=np.isfinite(direct)
            # Known ordinary responses break a run. Missing slots leave open whether it continued.
            definite=np.array([longest(x<0) for x in direct])
            possible=np.array([longest((x<0)|~np.isfinite(x)) for x in direct])
            opportunity=np.array([longest(o) for o in observed])
            # Descriptive, post hoc. Search the same 22-slot windows for everyone.
            panels=np.lib.stride_tricks.sliding_window_view(direct,L,axis=1)
            assert panels.shape==(len(ids),len(cs)-L+1,L)
            supported=np.isfinite(panels).sum(axis=2)
            observed_all_lower=(panels<0).sum(axis=2)==supported
            for where,idx in [('same interval',[best[0]]),('anywhere',list(range(panels.shape[1])))]:
                for minimum in [int(np.ceil(L*.5)),int(np.ceil(L*.75)),L]:
                    valid=supported[:,idx]>=minimum
                    any_hit=(observed_all_lower[:,idx]&valid).any(axis=1)
                    assert not (any_hit & (possible<L)).any()
                    gaps.append(dict(screen_s=threshold,reference=name,where=where,scheduled=L,
                                 required=minimum,total=len(ids),enough=valid.any(axis=1).sum(),
                                 all_measured_negative=any_hit.sum()))
            coverage.append(dict(threshold_s=threshold,reference=name,n=len(ids),focal_longest=L,
                observed_run_ge_L=(definite>=L).sum(),ruled_out=(possible<L).sum(),
                unresolved=((definite<L)&(possible>=L)).sum(),enough_consecutive_slots=(opportunity>=L).sum(),
                median_usable=np.median(observed.sum(1))))
        out.append(r.reset_index(drop=True))
    return pd.concat(out,ignore_index=True),pd.DataFrame(overview),pd.DataFrame(coverage),pd.DataFrame(gaps)


def draw(z,extended=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    green,navy,muted,blue,purple='#006F50','#122E3D','#465D6D','#235F9F','#814896'
    fig=plt.figure(figsize=(202/25.4,116/25.4),dpi=210,facecolor='white')
    def txt(x,y,s,size=8,c=navy,bold=False):
        fig.text(x,y,s,ha='left',va='center',family='Arial',fontsize=size,
                 color=c,weight='bold' if bold else 'normal')
    txt(.025,.955,'Fish P01',11,bold=True)
    txt(.16,.953,'Vigor during the cue',9,bold=True)
    txt(.63,.953,'Change from immediate baseline',7.4,muted)
    parts=[(5,14,.079,.161,'Pre · CS'),(15,64,.257,.505,'Training'),(65,69,.78,.197,'Test')]
    if extended:
        parts=[(5,14,.079,.136,'Pre · CS'),(15,64,.228,.45,'Training'),(65,94,.691,.286,'Test')]
    def axis(l,h,x0,width,label,y0,height,zoom=False):
        a=fig.add_axes([x0,y0,width,height])
        d=z.loc[l:h]
        a.set_facecolor('#F2F6F7')
        a.set_xlim(l-.58,h+.58)
        a.set_ylim(*np.log1p(np.array([-35,35] if zoom else [-59,60])/100))
        ticks=np.array([-30,-20,-10,0,10,20,30] if zoom else [-50,-40,-30,-20,-10,0,10,25,50])
        a.set_yticks(np.log1p(ticks/100),labels=[f'{k:+}%' if k else '0%' for k in ticks])
        a.tick_params(labelsize=6.9,length=2.1,width=.5,colors=muted,pad=2.5,
                      left=x0<.1,labelleft=x0<.1)
        if l==5: tick=[5,7,9,11,14]
        elif l==15: tick=[15,19,24,29,34,39,44,49,54,59,64]
        elif l==65 and h>69: tick=[65,69,74,79,84,89,94]
        else: tick=np.arange(l,h+1)
        a.set_xticks(tick,labels=[str(k-(14 if l>=15 and l<65 else 64 if l==65 else 0)) for k in tick])
        a.set_title(label,fontsize=7.7,pad=4,fontweight='bold',loc='left',color=navy)
        for name,sp in a.spines.items():
            sp.set_visible(name=='bottom' or (name=='left' and x0<.1))
            sp.set_color('#78919E')
            sp.set_linewidth(.5)
        a.grid(axis='y',color='white',linewidth=.75)
        a.axhline(0,color='#869DA7',lw=.65)
        a.axhline(z.pre.iloc[0],color=navy,lw=.7,ls=(0,(3,2)))
        def layer(b):
            x=b.index.to_numpy()
            a.fill_between(x,b.lower.to_numpy(),b.upper.to_numpy(),color='#98D4B8',alpha=.59,lw=0)
            a.plot(x,b.ctrl,color=blue,lw=1.05,zorder=3)
            a.plot(x,b.center,color=green,lw=1.45,zorder=5)
            if zoom:
                a.plot(x,b.connected,color=purple,lw=1.3,ls=(0,(4,2)),zorder=6)
        if l==65 and h==94:
            layer(d.loc[:69])
            layer(d.loc[70:])
            a.axvline(69.5,lw=.7,ls=':',color=muted)
        else:
            layer(d)
        pts=d.dropna(subset=['x'])
        a.vlines(pts.index,pts.low,pts.high,linewidth=.7,colors='#436E64',zorder=3)
        a.scatter(pts.index,pts.x,s=13 if zoom else 8.5,color='#094B3A',edgecolor='white',
                  linewidth=.48,zorder=7)
        for j in d.index[d.x.isna()]:
            a.text(j,.055,'×',color=muted,transform=a.get_xaxis_transform(),ha='center',va='center',size=8)
        return a
    for part in parts:
        axis(*part,.525,.335)
    axis(55,64,.079,.565,'Last 10 Training trials',.161,.242,True)
    axis(65,69,.665,.312,'First 5 Test trials',.161,.242,True)
    legend=[Line2D([],[],marker='o',ms=3.3,color='#094B3A',lw=0,label='Observed'),
            Line2D([],[],color=green,lw=1.45,label='P01 trend'),Patch(fc='#98D4B8',alpha=.65,label='95% trend band'),
            Line2D([],[],color=blue,lw=1,label='Control median'),
            Line2D([],[],color=navy,ls='--',lw=.75,label='Late Pre'),
            Line2D([],[],color=purple,lw=1.2,ls='--',label='Linked fit')]
    fig.legend(handles=legend,loc='center',bbox_to_anchor=(.505,.082),ncol=6,frameon=False,
               handlelength=1.6,columnspacing=1.12,labelcolor=navy,fontsize=7,handletextpad=.45)
    txt(.028,.029,'Bars show 95% bout resampling ranges. Shading is pointwise. The purple fit allows smoothing across the phase change.',6.95,muted)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=210,metadata={'Title':'P01 cue response, blinded study'})
    plt.close(fig)
    with Image.open(io.BytesIO(buf.getvalue())) as im: im.verify()
    return buf.getvalue()

def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    start=now()
    assert __debug__ and Path.cwd()==prev.root and prev.root.resolve()==prev.root
    for target in [DATA,STUDY]:
        assert target.parent.resolve(strict=True)==target.parent and not target.exists()
    import matplotlib
    head=prev.git('rev-parse','HEAD')
    t,ids,peers,base,paths,inputs=load()
    styles,measures=prev.style_review(paths)
    bindings={str(f):sha(f) for f in set(paths)}
    tab,windows,coverage,gaps=analyze(t,ids,peers,base)
    z=tab.loc[tab.prior_us_screen_s.eq(30)].set_index('trial')
    assert len(z)==90 and z.loc[15:64,'x'].notna().all()
    for b,lo,hi in [(z,-59,60),(z.loc[55:69],-35,35)]:
        vals=prev.pct(b[['lower','upper','low','high','ctrl','connected']].to_numpy())
        assert np.nanmin(vals)>lo and np.nanmax(vals)<hi
    pics={'p01-training.png':draw(z),'p01-all-trials.png':draw(z,True)}
    files={name+'.csv':df.to_csv(index=False).encode('utf-8') for name,df in
           [('observations',tab),('periods',windows),('coverage',coverage),('gaps',gaps)]}
    for v in [*pics.values(),*files.values()]:
        assert not any(i.encode() in v for i in ids)
    files['producer.py']=Path(__file__).read_bytes()
    rec=dict(revision=RUN,chat=os.environ.get('CODEX_THREAD_ID'),head=head,started_utc=start,
        command=sys.orig_argv,source_sha256=inputs,input_sha256=bindings,style_refs=styles,
        reference_measurements=measures,versions=dict(python=sys.version.split()[0],pandas=pd.__version__,
                     numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__),
        case='P01',parent=V.name,peers=len(peers),main_screen=30,
        objective='Blinded exploratory visualization. No learner classifier or individual significance test.',
        observations='Median log positive moving vigor during cue minus immediate baseline. CS 5–94. 100 ms margins, tracking >=90%, moving in both windows, no unrelated overlap, finite whole-bout SE. Use 30 s from prior US onset to CS onset for Training only, also check overlap only and 45 s. Apply masks to all. No prior-US filter in Test.',
        model='Independent Gaussian walk on log ratios. Step SD .04, initial SD 1.7, additional scatter half-normal scale .05 integrated by Gauss-Legendre on [0,.5]. Posterior mean on log scale and pointwise 95% equal-tail limits, displayed as percent. Plot separate Pre, Training, Test 1–5 and later Test. Purple links Training to early Test. Responsive step .102 in tables. No shape borrowing between fish.',
        reference='Same empirical neighbors as pooled Test model at P01. Require three usable late Pre, weighted Pre within one predictive SD and a shared early Test position. Median of individually smoothed controls with actual measurements at each trial, minimum three. Illustrative only, selected with early Test availability. Dashed black is original weighted late Pre, with no training contribution.',
        windows='Search longest complete run below immediate baseline in CS16–64, then audit opportunities and gaps among reference fish. Descriptive only. Gap sensitivity uses that observed length post hoc and requires half, three quarters or all positions. Missing slots are never credited. Do not equate complete and partial runs.',
        checks='Same subject, observations and Pre reference as masked review. Source receipts, trial medians from bout packets, timing from stimulus events, precision with overlap masked. Compare 96 vs 192 nodes for all primary P01 segments. No change to Test-only result.',
        style='Study layout derived from the previous blind review and frozen 3 and 2:G references. Neutral green preserves masking. Purple is a sensitivity curve. Test 6–30 is a separate context fit with no influence on early Test.')
    assert all(sha(f)==h for f,h in {**bindings,**inputs}.items())
    assert head==prev.git('rev-parse','HEAD')
    json.dumps(rec,allow_nan=False)
    for folder,assets in [(DATA,files),(STUDY,pics)]:
        folder.mkdir()
        for name,raw in assets.items():
            with (folder/name).open('xb') as f:
                f.write(raw)
            assert (folder/name).read_bytes()==raw
    rec['files']={str(f):sha(f) for folder in [DATA,STUDY] for f in folder.iterdir()}
    rec.update(completed_utc=now(),status='complete')
    with (DATA/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(rec,f,allow_nan=False,indent=1,ensure_ascii=False)
    assert get(DATA/'manifest.json')==json.loads(json.dumps(rec))
    print('Completed',sha(DATA/'manifest.json'))
    print(windows[windows.screen_s.eq(30)].round(3).to_string(index=False))
    print(gaps[gaps.screen_s.eq(30)&gaps.reference.eq('similar Pre')].to_string(index=False))


if __name__=='__main__':
    main()
