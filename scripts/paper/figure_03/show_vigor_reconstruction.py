"""Render the verified Figure 3 exploratory comparison. No refit."""
from pathlib import Path
import io
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
from PIL import Image
from scripts.paper.figure_03 import vigor_reconstruction as r

v=r.v
NAVY='#132F3D'
GREEN='#007855'
INK='#004E3B'
BLUE='#215F9F'
MUTED='#465D6D'
VIOLET='#83478B'
BG='#F2F6F7'
FULL=[(5,14,.079,.136,'Pre · CS'),(15,64,.228,.45,'Training'),(65,94,.691,.286,'Test')]
ZOOM=[(55,64,.079,.587,'Last 10 Training trials'),(65,69,.687,.29,'First 5 Test trials')]
NAMES=['Observations','5-trial blocks','Rolling median','Random walk','Fixed spline','Adaptive spline']
NOTES=['No smoothing','Median of five','Centered on trial','Local changes','Fixed flexibility','REML smoothness']


def tex(fig,x,y,s,size=8,color=NAVY,bold=False,align='left'):
    fig.text(x,y,s,ha=align,va='center',family='Arial',fontsize=size,
             color=color,weight='bold' if bold else 'normal')


def build_axis(fig,d,part,y0,height,lim,ticks,left,top,bottom,small=False,linked=False,labels=True):
    l,h,x0,width,title=part
    ax=fig.add_axes([x0,y0,width,height],facecolor=BG)
    g=d.set_index('trial').loc[l:h]
    cs=g.index.to_numpy()
    method=d.method.iloc[0]
    ax.set_xlim(l-.56,h+.56)
    ax.set_ylim(lim)
    ax.set_yticks(np.log1p(np.array(ticks)/100),labels=[f'{k:+}%' if k else '0%' for k in ticks])
    ax.tick_params(labelsize=6.4 if small else 6.9,length=2.0,width=.5,colors=MUTED,pad=2,
                   left=left,labelleft=left,bottom=bottom,labelbottom=bottom)
    if l==5: tick=[5,9,14] if small else [5,7,9,11,14]
    elif l==15: tick=[15,19,24,29,34,39,44,49,54,59,64]
    elif l==65 and h>69: tick=[65,69,74,79,84,89,94]
    else: tick=np.arange(l,h+1)
    ax.set_xticks(tick,labels=[str(k-(14 if 15<=l<65 else 64 if l==65 else 0)) for k in tick])
    if top:
        ax.set_title(title,fontsize=7.6,pad=4,fontweight='bold',loc='left',color=NAVY)
    for name,sp in ax.spines.items():
        sp.set_visible((name=='bottom' and bottom) or (name=='left' and left))
        sp.set_color('#78919E')
        sp.set_linewidth(.5)
    ax.grid(axis='y',color='white',linewidth=.75)
    ax.set_axisbelow(True)
    ax.axhline(0,color='#869DA7',lw=.65)
    if h==94:
        ax.axvline(69.5,color=MUTED,lw=.65,ls=':')
    pre=d[d.trial.between(10,14)&d.included].raw
    if len(pre)>=3 and not small:
        ax.axhline(pre.mean(),color=NAVY,ls=(0,(3,2)),lw=.72)
    if small:
        ax.fill_between(cs,g.q25,g.q75,facecolor='#C3D9EF',alpha=.83,lw=0)
    else:
        ax.fill_between(cs,g.trend_low,g.trend_high,facecolor='#B2DFCD',alpha=.9,lw=0)
    ax.plot(cs,g.reference,color=BLUE,lw=1 if small else 1.15,
            drawstyle='steps-mid' if method=='Blocks' else 'default')
    if linked:
        ax.plot(cs,g.linked.where(g.included),color=VIOLET,lw=1.25,ls='--',zorder=4)
    if method!='Observed':
        ax.plot(cs,g.estimate,color=GREEN,lw=1.45 if small else 1.6,zorder=3,
                drawstyle='steps-mid' if method=='Blocks' else 'default')
    # Draw percentile bars directly. Their endpoints need not straddle the dot.
    ok=g.included.to_numpy()
    for sel,color in [(ok,INK),(~ok,'#818C94')]:
        ax.vlines(cs[sel],g.low[sel],g.high[sel],colors=color,linewidth=.52 if small else .69,
                  alpha=.63 if small else .77,zorder=2)
    ax.scatter(cs[ok],g.raw[ok],s=7 if small else 11,facecolor=INK,edgecolor='white',lw=.45,zorder=6)
    openpt=~ok&g.raw.notna().to_numpy()
    ax.scatter(cs[openpt],g.raw[openpt],s=8 if small else 12,facecolor='white',edgecolor='#687A84',lw=.7,zorder=5)
    miss=g.raw.isna().to_numpy()
    ax.scatter(cs[miss],np.repeat(lim[0]+.054*(lim[1]-lim[0]),miss.sum()),s=8,
               marker='x',color=MUTED,lw=.68,zorder=5)
    values=g[['raw','low','high','reference','estimate']+(['q25','q75'] if small else ['trend_low','trend_high'])].values
    assert np.nanmin(values)>lim[0] and np.nanmax(values)<lim[1],(title,np.nanmin(values),np.nanmax(values))
    return ax


def export(fig):
    import matplotlib.pyplot as plt
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=215,facecolor='white')
    plt.close(fig)
    Image.open(io.BytesIO(buf.getvalue())).verify()
    return buf.getvalue()


def overview(frame,title,legacy=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    d=frame[frame.method=='Walk']
    pool=int(d.pool.iloc[0])
    fig=plt.figure(figsize=(202/25.4,116/25.4),facecolor='white')
    tex(fig,.025,.955,title,10.5,bold=True)
    tex(fig,.977,.955,'Cue vigor relative to immediate baseline',8,MUTED,align='right')
    for zoom,parts in enumerate([FULL,ZOOM]):
        lim=([(-1.68,.92),(-1.06,.53)] if legacy else [(-1.05,.68),(-.72,.38)])[zoom]
        ticks=([[-75,-60,-40,-20,0,25,50,100],[-60,-40,-20,0,20,50]] if legacy else
               [[-60,-50,-40,-30,-20,-10,0,10,25,50,80],[-45,-35,-25,-15,-5,0,10,20,35]])[zoom]
        for j,part in enumerate(parts):
            build_axis(fig,d,part,.507 if not zoom else .176,.351 if not zoom else .25,lim,ticks,
                       j==0,True,True,linked=bool(zoom))
    handles=[Line2D([],[],marker='o',ms=4,color=INK,lw=0,label='Observed'),
             Line2D([],[],color=GREEN,lw=1.55,label='Random walk'),
             Patch(color='#B2DFCD',label='95% trend band'),
             Line2D([],[],color=BLUE,lw=1.1,label='Control median'),
             Line2D([],[],color=VIOLET,lw=1.2,ls='--',label='Linked fit')]
    if not legacy:
        handles.append(Line2D([],[],color=NAVY,lw=.75,ls='--',label='Late Pre'))
    fig.legend(handles=handles,ncol=len(handles),loc='center',bbox_to_anchor=(.515,.097),
               fontsize=7.1,handlelength=1.6,handletextpad=.43,columnspacing=.95,frameon=False,labelcolor=NAVY)
    pre='No reliable Pre match. Other controls shown for context.' if legacy else f'{pool} Pre-matched controls. Availability varies by trial.'
    tex(fig,.023,.052,pre+'   Bars show 95% whole-bout resampling ranges.',7,MUTED)
    tex(fig,.023,.021,'Open circles are screened out. Crosses mark missing vigor. Only the purple fit links Training and early Test.',7,MUTED)
    return export(fig)


def gallery(frame,title,legacy=False,zoom=False):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(221/25.4,171/25.4),facecolor='white')
    tex(fig,.023,.968,title,10.4,bold=True)
    tex(fig,.98,.969,'Change from immediate baseline',7.9,MUTED,align='right')
    parts=ZOOM if zoom else FULL
    for m,method in enumerate(r.METHODS):
        d=frame[frame.method==method]
        bottom=.76-.129*m
        tex(fig,.022,bottom+.068,NAMES[m],7.9,bold=True)
        tex(fig,.022,bottom+.038,NOTES[m],6.35,MUTED)
        for j,(l,h,x,w,lab) in enumerate(parts):
            part=(l,h,.218+.845*(x-.079),.845*w,lab)
            lim=(-.72,.38) if zoom else (-1.05,.68)
            ticks=[-40,-20,0,25] if zoom else [-50,-25,0,50]
            if legacy:
                lim=(-1.68,.92) if not zoom else (-1.06,.53)
                ticks=[-75,-50,0,100] if not zoom else [-60,-30,0,40]
            build_axis(fig,d,part,bottom,.119,lim,ticks,j==0,m==0,m==5,small=True)
    tex(fig,.023,.055,'●  Observed with 95% bout ranges',7.6,INK,True)
    tex(fig,.336,.055,'—  Individual fit',7.6,GREEN,True)
    tex(fig,.524,.055,'—  Control median and middle 50%',7.6,BLUE,True)
    tex(fig,.023,.022,'Each row uses the same trial screen. Open circles are excluded. Crosses mark gaps. Test 1–5 is fitted separately.',7.1,MUTED)
    return export(fig)


def main():
    start=r.START()
    assert __debug__ and Path.cwd()==v.root and r.STUDY.parent.resolve(strict=True)==r.STUDY.parent
    man=r.DATA/'manifest.json'
    assert v.sha(man)=='b0a2b5c86c3de2fdfcd6c84b2c9a01f0d3fb1d9794f5a66381a79f491a335689'
    meta=v.get(man)
    assert meta['status']=='complete' and all(v.sha(f)==h for f,h in meta['files'].items())
    assert all(v.sha(f)==h for f,h in meta['source_sha256'].items())
    styles,measures=v.style_review([])
    assert styles==meta['style_refs']
    ex=pd.read_csv(r.DATA/'examples.csv')
    files={}
    names=['Fish 7   ·   Delay','Fish 5   ·   Delay','Control 13   ·   Sparse Pre','Held-out control   ·   Unpaired']
    ids=[*meta['fixed_examples'],meta['control_example']]
    keys=['fish-7','fish-5','control-13','held-out-control']
    for i,(name,label,key) in enumerate(zip(ids,names,keys,strict=True)):
        frame=ex[ex.fish==name]
        assert len(frame)==540
        files[key+'.png']=overview(frame,label,i==2)
        files[key+'-methods.png']=gallery(frame,label,i==2)
        files[key+'-boundary.png']=gallery(frame,label,i==2,True)
    files['renderer.py']=Path(__file__).read_bytes()
    r.STUDY.mkdir()
    for f,b in files.items():
        (r.STUDY/f).write_bytes(b)
    rec=dict(status='complete',revision=r.RUN,chat=os.environ.get('CODEX_THREAD_ID'),head=v.git('rev-parse','HEAD'),
        command=sys.orig_argv,started_utc=start,completed_utc=r.START(),python=sys.version,matplotlib=matplotlib.__version__,
        source_manifest={str(man):v.sha(man)},files={str(r.STUDY/f):v.sha(r.STUDY/f) for f in files},
        identity=dict(zip(keys,ids)),style_refs=styles,reference_measurements=measures,
        style='Study layout after the P01 full view with nature-main. Green identifies the focal history regardless of group, blue other controls. Control 13 needs wider axes and lacks Pre support.',
        legend='Percent change from each immediate baseline, log-spaced axis. Dots and bars are the measured response and whole-bout 95% resampling limits. Open marks excluded. Crosses indicate gaps. In overviews green shading is pointwise walk uncertainty. The dashed purple sensitivity joins Training to early Test. Comparisons show the middle half of observed-position control curves in blue, not a significance threshold. Blocks and rolling use >=3 measured positions. See numerical rule.txt for support, matching, models and sensitivity checks.')
    (r.STUDY/'manifest.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    print(v.sha(r.STUDY/'manifest.json'),flush=True)


if __name__=='__main__':
    main()
