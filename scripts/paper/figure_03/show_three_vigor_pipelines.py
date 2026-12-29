"""One-sheet diagnostic of four exploratory cases. Never publish to figure state."""
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from scripts.paper.figure_03 import three_vigor_pipelines as t

p, r = t.p, t.r
DATA, VIEW = t.DATA, t.VIEW
PIN = 'be323c54075314284494dfa0cc7fe81806d5e6bf885ae0fb0c704bae6d821f28'
INK,MUTE,BLUE,PINK,TEAL,PURPLE,AMBER = '#162C40','#475E70','#006FAB','#BB1F63','#02795E','#7752AA','#B45C00'
LEGEND = """Diagnostic only. Original within-arm codes, sorted neither by effect nor by cohort status here.
All 90 scheduled trials, numbered within phase. Cue minus immediate baseline median of log positive
in-bout angular speed, on a log axis labelled 100*(exp(response)-1). Dot and central 95% resampling
interval for usable contrasts, amber for <10% movement on either side. Gray crosses have a measured
contrast outside the main screen. Gray ticks below mark absent contrasts. Lines and shading show
the posterior mean and marginal 95% credible interval for the fish's Gaussian walk including internal
gaps. Separate fits per Pre, Training, Tests 1-5 and Tests 6-30. Gaps never count as observations.
Five-slot medians appear across the block with >=3 usable points. Reference median and interquartile
range use measured slots in the same-year control walks after setting aside either historical flag,
with at least three controls per slot. This common descriptive context differs from the classifiers'
matched and pooled references. Scales differ between the top and bottom pair. A downward triangle
marks one truncated lower interval for 08. Gray panels show the proposed final ten Training and
first ten Test positions. Bold underlines show late Pre, final five Training and first five Test.
No decisions about whole fish or threshold adoption."""
PARTS = [(5,14,4,'Pre',[1,5,10],.133),(15,54,14,'Training',[1,10,20,30,40],.283),
         (55,64,14,'Late Training',[41,45,50],.135),(65,74,64,'Early Test',[1,5,10],.135),
         (75,94,64,'Later Test',[11,15,20,25,30],.155)]


def text(fig,x,y,s,size=9,color=INK,bold=False,ha='left'):
    fig.text(x,y,s,fontsize=size,color=color,va='center',ha=ha,weight='bold' if bold else 'normal')


def drawing(frame):
    fig = plt.figure(figsize=(14,9.3),facecolor='white')
    text(fig,.023,.961,'Vigor during the cue relative to baseline',16,INK,True)
    text(fig,.977,.961,'Delay   /   individual trials     •     exploratory review',10,MUTE,False,'right')
    labels = [('o',PINK,'Measured',.025),('o',AMBER,'Under 10% swimming',.139),
              ('x',MUTE,'Unused contrast',.301),('-',PURPLE,'Five-trial median',.445),
              ('-',TEAL,'Random walk  ·  95% band',.602),('-',BLUE,'Controls  ·  middle 50%',.79)]
    for sym,color,label,x in labels:
        line = sym=='-'
        fig.add_artist(Line2D([x,x+.019] if line else [x+.009],[.912]* (2 if line else 1),
                   transform=fig.transFigure,marker=None if line else sym,markersize=5,
                   color=color,lw=2,ls='-' if line else 'None'))
        text(fig,x+.025,.912,label,9,color,True)
    text(fig,.021,.856,'Delay ID',9,MUTE,True)
    assert frame.loc[frame.code.eq('P08') & frame.included & frame.low.lt(-.77),'trial'].tolist()==[75]
    for i,code in enumerate(t.TARGETS):
        row = frame.loc[frame.code.eq(code)].set_index('trial')
        y0 = .670-.180*i
        limits = (-.77,.62) if i<2 else (-1.60,1.10)
        values = [-40,-20,0,25,60] if i<2 else [-75,-50,0,50,150]
        text(fig,.021,y0+.106,code[1:],17,INK,True)
        text(fig,.021,y0+.076,str(row.series.iloc[0]),9,MUTE)
        text(fig,.021,y0+.043,['Both lists','Unlisted','Unlisted','2022 list'][i],8.3,
             AMBER if row.historical.iloc[0] else MUTE,True)
        x0 = .118
        for j,(lo,hi,base,title,ticks,width) in enumerate(PARTS):
            ax = fig.add_axes([x0,y0,width,.148])
            z = row.loc[lo:hi].copy()
            z.index = z.index-base
            x = z.index.to_numpy()
            if i==0:
                text(fig,x0+width/2,.856,title,10.6,INK,True,'center')
            ax.set_facecolor('#F2F5F7' if j in (2,3) else 'white')
            ax.set_xlim(x[0]-.58,x[-1]+.58)
            ax.set_ylim(*limits)
            ax.set_xticks(ticks)
            ax.set_yticks(np.log1p(np.array(values)/100),labels=[f'{v:+d}%' if v else '0' for v in values])
            ax.tick_params(length=0,labelleft=j==0,labelbottom=i==3,labelsize=8,colors=MUTE,pad=4)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.axhline(0,color='#8698A3',lw=.72,ls=(0,(3,2)))
            for _,g in z.groupby('phase',sort=False):
                xx = g.index.to_numpy()
                for y,a,b,c in [('median','q25','q75',BLUE),('walk_mid','walk_low','walk_high',TEAL)]:
                    ax.fill_between(xx,g[a],g[b],color=c,alpha=.145,lw=0)
                    ax.plot(xx,g[y],color=c,lw=1.45 if c==TEAL else 1.1,zorder=3)
            for left in range(x[0],x[-1]+1,5):
                group = z.loc[left:left+4]
                vals = group.Blocks.dropna()
                if len(vals):
                    assert len(vals)>=3 and np.allclose(vals,group.Observed.median())
                    ax.plot([left-.33,left+4.33],[vals.iloc[0]]*2,color=PURPLE,lw=1.4,zorder=3)
            ok = z.included
            assert np.isfinite(z.loc[ok,['low','high']]).all().all()
            assert z.raw.dropna().between(*limits).all() and (z.high[ok]<limits[1]).all()
            crop = ok & z.low.lt(limits[0])
            assert not crop.any() or (code=='P08' and crop.sum()==1)
            ax.vlines(x[ok],z.low[ok],z.high[ok],lw=.86,color='#8B98A5',zorder=2)
            ax.scatter(x[crop],np.full(crop.sum(),limits[0]+.018),s=16,color=MUTE,marker='v',zorder=5)
            ax.scatter(x[ok],z.raw[ok],s=17,c=np.where(z.short_swim[ok],AMBER,PINK),
                       edgecolor='white',linewidth=.45,zorder=5)
            ax.scatter(x[~ok],z.raw[~ok],s=14,c=MUTE,marker='x',linewidth=.85,zorder=4)
            missing = z.raw.isna()
            ax.scatter(x[missing],np.full(missing.sum(),.038),s=11,marker='|',c='#798A96',
                       transform=ax.get_xaxis_transform(),linewidth=.8)
            if j in (0,2,3):
                left = [6,0,46,1][j]
                ax.plot([left-.4,left+4.4],[-.016]*2,color=INK,lw=1.3,
                        transform=ax.get_xaxis_transform(),clip_on=False)
            x0 += width+.009
    text(fig,.023,.076,'Bars show 95% bout resampling intervals. Gray ticks mark missing contrasts. The triangle marks one interval extending below the axis. Scales change after 09.',9,MUTE)
    text(fig,.023,.048,'Underlines mark five-trial windows. Blue uses same-year controls on neither list, with at least three per trial. Formal decisions use separate matched references.',9,MUTE)
    out = io.BytesIO()
    fig.savefig(out,format='png',dpi=215,facecolor='white')
    plt.close(fig)
    return out.getvalue()


def render(publish=False):
    assert Path.cwd()==p.root and __debug__
    start = r.START()
    man = DATA/'manifest.json'
    assert p.sha(man)==PIN
    m = p.get(man)
    assert m['status']=='complete' and m['revision']==t.RUN
    assert all(p.sha(DATA/name)==v for name,v in m['files'].items())
    assert all(p.sha(k)==v for k,v in m['source_sha256'].items())
    refs = []
    style,measurements = p.style_review(refs)
    source = {str(k):p.sha(k) for k in [Path(__file__),Path(t.__file__),Path(p.__file__)]}
    inputs = {str(k):p.sha(k) for k in [man,*refs]}
    frame = pd.read_csv(DATA/'cases.csv')
    assert frame.groupby('code').size().eq(90).all()
    result = drawing(frame)
    if publish:
        assert VIEW.parent.resolve(strict=True)==VIEW.parent and not VIEW.exists()
        assert all(p.sha(k)==v for k,v in {**source,**inputs}.items())
        VIEW.mkdir()
        path = VIEW/'four-fish.png'
        path.write_bytes(result)
        assert path.read_bytes()==result
        with Image.open(path) as image:
            image.verify()
        m = dict(revision=t.RUN,status='complete',started_utc=start,completed_utc=r.START(),
                 command=sys.orig_argv,chat=os.environ.get('CODEX_THREAD_ID'),head=p.git('rev-parse','HEAD'),
                 source_sha256=source,input_sha256=inputs,legend=LEGEND,style_refs=style,
                 reference_measurements=measurements,files={path.name:p.sha(path)},
                 differences='nature-main study with larger Arial labels, paired scales, colored intervals and split axes for trial detail.')
        (VIEW/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
        print(p.sha(VIEW/'manifest.json'))
    return result


if __name__=='__main__':
    render(True)
