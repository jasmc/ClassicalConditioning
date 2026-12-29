"""Render the saved descriptive walks only. Run after retained_walk."""
from pathlib import Path
import io
import re
import sys

from scripts.paper.figure_03 import retained_walk as run
from scripts.paper.figure_03.show_vigor_reconstruction import NAVY, GREEN, MUTED, BG, tex
import numpy as np
import pandas as pd
from PIL import Image

v, r, DATA = run.v, run.r, run.DATA
VERSION=run.RUN.removesuffix('v01')+'v02'
VIEW=run.VIEW.parent/VERSION
FISH = '#004D3B'
AMBER = '#B45C00'
PEER = '#245EA1'
GRAY = '#788897'
GAPS = '#8B5C73'
FULL = [(5,14,0,'Pre  ·  CS',[5,10,14]),(15,64,14,'Training',[1,10,20,30,40,50]),
        (65,69,64,'Test 1–5',[1,5]),(70,94,64,'Test 6–30',[6,10,15,20,25,30])]
DETAIL = [(10,14,0,'Late Pre',[10,11,12,13,14]),(55,64,14,'Last ten Training cues',list(range(41,51))),
          (65,69,64,'First five Test cues',[1,2,3,4,5])]
LIMITS = (-.89,.59)
TICKS = [-50,-25,0,25,50]
PAGES = [('Delay',1,10),('Delay',11,19),('Control',1,8),('Control',9,15)]
LEGEND = """Every row is one fish. D = paired Delay, U = unpaired. Numbered anew by series,
recording day and recording within group, unrelated to codes in other studies. Activity-based
historical exclusions may select for better swimming support. No learner score or inclusion decision.
Vigor = cue minus immediate baseline median of log positive angular speeds in detected swimming,
pooling samples within each window. Percent ticks are 100 × expm1(log contrast). Below zero
means slower swimming during the cue. A pause can leave vigor undefined. Trial numbers restart within
Training and Test. Pre uses original cue numbers. Independent walks by fish and segment. No
estimate is displayed at unsupported positions. Smoothing still shares information within a
segment across gaps. The fitted value at Test 1 uses only Tests 1–5. It is not a forecast.
Green line and band = fitted mean log contrast and pointwise 95% model interval. Dots and bars
are measurements and diagnostic 95% whole-bout resampling intervals. Orange marks fitted points with <10% of
valid time moving in either window. Gray crosses are measured values outside the fit (prior
shock or no usable SE). Ticks below indicate unavailable measurements. Triangles mark values
or bars beyond the common scale. Exact log values and reasons are in trials.csv.
Blue dots = median fitted log response among at least three other unpaired fish in the same
series with similar observed late Pre and support at this position. The focal fish is absent
throughout. Violet rings in the detail view omit the recording day too. Matching uses ≥3 CS10–14
measurements entering the walk and mean log difference ≤0.10. Descriptive only. No stability
screen, significance claim or group shrinkage. Late Pre guide is the focal mean of eligible
raw logs on those positions (≥3). Fit counts distinguish scheduled slots from evidence.
"""


def read():
    path = DATA/'manifest.json'
    meta = v.get(path)
    assert meta['status']=='complete' and meta['revision']==run.RUN
    assert v.sha(run.__file__)==meta['files']['producer.py']
    for name,h in meta['files'].items():
        assert v.sha(DATA/name)==h
    tables = [pd.read_csv(DATA/(k+'.csv')) for k in ('index','trials','references')]
    roster,trials,refs = tables
    assert set(roster.label)==set(trials.label)==set(refs.label)
    for mode,g in refs.groupby('mode'):
        col = g.set_index(['label','trial'],verify_integrity=True)['median']
        trials = trials.join(col.rename(mode),on=['label','trial'])
    return roster,trials,{str(path):v.sha(path)}


def label(fig,x,y,s,size=9,color=NAVY,bold=False,align='left'):
    tex(fig,x,y,s,size,color,bold,align)


def key(fig,y,compact):
    from matplotlib.lines import Line2D
    items=[('o',FISH,'Observed',.038),('o',AMBER,'Under 10% moving',.163),
           ('x',GRAY,'Measured, unused',.329),('|',GAPS,'Missing',.492),
           ('-',GREEN,'Walk and 95% band',.596),('o',PEER,'Matched controls',.79)]
    for sym,color,title,x in items:
        line = sym=='-'
        fig.add_artist(Line2D([x,x+.017] if line else [x+.008],[y]*(2 if line else 1),
                   transform=fig.transFigure,marker=None if line else sym,markersize=5,
                   color=color,lw=2,ls='-' if line else 'None'))
        label(fig,x+.023,y,title,9 if compact else 8.6,color,True)


def panel(ax,z,part,small,first,ticks,zoom=False):
    a,b,start,name,xt = part
    d = z.loc[a:b]
    x = d.index.to_numpy()-start
    ax.set_facecolor(BG if a in (5,10,65) else '#FAFBFC')
    ax.set_xlim(x.min()-.55,x.max()+.55)
    ax.set_ylim(*LIMITS)
    values = [-50,0,50] if small else TICKS
    ax.set_yticks(np.log1p(np.array(values)/100),labels=[f'{i:+}%' if i else '0%' for i in values])
    ax.set_xticks(xt)
    ax.tick_params(length=0,labelsize=7.6 if small else 8,colors=MUTED,
                   labelleft=first,labelbottom=ticks,pad=3)
    ax.tick_params(axis='x',pad=6 if small else 9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0,color='#94A7B3',lw=.8,zorder=1)
    if a==15:
        ax.axvspan(40.5,50.5,color='#E6EEF1',lw=0)
        ax.axvline(45.5,color='#91A5B0',ls=':',lw=.7)
    if a==70:
        ax.axvspan(20.5,30.5,color='#E6EEF1',lw=0)
    if zoom:
        pre = z.loc[10:14,'use']
        if pre.count()>=3:
            ax.axhline(pre.mean(),color=NAVY,lw=1,ls=(0,(3,2)))
    lo,hi = LIMITS
    used = d.use.notna()
    visible = d.raw.notna()
    if not small:
        assert d.walk.dropna().between(lo,hi).all()
        assert d.lower.dropna().ge(lo).all() and d.upper.dropna().le(hi).all()
    # Vertical interval segments are drawn individually to keep asymmetric limits intact.
    ax.vlines(x,d.low.clip(lo,hi),d.high.clip(lo,hi),lw=.65 if small else .9,
              colors=np.where(used,'#79968E','#A7B3BC'),alpha=.8,zorder=1.5)
    ax.fill_between(x,d.lower,d.upper,color='#8BD0B1',alpha=.5,lw=0)
    ax.plot(x,d.walk,lw=1.45 if small else 2,color=GREEN,zorder=3,marker='o',ms=2)
    ax.scatter(x,d.inclusive,s=5 if small else 12,c=PEER,lw=0,zorder=3.1)
    if zoom:
        ax.scatter(x,d.other_days,s=40,facecolors='none',edgecolors='#875699',lw=1,zorder=3.2)
    y = d.raw.clip(lo,hi)
    for mask,c in [(used & ~d.low_motion,FISH),(used & d.low_motion,AMBER)]:
        ax.scatter(x[mask],y[mask],s=11 if small else 22,c=c,edgecolors='white',lw=.55,zorder=5)
    excluded = visible & ~used
    ax.scatter(x[excluded],y[excluded],marker='x',s=12 if small else 22,c=GRAY,lw=.9,zorder=4)
    ax.scatter(x[~visible],np.full((~visible).sum(),-.047 if small else -.041),transform=ax.get_xaxis_transform(),
               clip_on=False,marker='|',s=13 if small else 24,color=GAPS,lw=1)
    for out,level,marker in [(d.high.gt(hi)|d.raw.gt(hi),hi,'^'),(d.low.lt(lo)|d.raw.lt(lo),lo,'v')]:
        ax.scatter(x[out],np.full(out.sum(),level),c=GRAY,marker=marker,s=10 if small else 16,
                   clip_on=False,zorder=6,lw=0)
    if d.walk.isna().all():
        ax.text(.5,.91,'No fit',transform=ax.transAxes,ha='center',va='top',color=MUTED,fontsize=8)
    if not small and name=='First five Test cues':
        assert d.index.tolist()==list(range(65,70))
    return int(used.sum())


def row(fig,z,bottom,height,small=False,heading=True,ticks=True,zoom=False):
    parts = DETAIL if zoom else FULL
    area = [(.078,.217),(.318,.36),(.701,.268)] if zoom else (
        [(.105,.114),(.23,.397),(.641,.086),(.739,.233)] if small else
        [(.078,.126),(.216,.407),(.637,.086),(.736,.233)])
    count=0
    for j,(part,(x,width)) in enumerate(zip(parts,area,strict=True)):
        if heading:
            label(fig,x,bottom+height+(.014 if small else .023),part[3],9.2 if small else 10,NAVY,True)
        ax=fig.add_axes([x,bottom,width,height])
        count+=panel(ax,z,part,small,j==0,ticks,zoom)
    if not zoom:
        assert count==z.walk.count()


def detail(rec,z):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(12,6.15),facecolor='white')
    arm = 'Paired Delay' if rec.label.startswith('D') else 'Unpaired control'
    label(fig,.033,.95,f'{rec.label}    {arm}    ·    {rec.series}',16,NAVY,True)
    label(fig,.97,.95,'Swimming vigor during the cue relative to the preceding baseline',10,MUTED,False,'right')
    key(fig,.882,False)
    row(fig,z,.494,.305)
    row(fig,z,.153,.232,zoom=True)
    label(fig,.034,.064,'Bars show 95% bout resampling intervals. The green band shows uncertainty in the fit. Triangles mark values beyond the scale.',8.8)
    ref = f'{rec.inclusive} matches ({rec.other_days} on other days)' if rec.inclusive>=3 else f'{rec.inclusive} matches (too few for blue)'
    label(fig,.034,.028,f'{rec.usable}/90 used    •    {ref}    •    Blue needs 3 per cue. Purple excludes that day. Dashes mark late Pre. Test 1 fit uses Tests 1–5.',8.6,MUTED)
    return fig


def sheet(frame,trials,arm,page):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(13.5,14),facecolor='white')
    label(fig,.024,.971,('Paired Delay' if arm=='Delay' else 'Unpaired controls')+'    /    '+frame.index[0]+' – '+frame.index[-1],16,NAVY,True)
    label(fig,.972,.971,'Cue vigor relative to immediate baseline     •     '+str(page)+' / 4',11,MUTED,False,'right')
    key(fig,.94,True)
    label(fig,.02,.909,'Fish',9.2,NAVY,True)
    dy=.828/len(frame)
    for i,rec in enumerate(frame.reset_index().itertuples()):
        z=trials.loc[trials.label.eq(rec.label)].set_index('trial')
        y=.897-(i+1)*dy+.013
        h=dy-.019
        label(fig,.02,y+.72*h,rec.label,11,NAVY,True)
        label(fig,.02,y+.41*h,str(rec.series),8,MUTED)
        label(fig,.02,y+.13*h,f'{rec.usable}/90',8,MUTED)
        row(fig,z,y,h,True,i==0,i==len(frame)-1)
    label(fig,.022,.041,'Counts show trials used. Bars show 95% bout resampling intervals. Triangles mark clipped values. The walk restarts at each panel and breaks at missing trials.',9)
    label(fig,.022,.019,'Shaded regions mark Training 41–50 and Test 21–30. Blue shows the median of at least three other unpaired fish matched on series and late Pre at each trial.',9,MUTED)
    return fig


def png(fig,dpi):
    import matplotlib.pyplot as plt
    out=io.BytesIO()
    fig.savefig(out,format='png',dpi=dpi,facecolor='white')
    plt.close(fig)
    with Image.open(out) as im:
        im.verify()
    return out.getvalue()


def verify(files,meta):
    """Read-only replay of the archived drawing, apart from PDF creation time."""
    # Compare the native file bytes before comparing with the replay.
    record=v.get(VIEW/'manifest.json')
    assert record['status']=='complete' and record['revision']==VERSION
    assert record['source_manifest']==meta['source_manifest']
    for key in ('style_refs','reference_measurements','order','pages','legend','versions'):
        assert record[key]==run.json.loads(run.json.dumps(meta[key])),key
    for key,h in record['source_sha256'].items():
        if Path(key)==Path(__file__):
            assert h==record['files']['renderer.py']
        else:
            assert v.sha(key)==h
    assert set(files)==set(record['files'])-{'renderer.py'}
    for name,h in record['files'].items():
        path=VIEW/name
        assert v.sha(path)==h
        if name=='renderer.py':
            continue
        saved=path.read_bytes()
        new=files[name]
        if name.endswith('.pdf'):
            date=rb'/CreationDate \(D:[0-9]{14}'
            assert len(re.findall(date,saved))==len(re.findall(date,new))==1
            saved=re.sub(date,b'',saved)
            new=re.sub(date,b'',new)
        assert saved==new,name
        if name.endswith('.png'):
            with Image.open(path) as im:
                im.load()
                assert min(im.size)>950
    print('Replay verified',len(files),'artifacts',v.sha(VIEW/'manifest.json'))


def archive(files,meta):
    """Use a fresh study revision without relabeling its numerical parent."""
    assert VIEW.name==VERSION and not VIEW.exists()
    VIEW.mkdir()
    for name,payload in files.items():
        path=VIEW/name
        with path.open('xb') as f:
            f.write(payload)
        assert path.read_bytes()==payload
    record=dict(meta,files={key:v.sha(VIEW/key) for key in files},
                elapsed_end=r.START(),status='complete',revision=VERSION)
    with (VIEW/'manifest.json').open('x',encoding='utf8') as f:
        run.json.dump(record,f,indent=2)
    assert v.get(VIEW/'manifest.json')==record
    print(VIEW,v.sha(VIEW/'manifest.json'),flush=True)


def render(replay=False):
    import matplotlib
    meta=run.base()
    meta['numerical_revision']=DATA.name
    assert VIEW.exists()==replay and VIEW.parent.resolve(strict=True)==VIEW.parent
    meta['source_sha256'][str(Path(run.__file__))]=v.sha(run.__file__)
    roster,trials,source=read()
    paths=[]
    styles,measures=v.style_review(paths)
    assert styles==v.get(r.DATA/'manifest.json')['style_refs']
    from matplotlib.backends.backend_pdf import PdfPages
    files,ids={},[]
    pdf=io.BytesIO()
    with PdfPages(pdf,metadata={'Title':'Cue vigor across trials | Delay and unpaired controls'}) as pages:
        for i,(arm,first,last) in enumerate(PAGES,1):
            frame=roster[roster.condition.eq(arm)].set_index('label').iloc[first-1:last]
            ids.extend(frame.index)
            fig=sheet(frame,trials,arm,i)
            pages.savefig(fig)
            files['page-'+str(i)+'.png']=png(fig,155)
    assert ids==roster.label.tolist() and len(ids)==len(set(ids))==34
    files['all-fish.pdf']=pdf.getvalue()
    for rec in roster.itertuples():
        z=trials.loc[trials.label.eq(rec.label)].set_index('trial')
        files[rec.label+'.png']=png(detail(rec,z),165)
    meta.update(source_manifest=source,style_refs=styles,reference_measurements=measures,
        versions={**meta['versions'],'matplotlib':matplotlib.__version__},legend=LEGEND,order=ids,
        pages=[list(x) for x in PAGES],style='Exploratory PNG and PDF. Nature-main theme and frozen 3 and 2:G references. Larger Arial, green focal fish, blue peers, enlarged Test 1–5 following the full trial study. Percent ticks on common log coordinates. No SVG identity comparison.')

    paths.append(v.root/'scripts/paper/figure_03/show_vigor_reconstruction.py')
    assert all(v.sha(k)==h for k,h in meta['source_sha256'].items())
    meta['source_sha256'].update({str(k):v.sha(k) for k in paths})
    assert all(v.sha(k)==h for k,h in source.items())
    meta=run.json.loads(run.json.dumps(meta))
    files['legend.txt']=LEGEND.encode()
    if replay:
        verify(files,meta)
    else:
        files['renderer.py']=Path(__file__).read_bytes()
        archive(files,meta)


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    render('--verify' in sys.argv)
