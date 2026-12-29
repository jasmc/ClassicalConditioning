"""Short atlas of every fish in the fixed-period vigor comparison. No fitting."""
import io
import json
import os
from pathlib import Path
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

from scripts.paper.figure_03 import delay_vigor_pipelines as study

p, r = study.p, study.r
DATA, VIEW = study.DATA, study.VIEW
PIN = '77e5fa3341642116c20bc1d1819d78eacf044eae6986ef23de1af95f0244af51'
NAMES = ['comparison','all-fish','delay','controls']
LABELS = ['Observed trials','Five-trial blocks','Rolling median','Gaussian walk','Fixed spline','Adaptive spline']
INK,GRAY,RULE = '#132F42','#4E6575','#C7D3DB'
PINK,BLUE,TEAL,GOLD = '#BB1F63','#006FAB','#067864','#B56403'
PURPLE,PALE = '#7049A2','#E7F5F0'
DIMS = (13,9.5)
DPI = 185
STYLES = {'Priority':(TEAL,'Both'),'Strong':('#3666AA','Test'),'Additional':(PURPLE,'Possible'),
          'Below rule':('#8798A3','Below'),'Unclassified':('#DCE4E9','Open')}


def read():
    path = DATA/'manifest.json'
    assert p.sha(path)==PIN and p.get(path)['status']=='complete'
    m = p.get(path)
    hashes = {str(path):PIN,**{str(DATA/k):h for k,h in m['files'].items()},
              **m['source_sha256'], **m['input_sha256']}
    assert all(p.sha(f)==h for f,h in hashes.items())
    paths = []
    styles, measurements = p.style_review(paths)
    paths += [p.root.parent/'Paper Figures/Recovery/Maintenance Records/repository-history'
              /'2026-12-16-figure-03-presentation-check/figure-03-assembly-visual-proof.png']
    hashes.update({str(f):p.sha(f) for f in paths})
    a = pd.read_csv(DATA/'decisions.csv').query("scenario=='Primary'")
    z = a[a.method.eq('Walk')].set_index('code',verify_integrity=True).sort_index()
    v = pd.read_csv(DATA/'review.csv').set_index('code',verify_integrity=True).sort_index()
    counts = pd.read_csv(DATA/'summary.csv').query("scenario=='Primary'").set_index(['group','method'])
    t = pd.read_csv(r.DATA/'trials.csv').query("scenario=='Main'")
    t = t.merge(z.reset_index()[['code','fish']],on='fish',validate='m:1').sort_values(['code','trial'])
    assert len(t)==6750 and set(z.index)==set(t.code) and v.index.equals(z.index)
    np.testing.assert_array_equal(t.trial,np.tile(np.arange(5,95),75))
    assert z[z.priority].index.tolist()==['P01','P02','P03','P04','P05']
    assert z.loc['P05','priority'] and v.loc['P05','Rolling']=='Strong'
    assert z.loc['U01','test_flag'] and z.loc['U01','gate']=='No convincing evidence'
    assert set(z.loc[z.priority,'series'])=={2022} and z[z.priority].day.nunique()==3
    for (arm, method),row in counts.iterrows():
        g = a[(a.method==method)&(a.group==arm)]
        assert row.priority==g.priority.sum() and row.assessed_both==g.both_eligible.sum()
        assert row.strong==g.result.eq('Strong').sum() and row.assessed==g.result.ne('Unclassified').sum()
        assert row.curve_pass==g.test_flag.sum() and row.curve_assessed==g.test_eligible.sum()
    return z,v,counts,t,hashes,styles,measurements


def txt(fig,x,y,s,size=10,color=INK,bold=False,align='left'):
    return fig.text(x,y,s,ha=align,va='center',family='Arial',fontsize=size,
                    color=color,weight='bold' if bold else 'normal')


def rect(fig,x,y,width,height,color):
    fig.add_artist(mpl.patches.Rectangle((x,y),width,height,transform=fig.transFigure,
                                        fc=color,ec='none',zorder=-2))


def start(num,title,subtitle):
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=DIMS,dpi=DPI,facecolor='white')
    txt(fig,.033,.966,'FIGURE 3     /     DELAY CONDITIONING                                          EXPLORATORY    •    29 DEC 2026',8.7,GRAY,True)
    txt(fig,.968,.966,f'{num}   /   4',9,GRAY,True,'right')
    txt(fig,.032,.919,title,19.5,INK,True)
    txt(fig,.033,.875,subtitle,10.6,GRAY)
    return fig


def overview(z,v,counts,t):
    fig=start(1,'Five Delay fish meet both checks with the Gaussian walk',
              'The same five qualify with direct observations, blocks and both splines. All five came from three days in 2022.')
    for x,title,sub in [(.036,'1    Curve alone','Level and drop in the lowest fifth'),
                        (.365,'2    Strong Test','Curve plus strict pooled check on Tests 1–3'),
                        (.69,'3    Shortlist','Strong Test plus support on Training 46–50')]:
        txt(fig,x,.812,title,12,TEAL,True)
        txt(fig,x,.779,sub,9.8,GRAY)
    cols=[.26,.375,.541,.656,.823,.933]
    rect(fig,.031,.697,.94,.045,'#EFF4F6')
    txt(fig,.041,.72,'Method',10,INK,True)
    for j,(xx,lab) in enumerate(zip([.317,.599,.878],['Curve alone','Strong Test','Shortlist'])):
        txt(fig,xx,.744,lab,9.4,GRAY,True,'center')
        for k,tag in enumerate(['Delay','Control']):
            txt(fig,cols[2*j+k],.714,tag,9.7,[PINK,BLUE][k],True,'center')
    for j, (method,name) in enumerate(zip(study.METHODS,LABELS,strict=True)):
        y=.674-.039*j
        if method=='Walk':
            rect(fig,.031,y-.018,.94,.037,PALE)
        txt(fig,.041,y,name,10.6,INK,method=='Walk')
        for k,arm in enumerate(['Delay','Control']):
            g=counts.loc[(arm,method)]
            for h,(n,m) in enumerate([('curve_pass','curve_assessed'),('strong','assessed'),('priority','assessed_both')]):
                txt(fig,cols[2*h+k],y,f'{g[n]:.0f} / {g[m]:.0f}',10.6,INK,h==2 or j==3,'center')
    txt(fig,.035,.438,'Counts are fish passing / fish assessable at that step, from 40 Delay and 35 controls. The pooled check alone passed 7/20 and 0/16.',9.35,GRAY)
    txt(fig,.035,.408,'The zero strong control count was already present before screening curves. It cannot establish the true false-positive rate.',9.35,GRAY)
    rect(fig,.034,.38,.933,.0012,RULE)
    txt(fig,.035,.35,'Three examples',12.6,INK,True)
    for x,color,label in [(.275,GRAY,'Observed with 95% resampling range'),(.604,TEAL,'Gaussian walk'),(.782,PURPLE,'Rolling median')]:
        rect(fig,x,.347,.023,.004,color)
        txt(fig,x+.031,.35,label,9.55,color,True)
    examples=[('P02','Delay 02','All six select it.'),
              ('P05','Delay 05','Rolling misses the Training check.'),
              ('U01','Control 01','Passes the curve check alone.')]
    for j,(code,name,descr) in enumerate(examples):
        left=.064+.316*j
        txt(fig,left,.303,name,10.6,PINK if j!=2 else BLUE,True)
        txt(fig,left,.276,descr,9.25,GRAY)
        ax=fig.add_axes([left,.119,.265,.132])
        frame=t[t.code.eq(code)].set_index('trial')
        for i,k in enumerate([10,60,65]):
            e=frame.loc[k:k+4]
            u=i*6+np.arange(5)
            if i==2:
                ax.axvspan(11.5,14.5,fc='#FCF1D7',lw=0)
            ax.vlines(u,p.pct(e.low.where(e.included)),p.pct(e.high.where(e.included)),lw=.68,color='#98A8B1',zorder=1)
            ax.scatter(u,p.pct(e.Observed),color=GRAY,s=11,zorder=3)
            for col,c,ls in [('Rolling',PURPLE,'--'),('Walk',TEAL,'-')]:
                ax.plot(u,p.pct(e[col]),lw=1.5,color=c,ls=ls,zorder=4,marker='.',ms=2.8)
        ax.axhline(0,color=GRAY,lw=.55,zorder=.6)
        ax.set_xlim(-.65,16.65)
        ex=frame.loc[[*range(10,15),*range(60,70)],['low','high','Walk','Rolling']]
        vals=p.pct(ex.to_numpy())
        assert np.nanmin(vals)>-55 and np.nanmax(vals)<75, (code,np.nanmin(vals),np.nanmax(vals))
        ax.set_ylim(-55,75)
        ax.set_xticks([2,8,14],['Pre 10–14','Train 46–50','Test 1–5'])
        ax.set_yticks([-40,0,40],['−40%','0','+40%'])
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(labelsize=8,colors=GRAY,width=.55,length=2.2)
    txt(fig,.035,.058,'Vigor change during the cue relative to immediate baseline. Gold marks Tests 1–3. Test fits use Tests 1–5, separately from Training.',9.4,GRAY)
    txt(fig,.035,.028,'Each check needs repeated observations below both late Pre and controls. The same data recur across methods. No labels have been adopted.',9.4,GRAY)
    return fig


def heat(z,v,t):
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
    fig=start(2,'Observed vigor across every scheduled cue',
              'One row per fish. Within each group, the walk shortlist comes first, followed by other Test results. Numbers apply only to this comparison.')
    cmap=LinearSegmentedColormap.from_list('vigor',['#005F68','#59B5A7','#FCFDFA','#F0A77D','#AD372E'])
    cmap.set_bad('#DFE4E9')
    norm=Normalize(vmin=-35,vmax=35,clip=True)
    for side,(arm,title) in enumerate([('Delay','Delay   /   40 fish'),('Control','Unpaired controls   /   35 fish')]):
        x=.056+.483*side
        txt(fig,x,.822,title,12,PINK if side==0 else BLUE,True)
        group=z.loc[z.group.eq(arm)]
        w=.334
        height=.626*len(group)/40
        bottom=.745-height
        mat=t[t.condition.eq(arm)].pivot(index='code',columns='trial',values='Observed').loc[group.index]
        assert list(mat.columns)==list(range(5,95))
        ax=fig.add_axes([x,bottom,w,height])
        ax.imshow(p.pct(mat.to_numpy()),aspect='auto',interpolation='nearest',cmap=cmap,norm=norm)
        ax.set_yticks(np.arange(len(group)),[c[1:] for c in group.index])
        ax.set_xticks([])
        ax.tick_params(length=0,pad=3,labelsize=7.6,colors=GRAY)
        ax.spines[:].set_visible(False)
        for k,(i,j,name) in enumerate([(0,10,'Pre'),(10,60,'Training'),(60,65,'1–5'),(65,90,'Test 6–30')]):
            txt(fig,x+w*(i+j)/180,.766,name,8.5,INK,True,'center')
            if k:
                ax.axvline(i-.5,color=INK,lw=.62)
        # One outcome strip per method, with the same ordering and fish IDs.
        sx=x+w+.013
        b=fig.add_axes([sx,bottom,.065,height])
        values=v.loc[group.index,study.METHODS].to_numpy()
        b.imshow([[to_rgba(STYLES[k][0]) for k in row] for row in values],
                 aspect='auto',interpolation='nearest')
        for j in range(1,6):
            b.axvline(j-.5,lw=.48,color='white')
        for j in range(1,len(group)):
            b.axhline(j-.5,lw=.38,color='white')
        b.set_axis_off()
        txt(fig,sx+.0325,.792,'Method',8.6,GRAY,True,'center')
        for j,k in enumerate('OBRWSA'):
            txt(fig,sx+.065*(j+.5)/6,.766,k,7.8,INK,True,'center')
        for i,code in enumerate(group.index):
            if z.at[code,'priority']:
                txt(fig,x-.024,.745-(i+.5)*.626/40,'•',9.4,TEAL,True,'center')
    grad=fig.add_axes([.546,.159,.178,.017])
    grad.imshow(np.linspace(-35,35,201)[None,:],aspect='auto',cmap=cmap,norm=norm)
    grad.set_axis_off()
    for x,label in [(.546,'−35%'),(.635,'0'),(.724,'+35%')]:
        txt(fig,x,.141,label,8.5,GRAY,False,'center')
    rect(fig,.759,.159,.019,.016,'#DFE4E9')
    txt(fig,.785,.167,'Unavailable or screened out',8.9,GRAY)
    for x,tag in zip([.034,.215,.405,.605,.786],['Shortlist','Strong Test, off list','Additional','Below rule','Unclassified']):
        key=list(STYLES)[int(np.argmin(abs(np.array([.034,.215,.405,.605,.786])-x)))]
        rect(fig,x,.079,.016,.018,STYLES[key][0])
        txt(fig,x+.023,.088,tag,9.25,INK,True)
    txt(fig,.033,.052,'O  Observed      B  Blocks      R  Rolling      W  Walk      S  Fixed spline      A  Adaptive spline          •   Teal dots identify the walk shortlist.',9.35,GRAY)
    txt(fig,.033,.025,'Colors saturate at ±35%. Pre starts at CS5. Training has 50 trials. The five narrow columns immediately after Training are Tests 1–5.',9.15,GRAY)
    return fig


def grid(z,v,t,arm):
    delay=arm=='Delay'
    group=z[z.group.eq(arm)]
    title='All 40 Delay fish' if delay else 'All 35 unpaired controls'
    fig=start(3 if delay else 4,title+'    /    Observations and fitted vigor',
              'Each plot spans Pre 5–14, Training 1–50 and Test 1–30. Shading marks late Pre, late Training and Tests 1–5.')
    for x,c,name in [(.034,PINK if delay else BLUE,'Observed'),(.176,TEAL,'Gaussian walk'),(.36,'#98A3B0','95% resampling range'),
                     (.581,GOLD,'Below 10% swimming'),(.793,'#6F7F8F','×   No bout range')]:
        rect(fig,x,.828,.018,.004,c)
        txt(fig,x+.025,.83,name,9.7,c if c!='#98A3B0' else GRAY,True)
    nrows = 10 if delay else 9
    step=.724/nrows
    for i, (code,row) in enumerate(group.iterrows()):
        x=.064+.236*(i%4)
        top=.784-step*(i//4)
        bottom=top-step*.81
        width=.199
        rec=t[t.code.eq(code)]
        ax=fig.add_axes([x,bottom,width,step*.76])
        ax.set_ylim(-.72,.72)
        ax.set_xlim(4,95)
        for low,high in [(9.5,14.5),(59.5,64.5),(64.5,69.5)]:
            ax.axvspan(low,high,fc='#F3EBD4',lw=0)
        ax.axhline(0,color='#9CA9B4',lw=.47)
        for pos in [14.5,64.5]:
            ax.axvline(pos,color='#798891',lw=.5)
        ax.set_xticks([])
        ax.set_yticks([-.693147,0,.693147])
        ax.tick_params(length=0,pad=1.5,colors=GRAY,labelsize=6.4)
        ax.set_yticklabels(['−50','0','+100'] if i%4==0 else [])
        ax.spines[:].set_visible(False)
        col=PINK if delay else BLUE
        use=rec.included
        point=rec.loc[use]
        ax.vlines(point.trial,point.low,point.high,lw=.46,color='#AEBBC4',zorder=1)
        scant=(rec.baseline_fraction<.10)|(rec.response_fraction<.10)
        for small,c in [(False,col),(True,GOLD)]:
            q=rec.loc[use & (scant==small)]
            ax.scatter(q.trial,np.clip(q.raw,-.68,.68),s=4,fc=c,lw=0,zorder=3)
        uncertain=rec.loc[rec.raw.notna() & rec.se.isna() & (~rec.phase.eq('Training') | rec.lag_s.ge(30))]
        ax.scatter(uncertain.trial,np.clip(uncertain.raw,-.68,.68),s=6,marker='x',lw=.57,color='#6F7F8F',zorder=3)
        for phase in r.PHASES:
            block=rec[rec.phase.eq(phase)]
            ax.plot(block.trial,block.Walk,color=TEAL,lw=1.03,zorder=4)
        tag=v.loc[code,'Walk']
        color,label=STYLES[tag]
        txt(fig,x-.004,top+.004,code[1:]+'    '+str(row.series),7.8,INK,True)
        txt(fig,x+width,top+.004,{'Both':'Shortlist','Test':'Strong Test','Open':'Unclassified',
                                 'Possible':'Additional','Below':'Below rule'}[label],7.7,
            color if label in ('Both','Test','Possible') else GRAY,True,'right')
    if not delay:
        txt(fig,.794,.121,'Same rule for every fish',10.3,INK,True)
        txt(fig,.794,.095,'Each control is held out of its own reference.',8.1,GRAY)
    txt(fig,.034,.051,'Vertical axis shows % change in vigor on a log ratio scale. Values and bars extending beyond the display are capped. Empty slots provide no evidence.',9.25,GRAY)
    txt(fig,.034,.024,'Amber points have less than 10% swimming in either window. Crosses are shown for context. Training screens use a provisional 30 s from prior US onset to CS.',9.25,GRAY)
    return fig


def render():
    z,v,counts,t,hashes,styles,measurements=read()
    import matplotlib.pyplot as plt
    pages=[]
    for maker in [lambda:overview(z,v,counts,t),lambda:heat(z,v,t),
                  lambda:grid(z,v,t,'Delay'),lambda:grid(z,v,t,'Control')]:
        fig=maker()
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for item in fig.texts:
            box=item.get_window_extent(renderer)
            assert min(box.x0,box.y0)>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,item.get_text()
        buf=io.BytesIO()
        fig.savefig(buf,format='png',dpi=DPI,facecolor='white')
        pages.append(buf.getvalue())
        plt.close(fig)
    return pages,hashes,styles,measurements


def package(pages):
    # PDF assembly and independent in-memory rendering, only after analytical work.
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    import reportlab
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    import pypdf
    import pypdfium2 as pdfium
    pdf=io.BytesIO()
    w,h=(size*72 for size in DIMS)
    c=canvas.Canvas(pdf,pagesize=(w,h),pageCompression=1)
    c.setTitle('Figure 3  |  Delay vigor across trials')
    c.setAuthor('Analysis + Paper')
    for title,raw in zip(['Comparison','All fish','Delay','Unpaired controls'],pages,strict=True):
        c.bookmarkPage(title)
        c.addOutlineEntry(title,title,0)
        c.drawImage(ImageReader(io.BytesIO(raw)),0,0,width=w,height=h)
        c.showPage()
    c.save()
    content=pdf.getvalue()
    doc=pypdf.PdfReader(io.BytesIO(content))
    assert len(doc.pages)==4
    with pdfium.PdfDocument(content) as document:
        for i,raw in enumerate(pages):
            page=document[i]
            im=page.render(scale=1).to_pil().convert('RGB')
            ref=Image.open(io.BytesIO(raw)).convert('RGB').resize(im.size)
            assert np.abs(np.asarray(im,dtype=float)-np.asarray(ref,dtype=float)).mean()<10
            page.close()
    return content,dict(reportlab=reportlab.Version,pypdf=pypdf.__version__,pdfium=str(pdfium.version.PYPDFIUM_INFO))


def main():
    start=r.START()
    assert __debug__ and Path.cwd()==p.root and VIEW.parent.resolve(strict=True)==VIEW.parent and not VIEW.exists()
    pages,hashes,styles,measurements=render()
    pdf,versions=package(pages)
    assets={name+'.png':content for name,content in zip(NAMES,pages,strict=True)}
    assets['vigor-across-trials.pdf']=pdf
    fmt=dict(revision=study.RUN,head=p.git('rev-parse','HEAD'),chat=os.environ['CODEX_THREAD_ID'],
             started_utc=start,command=sys.orig_argv,source_sha256={str(Path(__file__)):p.sha(__file__)},
             versions=dict(python=sys.version.split()[0],matplotlib=mpl.__version__,**versions),
             data_manifest=str(DATA/'manifest.json'),data_sha256=PIN,style_refs=styles,
             reference_measurements=measurements,plot_inputs={k:h for k,h in hashes.items()
                 if k.endswith(('trials.csv','controls.csv','visual-proof.png'))},
             legend='Four-page descriptive atlas. Methods, filters, masks and outcome levels in numerical rule and synthesis. Display numbers local within each arm and sorted by walk Test result, priority within result, then pooled tail. Examples chosen to show agreement and disagreement. Percent scale in examples, fixed log ratio axis on small multiples. Missing slots left blank. Drawing limits on grid are ±0.72 log units, points beyond ±0.68 clipped to that edge. Map saturates at ±35%.',
             size_inches=DIMS,dpi=DPI,profile='nature-main, larger comparison layout, Arial, dark pink and blue by arm, green for walk, purple for rolling, amber for low swimming. No state publication.')
    json.dumps(fmt,allow_nan=False)
    assert all(p.sha(f)==h for f,h in hashes.items())
    VIEW.mkdir()
    for name,payload in assets.items():
        with (VIEW/name).open('xb') as f:
            f.write(payload)
        assert (VIEW/name).read_bytes()==payload
    fmt.update(status='complete',completed_utc=r.START(),files={name:p.sha(VIEW/name) for name in assets})
    with (VIEW/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(fmt,f,indent=1,ensure_ascii=False,allow_nan=False)
    assert p.get(VIEW/'manifest.json')==json.loads(json.dumps(fmt))
    print(VIEW.name, p.sha(VIEW/'manifest.json'),len(pdf))


if __name__=='__main__':
    main()
