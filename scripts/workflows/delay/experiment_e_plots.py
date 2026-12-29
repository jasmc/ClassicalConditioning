"""Plot measured experiment E responses. No change to Figure 2 populations or selections."""
import sys
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.theme import apply_theme, condition_color
from classical_conditioning.config.spaced_delay import SPECS, experiment_id
from scripts.paper.shared.frozen_style import reference, Snapshot, inspect_style
from scripts.workflows.delay import experiment_e_summary as stats
from scripts.workflows.delay.experiment_e_summary import TABLES, ARMS, PHASES
from scripts.workflows.delay.experiment_e_bins import (
    sha, check, read, STUDY, PROJECT, CHAT, LEDGER, OUT, inputs, write_json_atomic, reference as fig2)

W,H = 183,170
PROFILE = load_presentation_profile('nature-main')
ST = PROFILE.contract['styles']
PAL = PROFILE.contract['colors']
CLR = {arm:condition_color(next(c for c in SPECS[experiment_id(1)].conditions
                               if c.condition_id==arm+'spacednopuromycin-1')) for arm in ARMS}
COLS = (19,102)
WIDTH = 66


def axes(fig,x,y,w,h,tag):
    a = fig.add_axes([x/W,1-(y+h)/H,w/W,h/H],gid=tag)
    a.spines[['right','top']].set_visible(False)
    a.tick_params(pad=2)
    return a


def label(fig,x,y,s,*,size=6,**kw):
    fig.text(x/W,1-y/H,s,fontsize=size,va='center',ha='center',**kw)


def letter(fig,x,y,s):
    style = ST['panel_letter']
    label(fig,x,y,s,size=style['font_size_pt'],weight=style['font_weight'])


def line_opts(name):
    style = ST[name]
    return dict(color=style['color'],lw=style['linewidth_pt'],ls=style.get('linestyle','solid'),
                zorder=style.get('zorder',3))


def heatmaps(fig,x,col,dose,heat,fish):
    cmap = mpl.colormaps[PAL['heatmap_cmap']].copy()
    cmap.set_bad(PAL['heatmap_missing'])
    for j,arm in enumerate(ARMS):
        left = x+j*35
        ns = fish.loc[fish.arm.eq(arm),'fish'].nunique()
        label(fig,left+15.5,10.5,f'{arm.title()} (n = {ns})',size=7)
        z = heat.loc[heat.arm.eq(arm)].pivot(index='display',columns='second',values='z')
        check(z.shape==(120,40) and list(z.columns)==list(range(-20,20)), 'heatmap grid')
        for k in (0,1):
            top = 14+k*24.75
            a = axes(fig,left,top,31,21.75,f'heat-{dose}-{arm}-B{k+1}')
            a.spines[['right','top']].set_visible(True)
            im = a.imshow(z.to_numpy()[k*60:(k+1)*60],extent=(-20,20,60,0),
                          interpolation='nearest',aspect='auto',cmap=cmap,vmin=-2,vmax=2)
            a.axvline(0,**line_opts('stimulus_cs_onset'))
            a.axvline(10,**line_opts('stimulus_cs_offset'))
            split = 30 if k else 10
            if k or arm=='delay':
                a.plot([9,9],[split,60],**line_opts('stimulus_us_expected'))
            a.axhline(split,**line_opts('heatmap_phase_separator'))
            ticks = [1,15,30,45,60] if k else [5,15,30,45,64]
            a.set_yticks(np.array(ticks)-(.5 if k else 4.5),ticks)
            a.tick_params(axis='y',labelleft=j==0,length=1.6)
            a.set_xticks([-20,0,20] if k else [])
            a.set_xlim(-20,20)
            a.set_ylim(60,0)
            if j==0:
                label(fig,left-9,top+10.875,f'Block {k+1} CS',rotation=90,size=7)
    label(fig,x+33,68,'Time from CS onset (s)',size=7)
    if col==1:
        cb = fig.add_axes([172/W,1-53/H,2.1/W,32/H])
        fig.colorbar(im,cax=cb,ticks=[-2,0,2])
        cb.tick_params(pad=1.6)
        label(fig,174.5,17.6,'Robust z',size=6)


def blocks(fig,x,dose,fish,show_y):
    a = axes(fig,x,79,WIDTH,26,f'phase-{dose}')
    a.axhline(0,color='black',lw=.5,zorder=0)
    ticks,labels = [],[]
    for j,arm in enumerate(ARMS):
        mat = fish.loc[fish.arm.eq(arm)].pivot(index='fish',columns='phase',values='value')
        vals = mat[list(PHASES)].to_numpy()
        xx = np.arange(3)+j*3.55
        ticks.extend(xx)
        labels.extend([f'{p}\n{n}' for p,n in zip(['PT','ET','LT'],np.isfinite(vals).sum(axis=0))])
        a.text(xx[1],.326,arm.title(),va='bottom',ha='center',fontsize=7)
        for rid,row in zip(mat.index,vals):
            a.plot(xx,row,'o-',color=CLR[arm],alpha=ST['fish_trajectory']['alpha'],
                   lw=ST['fish_trajectory']['linewidth_pt'],ms=2,mew=0,
                   gid=f'fish-{dose}-{arm}-{rid}',zorder=2)
        for xpos,points in zip(xx,vals.T):
            for sign,symbol in [(1,'^'),(-1,'v')]:
                n = np.count_nonzero(sign*points>.30)
                if n:
                    a.plot(xpos,sign*.285,symbol,ms=4,color=CLR[arm],mew=0,zorder=6)
                    if n>1:
                        a.text(xpos+.16,sign*.272,str(n),fontsize=6,va='center')
        q1,med,q3 = np.nanquantile(vals,[.25,.5,.75],axis=0)
        a.errorbar(xx,med,yerr=[med-q1,q3-med],color='black',fmt='o-',ms=2.3,
                   lw=ST['median_iqr']['linewidth_pt'],alpha=ST['median_iqr']['alpha'],
                   capsize=1.8,capthick=.9,zorder=5)
    a.set(xlim=(-.48,6.03),ylim=(-.3,.3),yticks=[-.3,-.15,0,.15,.3])
    a.set_xticks(ticks,labels)
    if show_y:
        a.set_ylabel('Δ log vigor')
    else:
        a.tick_params(labelleft=False)
    label(fig,x-2,109.5,'n',style='italic')


def curves(fig,x,col,dose,data):
    handles = [Line2D([0],[0],lw=1,color=CLR[a],label=a.title()) for a in ARMS]
    fig.legend(handles=handles,ncols=2,loc='center',bbox_to_anchor=((x+33)/W,1-117.1/H),
               handlelength=1.5,columnspacing=1.5,frameon=False)
    for k in (0,1):
        left = x+k*34.5
        a = axes(fig,left,124,31.5,24,f'curve-{dose}-B{k+1}')
        b = axes(fig,left,150,31.5,8.5,f'support-{dose}-B{k+1}')
        mid = 30 if k else 10
        for axis in (a,b):
            axis.set_xlim(0,60)
            axis.axvline(mid,**line_opts('phase_boundary'))
            if k:
                axis.tick_params(left=False,labelleft=False)
                axis.spines['left'].set_visible(False)
        a.set(ylim=(-.64,.66),yticks=[-.6,-.3,0,.3,.6],xticks=[])
        a.axhline(0,color='black',lw=.5,zorder=1)
        b.set(ylim=(0,17),yticks=[0,8,16])
        ticks = [1,15,30,45,60] if k else [5,20,35,50,64]
        b.set_xticks(np.array(ticks)-(.5 if k else 4.5),ticks)
        if not (k or col):
            a.set_ylabel('Δ log vigor')
            b.set_ylabel('Fish',fontsize=6)
        if col:
            for axis in (a,b):
                axis.tick_params(labelleft=False)
        for j,arm in enumerate(ARMS):
            f = data.loc[(data.arm==arm)&(data.block==k+1)].sort_values('cs')
            check(len(f)==60, 'trajectory order')
            xx = np.arange(60)+.5
            a.fill_between(xx,f.low.to_numpy(),f.high.to_numpy(),facecolor=CLR[arm],
                           alpha=ST['uncertainty_band']['alpha'],linewidth=0,zorder=2)
            a.plot(xx,f['median'],color=CLR[arm],lw=ST['summary_curve']['linewidth_pt'],
                   gid=f'median-{dose}-{arm}-B{k+1}',zorder=4)
            b.plot(xx,f.n,color=CLR[arm],lw=.6,gid=f'support-{dose}-{arm}-B{k+1}')
        names = ('Test','Retrain') if k else ('Pre','Train')
        for pos,s in zip([mid/2,(mid+60)/2],names):
            label(fig,left+pos*31.5/60,121.5,s)
        label(fig,left+15.75,166.4,f'Block {k+1} CS',size=7)

def draw(tables,margin):
    fish,curves_,heat = [tables[n] for n in ('fish','curves','heat')]
    fig = plt.figure(figsize=(W/25.4,H/25.4),layout='none')
    for col,dose in enumerate([0,5]):
        x = COLS[col]
        for j,y in enumerate([4,75,117]):
            letter(fig,x-15.5,y,'abcdef'[2*j+col])
        label(fig,x+33,4,['Untreated','Puromycin during training (5 mg/L)'][col],
              size=7,weight='bold')
        f = fish[(fish.mg_l==dose)&(fish.margin==margin)]
        c = curves_[(curves_.mg_l==dose)&(curves_.margin==margin)]
        heatmaps(fig,x,col,dose,heat[heat.mg_l==dose],f)
        blocks(fig,x,dose,f,col==0)
        curves(fig,x,col,dose,c)
    label(fig,180,118,'Eligibility pending' if margin else 'Zero-margin check  ·  Eligibility pending',
          rotation=90,color='#505050')
    return fig


def checked_tables():
    check(Path.cwd()==PROJECT and STUDY.resolve()==STUDY,'location')
    inputs()
    digest = sha(TABLES/'manifest.json')
    m = read(TABLES/'manifest.json',digest)
    check(m['producer']==sha(Path(stats.__file__)) and m['source']==LEDGER and
          m['bin_manifest']==sha(OUT/'manifest.json'),'provenance')
    loaded = {}
    for name,h in m['files'].items():
        p = TABLES/name
        check(sha(p)==h,name)
        loaded[p.stem] = pd.read_csv(p,float_precision='round_trip')
    return loaded,digest


def context():
    apply_theme(profile=PROFILE)
    mpl.rcParams.update({'svg.fonttype':'none','savefig.bbox':None,'svg.hashsalt':'E-20261229',
                         'pdf.fonttype':42,'figure.constrained_layout.use':False})


def preview():
    import base64,io
    tables,_ = checked_tables()
    with mpl.rc_context():
        context()
        fig = draw(tables,100)
        png = io.BytesIO()
        fig.savefig(png,format='png',dpi=180)
        print(base64.b64encode(png.getvalue()).decode())
        plt.close(fig)


LEGEND = """# Spaced Delay conditioning and long-term memory in experiment E

**Provisional observations.** The left column shows untreated fish. The right column shows fish exposed to 5 mg/L puromycin during training only. Assignment follows workbook 13. Blue indicates originally unpaired controls and pink indicates paired Delay fish. Both groups received paired retraining in Block 2. All 48 candidates have both recordings. Eligibility review remains open. Individual response and pulse flags remain in the [run ledger](<{ledger}>). These plots do not establish a treatment effect.

**a, b · Population responses.** Rows run from top to bottom within each recording. Block 1 shows CS 5–14 before training and CS 15–64 during spaced training. The four startup cues are omitted. Block 2 starts after swim priming and shows test CS 1–30 followed by retraining CS 31–60. White rules separate phases. The gap separates recording clocks and does not encode elapsed time. Green guides show cue onset and nominal offset. Violet marks expected paired US timing within training and retraining, including the reference time on catch trials.

Each one-second bin shows the median natural log of positive within-bout angular speed (rad/ms). Subtract each fish’s median across finite baseline bins from −15 to 0 s for that trial and average contributing fish equally. Subtract the pooled row’s baseline median and divide by its baseline median absolute deviation divided by 0.6744897501960817. Colour saturates at ±2 robust z units. Black indicates an undefined value.

**c, d · Five-cue summaries.** PT is late pre-training (Block 1 CS 10–14), ET is early test (Block 2 CS 1–5), and LT is late test (Block 2 CS 26–30). Each coloured point is the within-fish median of at least three defined trial responses. Thin lines join consecutive defined phases of the same fish. Triangles mark observations beyond ±0.30. All summaries retain the original values. Black points and whiskers show the median and interquartile range. The n below each phase counts contributing fish. PT and ET both have support in 12 untreated Delay fish and 9 controls, and 7 training-only Delay fish and 8 controls. A valid single phase remains visible even when the paired change is undefined.

**e, f · Responses by trial.** Curves show across-fish medians. Shading gives pointwise 95% percentile intervals from 5,000 within-group whole-fish draws (seed 10), using defined resamples. Lower traces count contributing fish at each cue. The horizontal axis restarts at each recording. All 30 test cues precede retraining. The expanded vertical scale includes the full intervals. No model fits, tests or significance marks are shown pending eligibility review.

**Measurement.** Δ log vigor is the difference between response and baseline medians of log positive within-bout angular speed on the 700 Hz capture grid. The main baseline spans [−15, −0.10) s relative to cue onset and the response spans [+0.10, E − 0.10) s. E is the logged paired US onset, or 9 s for unpaired and catch trials. A window with no positive samples leaves the response undefined. The separate zero-margin check uses [−15, 0) and [0, E). Heatmaps use identical one-second bins in both views.

**Unrelated pulses.** During Block 1 training, an unrelated US overlaps at least one measurement window in 70 of 1,125 defined untreated Control trials and 65 of 1,098 defined training-only Control trials, with denominators across both recordings. Trials are retained. The control traces can include these US responses. No overlap affects the three five-cue summaries. Priming, additional nonpaired pulses and paired retraining have separate timing.

[Fish summaries](<{fish}>) · [Trial curves and contributing counts](<{curves}>) · [Heatmap cells](<{heat}>) · [Trial data](<{trials}>)
"""


def main():
    tables,digest = checked_tables()
    snap = Snapshot([])
    refs = {s:reference(s,snap) for s in ['2:A','2:D','2:G']}
    fig2.inputs()
    for layout in ('main','alternative'):
        fig2.require_artwork(fig2.artwork(layout),layout)
        fig2.artwork(layout,'legend.md')
    check(not STUDY.exists(),'existing study')
    STUDY.mkdir(parents=True)
    name = 'experiment-E-vigor'
    evidence = dict(chat=CHAT,producer=sha(Path(__file__)),tables_sha256=digest,ledger=LEDGER,
                    figure2=fig2.ART_SHA,display=fig2.DISPLAY_SHA,reference=refs,files={},status='provisional',
                    command='python -B -m scripts.workflows.delay.experiment_e_plots',
                    profile=PROFILE.inputs,dimensions_mm=[W,H])
    with mpl.rc_context():
        context()
        for margin in (100,0):
            fig = draw(tables,margin)
            stem = name+('' if margin else '-zero-margin')
            for ext in ['png','svg','pdf']:
                path = STUDY/(stem+'.'+ext)
                fig.savefig(path,dpi=320,facecolor='white')
                evidence['files'][path.name] = sha(path)
            plt.close(fig)
    svg = (STUDY/(name+'.svg')).read_bytes()
    checks = {scope:inspect_style(svg,scope,snapshot=snap) for scope in refs}
    snap.check()
    legend = STUDY/(name+'-legend.md')
    legend.write_text(LEGEND.format(ledger=(stats.source.RUN/'analysis.json').as_uri(),
                      **{k:(TABLES/(k+'.csv')).as_uri() for k in tables}),encoding='utf-8')
    evidence['files'][legend.name]=sha(legend)
    evidence['style_checks']=checks
    write_json_atomic(STUDY/'manifest.json',evidence)
    print(STUDY,[(s,v['status']) for s,v in checks.items()])


if __name__=='__main__':
    if sys.argv[1:]==['--preview']:
        preview()
    else:
        main()
