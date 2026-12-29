"""Plot three independently computed cohorts on aligned windows, with no cross-cohort estimates."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.workflows.delay import untreated_summary as summary
from scripts.workflows.delay.untreated_summary import (
    DISPLAY,ROOT,PROJECT,CHAT,NOW,READ,SIZES,KEYS,PHASES,sha,need,write_json_atomic)
from scripts.workflows.delay.untreated_intake import STUDY
from scripts.workflows.delay.experiment_e_plots import (
    mpl,plt,Line2D,PROFILE,ST,PAL,CLR,context,fig2,axes,label,letter,line_opts,
    Snapshot,reference,inspect_style)

COLUMNS=[('E','Untreated E','Nov–Dec 2023'),('D','Untreated D','Oct–Nov 2023'),
         ('G','Untreated G','8–9 July 2024')]
X=(16,70,124)
WIDTH=46
STEM='untreated-delay-E-D-G'


def tables():
    need(PROJECT==Path.cwd() and STUDY.resolve()==STUDY,'location')
    m=READ(DISPLAY/'manifest.json')
    need(sha(Path(summary.__file__))==m['producer'] and m['E_figure']==summary.REF_SHA,'stale source')
    need(all(sha(Path(p))==h for p,h in m['inputs'].items()),'changed run')
    data={}
    for name,h in m['files'].items():
        p=DISPLAY/name
        need(sha(p)==h,name)
        data[p.stem]=pd.read_csv(p,float_precision='round_trip')
    summary.check_tables(data)
    original,_,_,digest=summary.previous()
    need(m['E_tables']==digest,'E reference')
    for key,t in original.items():
        pd.testing.assert_frame_equal(data[key].query("cohort=='E'").reset_index(drop=True),
                                      t.reset_index(drop=True),check_dtype=False,check_exact=True)
    late=data['flags'].query("cohort=='G' and fish=='20240709_01' and block==2")
    need(len(late)==24 and late.us.gt(15).all() and late.moving_frames_5s.eq(0).all()
         and late.valid_frames_5s.eq(3500).all(),'G late screen')
    p=data['pulses'].query("us>=5 and us<=7")
    july=p.loc[p.cohort.eq('G'),'duration_ms']
    need((july.min(),july.max())==(38,53) and p.loc[p.cohort.ne('G'),'duration_ms'].min()>53,
         'early pulse durations')
    return data


def heatmaps(fig,x,col,group,arms,table):
    cmap=mpl.colormaps[PAL['heatmap_cmap']].copy()
    cmap.set_bad(PAL['heatmap_missing'])
    for j,arm in enumerate(arms):
        left=x+(12.5 if len(arms)==1 else j*25)
        label(fig,left+10.5,13,f'{arm.title()} (n = {SIZES[group,arm]})',size=6)
        cell=table.loc[table.arm.eq(arm)].pivot(index='display',columns='second',values='z')
        need(cell.shape==(90,40) and list(cell.columns)==list(range(-20,20)),'heat dimensions')
        for k,(top,h,lo,hi) in enumerate([(16,28,0,60),(46.5,14,60,90)]):
            ax=axes(fig,left,top,21,h,f'heat-{group}-{arm}-B{k+1}')
            ax.spines[['right','top']].set_visible(True)
            im=ax.imshow(cell.to_numpy()[lo:hi],extent=(-20,20,hi-lo,0),interpolation='nearest',
                         aspect='auto',cmap=cmap,vmin=-2,vmax=2)
            ax.axvline(0,**line_opts('stimulus_cs_onset'))
            ax.axvline(10,**line_opts('stimulus_cs_offset'))
            if k==0:
                if arm=='delay':
                    ax.plot([9,9],[10,60],**line_opts('stimulus_us_expected'))
                ax.axhline(10,**line_opts('heatmap_phase_separator'))
            ticks=[1,15,30] if k else [5,15,30,45,64]
            ax.set_yticks(np.array(ticks)-(.5 if k else 4.5),ticks)
            ax.tick_params(axis='y',labelleft=j==0,length=1.6)
            ax.set_xticks([-20,0,20] if k else [])
            ax.set_xlim(-20,20)
            ax.set_ylim(hi-lo,0)
            if col==0 and j==0:
                label(fig,left-9,top+h/2,f'B{k+1} CS',rotation=90,size=7)
    label(fig,x+23,68,'Time from CS onset (s)',size=7)
    if col==2:
        cax=fig.add_axes([174/183,1-53/170,2/183,32/170])
        fig.colorbar(im,cax=cax,ticks=[-2,0,2])
        cax.tick_params(pad=1)
        label(fig,176,18,'Robust z')


def phase_plot(fig,x,col,group,arms,fish,limit):
    ax=axes(fig,x,79,WIDTH,25,f'phases-{group}')
    ax.axhline(0,color='black',lw=.5,zorder=0)
    ticks,labels=[],[]
    for j,arm in enumerate(arms):
        mat=fish.loc[fish.arm.eq(arm)].pivot(index='fish',columns='phase',values='value')
        vals=mat[list(PHASES)].to_numpy()
        xx=np.array([.65,2.775,4.9]) if len(arms)==1 else np.arange(3)+j*3.55
        ticks.extend(xx)
        labels.extend([f'{p}\n{n}' for p,n in zip(['PT','ET','LT'],np.isfinite(vals).sum(axis=0))])
        ax.text(xx[1],limit*1.075,arm.title(),va='bottom',ha='center',fontsize=7)
        for rid,row in zip(mat.index,vals):
            ax.plot(xx,row,'o-',color=CLR[arm],alpha=ST['fish_trajectory']['alpha'],
                    lw=ST['fish_trajectory']['linewidth_pt'],ms=2,mew=0,
                    gid=f'fish-{group}-{arm}-{rid}',zorder=2)
        for xpos,points in zip(xx,vals.T):
            for sign,symbol in [(1,'^'),(-1,'v')]:
                n=np.count_nonzero(sign*points>limit)
                if n:
                    ax.plot(xpos,sign*limit*.94,symbol,ms=3.5,color=CLR[arm],mew=0,zorder=6)
                    if n>1:ax.text(xpos+.16,sign*limit*.89,str(n),fontsize=6,va='center')
        q1,med,q3=np.nanquantile(vals,[.25,.5,.75],axis=0)
        ax.errorbar(xx,med,yerr=[med-q1,q3-med],color='black',fmt='o-',ms=2.3,
                    lw=ST['median_iqr']['linewidth_pt'],alpha=ST['median_iqr']['alpha'],
                    capsize=1.8,capthick=.9,zorder=5)
    ax.set(xlim=(-.48,6.03),ylim=(-limit,limit),yticks=np.linspace(-limit,limit,5))
    ax.set_xticks(ticks,labels)
    if col==0:ax.set_ylabel('Δ log vigor')
    else:ax.tick_params(labelleft=False)
    label(fig,x-2,108.5,'n',style='italic')


def curves(fig,x,col,group,arms,data,limits):
    handles=[Line2D([0],[0],lw=1,color=CLR[a],label=a.title()) for a in arms]
    fig.legend(handles=handles,ncols=2,loc='center',bbox_to_anchor=((x+23)/183,1-116/170),
               handlelength=1.5,columnspacing=1.5,frameon=False)
    for k,(left,width,n) in enumerate([(x,29,60),(x+31.5,14.5,30)]):
        a=axes(fig,left,123,width,24,f'curve-{group}-B{k+1}')
        b=axes(fig,left,149,width,9,f'support-{group}-B{k+1}')
        for ax in (a,b):
            ax.set_xlim(0,n)
            if k:
                ax.tick_params(left=False,labelleft=False)
                ax.spines['left'].set_visible(False)
            else:ax.axvline(10,**line_opts('phase_boundary'))
        a.set(ylim=limits,xticks=[])
        a.axhline(0,color='black',lw=.5,zorder=1)
        b.set(ylim=(0,17),yticks=[0,8,16])
        ticks=[1,15,30] if k else [5,20,35,50,64]
        b.set_xticks(np.array(ticks)-(.5 if k else 4.5),ticks)
        if not (k or col):
            a.set_ylabel('Δ log vigor')
            b.set_ylabel('Fish',fontsize=6)
        if col:
            for ax in (a,b):ax.tick_params(labelleft=False)
        for arm in arms:
            f=data.loc[(data.arm==arm)&(data.block==k+1)].sort_values('cs')
            need(len(f)==n,'clock')
            xx=np.arange(n)+.5
            a.fill_between(xx,f.low.to_numpy(),f.high.to_numpy(),facecolor=CLR[arm],
                           alpha=ST['uncertainty_band']['alpha'],linewidth=0,zorder=2)
            a.plot(xx,f['median'],color=CLR[arm],lw=ST['summary_curve']['linewidth_pt'],
                   gid=f'median-{group}-{arm}-B{k+1}',zorder=4)
            b.plot(xx,f.n,color=CLR[arm],lw=.6,gid=f'support-{group}-{arm}-B{k+1}')
        if k:label(fig,left+width/2,120.5,'Test')
        else:
            label(fig,left+width/12,120.5,'Pre')
            label(fig,left+width*35/60,120.5,'Train')
        label(fig,left+width/2,165.5,f'B{k+1} CS',size=7)


def ranges(t):
    q=t['fish'].groupby(KEYS+['margin','phase']).value.quantile([.25,.75])
    limit=max(.30,np.ceil(q.abs().max()*10+.15)/10)
    c=t['curves']
    return limit,(np.floor(c.low.min()*10-.2)/10,np.ceil(c.high.max()*10+.2)/10)


def draw(t,margin):
    fig=plt.figure(figsize=(183/25.4,170/25.4),layout='none')
    limit,limits=ranges(t)
    for col,(group,title,date) in enumerate(COLUMNS):
        arms=[arm for arm in ('control','delay') if (group,arm) in SIZES]
        x=X[col]
        for j,y in enumerate([4,74.5,116]):
            letter(fig,x-(12.5 if col==0 else 3.5),y,'abcdefghi'[3*j+col])
        label(fig,x+23,4,title,size=7,weight='bold')
        label(fig,x+23,8,date,size=6)
        heatmaps(fig,x,col,group,arms,t['heat'].loc[t['heat'].cohort.eq(group)])
        phase_plot(fig,x,col,group,arms,t['fish'].query('cohort==@group and margin==@margin'),limit)
        curves(fig,x,col,group,arms,t['curves'].query('cohort==@group and margin==@margin'),limits)
    label(fig,178,115,'Eligibility pending' if margin else 'Zero-margin check  ·  Eligibility pending',
          rotation=90,color='#505050')
    return fig

def legend(t):
    limit,limits=ranges(t)
    info=[]
    for group,arm in SIZES:
        subset=t['paired'].query('cohort==@group and arm==@arm and margin==100')
        curves_=t['curves'].query('cohort==@group and arm==@arm and margin==100')
        change=subset.early_minus_pre.dropna()
        estimate=f'{change.median():+.3f}' if len(change) else 'undefined'
        info.append(f"| {group} | {arm.title()} | {len(subset)} | {subset.baseline.count()} | "
                    f"{subset.retention_early.count()} | {subset.retention_late.count()} | "
                    f"{subset.early_minus_pre.count()} | {estimate} | {curves_.unrelated_us.sum()}/{curves_.n.sum()} |")
    return f"""# Untreated spaced Delay conditioning and retention

Provisional study of experiments E, D and G. Each column uses its own fish. There is no pooled estimate, treatment comparison or formal test. All candidates have both recordings and await whole-fish eligibility review.

- **E** uses only the untreated November–December 2023 recordings from the [puromycin study]({(summary.eb.STUDY/'experiment-E-vigor.pdf').as_uri()}). The original group assignments are preserved.
- **D** uses October–November 2023 fish with spaced filenames, the spaced schedule in workbook 12 and spaced Delay timing in the logs. The worksheet uses Trace wording, while the recorded paired US begins about 9 s after onset of the 10 s cue. The discordant assignments 20231031_03 and 20231031_04 are held out. D has no unpaired arm. The within-fish profile cannot isolate the effect of pairing.
- **G** is restricted to 8–9 July 2024, when both arms had spaced training. G fish were 5–6 days post-fertilization and carried a different reporter line from the 6–7 day fish in E and D. The July Block 2 schedule lacks the long terminal pulse present in E and D. A missing terminal check cannot establish viability. Additional July dates, third recordings, massed training and all puromycin exposures are outside this comparison.

**Pulses during retention.** Four swim-priming pulses precede the first B2 cue. Additional pulses follow test cues 4, 7, 10, 12, 14, 17, 19, 21, 24, 26 and 28. In G, the first three of these lasted 38–53 ms. The corresponding ranges were 89–116 ms in D and 55–101 ms in E. The first is between cues 4 and 5 of ET. The G pulse-duration warnings for these events are retained separately from the training and terminal screens. Their effect on behaviour is unknown. [Per-fish pulse timings]({(DISPLAY/'pulses.csv').as_uri()}).

**Whole-fish review.** [The flagged pulse table]({(DISPLAY/'flags.csv').as_uri()}) lists the logged durations, onset support and number of valid and moving frames in the 5 s after pulse onset. This screen covers B1 training, pulses after the B2 test and the terminal pulse where present. Control fish 20240709_01 in G had no detected movement after 24 later B2 pulses despite complete support in each 5 s window. These pulses fall after the displayed test. The fish remains visible pending review. In E, Delay fish 20231214_01 had no detected movement in the terminal check and lacks both test phase summaries. It contributes no paired change.

**a–c · Heatmaps.** Blue and pink line colours in the lower panels denote the original Control and Delay assignments. Heatmaps share a separate robust z scale. B1 shows CS 5–64, with a white rule before training at cue 15. B2 shows CS 1–30 after swim priming, ending before paired retraining in every cohort. Green marks CS onset and nominal offset. Violet marks expected US onset in paired training, with the same time guide on omission trials. The gap separates clocks and does not encode elapsed time. Each bin is one second. For each fish and trial, centre the median log positive within-bout angular speed on the median of finite baseline bins over [−15, 0) s. Average these differences with equal weight per contributing fish. For each row within that cohort and arm, subtract its own median baseline and divide by its baseline median absolute deviation divided by 0.6744897501960817. Colour saturates at ±2. Black represents missing values or undefined spread.

**d–f · Phases.** PT is late pre-training (B1 CS 10–14), ET is early test (B2 CS 1–5) and LT is late test (B2 CS 26–30). Each coloured point is the median across at least three defined trials of five. Thin lines join consecutive defined phases of a fish. Black points and whiskers show the median and interquartile range. Triangles indicate individual values outside ±{limit:.2f} log units. Counts below each phase give contributing fish. Paired changes require both phases and are retained in a separate table.

**g–i · Trial trajectories.** Lines show group medians of observed Δ log vigor, with pointwise 95% percentile intervals from 5,000 within-arm whole-fish resamples per cohort, using defined draws. D and G each start with seed 10. E retains the earlier estimates and intervals unchanged. The shared range from {limits[0]:.1f} to {limits[1]:.1f} includes the full intervals. Lower traces count fish per trial. Blank intervals indicate unavailable estimates. Small groups, especially G, can produce unstable intervals. No mixed-model differences or significance marks are shown.

**Outcome.** On the reconstructed 700 Hz capture grid, Δ log vigor is the response median minus the baseline median of natural log positive within-bout angular speed (rad/ms). The main baseline spans [−15, −0.10) s. The response spans [+0.10, endpoint − 0.10) s. The endpoint is the logged paired US onset, or 9 s on unpaired and catch trials. Empty windows remain undefined. The sensitivity view removes both 100 ms margins. The same one-second bins are used in each view.

**Primary display support.** The final column counts defined fish-trials with unrelated US overlap in either measurement window, out of all defined fish-trials in the 90 displayed cues. Those trials remain visible. In the main view, these overlaps occurred only in B1 control training. The PT, ET and LT summaries contain no such overlaps. PT + ET counts fish with both observations. ET − PT is the median of those within-fish changes in Δ log vigor, in natural log units. The median for a single phase can include a different set of fish.

| Cohort | Arm | Candidates | PT | ET | LT | PT + ET | ET − PT | US overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(info)}

[Trial observations]({(DISPLAY/'trials.csv').as_uri()}) · [Fish summaries]({(DISPLAY/'fish.csv').as_uri()}) · [Paired changes]({(DISPLAY/'paired.csv').as_uri()}) · [Trial curves]({(DISPLAY/'curves.csv').as_uri()}) · [Heatmap cells]({(DISPLAY/'heat.csv').as_uri()}) · [Eligibility flags]({(DISPLAY/'review.csv').as_uri()}) · [Protocol and input manifest]({(ROOT/'manifest.json').as_uri()})
"""


def main():
    t=tables()
    snap=Snapshot([])
    refs={s:reference(s,snap) for s in ['2:A','2:D','2:G']}
    fig2.inputs()
    for layout in ('main','alternative'):
        fig2.require_artwork(fig2.artwork(layout),layout)
        fig2.artwork(layout,'legend.md')
    if sys.argv[1:]==['--preview']:
        import io,base64
        with mpl.rc_context():
            context()
            png=io.BytesIO()
            draw(t,100).savefig(png,format='png',dpi=166)
            print(base64.b64encode(png.getvalue()).decode())
        return
    need(sys.argv[1:]==['--publish-study'],'specify --preview or --publish-study')
    evidence=dict(chat=CHAT,producer=sha(Path(__file__)),started=NOW(),reference=refs,
                  source=sha(DISPLAY/'manifest.json'),files={},status='provisional, no pooling',
                  theme=PROFILE.inputs,dimensions_mm=[183,170],display=fig2.DISPLAY_SHA,
                  E_renderer=sha(Path(summary.ep.__file__)),
                  command='python -B -m scripts.workflows.delay.untreated_plots --publish-study')
    STUDY.mkdir(parents=True)
    with mpl.rc_context():
        context()
        for margin in (100,0):
            fig=draw(t,margin)
            for ext in ['png','svg','pdf']:
                path=STUDY/(STEM+('' if margin else '-zero-margin')+'.'+ext)
                fig.savefig(path,dpi=320,facecolor='white')
                evidence['files'][path.name]=sha(path)
            plt.close(fig)
    svg=(STUDY/(STEM+'.svg')).read_bytes()
    checks={s:inspect_style(svg,s,snapshot=snap) for s in refs}
    snap.check()
    note=STUDY/(STEM+'-legend.md')
    note.write_text(legend(t),encoding='utf-8')
    evidence['files'][note.name]=sha(note)
    evidence.update(style_checks=checks,completed=NOW())
    write_json_atomic(STUDY/'manifest.json',evidence)
    print(STUDY,[(s,v['status']) for s,v in checks.items()])


if __name__=='__main__':
    main()
