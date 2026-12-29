"""Descriptive D12 follow-up on saved Figure 3 observations. No scoring or smoothing."""
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

from classical_conditioning.analysis.cs_us_windows import grid_edges, event_windows
from scripts.paper.figure_03 import test_vigor_methods as prev, test_vigor_sparse as sparse


RUN = 'd12-vigor-swimming-20261229-v01'
DATA = prev.db / RUN
VIEW = prev.study.parent / RUN
PHASES = [('Pre', 5, 14), ('Training', 15, 64), ('Test', 65, 94)]
DETAIL = [('Late Pre', 10, 14), ('Late Training', 60, 64), ('Early Test', 65, 69)]
sha, get = prev.sha, prev.get


def load():
    parent = sparse.DATA / 'manifest.json'
    assert sha(parent) == '28a0f90f0d3e6f66a0fb5b5da56f96ab91ffc5c67c76666f1d8ab8b859646da6'
    m = get(parent)
    assert m['status']=='complete' and m['revision']==sparse.RUN
    assert sha(sparse.__file__)==sha(sparse.DATA/'producer.py')==m['files'][str(sparse.DATA/'producer.py')]
    inv, _, selected, _, windows, _, paths, code = sparse.inputs()
    assert all(sha(f) == m['input_sha256'][str(f)] for f in paths)
    order = selected.assign(arm=selected.group.eq('Control'), deficit=selected.reason.map(list(sparse.REASONS).index))
    order = order.sort_values(['arm','deficit','npre','ntest','fish'])
    focal = order[order.group.eq('Delay')].index[11]
    assert selected.loc[focal,'reason'] == 'sparse Test'
    folder = sparse.DATA
    for name in ('producer.py','trials.csv','fish.csv'):
        path = folder / name
        assert sha(path) == m['files'][str(path)]
        paths.append(path)
    paths.append(parent)
    for path in [Path(prev.__file__), Path(sparse.__file__), Path(__file__)]:
        code[str(path.relative_to(prev.root))] = sha(path)
    old = pd.read_csv(folder/'trials.csv').query("case=='D12'").set_index('cs')
    assert list(old.index)==sparse.POSITIONS
    peers = inv.index[inv.condition.eq('Control') & inv.stratum.eq(inv.at[focal,'stratum'])]
    ids = [focal] + sorted(peers)
    assert len(peers)==23 and inv.loc[ids,'series'].nunique()==1
    assert inv.loc[ids,'schedule'].eq('standard 94 CS/79 US').all()
    assert inv.loc[ids,'resolved_dose'].isna().all()
    ix = pd.MultiIndex.from_product([ids, range(5,95)], names=['fish','trial'])
    def aligned(f):
        return pd.read_parquet(f).set_index(['fish','trial'],verify_integrity=True).loc[ix]
    t = aligned(prev.o/'scheduled.parquet')
    err = aligned(prev.q/'trial-precision.parquet')
    led = prev.db/'cs-us-event-windows-20261207-v1/window-outcomes.parquet'
    assert led in paths
    ledger = pd.read_parquet(led,filters=[('fish_id','in',ids),('figure3','=',True),('margin_ms','=',100)])
    ledger = ledger.rename(columns={'fish_id':'fish','acquisition_cs':'trial'}).set_index(['fish','trial'],verify_integrity=True).loc[ix]
    assert t.index.equals(ledger.index) and t.index.equals(err.index)
    np.testing.assert_allclose(ledger.response_minus_baseline_log_median,t.log_difference_100ms,equal_nan=True)
    ok = ~t.shock_overlap_100ms.astype(bool).to_numpy()
    a = pd.DataFrame(index=t.index)
    a['overlap'] = ~ok
    limits = [event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,100) for r in t.itertuples()]
    for idx, (side, label) in enumerate([('baseline','baseline'),('response','cue')]):
        exp = np.asarray([np.diff(grid_edges(epoch,s[idx]))[0] if pd.notna(epoch)
                          else int(np.ceil((s[idx][1]-s[idx][0])*.7))
                          for epoch,s in zip(t.capture_epoch_ms, limits, strict=True)])
        n = t[side+'_valid_nodes_100ms']
        k = t[side+'_moving_nodes_100ms']
        np.testing.assert_array_equal(n, ledger[side+'_detector_valid_samples'])
        np.testing.assert_array_equal(k, ledger[side+'_moving_samples'])
        assert (n >= exp*.9).all() and (n >= k).all()
        w = windows.xs(side, level='window').loc[ix]
        np.testing.assert_allclose(w.moving_s, k/700)
        np.testing.assert_allclose(w.valid_s, n/700)
        a[label+'_pct'] = (100*k/n).where(ok)
        a[label+'_bouts'] = w.nb
        a[label+'_swim_s'] = k/700
        a[label+'_valid_s'] = n/700
        np.testing.assert_allclose(w['median'], t[side+'_vigor_log_median_100ms'],equal_nan=True)
        for tag in ['bouts','swim_s','valid_s']:
            np.testing.assert_allclose(old[('cs' if idx else 'baseline')+'_'+tag], a.loc[focal].loc[old.index,label+'_'+tag])
    a['swim_pp'] = a.cue_pct-a.baseline_pct
    np.testing.assert_allclose(a.swim_pp, t.movement, atol=1e-10,equal_nan=True)
    log = (t.response_vigor_log_median_100ms-t.baseline_vigor_log_median_100ms).where(ok)
    np.testing.assert_allclose(log,t.raw,atol=1.e-10,equal_nan=True)
    np.testing.assert_allclose(log,err.observed.where(ok),equal_nan=True)
    np.testing.assert_allclose(log.loc[focal].loc[old.index],old.raw_log_ratio)
    np.testing.assert_allclose(err.loc[focal].loc[old.index,'se'],old.contrast_se,equal_nan=True)
    for fish in ids:
        with np.load(prev.o/'samples'/(fish+'.npz')) as s:
            vals, bid = s['logs'],s['bout']
            for row,(_,__,b,c,x,y) in zip(a.loc[fish].itertuples(),s['off'],strict=True):
                assert row.baseline_bouts==len(np.unique(bid[b:c])) and row.cue_bouts==len(np.unique(bid[x:y]))
                if row.overlap:
                    continue
                actual = np.median(vals[x:y])-np.median(vals[b:c]) if c>b and y>x else np.nan
                np.testing.assert_allclose(log.at[(fish,row.Index)],actual,atol=1e-10,equal_nan=True)
    a['vigor_pct'] = prev.pct(log)
    for q in ['low','high']:
        a[q+'_pct'] = prev.pct(err[q].where(log.notna()))
    assert a.low_pct.notna().equals(a.high_pct.notna())
    assert a.low_pct.notna().equals(err.se.where(log.notna()).notna())
    point = a.loc[focal].copy()
    assert not point.overlap.any() and point.swim_pp.count()==90
    assert point.vigor_pct.notna().equals((point.baseline_pct>0)&(point.cue_pct>0))
    assert point.low_pct.notna().equals((point.baseline_bouts>1)&(point.cue_bouts>1))
    refs = a.loc[peers].copy()
    # Display all observed values, even when resampling is unsupported, for both arms.
    for field in ['vigor_pct','swim_pp']:
        matrix = refs[field].unstack('trial')
        point[field+'_n'] = matrix.count()
        for q, suffix in [(.25,'q25'),(.5,'median'),(.75,'q75')]:
            point[field+'_'+suffix] = matrix.quantile(q)
    point['phase'] = np.repeat([a[0] for a in PHASES],[10,50,30])
    point['position'] = np.r_[np.arange(5,15),np.arange(1,51),np.arange(1,31)]
    point['quiet_both'] = point.baseline_pct.eq(0)&point.cue_pct.eq(0)
    # File-local labels. No key to prior blinded displays is exported.
    refs = refs.reset_index()
    refs['fish'] = refs.fish.map({f:'U%02d'%j for j,f in enumerate(sorted(peers),1)})
    return point, refs, paths, code, inv.loc[peers,'day'].nunique()


def describe(point):
    rows = []
    for name,lo,hi in PHASES+DETAIL+[('Tests 1–3',65,67)]:
        g = point.loc[lo:hi]
        row = dict(period=name,first_cs=lo,last_cs=hi,trials=len(g),error_bars=g.low_pct.count(),
                   quiet_both=g.quiet_both.sum(),baseline_only=((g.baseline_pct>0)&(g.cue_pct==0)).sum(),
                   cue_only=((g.baseline_pct==0)&(g.cue_pct>0)).sum())
        for col in ['vigor_pct','swim_pp']:
            row.update({col+'_n':g[col].count(),col+'_median':g[col].median(),col+'_negative':g[col].lt(0).sum(),
                        col+'_min_controls':g[col+'_n'].min(),col+'_max_controls':g[col+'_n'].max()})
        rows.append(row)
    return pd.DataFrame(rows)

INK,GRAY,PINK,BLUE,SKY = '#132F42','#475E6F','#CB226D','#006DAB','#ABD7EE'
COLUMNS=[('vigor_pct','Vigor change (%)'),('swim_pp','Swimming time (pp)')]


def draw(point, refs, detail=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig=plt.figure(figsize=(204/25.4,(154 if detail else 123)/25.4),dpi=220,facecolor='white')
    def text(x,y,s,sz=7.1,color=INK,bold=False):
        fig.text(x,y,s,ha='left',va='center',family='Arial',fontsize=sz,color=color,
                 weight='bold' if bold else 'normal')
    text(.023,.957,'D12    /    '+('Late Pre, late Training and early Test' if detail else 'Vigor and time swimming across all 90 cues'),10.3,INK,True)
    text(.024,.906,('Each blue dot is one unpaired control on that trial. Bottom row shows D12 alone.' if detail else
                    'Change during the cue from the immediately preceding baseline. Values below zero indicate suppression.'),7.3,GRAY)
    phases = DETAIL if detail else PHASES
    widths = [.266,.266,.266] if detail else [.138,.417,.251]
    lefts = [.13,.422,.714] if detail else [.13,.292,.733]
    h = .188 if detail else .255
    ys = [.62,.367,.14] if detail else [.547,.197]
    fields = COLUMNS+([('absolute','D12 swimming (%)')] if detail else [])
    scales = [((-64,192),[-50,0,50,100,150]),((-41,104),[-30,0,30,60,90]),((-3,46),[0,10,20,30,40])] if detail else [
        ((-60,128),[-40,0,40,80,120]),((-40,18),[-30,-20,-10,0,10])]
    for k,(phase,lo,hi) in enumerate(phases):
        frame = point.loc[lo:hi]
        xx = frame.position.to_numpy()
        for j,(col,title) in enumerate(fields):
            a=fig.add_axes([lefts[k],ys[j],widths[k],h if j<2 else .158])
            (ymin,ymax),ticks=scales[j]
            a.set_xlim(xx[0]-.62,xx[-1]+.62)
            a.set_ylim(ymin,ymax)
            if j==0:
                a.set_title(phase+('  ·  CS' if k==0 else ''),loc='left',fontsize=8.35,color=INK,weight='bold',pad=5)
            if not detail and k==2:
                a.axvspan(.5,5.5,color='#F9EAF1',lw=0,zorder=-2)
                a.axvline(5.5,color='#B890A2',ls=(0,(2,2)),lw=.55)
            a.set_yticks(ticks)
            if k==0:
                a.set_ylabel(title,fontsize=7.25,color=INK,fontweight='bold',labelpad=4)
            else:
                a.tick_params(axis='y',labelleft=False)
            a.set_xticks(xx if detail else [[5,10,14],[1,5,10,15,20,25,30,35,40,45,50],[1,5,10,15,20,25,30]][k])
            a.tick_params(axis='both',labelsize=6.8,colors=GRAY,width=.5,length=2.2,pad=2)
            for s in ['left','bottom']:
                a.spines[s].set(color='#A1AFB8',linewidth=.45,visible=True)
            for s in ['top','right']:
                a.spines[s].set_visible(False)
            a.grid(False)
            for y in ticks:
                a.axhline(y,color='#7E919D' if y==0 else '#E0E7EB',lw=.72 if y==0 else .42,zorder=-1)
            if col=='absolute':
                a.vlines(xx,frame.baseline_pct,frame.cue_pct,color='#96A9B2',lw=1.5,zorder=1)
                a.scatter(xx,frame.baseline_pct,s=20,marker='s',color=GRAY,edgecolor='white',lw=.48,zorder=2)
                a.scatter(xx,frame.cue_pct,s=19,color=PINK,edgecolor='white',lw=.45,zorder=3)
                for x,b,c in zip(xx,frame.baseline_pct,frame.cue_pct):
                    a.text(x-.14,b,f'{b:.1f}',fontsize=6.15,ha='right',va='center',color=GRAY)
                    a.text(x+.14,c,f'{c:.1f}',fontsize=6.15,ha='left',va='center',color=PINK)
                continue
            if detail:
                for x,cs in zip(xx,frame.index):
                    values=refs.loc[refs.trial==cs,col].dropna().to_numpy()
                    assert len(values)==frame.at[cs,col+'_n'] and min(values)>ymin and max(values)<ymax
                    # Horizontal jitter separates controls on a single scheduled trial.
                    loc=x+np.linspace(-.37,-.015,len(values))
                    a.scatter(loc,values,s=6.6,color='#4799CA',edgecolor='none',alpha=.68,zorder=1)
                    a.plot([x-.40,x+.01],[np.median(values)]*2,color=BLUE,lw=1.45,zorder=2)
                xd=xx+.20
            else:
                for side in ['_q25','_q75']:
                    assert frame[col+side].between(ymin,ymax).all()
                a.fill_between(xx,frame[col+'_q25'],frame[col+'_q75'],color=SKY,alpha=.58,lw=0)
                a.plot(xx,frame[col+'_median'],color=BLUE,lw=.82)
                xd=xx
            observed=frame[col].notna().to_numpy()
            assert frame.loc[observed,col].between(ymin,ymax).all()
            if col=='vigor_pct':
                err=frame.low_pct.notna().to_numpy()
                assert (frame.loc[err,'low_pct'] > ymin).all()
                assert (frame.loc[err,'high_pct'] < ymax).all()
                a.vlines(xd[err],frame.low_pct[err],frame.high_pct[err],color=PINK,lw=.85,zorder=3)
                a.scatter(xd[~observed],np.full((~observed).sum(),ymin+.045*(ymax-ymin)),
                          s=10,marker='x',color='#8798A3',lw=.64,zorder=3)
                outline=observed&~err
                a.scatter(xd[outline],frame[col][outline],s=20 if detail else 13,
                          fc='white',ec=PINK,lw=1,zorder=4)
                fill=err
            else:
                quiet=frame.quiet_both.to_numpy()
                a.scatter(xd[quiet],frame[col][quiet],marker='s',s=14,fc='white',ec=GRAY,lw=.8,zorder=4)
                fill=observed&~quiet
            a.scatter(xd[fill],frame[col][fill],s=23 if detail else 15,fc=PINK,ec='white',lw=.45,zorder=5)
    def mark(marker,fc,ec,label):
        return Line2D([],[],marker=marker,ms=4.2,mfc=fc,mec=ec,mew=.85,linestyle='none',label=label)
    keys=[mark('o',PINK,PINK,'D12'),mark('o','white',PINK,'One bout in at least one window'),
          mark('x',GRAY,GRAY,'Vigor unavailable')]
    if detail:
        keys += [mark('s',GRAY,GRAY,'D12 baseline'),mark('o',PINK,PINK,'D12 cue')]
    else:
        keys += [mark('s','white',GRAY,'Both quiet'),Line2D([],[],lw=1.1,color=BLUE,label='Control median'),
                 Patch(fc=SKY,alpha=.75,label='Middle 50%')]
    fig.legend(handles=keys,loc='center',bbox_to_anchor=(.50,.075 if detail else .103),ncol=len(keys),
               frameon=False,fontsize=6.85,labelcolor=INK,handletextpad=.37,columnspacing=1.04,handlelength=1.3)
    text(.024,.028 if detail else .050,
         'Bars show 95% resampling ranges for D12 vigor. Swimming time is the observed change in percentage points (pp).',6.9,GRAY)
    if not detail:
        text(.024,.018,'Blue shows available observations from 23 same-protocol controls. Pink shading marks Tests 1–5. Trial numbers restart in Training and Test.',6.75,GRAY)
    else:
        text(.024,.050,'Blue lines show control medians. Horizontal offsets separate observations within each trial.',6.95,GRAY)
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=220,metadata={'Title':'D12, observed cue responses'})
    plt.close(fig)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        im.verify()
    return buf.getvalue()

def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    import matplotlib
    start = now()
    assert __debug__ and Path.cwd() == prev.root == prev.root.resolve()
    for folder in (DATA,VIEW):
        assert folder.parent.resolve(strict=True)==folder.parent and not folder.exists()
    head = prev.git('rev-parse','HEAD')
    point, controls, paths, code, days = load()
    styles, measurements = prev.style_review(paths)
    paths.append(prev.root.parent / 'Paper Figures/Recovery/Maintenance Records/repository-history'
                 / '2026-12-16-figure-03-presentation-check/figure-03-assembly-visual-proof.png')
    hashes = {str(f):sha(f) for f in set(paths)}
    assert len(point) == 90 and len(controls)==23*90
    assert point.vigor_pct.count()==37 and point.low_pct.count()==19
    assert point.loc[65:67,'cue_bouts'].eq(1).all()
    point.index.name = 'cs'
    periods=describe(point)
    figs={'d12-all-trials.png':draw(point,controls),'d12-detail.png':draw(point,controls,True)}
    files = {'producer.py':Path(__file__).read_bytes()}
    for key,table in [('d12',point.reset_index()),('controls',controls.rename(columns={'trial':'cs'})),('periods',periods)]:
        files[key+'.csv'] = table.to_csv(index=False).encode()
    record=dict(revision=RUN, parent=sparse.RUN, chat=os.environ['CODEX_THREAD_ID'],
        started_utc=start,command=sys.orig_argv,head=head,input_sha256=hashes,source_sha256=code,
        style_refs=styles,reference_measurements=measurements,control_days=int(days),
        versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__),
        case='D12 as ordered by the sparse audit. Verified against all eight index trials. Descriptive only.',
        controls='Provisional primary Delay cohort. All 23 unpaired controls with same series, dose category and schedule including same-day fish. No activity or Pre matching. Available fish by cue with equal fish weight, raw median and central half. U codes local only.',
        definitions='100 ms margins, exclude unrelated US overlaps. No extra post-US cutoff. No movement floor or fitted curve. Vigor is 100 times expm1 of the difference of medians of log positive bout speed. Swimming time is cue minus baseline, percentage points of detector-valid time. Quiet in both gives zero time change, undefined vigor.',
        error='D12 bars are the 2.5 and 97.5 percentiles from the saved 5000 whole-bout resamples of the log contrast, transformed to percent. Hollow when only one contributing bout in a window. No trial-level error bars for fully observed time fractions. Control IQR is spread among available fish.',
        plotting='First plot shows all scheduled D12 points with control summaries. Detail shows all available controls with offset within each trial, D12 on the right, and raw baseline and cue percentages for D12. Independent axis scales across plots. Nature-main profile, frozen 3 and 2:G references, darker group colors for contrast and study-size text. No changes to presentation state.')
    assert prev.git('rev-parse','HEAD')==head
    assert all(sha(f)==h for f,h in {**hashes,**code}.items())
    json.dumps(record,allow_nan=False)
    for folder,assets in [(DATA,files),(VIEW,figs)]:
        folder.mkdir()
        for name,raw in assets.items():
            with (folder/name).open('xb') as f:
                f.write(raw)
            assert (folder/name).read_bytes()==raw
    record.update(status='complete',completed_utc=now(),
        files={str(folder/name):sha(folder/name) for folder,assets in [(DATA,files),(VIEW,figs)] for name in assets})
    with (DATA/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(record,f,allow_nan=False,indent=1,ensure_ascii=False)
    assert get(DATA/'manifest.json')==json.loads(json.dumps(record))
    print(RUN,sha(DATA/'manifest.json'))
    print(periods[['period','trials','vigor_pct_n','error_bars','swim_pp_median']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
