"""Show D09 or the five original disagreements from saved Delay viewers. No refit."""
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

from scripts.paper.figure_03 import test_vigor_methods as v

STUDIES = v.study.parent
WALK = STUDIES / 'delay-random-walk-after-discards-20261229-v03'
VIEW = STUDIES / 'delay-vigor-methods-20261229-v02'
TRIALS = v.db / 'delay-random-walk-after-discards-20261229-v01'
RUN = v.db / VIEW.name
OUT = STUDIES / 'd09-vigor-review-20261229-v01'
PINS = {
    WALK: 'f5fa0234e8f8a4a22c5ac742bb80f4a300e67da8c09ba662e4cf11520274e207',
    VIEW: 'e48c728713906374d9eae4fbbfe2a9672c4f2cac567fb0148a52bc63eddd0c67',
    TRIALS: 'b2251785a50ce59640dfb433f8a1f46a034251a463cb175e6037ede1cf05fad0',
    RUN: '388518eb306553eb4ca82cc62b3146f616f667caf039b1cc83cd912f8cbcb690',
}
TARGET = 'D09'
NAVY, TEXT, GREEN, BLUE = '#132f3d', '#445e70', '#00694f', '#245ea1'
LIGHT, MINT, INK, RULE = '#d5e5f6', '#a4d8c6', '#1d3345', '#884064'
FULL = [(5, 14, 0, 'Pre', [5, 10, 14]), (15, 64, 14, 'Training', [1, 10, 20, 30, 40, 50]),
        (65, 69, 64, 'Test 1–5', [1, 3, 5]), (70, 94, 64, 'Test 6–30', [6, 10, 15, 20, 25, 30])]
ZOOM = [(10, 14, 0, 'Late Pre', range(10, 15)), (55, 64, 14, 'Late Training', range(41, 51)),
        (65, 69, 64, 'Early Test', range(1, 6))]


def checked_display():
    """Read the fixed review cohort. Use the exact v02 display function and cross-check v03."""
    assert __debug__ and Path.cwd() == v.root
    for folder, digest in PINS.items():
        path = folder / 'manifest.json'
        assert v.sha(path) == digest
        rec = v.get(path)
        assert rec['status'] == 'complete' and rec['elapsed_end'] > rec['started_utc']
        for name, value in rec['files'].items():
            assert v.sha(folder / name) == value, name
    page = (VIEW / 'review.html').read_text(encoding='utf-8')
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    original = json.loads((WALK / 'review.html').read_text(encoding='utf-8').split(
        'id="source">')[1].split('</script>')[0])
    assert data['sha'] == PINS[RUN] and original['token'] == PINS[TRIALS]
    assert data['parent'] == original['parent'] == TRIALS.name
    assert v.get(RUN / 'manifest.json')['input_sha256'][str(TRIALS / 'manifest.json')] == PINS[TRIALS]
    roster = pd.read_csv(TRIALS / 'roster.csv').set_index('label', verify_integrity=True)
    features = pd.read_csv(RUN / 'features.csv').set_index('label', verify_integrity=True)
    assert set(roster.index) == set(data['fish']) == set(original['fish']) == set(features.index)
    for k in ('fish', 'Fish key', 'condition', 'series', 'day'):
        assert roster[k].sort_index().equals(features[k].sort_index())
    assert roster.at[TARGET, 'fish'] == '20240607_01' and not roster.either.any()
    controls = list(roster.index[roster.condition == 'Control'])
    assert sorted(controls) == sorted(i for i in data['fish'] if i.startswith('U'))
    t = pd.read_csv(RUN / 'trials.csv').set_index(['label', 'trial'], verify_integrity=True)
    for i, fish in data['fish'].items():
        block = t.loc[i].sort_index()
        assert block.index.tolist() == list(range(5, 95))
        assert block.fish.eq(roster.at[i, 'fish']).all()
        for key in ('low', 'high', 'lower', 'upper', 'raw', 'walk', 'rolling'):
            vals = fish['v'][key.title()] if key in ['walk', 'rolling'] else fish[key]
            np.testing.assert_allclose(np.asarray(vals, float), block[key], atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.asarray(original['fish'][i]['walk'], float), block.walk, atol=1e-9)
        assert block.reason.tolist() == fish['reason']
    # These pure display functions come from the hash-pinned local viewer.
    js = page[page.index('function quant('):page.index('function tip(')]
    replay = ('const {fish,methods,controls}=JSON.parse(require("fs").readFileSync(0,"utf8"));'
              'const scenario=()=>"Main";\n' + js +
              'console.log(JSON.stringify(Object.fromEntries(methods.map(m=>[m,pool("D09",m)]))))')
    result = subprocess.run(['node', '-e', replay], check=True, capture_output=True,
                            input=json.dumps(dict(fish=data['fish'], methods=data['methods'],
                                                  controls=controls)).encode(), timeout=30)
    band = {m: np.asarray(x, float) for m, x in json.loads(result.stdout).items()}
    for m, arr in band.items():
        z = np.asarray([data['fish'][i]['v'][m] for i in controls], float)
        np.testing.assert_array_equal(np.isfinite(z).sum(0), arr[:, 3])
        assert arr[:, 3].min() >= 3
        np.testing.assert_allclose(np.nanquantile(z, [.25, .5, .75], axis=0).T, arr[:, :3], atol=1e-10)
    np.testing.assert_allclose(original['check']['0']['quartiles'], band['Walk'][:, :3], atol=1e-8)
    np.testing.assert_array_equal(original['check']['0']['n'], band['Walk'][:, 3])
    focus = t.loc[TARGET].sort_index()
    assert focus.reason.eq('used').all() and focus['use'].eq(focus.raw).all()
    assert focus.loc[22:60, 'use'].lt(0).all() and focus.loc[[21, 61], 'use'].gt(0).all()
    assert (focus.loc[22:60, 'walk'] < band['Walk'][17:56, 0]).all()
    assert focus.loc[65:67, 'use'].gt(focus.loc[10:14, 'use'].mean()).all()
    return focus, data['fish'][TARGET]['v'], band


def frame(ax, section, limits, yticks, first):
    lo, hi, offset, _, ticks = section
    ax.set_xlim(lo-.55, hi+.55)
    ax.set_ylim(*limits)
    ax.set_xticks(np.array(ticks)+offset, labels=ticks)
    ax.set_yticks(yticks, labels=[f'{k}%' if first else '' for k in yticks])
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis='y', color='#e2e8eb', linewidth=.45)
    ax.axhline(0, color='#7c909c', lw=.68, zorder=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', which='both', length=0, labelsize=7.4, colors=TEXT, pad=2)
    ax.minorticks_off()


def points(ax, x, raw):
    y, low, high = (v.pct(raw.loc[x, k].values) for k in ['use', 'low', 'high'])
    assert min(low) >= ax.get_ylim()[0] and max(high) <= ax.get_ylim()[1]
    ax.vlines(x, low, high, color='#758a99', lw=.68, zorder=5)
    dx = .115 if len(x) < 11 else .19
    ax.hlines(np.r_[low, high], np.tile(x-dx, 2), np.tile(x+dx, 2), color='#758a99', lw=.65, zorder=5)
    dots = ax.scatter(x, y, s=12, color=INK, edgecolors='white', linewidths=.38, zorder=6)
    np.testing.assert_allclose(dots.get_offsets(), np.c_[x,y])


def curves(ax, x, raw, methods, refs, name):
    """Split fixed periods and phase fits exactly as in the saved display."""
    cuts = [i for i in range(1,len(x)) if name in ['Mean','Median'] and x[i]%5 == 0 and x[i]!=60]
    for part in np.split(x, cuts):
        idx = part-5
        a, c, b = v.pct(refs[name][idx,:3]).T
        y = v.pct(np.asarray(methods[name])[idx])
        assert min(a.min(), y.min()) > ax.get_ylim()[0] and max(b.max(), y.max()) < ax.get_ylim()[1]
        ax.fill_between(part, a, b, color=LIGHT, lw=0, zorder=1.2)
        ax.plot(part, c, lw=1.03, color=BLUE, zorder=2)
        if name=='Walk':
            lo, hi = v.pct(raw.loc[part, ['lower','upper']].to_numpy()).T
            assert lo.min()>ax.get_ylim()[0] and hi.max()<ax.get_ylim()[1]
            ax.fill_between(part, lo, hi, color=MINT, alpha=.62, lw=0, zorder=2.3)
        line, = ax.plot(part, y, color=GREEN, lw=1.48, zorder=3, solid_capstyle='round')
        np.testing.assert_allclose(line.get_xydata(), np.c_[part,y])


def draw(raw, methods, refs, detail=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = 3.75 if detail else 7.72
    fig = plt.figure(figsize=(10.4,h), dpi=176, facecolor='white')
    def text(x, y, words, size=8, color=NAVY, weight='normal', ha='left'):
        fig.text(x, 1-y/h, words, ha=ha, va='center', color=color, fontsize=size,
                 family='Arial', weight=weight)
    text(.023,.20,'D09    /    '+('What the decision windows capture' if detail else
         'Vigor during the cue'),12,weight='bold')
    text(.978,.20,'Delay    ·    20240607_01',8.4,TEXT,ha='right')
    text(.023,.46,'Change from the preceding baseline while swimming. Negative values mean slower swimming during the cue.',8.6,TEXT)
    keys = [Line2D([],[],color=INK,marker='o',ms=4,lw=0),Line2D([],[],color=GREEN,lw=1.8),
            Patch(fc=MINT),Line2D([],[],color=BLUE,lw=1.4),Patch(fc=LIGHT)]
    titles=['Observation and 95% interval','D09','Walk 95% interval','Control median','Control middle 50%']
    if detail:
        keys.append(Line2D([],[],color=RULE,lw=1,ls='--'))
        titles.append('Late Pre mean')
    fig.legend(keys,titles,loc='center left',bbox_to_anchor=(.021,1-.755/h),ncol=len(titles),
               handlelength=1.5,handletextpad=.45,columnspacing=1.65,borderaxespad=0,
               frameon=False,fontsize=7.9,labelcolor=NAVY)
    if detail:
        phases, widths, start = ZOOM, [.239,.428,.239], .048
        layout = [('Walk','',1.25,1.98,(-53,32),[-50,-25,0,25])]
    else:
        phases, widths, start = FULL, [.123,.413,.094,.204], .108
        layout = [('Raw','Measured',1.32,1.42,(-53,53),[-50,-25,0,25,50]),
                  ('Walk','Random\nwalk',3.08,1.14,(-18,18),[-15,0,15]),
                  ('Rolling','Rolling\nmedian',4.56,.75,(-18,25),[-15,0,15]),
                  ('Mean','Period\nmean',5.65,.75,(-18,25),[-15,0,15]),
                  ('Median','Period\nmedian',6.74,.75,(-18,25),[-15,0,15])]
    for row,(name,label,top,height,limits,ticks) in enumerate(layout):
        left=start
        if label:
            text(.014,top+height/2,label,8.35,INK if row==0 else GREEN,'bold')
        for col,section in enumerate(phases):
            lo,hi,offset,head,xt=section
            x=np.arange(lo,hi+1)
            if row==0:
                text(left+widths[col]/2,1.084,head,9.3,NAVY,'bold','center')
            ax=fig.add_axes([left,1-(top+height)/h,widths[col],height/h])
            frame(ax,section,limits,ticks,col==0)
            if name=='Raw':
                points(ax,x,raw)
                if lo==15:
                    ax.plot([22,22,60,60],[27,32,32,27],lw=.84,color=GREEN)
                    ax.text(41,36,'Below baseline for 39 consecutive cues',fontsize=8,
                            weight='bold',va='bottom',ha='center',color=GREEN)
            else:
                curves(ax,x,raw,methods,refs,name)
                if detail:
                    points(ax,x,raw)
                    ax.axhline(v.pct(raw.loc[10:14,'use'].mean()),lw=.88,ls=(0,(4,2)),color=RULE,zorder=4)
            left += widths[col] + .014
    if detail:
        text(.023,3.59,'Green shows the random walk. The dashed line marks the raw late Pre reference used to check repetition in every method.',7.9,TEXT)
    out=io.BytesIO()
    fig.savefig(out,format='png',dpi=176,facecolor='white')
    plt.close(fig)
    buf=out.getvalue()
    with Image.open(io.BytesIO(buf)) as pic:
        pic.load()
        assert pic.width>1700 and pic.height>=650
    return buf

LEGEND = """D09 (20240607_01), exploratory paired Delay review, 29 December 2026.
The v03 individual viewer and v02 comparison viewer share this provisional fish. Labels
and curves come from the retained data after setting aside fish on either historical list.
No new selection, refit, threshold, author classification or manuscript result.

Pre shows CS5–14. Training 1–50 is CS15–64. Test 1–30 is CS65–94. Training
8–46 is CS22–60. The bracket describes observed reductions relative to the immediate
baseline on each trial. Consecutive trials need not be progressively lower. This interval
was noticed retrospectively. It supplies no calibrated probability or independent tests.

Each dot shows 100 × (exp(d) − 1), where d is the difference of medians of log
positive angular speed during movement, cue minus baseline. Use the same transform
for interval ends and curves. Bars are 95% whole-bout bootstrap intervals. All 90
displayed D09 cues were measured. The first row shows a wider range to include all bars.
Green is D09, with a pointwise 95% interval only for the random walk. The fit is
separate in Pre, Training, Test 1–5 and Test 6–30. The rolling median uses up to
five scheduled slots within a segment. Fixed summaries use five-cue blocks except
for the last ten Training trials, which are one block. The comparison viewer defines
the control median and middle 50% separately for each representation, using available
retained unpaired fish at each cue from both years. The number varies from 5 to 15.
The blue ribbon describes individual control variation, not uncertainty in the median.
The scoring model uses a separate individual prediction conditional on late Pre and series.

The detail uses the same trial measurements and random walk. The dashed horizontal
reference is the mean of D09's measured log contrasts at CS10–14, transformed to
percent. It is one part of the shared repetition check. Read the late Training
and early Test observations against both that reference and the same-cue controls.
No interval here tests learning or the statistical rarity of an entire episode.
"""


def build():
    paths = [Path(__file__),Path(v.__file__),v.root/'uv.lock']
    styles, measured = v.style_review(paths)
    expected = v.get(VIEW/'manifest.json')
    assert styles == expected['style_refs']
    assert json.loads(json.dumps(measured)) == expected['reference_measurements']
    raw, methods, refs = checked_display()
    files = {'all-trials.png':draw(raw, methods, refs),
             'decision-windows.png':draw(raw, methods, refs, True),
             'legend.txt':LEGEND.encode('utf-8'), 'producer.py':Path(__file__).read_bytes()}
    meta = dict(style_refs=styles,reference_measurements=measured,
                source_sha256={str(x):v.sha(x) for x in paths},
                input_sha256={str(folder/'manifest.json'):digest for folder,digest in PINS.items()},
                display='Replayed Main for D09. Both years. No fitting. Matched 90 slots, original control quartiles, observations and interval endpoints.',
                style='Nature-main and the v02 viewer. Arial, larger study type and green focal line, blue background. Separate measured and fitted scales, expanded windows. PNG only.')
    return files,meta


FIVE = STUDIES / 'delay-five-vigor-histories-20261229-v01'
FISH = {'D09':'20240607_01', 'D02':'20221116_06', 'D14':'20240624_04',
        'D15':'20240625_03', 'D17':'20240702_01'}
AMBER = '#b45c00'
MISSING = '#955078'

FIVE_LEGEND = """Five paired Delay histories from the saved 29 December 2026 review.
These are the five original obvious ratings without a Main Overall Strong or
Potential label in any method. Selection on disagreement precludes validation.
D09 was subsequently judged to lack convincing early Test evidence.
The export remains unchanged. This display does not change any decision.

Vigor is the median of positive log angular speed samples during detected swimming.
Subtract the immediately preceding baseline from the cue window and transform
by 100 × (exp(difference) − 1). Negative values indicate slower swimming.
Pre shows CS5–14. Training and Test restart at 1. Breaks separate the independent
fits for Pre, Training 1–50, Test 1–5 and Test 6–30. An unavailable observation
gets no plotted value or credit for persistence. The green line is the saved
individual random walk. The green interval is pointwise 95% model uncertainty.
The blue median and middle 50% describe available unpaired control walks from
both years. The 5–15 contributors vary by trial. Individual labels compare against
a separate period prediction conditional on late Pre and series.

The detail shows measured trials with 95% whole-bout bootstrap intervals and
the walk. Amber dots have less than 10% swimming in either window. Crosses mark
a measurement without a usable uncertainty estimate. A bottom tick means no
movement in at least one window. A gap does not indicate zero vigor.
The early Test rule examines Tests 1–5 with repetition in Tests 1–3.
No new fit, definition, roster selection or primary classification.
"""


def five_display():
    # checked_display authenticates all 34 histories and both viewer references.
    _, _, ref = checked_display()
    original = json.loads((WALK / 'review.html').read_text(encoding='utf-8').split(
        'id="source">')[1].split('</script>')[0])
    raw = pd.read_csv(RUN / 'trials.csv').set_index(['label', 'trial'], verify_integrity=True)
    file = WALK/'delay-review-2026-12-29T21-46-03-605Z.json'
    assert v.sha(file) == 'b8f4a39543a20028a80d94fb3cb321f8e79bdbd6dcd2d16b4583378b4b0e632c'
    review = v.get(file)
    assert review['source'] == PINS[TRIALS] and review['version'] == WALK.name
    decisions = pd.read_csv(RUN/'decisions.csv')
    main = decisions.query("scenario == 'Main'")
    assert main.groupby('label').method.nunique().eq(4).all()
    flagged = set(main.loc[main.Overall.isin(['Strong','Potential']), 'label'])
    assert set(review['picks']) - flagged == set(FISH)
    for label, fish_id in FISH.items():
        t = raw.loc[label].sort_index()
        assert t.fish.eq(fish_id).all() and t.condition.eq('Delay').all()
        assert t.walk.notna().equals(t.use.notna()) and t.low.notna().equals(t.use.notna())
        np.testing.assert_allclose(t.walk, np.asarray(original['fish'][label]['walk'],float),
                                   rtol=0, atol=1e-8)
        assert set(t.reason) <= {'used','no movement','no SE'}
        assert t.low_motion.eq((t.baseline_fraction < .1) | (t.response_fraction < .1)).all()
    return raw, ref['Walk'], file


def comparison(raw, ref, detail):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = 7.6
    fig = plt.figure(figsize=(10.4,h), dpi=176, facecolor='white')

    def text(x, y, words, size=8, color=NAVY, weight='normal', ha='left'):
        fig.text(x, 1-y/h, words, ha=ha, va='center', color=color, fontsize=size,
                 family='Arial', weight=weight)

    title = 'Measured responses in the scoring windows' if detail else 'Individual vigor across the experiment'
    text(.023,.2,title,12,weight='bold')
    text(.979,.2,'Delay    /    Random walk',8.4,TEXT,ha='right')
    text(.023,.455,'Change from the preceding baseline while swimming. Negative values mean slower swimming during the cue.',8.6,TEXT)
    keys = [Line2D([],[],color=GREEN,lw=1.65),Patch(fc=MINT),Line2D([],[],color=BLUE,lw=1.4),Patch(fc=LIGHT)]
    titles = ['Individual fit','95% fit interval','Control median','Control middle 50%']
    if detail:
        keys.extend([Line2D([],[],color=INK,marker='o',ms=4,lw=0),
                     Line2D([],[],color=AMBER,marker='o',ms=4,lw=0)])
        titles.extend(['Observed with 95% interval','<10% swimming'])
    fig.legend(keys,titles,loc='center left',bbox_to_anchor=(.021,1-.75/h),ncol=len(titles),
               handlelength=1.45,handletextpad=.45,columnspacing=1.35,borderaxespad=0,
               frameon=False,fontsize=7.65,labelcolor=NAVY)
    sections = ZOOM if detail else FULL
    widths = [.207,.403,.223] if detail else [.124,.399,.105,.191]
    limits, ticks = ((-56,60),[-50,-25,0,25,50]) if detail else ((-30,28),[-20,0,20])
    for row,label in enumerate(FISH):
        t = raw.loc[label].sort_index()
        top=1.245+1.195*row
        text(.019, top+.41, label, 10.1, GREEN, 'bold')
        left=.105
        for col,section in enumerate(sections):
            lo,hi,_,head,_=section
            if row==0:
                text(left+widths[col]/2,1.04,head,9.3,NAVY,'bold','center')
            ax=fig.add_axes([left,1-(top+.97)/h,widths[col],.97/h])
            frame(ax,section,limits,ticks,col==0)
            if row!=len(FISH)-1:
                ax.tick_params(axis='x',labelbottom=False)
            x=np.arange(lo,hi+1)
            part=t.loc[x]
            a, c, b = v.pct(ref[x-5,:3]).T
            ax.fill_between(x,a,b,color=LIGHT,lw=0,zorder=1.2)
            ax.plot(x,c,lw=1.05,color=BLUE,zorder=2)
            low,y,high=v.pct(part[['lower','walk','upper']].to_numpy()).T
            assert np.nanmin(low)>limits[0] and np.nanmax(high)<limits[1]
            ax.fill_between(x,low,high,color=MINT,alpha=.64,lw=0,zorder=2.3)
            live=np.isfinite(y)
            single=live & ~np.r_[False,live[:-1]] & ~np.r_[live[1:],False]
            ax.vlines(x[single],low[single],high[single],color='#7ac0ac',lw=2.3,zorder=2.4)
            ax.scatter(x[single],y[single],color=GREEN,s=10,zorder=3)
            line,=ax.plot(x,y,color=GREEN,lw=1.48,zorder=3)
            np.testing.assert_allclose(line.get_xydata(),np.c_[x,y],equal_nan=True)
            unknown=part.reason.eq('no movement').to_numpy()
            noerr=part.reason.eq('no SE').to_numpy()
            assert np.array_equal(~live,unknown|noerr)
            if detail:
                vals=v.pct(part.loc[live,'use'].to_numpy())
                l,u=v.pct(part.loc[live,['low','high']].to_numpy()).T
                assert l.min()>limits[0] and u.max()<limits[1]
                ax.vlines(x[live],l,u,color='#758a99',lw=.72,zorder=4)
                for side in [l,u]:
                    ax.hlines(side,x[live]-.10,x[live]+.10,color='#758a99',lw=.68,zorder=4)
                colrs=np.where(part.loc[live,'low_motion'],AMBER,INK)
                dots=ax.scatter(x[live],vals,s=14,edgecolors='white',linewidths=.35,c=colrs,zorder=6)
                np.testing.assert_allclose(dots.get_offsets(),np.c_[x[live],vals])
                ax.scatter(x[noerr],v.pct(part.loc[noerr,'raw'].to_numpy()),
                           marker='x',s=16,color=MISSING,lw=1.1,zorder=6)
            gaps=unknown if detail else ~live
            ax.vlines(x[gaps],limits[0]+1,limits[0]+(6 if detail else 3.5),color=MISSING,lw=1.2)
            left+=widths[col]+.018
    note=('Dots show measured trials. Crosses lack a usable error estimate. Bottom ticks mark absent movement in at least one window.'
          if detail else 'Bottom ticks mark gaps in the vigor record. Pre uses CS numbers. Trial numbering restarts in Training and Test.')
    text(.023,7.36,note,7.9,TEXT)
    out=io.BytesIO()
    fig.savefig(out,format='png',dpi=176,facecolor='white')
    plt.close(fig)
    buf=out.getvalue()
    with Image.open(io.BytesIO(buf)) as pic:
        pic.load()
        assert pic.width>1700 and pic.height>=1300
    return buf


def build_five():
    paths=[Path(__file__),Path(v.__file__),v.root/'uv.lock']
    styles,measured=v.style_review(paths)
    expected=v.get(VIEW/'manifest.json')
    assert styles==expected['style_refs']
    assert json.loads(json.dumps(measured))==expected['reference_measurements']
    raw,ref,review=five_display()
    files={'trajectories.png':comparison(raw,ref,False),
           'decision-windows.png':comparison(raw,ref,True),
           'legend.txt':FIVE_LEGEND.encode('utf-8'),'producer.py':Path(__file__).read_bytes()}
    inputs={str(folder/'manifest.json'):digest for folder,digest in PINS.items()}
    inputs[str(review)]=v.sha(review)
    meta=dict(style_refs=styles,reference_measurements=measured,
              source_sha256={str(x):v.sha(x) for x in paths},input_sha256=inputs,
              display='Five original disagreements. Walk display, both years pooled. No fits or decisions changed.',
              fish=FISH,style='Nature-main and v02 viewer. Arial, larger study type, green focal and blue controls. PNG, no SVG roles.')
    return files,meta


def main():
    if sys.argv[1:] not in ([], ['--five']):
        raise SystemExit('Specify --five for the five original disagreements or omit it for D09.')
    batch = '--five' in sys.argv
    out = FIVE if batch else OUT
    assert not out.exists() and out.parent.resolve(strict=True)==out.parent
    start=datetime.now(timezone.utc).isoformat()
    files, meta=build_five() if batch else build()
    out.mkdir(exist_ok=False)
    for name,payload in files.items():
        with (out/name).open('xb') as f:
            f.write(payload)
        assert (out/name).read_bytes()==payload
    meta.update(revision=out.name,started_utc=start,elapsed_end=datetime.now(timezone.utc).isoformat(),
                head=v.git('rev-parse','HEAD'),cwd=str(Path.cwd()),python=sys.version,
                command=[sys.executable,'-B','-X','utf8','-m','scripts.paper.figure_03.show_retained_fish',*sys.argv[1:]],
                chat=os.environ.get('CODEX_THREAD_ID'),files={k:v.sha(out/k) for k in files},status='complete')
    with (out/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
    print(out, v.sha(out/'manifest.json'))


if __name__=='__main__':
    main()
