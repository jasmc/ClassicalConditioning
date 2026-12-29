"""Audit missing measurements under the saved pooled Test rule. Run as a module."""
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
from classical_conditioning.pc_working_storage import canonical_pc_reference
from scripts.paper.figure_03 import test_vigor_methods as prev
from scripts.paper.figure_03.delay_score_inputs import physical_samples

RUN = 'test-vigor-sparse-20261229-v01'
DATA = prev.db / RUN
STUDY = prev.study.parent / RUN
SOURCE = prev.db / 'test-vigor-pooled-20261229-v01'
POSITIONS = [10, 11, 12, 13, 14, 65, 66, 67]
REASONS = {'both sparse': 'Both', 'sparse Pre': 'Pre', 'sparse Test': 'Test'}
STATUS = ['Neither', 'CS only', 'Baseline only', 'Single bout', 'Usable']
PHASES = ['Late Pre', 'Early Test']
sha, get = prev.sha, prev.get


def inputs():
    inv, t, r, _, paths, code = prev.load_and_verify()
    man = SOURCE / 'manifest.json'
    assert sha(man) == 'fe9892150f9f08a00ab4cf1c89088a166b39d407cd67afd3d301d4a11cde39b9'
    v = get(man)
    assert v['status'] == 'complete' and v['revision'] == SOURCE.name
    assert all(sha(f) == v['input_sha256'][str(f)] for f in paths)

    def bind(f, digest):
        assert f.resolve(strict=True).is_relative_to(prev.root.parent) and sha(f) == digest
        paths.append(f)
        return f

    def saved(name):
        return bind(SOURCE / name, v['files'][str(SOURCE / name)])

    paths.append(man)
    saved('producer.py')
    saved('rule.txt')
    saved('reasons.csv')
    saved('summary.csv')
    dec = pd.read_csv(saved('decisions.csv'), dtype={'test_mask': str, 'pre_mask': str})
    primary, alt = [dec.loc[dec.scenario.eq(k)].set_index('fish', verify_integrity=True).loc[inv.index]
                    for k in ['Pooled', 'Include single bouts']]
    assert len(primary) == len(inv) == 75
    assert primary.group.equals(inv.condition) and alt.group.equals(primary.group)
    ix = pd.MultiIndex.from_product([inv.index, POSITIONS], names=['fish', 'trial'])
    old = prev.dest / 'trial-inputs.csv'
    tidy = pd.read_csv(bind(old, v['input_sha256'][str(old)])).set_index(['fish','trial'],verify_integrity=True)
    t = t.loc[ix].copy()
    t['se'] = r.loc[ix, 'se']
    for col in ['raw','se','baseline_moving_nodes_100ms','response_moving_nodes_100ms',
                'baseline_valid_nodes_100ms','response_valid_nodes_100ms']:
        np.testing.assert_allclose(t[col], tidy.loc[ix, col], atol=1e-12, equal_nan=True)
    assert not t.shock_overlap_100ms.any()
    finite = t.raw.notna() & t.se.notna()
    for test, rule in [(primary, finite), (alt, t.raw.notna())]:
        for positions, column, count in [(POSITIONS[:5], 'pre_mask', 'npre'), (POSITIONS[5:], 'test_mask', 'ntest')]:
            mask = rule.unstack().loc[inv.index, positions]
            np.testing.assert_array_equal(mask.sum(axis=1), test[count])
            np.testing.assert_array_equal(mask.astype(int).astype(str).agg(''.join, axis=1), test[column])
    sparse = primary.loc[primary.reason.isin(REASONS)].copy()
    assert len(sparse) == 25 and sparse.category.eq('Unclassified').all()
    qm = get(prev.q / 'manifest.json')
    win = pd.read_parquet(bind(prev.q / 'windows.parquet', qm['files']['windows.parquet']))
    win = win.set_index(['fish','trial','window'], verify_integrity=True)
    om = get(prev.o / 'manifest.json')
    prov = get(prev.db / 'delay-cs-us-event-window-shard-20261207-v1/input-provenance.json')
    origin = prev.root / 'scripts/paper/figure_03/delay_score_inputs.py'
    bind(origin, om['bindings'][str(origin)])
    for path in [Path(prev.__file__), Path(__file__), origin]:
        code[str(path.relative_to(prev.root))] = sha(path)
    assert sha(prev.__file__) == v['source_sha256'][str(Path(prev.__file__).relative_to(prev.root))]
    return inv, t, sparse, alt, win, prov, paths, code


def clipped(runs, a, b):
    selected = runs[(runs[:, 0] < b) & (runs[:, 1] > a)]
    return np.clip(selected, a, b)


def length(runs):
    return int(np.sum(runs[:, 1] - runs[:, 0]))


def audit(inv, t, selected, alt, win, prov, paths):
    trials, fishrows, strokes = [], [], []
    counters = dict(Delay=0, Control=0)
    order = selected.assign(arm=selected.group.eq('Control'), deficit=selected.reason.map(list(REASONS).index))
    order = order.sort_values(['arm','deficit','npre','ntest','fish'])
    for fish, decision in order.iterrows():
        arm = decision.group
        counters[arm] += 1
        label = f'{arm[0]}{counters[arm]:02d}'
        bindings = {}
        _, exposure, epoch = physical_samples(dict(inv.loc[fish], fish=fish), bindings)
        assert bindings == prov['sample_sources'][fish]
        for k, digest in bindings.items():
            f = canonical_pc_reference(Path(k))
            assert f.resolve(strict=True).is_relative_to(prev.db) and sha(f) == digest
            paths.append(f)
        valid, bouts = [np.column_stack([x.first_grid_id, x.last_grid_id+1]) for x in exposure]
        with np.load(prev.o / 'samples' / (fish + '.npz')) as packet:
            bid, offsets, logs = (packet[k] for k in ['bout', 'off', 'logs'])
        raw_slots = []
        for j in POSITIONS:
            row = t.loc[(fish, j)]
            assert row.endpoint_relative_ms == 9000
            c = int(row.cue_ms)
            assert c == row.cue_ms
            a, b, d, e = [n for bounds in event_windows(c, c+9000, 100) for n in grid_edges(epoch, bounds)]
            onset, end = grid_edges(epoch, [c, c+9000])
            assert (b-a, e-d, end-a) == (10430, 6160, 16800)
            assert length(clipped(valid, a, end)) == end-a
            phase = PHASES[int(j >= 65)]
            z = dict(case=label, group=arm, phase=phase, cs=j, trial=j if j < 65 else j-64)
            for s, (name, lo, hi) in enumerate([('baseline', a, b), ('response', d, e)]):
                w = win.loc[(fish,j,name)]
                x, y = offsets[j-5, 2+s*2:4+s*2]
                nb = len(np.unique(bid[x:y]))
                m = length(clipped(bouts, lo, hi))
                assert (hi-lo) == row[name+'_valid_nodes_100ms']
                assert m == row[name+'_moving_nodes_100ms'] and abs(m/700 - w.moving_s) < 1e-9
                assert y-x == w.nf == row[name+'_positive_vigor_nodes_100ms'] and nb == w.nb
                assert (nb == 0) == (m == 0) and (nb >= 2) == np.isfinite(w.se)
                if y > x:
                    assert abs(np.median(logs[x:y])-w['median']) < 1e-10
                key = ['baseline', 'cs'][s]
                z[key+'_bouts'] = nb
                z[key+'_swim_s'] = m/700
                z[key+'_valid_s'] = (hi-lo)/700
                z[key+'_se'] = w.se
            nb, nc = z['baseline_bouts'], z['cs_bouts']
            assert np.isfinite(row.raw) == (min(nb,nc) > 0)
            assert np.isfinite(row.se) == (min(nb,nc) >= 2)
            raw_slots.append(int(min(nb,nc) > 0))
            reason = (0 if not nb and not nc else 1 if not nb else 2 if not nc
                      else 3 if min(nb,nc) == 1 else 4)
            z.update(state=STATUS[reason], usable=reason == 4, raw_log_ratio=row.raw, contrast_se=row.se,
                     one_bout_limit=('both' if nb == nc == 1 else 'baseline' if nb == 1 else 'CS')
                     if reason == 3 else '')
            if reason == 2:
                # Check the two scoring margins and cue end before describing an entire silent CS.
                segments = clipped(bouts, a, end)
                assert np.all(segments[:,1] <= b)
                rel = (segments/700 - (c-epoch)/1000)
                z['gap_to_cs_s'] = -rel[-1,1]
                for left, right in rel:
                    strokes.append(dict(case=label, phase=phase, cs=j, start_s=left, end_s=right))
            trials.append(z)
        n, m = sum(raw_slots[:5]), sum(raw_slots[5:])
        assert (n, m) == tuple(alt.loc[fish,['npre','ntest']])
        fishrows.append(dict(case=label,group=arm,short_in=REASONS[decision.reason],pre=int(decision.npre),
                             test=int(decision.ntest),pre_with_singles=n,test_with_singles=m,
                             sufficient_with_singles=(n>=3 and m>=2)))
    tab, roster, intervals = map(pd.DataFrame, (trials, fishrows, strokes))
    assert len(tab)==200 and not tab.duplicated(['case','cs']).any()
    assert roster.short_in.value_counts().to_dict()=={'Both':14,'Pre':5,'Test':6}
    assert int(roster.sufficient_with_singles.sum()) == 6
    counts = []
    for group in ['All','Delay','Control']:
        for phase in PHASES:
            block = tab[tab.phase.eq(phase)]
            if group != 'All':
                block = block[block.group.eq(group)]
            for state in STATUS:
                sub = block[block.state.eq(state)]
                counts.append(dict(group=group,phase=phase,state=state,trials=len(sub),all_trials=len(block),
                                   fish=sub.case.nunique(),all_fish=block.case.nunique()))
    return tab, roster, intervals, pd.DataFrame(counts)

NAVY = '#112F3E'
SLATE = '#415A69'
TEAL = '#006F58'
PINK, BLUE = '#D22B85', '#007CAB'
AMBER = '#B76304'
PALE = '#EDF2F4'


def canvas(width, height):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    f = plt.figure(figsize=(width/25.4, height/25.4), dpi=220, facecolor='white')
    a = f.add_axes([0,0,1,1], xlim=(0,width), ylim=(height,0))
    a.set_axis_off()
    def box(x,y,w,h,fc):
        return a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor='none'))
    def txt(x,y,text,sz=7.6,color=NAVY,bold=False,align='left'):
        a.text(x,y,text,ha=align,va='center',family='Arial',fontsize=sz,color=color,
               weight='bold' if bold else 'normal',zorder=4)
    return f, a, box, txt


def png(f):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    f.savefig(buf,format='png',dpi=220,metadata={'Title':'Figure 3   |   Availability of cue vigor'})
    plt.close(f)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        im.verify()
    return buf.getvalue()


def summary(counts):
    f,a,box,txt = canvas(188,100)
    txt(5,7,'Which trials had a usable vigor measurement?',10.7,bold=True)
    txt(5,14,'Same 25 fish in both phases. Each trial appears once. Bars use a common scale from 0 to 50% of scheduled trials.',7.3,SLATE)
    for x,title,sub in [(76,'Late Pre','CS 10–14   ·   125 trials'),(132,'Early Test','Tests 1–3   ·   75 trials')]:
        txt(x,23,title,8.6,bold=True)
        txt(x,28,sub,7.15,SLATE)
    txt(5,25,'Swimming detected',8.4,bold=True)
    labels = ['Neither window','CS only','Baseline only','Both, one bout limits precision','Both, usable vigor contrast']
    colors = ['#657C8A','#748FAD','#754893',AMBER,TEAL]
    for k,(label,col) in enumerate(zip(labels,colors)):
        y = 37+k*10.4
        txt(5,y,label,7.65,col,k in [2,4])
        for x,phase in zip([76,132],PHASES):
            sub = counts[(counts.phase==phase)&(counts.state==STATUS[k])&(counts.group=='All')].iloc[0]
            ratio = sub.trials/sub.all_trials
            box(x,y-2.2,29,4.4,PALE)
            box(x,y-2.2,29*ratio/.50,4.4,col)
            txt(x+31,y,f'{sub.trials}  ({ratio:.1%})',7.4,NAVY,True)
    box(5,85,178,.25,'#CCD9DE')
    txt(5,89.8,'The two windows are the 14.9 s baseline and the 8.8 s cue (CS). All scored windows had full tracking.',7.15,SLATE)
    txt(5,95,'A single contributing bout in either window prevents the current method from estimating uncertainty.',7.15,SLATE)
    return png(f)


def matrix(tab, roster):
    f,a,box,txt = canvas(201,184)
    txt(5,6.6,'How many bouts contributed to vigor?',10.8,bold=True)
    txt(5,13,'Each pair shows baseline (B) and cue (CS). Counts on the right show how many trials met the rule.',7.5,SLATE)
    palette = [('#E9EEF1','#506673'),('#FFDEA3','#874100'),('#BBE3D7','#084837')]
    for x,label,k in [(5,'0   No swimming',0),(50,'1   No error estimate',1),(104,'2 or more   Error available',2)]:
        box(x,17,4,3.8,palette[k][0])
        txt(x+5.5,18.9,label,7.1,palette[k][1],True)
    txt(5,27.2,'Fish',7.4,bold=True)
    txt(19,27.2,'Short in',7.4,bold=True)
    txt(72,27.2,'Late Pre',8.0,bold=True,align='center')
    txt(132.5,27.2,'Early Test',8.0,bold=True,align='center')
    txt(176,27.2,'Usable trials',7.8,bold=True,align='center')
    box(37,30,70,.36,'#597281')
    box(112,30,42,.36,'#597281')
    box(159,30,35,.36,'#597281')
    centers = [44+14*i for i in range(5)]+[119+14*i for i in range(3)]
    for x,j in zip(centers,POSITIONS):
        txt(x,33.6,str(j) if j<65 else str(j-64),7.2,bold=True,align='center')
        for dx,lab in [(-3.2,'B'),(3.2,'CS')]:
            txt(x+dx,38,lab,6.2,SLATE,align='center')
    for x,lab,req in [(167,'Pre','≥3 of 5'),(186,'Test','≥2 of 3')]:
        txt(x,33.6,lab,7.15,bold=True,align='center')
        txt(x,38,req,6.5,SLATE,align='center')
    for k,z in enumerate(roster.itertuples()):
        y = 43+4.96*k+2.6*(k>=13)
        color = PINK if z.group=='Delay' else BLUE
        txt(5,y,z.case,7.0,color,True)
        txt(19,y,z.short_in,6.95,SLATE)
        for x,t in zip(centers,tab.loc[tab.case==z.case].itertuples(),strict=True):
            for dx,n in [(-3.2,t.baseline_bouts),(3.2,t.cs_bouts)]:
                fc,fg=palette[min(n,2)]
                box(x+dx-3.1,y-2.28,6.2,4.56,fc)
                txt(x+dx,y,str(n),6.6,fg,n==1,'center')
        for x,n,goal in [(167,z.pre,3),(186,z.test,2)]:
            txt(x,y,str(n),7.25,TEAL if n>=goal else NAVY,True,'center')
        if z.sufficient_with_singles:
            txt(193,y,'*',10,AMBER,True,'center')
        if k == 12:
            box(5,y+3.68,189,.25,'#9EB4BF')
    txt(5,171.5,'D   Delay',7.3,PINK,True)
    txt(31,171.5,'C   Control',7.3,BLUE,True)
    txt(61,171.5,'Codes are local to this review. A gray zero is a tracked window with no detected swimming.',7.05,SLATE)
    txt(5,178.3,'*   Counting single bouts would bring this fish to both trial minimums. It could still fail other criteria.',7.25,AMBER,True)
    return png(f)


def raster(tab, intervals):
    f,a,box,txt = canvas(196,158)
    txt(5,7,'When did swimming end before a silent cue?',10.7,bold=True)
    txt(5,14,'Only trials with swimming in baseline and none in the CS. Each bar is a detected swimming bout.',7.65,SLATE)
    x0, step = 37, 5.25
    def xpos(t):
        return x0+(15+t)*step
    txt(5,22,'Fish',7.3,bold=True)
    txt(21,22,'Trial',7.3,bold=True)
    txt(xpos(-7.5),22,'Baseline',7.9,bold=True,align='center')
    txt(xpos(4.5),22,'Cue',7.9,bold=True,align='center')
    txt(179,22,'Quiet before CS',7.1,bold=True,align='center')
    for phase,y0,tag in [(PHASES[0],26,'Pre'),(PHASES[1],102,'Test')]:
        block=tab[(tab.state=='Baseline only')&(tab.phase==phase)].sort_values('gap_to_cs_s',ascending=False)
        h = len(block)*4.45
        box(x0,y0,15*step,h,'#F1F4F6')
        box(xpos(0),y0,9*step,h,'#E5F3EE')
        for sec in [-10,-5,5]:
            box(xpos(sec)-.08,y0,.16,h,'#D0DDE0')
        for k,r in enumerate(block.itertuples()):
            y = y0+(k+.5)*4.45
            color = PINK if r.group=='Delay' else BLUE
            txt(5,y,r.case,6.7,color,True)
            txt(18,y,f'{tag} {r.trial}',6.65,SLATE)
            if k:
                box(x0,y-2.28,step*24,.23,'white')
            subset=intervals[(intervals.case==r.case)&(intervals.cs==r.cs)]
            assert abs(subset.end_s.max()+r.gap_to_cs_s)<1e-8
            for b in subset.itertuples():
                box(xpos(b.start_s),y-1.42,(b.end_s-b.start_s)*step,2.84,color)
            txt(184,y,f'{r.gap_to_cs_s:.2f} s',6.85,NAVY,False,'right')
        box(xpos(0)-.16,y0,.32,h,TEAL)
    for t in [-15,-10,-5,0,5,9]:
        txt(xpos(t),141.3,str(t).replace('-','−'),7,TEAL if t==0 else SLATE,t==0,'center')
    txt(xpos(-3),146.3,'Time from CS onset (s)',7.3,bold=True,align='center')
    txt(5,153,'D   Delay',7.25,PINK,True)
    txt(31,153,'C   Control',7.25,BLUE,True)
    txt(62,153,'The full 9 s cue is shown, including the 0.1 s margins excluded from scoring.',7.0,SLATE)
    return png(f)


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    import matplotlib
    start = now()
    assert __debug__ and Path.cwd() == prev.root == prev.root.resolve()
    for folder in (DATA, STUDY):
        assert folder.parent.resolve(strict=True) == folder.parent and not folder.exists()
    head = prev.git('rev-parse', 'HEAD')
    inv, t, sparse, alt, win, prov, paths, code = inputs()
    tab, roster, segments, summary_table = audit(inv,t,sparse,alt,win,prov,paths)
    styles, measurements = prev.style_review(paths)
    paths.append(prev.root.parent / 'Paper Figures/Recovery/Maintenance Records/repository-history'
                 / '2026-12-16-figure-03-presentation-check/figure-03-assembly-visual-proof.png')
    hashes = {str(f):sha(f) for f in set(paths)}
    panels = {'window-summary.png':summary(summary_table),'fish-by-trial.png':matrix(tab,roster),
              'bout-timing.png':raster(tab,segments)}
    tables = {'trials':tab,'fish':roster,'bouts':segments,'summary':summary_table}
    assets = {k+'.csv':df.to_csv(index=False).encode() for k,df in tables.items()}
    for raw in [*panels.values(), *assets.values()]:
        assert not any(i.encode() in raw for i in inv.index)
    assets['producer.py'] = Path(__file__).read_bytes()
    record = dict(revision=RUN, parent=SOURCE.name, chat=os.environ['CODEX_THREAD_ID'],
        command=sys.orig_argv, head=head, started_utc=start, source_sha256=code, input_sha256=hashes,
        versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,
                      matplotlib=matplotlib.__version__),
        style_refs=styles,reference_measurements=measurements,
        style='Exploratory PNGs. Frozen 3 and 2:G references and shared nature-main roles. Arial, larger text, darker group colors for contrast and a separate categorical palette for bout availability. No new paper artwork.',
        cohort='Pooled cases with reason both sparse, sparse Pre or sparse Test only. Schedule exclusion precedes counts. Local codes D or C by deficit, npre, ntest and then recording key. No link to previous display numbers.',
        rule='At least 3 late Pre (CS10–14) and 2 early Test (CS65–67) usable raw log contrasts with finite whole-bout SE. No 10% cutoff. Both periods reported for every selected fish.',
        measures='Detector-valid movement on the 700 Hz grid, seconds. Baseline [-15,-0.1) and cue [0.1,8.9). Bouts count distinct IDs contributing positive vigor. Subtract baseline median log speed from cue median. SEs in natural log units.',
        status_key='Neither, CS only or Baseline only refer to windows with swimming. Single bout means both windows had swimming but only one contributing bout in at least one window. Usable means the original method returned a contrast and SE.',
        timing='For baseline swimming with no cue swimming, plot each actual detected movement interval in [-15,9), clipped to that span, including scoring margins. Gap to onset measured from the right-exclusive end of the last bout on the grid. A quiet cue does not identify a triggered stop.',
        sensitivity='Count finite raw trials even without SE for coverage only. Matched to the Include single bouts masks. No new fit, imputation or classification. No causal inference or extrapolation from this selected set.')
    assert prev.git('rev-parse','HEAD') == head
    assert all(sha(p)==digest for p,digest in {**hashes,**code}.items())
    json.dumps(record,allow_nan=False)
    for folder,files in [(DATA,assets),(STUDY,panels)]:
        folder.mkdir()
        for name,raw in files.items():
            with (folder/name).open('xb') as f:
                f.write(raw)
            assert (folder/name).read_bytes() == raw
    record.update(status='complete',completed_utc=now(),
                  files={str(folder/name):sha(folder/name) for folder,files in [(DATA,assets),(STUDY,panels)]
                         for name in files})
    with (DATA/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(record,f,allow_nan=False,indent=1,ensure_ascii=False)
    assert get(DATA/'manifest.json') == json.loads(json.dumps(record))
    print(RUN, sha(DATA/'manifest.json'))
    print(summary_table[summary_table.group=='All'].to_string(index=False))


if __name__ == '__main__':
    main()
