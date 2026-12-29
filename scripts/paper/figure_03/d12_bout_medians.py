"""Descriptive sensitivity for one fish. Keep the original D12 observations and every gap."""
from pathlib import Path
import io
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from scripts.paper.figure_03 import d12_vigor_swimming as d
from scripts.paper.figure_03.delay_dynamics import support

p = d.prev
RUN = 'd12-bout-medians-20261229-v01'
DATA, VIEW = p.db / RUN, p.study.parent / RUN
PARENT = '440bbd44885f6dbcb7ae93c1a3666ec36a93c92d6c34ec088543747c499e5938'
SHOW = [('Late Pre', range(10, 15)), ('Training', range(15, 17)), ('Early Test', range(65, 70))]


def sample_packet():
    manifest = d.DATA / 'manifest.json'
    assert p.sha(manifest) == PARENT
    meta = p.get(manifest)
    assert meta['status'] == 'complete' and meta['revision'] == d.RUN
    hashes = {**meta['input_sha256'], **meta['files'], str(manifest): PARENT}
    sources = meta['source_sha256'].copy()
    precision = p.get(p.q / 'manifest.json')
    for name in ('common.py', 'support.py'):
        key = str((Path(support.__file__).parent / name).relative_to(p.root))
        sources[key] = precision['files']['sources/' + name]
    sources[str(Path(__file__).relative_to(p.root))] = p.sha(__file__)
    assert all(p.sha(k) == v for k, v in {**sources, **hashes}.items())
    assert support.SEED == precision['seed'] and support.B == 5000
    # Resolve D12 through the original audit, then match every observed trial to the packet.
    choices = d.sparse.SOURCE / 'decisions.csv'
    assert str(choices) in hashes
    dec = pd.read_csv(choices)
    reasons = list(d.sparse.REASONS)
    cases = dec.loc[dec.group.eq('Delay') & dec.scenario.eq('Pooled') & dec.reason.isin(reasons)].copy()
    cases['order'] = cases.reason.map(reasons.index)
    fish = cases.sort_values(['order', 'npre', 'ntest', 'fish']).iloc[11].fish
    packet = p.o / 'samples' / (fish + '.npz')
    assert str(packet) in hashes
    x = pd.read_csv(d.DATA / 'd12.csv').set_index('cs', verify_integrity=True)
    assert list(x.index) == list(range(5, 95)) and not x.overlap.any()
    sched = pd.read_parquet(p.o / 'scheduled.parquet', filters=[('fish', '=', fish)])
    sched = sched.set_index('trial', verify_integrity=True).loc[x.index]
    assert not sched.shock_overlap_100ms.any()
    np.testing.assert_allclose(x.vigor_pct, p.pct(sched.raw), equal_nan=True)
    fields = ['phase', 'position']
    for label, src in [('baseline', 'baseline'), ('cue', 'response')]:
        k, n = (sched[src + '_' + t + '_nodes_100ms'] for t in ('moving', 'valid'))
        assert ((n > 0) & (k >= 0) & (k <= n)).all()
        np.testing.assert_allclose(x[label + '_pct'], 100 * k / n)
        x[label + '_below10'] = 10 * k < n
        fields.extend(label + suffix for suffix in ('_pct', '_below10', '_bouts'))
    return x[fields + ['vigor_pct', 'low_pct', 'high_pct']].copy(), fish, packet, hashes, sources


def trial(logs, bouts, bounds, rng):
    # Replay the draw order in support.runfish, including its secondary diagnostics,
    # so the two summaries see exactly the same resampled physical bouts.
    _, _, a, b, c, e = bounds
    sides = [slice(a, b), slice(c, e)]
    used = [np.unique(bouts[s]) for s in sides]
    ids = np.union1d(*used)
    weights = np.zeros((support.B, len(ids)), np.int32)
    for keys in ([ids] if np.intersect1d(*used).size else used):
        n = len(keys)
        if n:
            weights[:, np.searchsorted(ids, keys)] = rng.multinomial(n, np.full(n, 1/n), size=support.B)
            rng.integers(0, max(n-1, 1), (1000, (n+1)//2))
    centers, samples = [], []
    for side, keys in zip(sides, used, strict=True):
        obs = logs[side]
        idx = np.searchsorted(ids, bouts[side])
        local = np.searchsorted(ids, keys)
        per = np.array([np.median(obs[idx == j]) for j in local])
        centers.append([np.median(obs), np.median(per)] if len(per) else [np.nan, np.nan])
        samples.append([support.bootstrap(obs, idx, weights), support.bootstrap(per, local, weights)])
        for size in (1, 2, 4, 8, 16):
            if len(keys) >= 4 and size <= len(keys)//2:
                for _ in range(3):
                    rng.permutation(local)
    points = np.subtract(*centers[::-1])
    draws = np.subtract(*samples[::-1])
    return [len(keys) for keys in used], p.pct([[val, *support.stats(rep)[2:]] for val, rep in zip(points, draws, strict=True)])


def compare():
    x, fish, packet, hashes, sources = sample_packet()
    rng = np.random.default_rng([support.SEED, int(fish.replace('_', ''))])
    other = []
    with np.load(packet) as data:
        logs, bouts = data['logs'], data['bout']
        for (_, row), bounds in zip(x.iterrows(), data['off'], strict=True):
            counts, estimates = trial(logs, bouts, bounds, rng)
            assert counts == [row.baseline_bouts, row.cue_bouts]
            np.testing.assert_allclose(estimates[0], [row.vigor_pct, row.low_pct, row.high_pct],
                                       rtol=0, atol=1e-9, equal_nan=True)
            other.append(estimates[1])
    x[['equal_pct', 'equal_low', 'equal_high']] = np.array(other)
    assert x.equal_pct.isna().equals(x.vigor_pct.isna())
    assert x.low_pct.isna().equals(x.equal_low.isna())
    return x, hashes, sources


def draw(x):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ink, gray, purple, gold = d.INK, d.GRAY, '#6942AE', '#FFE4A9'
    fig = plt.figure(figsize=(202/25.4, 109/25.4), dpi=220, facecolor='white')

    def label(px, py, value, size=7.6, color=ink, bold=False, align='left'):
        fig.text(px, py, value, fontsize=size, ha=align, va='center', color=color,
                 family='Arial', weight='bold' if bold else 'normal')

    label(.025, .944, 'D12    /    How much did vigor change during the cue?', 10.8, bold=True)
    label(.025, .879, 'Each pair uses the same swimming observations.', 7.6, gray)
    keys = [Line2D([], [], color=col, marker=m, markersize=5, lw=0, label=txt)
            for col, m, txt in [(d.PINK, 'o', 'All samples pooled'), (purple, 'D', 'Each bout weighted equally')]]
    fig.legend(handles=keys, loc='center right', bbox_to_anchor=(.99, .879), ncol=2,
               frameon=False, handletextpad=.22, columnspacing=.7, fontsize=7.55, labelcolor=ink)
    groups = [(title, x.loc[list(cs)]) for title, cs in SHOW]
    fields = ['vigor_pct', 'low_pct', 'high_pct', 'equal_pct', 'equal_low', 'equal_high']
    seen = pd.concat([frame for _, frame in groups])[fields]
    lim = max(60, 10 * np.ceil((np.nanmax(np.abs(seen.to_numpy())) + 4)/10))
    left = .168
    unit = .0625
    for i, (title, frame) in enumerate(groups):
        count = len(frame)
        ax = fig.add_axes([left, .432, unit*count, .316])
        ax.set_xlim(-.5, count-.5)
        ax.set_ylim(-lim, lim)
        ax.set_title(title, fontsize=8.5, fontweight='bold', loc='center', color=ink, pad=5)
        ax.set_yticks([-50, -25, 0, 25, 50])
        ax.tick_params(length=2, width=.55, colors=gray, labelsize=7.7, pad=2)
        ax.set_xticks(np.arange(count), frame.position)
        ax.spines[['top', 'right']].set_visible(False)
        for key in ['left', 'bottom']:
            ax.spines[key].set_color(gray)
            ax.spines[key].set_linewidth(.55)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('Vigor change (%)', fontsize=8.2, fontweight='bold', color=ink)
        ax.axhline(0, color='#8E9FAA', lw=.7, zorder=-1)
        for j, (_, r) in enumerate(frame.iterrows()):
            if pd.isna(r.vigor_pct):
                ax.text(j, .55, 'No\nratio', ha='center', va='center', color=gray,
                        fontsize=7, transform=ax.get_xaxis_transform(), backgroundcolor='white')
            else:
                for shift, (col, lo, hi), color, mk in [
                    (-.128, fields[:3], d.PINK, 'o'), (.128, fields[3:], purple, 'D')
                ]:
                    if pd.notna(r[lo]):
                        ax.vlines(j+shift, r[lo], r[hi], lw=1.05, color=color)
                    ax.scatter(j+shift, r[col], marker=mk, s=24, color=color, ec='white', lw=.45, zorder=4)
            cx = left + unit*(j+.5)
            for row, key in enumerate(['baseline', 'cue']):
                val = r[key+'_pct']
                y = .292 - row*.069
                fill = '#DEE4E8' if val == 0 else gold if r[key+'_below10'] else '#F0F5F7'
                fig.add_artist(Rectangle((cx-.48*unit, y-.032), .96*unit, .064,
                                         transform=fig.transFigure, fc=fill, lw=0))
                label(cx, y, f'{val:.1f}%' if val else '0%', 7.4, bold=bool(val < 10), align='center')
            label(cx, .149, f'{int(r.baseline_bouts)} / {int(r.cue_bouts)}', 7.5, gray, align='center')
        left += unit*count + .026
    for y, name in [(.292, 'Baseline'), (.223, 'Cue'), (.149, 'Bouts  B / C')]:
        label(.15, y, name, 7.75, ink, True, 'right')
    label(.026, .075, 'Amber marks swimming for less than 10% of a window. Gray marks no swimming. B / C gives baseline and cue bout counts.', 7.05, gray)
    label(.026, .032, 'Bars show 95% resampling ranges when both windows have at least two bouts. These are selected trials from one fish.', 7.05, gray)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=220)
    plt.close(fig)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        im.verify()
    return buf.getvalue()


def main():
    start = d.now()
    assert __debug__ and Path.cwd() == p.root == p.root.resolve()
    for folder in (DATA, VIEW):
        assert folder.parent.resolve(strict=True) == folder.parent and not folder.exists()
    head = p.git('rev-parse', 'HEAD')
    x, hashes, sources = compare()
    paths = []
    styles, measurements = p.style_review(paths)
    assert all(p.sha(f) == hashes[str(f)] for f in paths)
    photo = draw(x)
    obs = x.dropna(subset=['vigor_pct'])
    low = obs.baseline_below10 | obs.cue_below10
    one = (obs.baseline_bouts == 1) | (obs.cue_bouts == 1)
    summary = dict(paired=len(obs), below10=int(low.sum()), single=int(one.sum()),
                   both=int((one & low).sum()), sign_changes=int((obs.equal_pct*obs.vigor_pct < 0).sum()),
                   median_absolute_difference_pp=float((obs.equal_pct - obs.vigor_pct).abs().median()))
    record = dict(revision=RUN, parent=d.RUN, chat=os.environ['CODEX_THREAD_ID'],
                  started_utc=start, command=sys.orig_argv, head=head,
                  parent_manifest=str(d.DATA / 'manifest.json'), parent_sha256=PARENT,
                  input_sha256={k: hashes[k] for k in hashes if k.endswith(('d12.csv', 'decisions.csv', 'scheduled.parquet', 'precision\\manifest.json'))},
                  source_sha256=sources, style_refs=styles, reference_measurements=measurements,
                  versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__),
                  scope='Exploratory D12 only, 90 scheduled trials. Same masks, 100 ms margins and positive speeds. Checked all parent input hashes. No flag changes the data or a label.',
                  method='Each window uses either all positive in-bout log speeds or the median of physical bout medians of those same logs inside that window. Change = 100 * expm1(cue minus baseline). Flag 10 * moving < valid separately. Zero swimming precludes a ratio.',
                  error='Replayed precision/support.runfish seed and 5000 whole-bout draws, shared draws across summaries. Reproduced stored pooled point and endpoints for every trial. Central 95% resampling ranges, unavailable with fewer than two contributing bouts per side. No calibrated coverage claim.',
                  display='Late Pre, first two Training trials and first five Test trials, chosen after inspection to show discordant warnings. Dark pink and purple distinguish summaries. Amber = positive swimming below 10%, gray = none. No control comparison.',
                  summary=summary)
    assert p.git('rev-parse', 'HEAD') == head
    assert all(p.sha(f) == h for f, h in {**hashes, **sources}.items())
    payload = {DATA/'trials.csv': x.to_csv().encode(), DATA/'producer.py': Path(__file__).read_bytes(),
               VIEW/'d12-bout-medians.png': photo}
    json.dumps(record, allow_nan=False)
    DATA.mkdir()
    VIEW.mkdir()
    for path, data in payload.items():
        with path.open('xb') as handle:
            handle.write(data)
        assert path.read_bytes() == data
    record.update(status='complete', completed_utc=d.now(), files={str(f): p.sha(f) for f in payload})
    manifest = DATA / 'manifest.json'
    with manifest.open('x', encoding='utf-8') as fp:
        json.dump(record, fp, allow_nan=False, indent=1, ensure_ascii=False)
    assert p.get(manifest) == json.loads(json.dumps(record))
    print(RUN, p.sha(manifest), summary)
    print(x.loc[[10, 11, 12, 13, 14, 15, 16, 65, 66, 67, 68, 69]].round(2).to_string())


if __name__ == '__main__':
    main()
