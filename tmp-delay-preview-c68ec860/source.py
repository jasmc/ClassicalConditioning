import hashlib, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(r'F:\Digested Data\paper-behavioral-reanalysis\delay-pooled-observations-20261205-v1')
key = 'c68ec860b34cc0af25c6f182964c34fa74f54cbd71c65c2bcab89eed8c961823'
snap = root / 'snapshots' / key
raw = (snap / 'manifest.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'ef73821cab6b63bac0a0c97a091cee55c2fd049c96d73742b39539d4bd66e8bd'
m = json.loads(raw)
invdata = (snap / 'delay-inventory.csv').read_bytes()
assert hashlib.sha256(invdata).hexdigest() == m['numerical_files_sha256']['delay-inventory.csv']
inv = pd.read_csv(io.BytesIO(invdata))
rows = []
for _, r in inv[inv.current_rule_eligible.eq(True)].iterrows():
    p = Path(r.cs_results)
    b = p.read_bytes()
    assert hashlib.sha256(b).hexdigest() == m['inputs'][r.recording_id][str(p)]
    t = pd.read_csv(io.BytesIO(b)) if p.suffix == '.csv' else pd.read_parquet(io.BytesIO(b))
    t = t.rename(columns={'source_ordinal': 'trial', 'acquisition_cs': 'trial'})
    for label, lo, hi in [('Pre', 10, 14), ('Early test', 65, 69), ('Late test', 90, 94)]:
        z = t.loc[t.trial.between(lo, hi), 'response_log_median'] - t.loc[t.trial.between(lo, hi), 'baseline_log_median']
        z = z[np.isfinite(z)]
        rows.append(dict(fish=r.recording_id, condition=r.assignments.split(' / ')[1], block=label, n_trials=len(z), value=z.median() if len(z) >= 3 else np.nan))
df = pd.DataFrame(rows)
assert df.fish.nunique() == 54
out = Path('tmp-delay-preview-c68ec860')
out.mkdir(exist_ok=True)
df.to_csv(out / 'block-values.csv', index=False)
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for ax, condition in zip(axs, ['Control', 'Delay']):
    d = df[df.condition == condition].pivot(index='fish', columns='block', values='value').reindex(columns=['Pre', 'Early test', 'Late test'])
    for _, row in d.iterrows():
        ax.plot(range(3), row, marker='o', ms=2, lw=.6, alpha=.25, color='#345f72')
    ax.plot(range(3), d.median(), marker='o', color='black', lw=2)
    ax.axhline(0, color='black', lw=.6)
    ax.set_xticks(range(3), ['Pre\n10–14', 'Early test\n65–69', 'Late test\n90–94'])
    ax.set_title(f'{condition} (n={len(d)})')
    ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('Response − baseline median log vigor')
fig.suptitle('Figure 2 D — provisional observational preview')
fig.tight_layout()
fig.savefig(out / 'figure2-delay-D-preview.svg')
fig.savefig(out / 'figure2-delay-D-preview.png', dpi=180)
(out / 'legend.txt').write_text('Provisional descriptive panel D: per fish, median of trial response-minus-baseline median log vigor, baseline [-15,0) s, response [0,9) s, at least 3 eligible trials per block. Lines connect fish; black line is per-block median. No inferential tests. QC-passing observational subset, whole-fish adjudication pending. Snapshot ' + key + ' manifest SHA-256 ' + hashlib.sha256(raw).hexdigest(), encoding='utf-8')
print(df.groupby(['condition', 'block']).value.count())
