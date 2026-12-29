"""Build the offline Figure 3 picker from the retained individual walks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import show_retained_walk as saved
from classical_conditioning.figures.presentation_profiles import load_presentation_profile

run, root = saved.run, saved.v
DATA = run.DATA
VERSION = run.RUN.removesuffix('v01')+'v03'
OUT = saved.VIEW.parent/VERSION
TEMPLATE = Path(__file__).with_suffix('.html')
KEYS = ['walk','raw','lower','upper','low_motion','reason']
DESCRIPTION = """Exploratory trial display of the provisional Delay histories after both discard lists.
Use the retained single-fish phase walks at measured, supported positions only. At each position
pool the eligible unpaired walks across both series with one vote per fish. Recompute the median,
25th and 75th percentiles on the fitted log contrasts using linear interpolation. Express each
as 100 * expm1(log contrast). Require three peers. Exclude an inspected unpaired fish throughout.
The display also offers pooling within one series. Contributors change by slot. No alignment,
late Pre match, prediction interval, learner threshold or model refit. Displaying other controls
does not make the pool independent evidence. Historical activity flags can select for movement.
Manual marks and notes are scoped to this source version in the local browser and optional export.
No paper selection, fish decision or classification is written back."""


def read_checked():
    roster,trials,parents = saved.read()
    study = root.get(saved.VIEW/'manifest.json')
    assert study['status']=='complete' and study['source_manifest']==parents
    inputs = dict(parents)
    inputs[str(saved.VIEW/'manifest.json')] = root.sha(saved.VIEW/'manifest.json')
    for parent in (DATA,saved.VIEW):
        rec = root.get(parent/'manifest.json')
        assert rec['status']=='complete' and rec['elapsed_end']>rec['started_utc']
        for filename,digest in rec['files'].items():
            assert root.sha(parent/filename)==digest,filename
        for path,h in rec.get('input_sha256',{}).items():
            assert root.sha(path)==h,path
    roster = roster.set_index('label',verify_integrity=True)
    assert roster.index.tolist()==study['order']
    assert roster.condition.value_counts().to_dict()=={'Delay':19,'Control':15}
    assert roster.index.str[0].tolist()==roster.condition.map({'Control':'U','Delay':'D'}).tolist()
    selection = pd.read_csv(DATA/'roster.csv').set_index('label',verify_integrity=True)
    assert selection.index.equals(roster.index) and not selection.either.any()
    trials = trials.sort_values(['label','trial'])
    assert trials.set_index(['label','trial']).index.is_unique
    assert trials.groupby('label').trial.apply(lambda x:x.tolist()==list(range(5,95))).all()
    assert trials.walk.notna().equals(trials.use.notna())
    assert trials.groupby('label').walk.count().equals(roster.usable.sort_index())
    assert trials.reason.eq('used').equals(trials.walk.notna())
    assert trials.walk.dropna().between(-.89,.59).all()
    assert trials.lower.dropna().ge(-.89).all() and trials.upper.dropna().le(.59).all()
    return roster,trials,inputs


def records(roster,trials):
    """Only study-local labels and measurements used by the viewer are carried over."""
    fish = {}
    for label,row in roster.iterrows():
        tab = trials.loc[trials.label.eq(label)].set_index('trial')
        obj = {'year':int(row.series),'used':int(row.usable)}
        for key in KEYS:
            col = tab[key]
            if key in ('walk','lower','upper','raw'):
                col = col.round(9)
            obj[key] = col.astype(object).where(col.notna(),None).tolist()
        fish[label] = obj
    return fish


def check_pools(roster,trials,fish):
    """Independently verify the browser's log-scale median, quartiles and support."""
    data = trials.pivot(index='trial',columns='label',values='walk')
    result = {}
    controls = roster.index[roster.condition.eq('Control')]
    for series in (0,2022,2024):
        members = [x for x in controls if not series or fish[x]['year']==series]
        frame = data[members]
        q = frame.quantile([.25,.5,.75],axis=1,interpolation='linear').T
        q.loc[frame.count(axis=1)<3,:] = np.nan
        result[str(series)] = {'n':frame.count(axis=1).tolist(),
            'quartiles':json.loads(q.to_json(orient='values',double_precision=10))}
        for j in range(90):
            values = [fish[k]['walk'][j] for k in members if fish[k]['walk'][j] is not None]
            assert len(values)==result[str(series)]['n'][j]
            if len(values)>=3:
                np.testing.assert_allclose(np.percentile(values,[25,50,75]),q.iloc[j],atol=1.e-8,rtol=0)
    return result


def build():
    meta = run.base()
    assert __debug__ and Path.cwd()==root.root and OUT.parent.resolve(strict=True)==OUT.parent
    assert not OUT.exists()
    sources = [Path(run.__file__),Path(saved.__file__),TEMPLATE,root.root/'uv.lock']
    for path in sources:
        meta['source_sha256'][str(path)] = root.sha(path)
    roster,trials,parents = read_checked()
    fish = records(roster,trials)
    checked = check_pools(roster,trials,fish)
    paths = []
    styles,measures = root.style_review(paths)
    assert styles==root.get(saved.VIEW/'manifest.json')['style_refs']
    theme = load_presentation_profile('nature-main')
    for path in paths:
        meta['source_sha256'][str(path)] = root.sha(path)
    payload = dict(version=VERSION,parent=DATA.name,token=parents[str(DATA/'manifest.json')],
                   fish=fish,check=checked,stages={k:list(bounds) for k,bounds in run.STAGES.items()})
    template = TEMPLATE.read_text(encoding='utf8')
    assert template.count('@@PAYLOAD@@')==1
    page = template.replace('@@PAYLOAD@@',json.dumps(payload,separators=(',',':'),allow_nan=False))
    for role,value in [('FISH',saved.FISH),('PEER',saved.PEER),('GREEN',saved.GREEN),('AMBER',saved.AMBER),
                       ('NAVY',saved.NAVY),('BG',saved.BG),('MUTED',saved.MUTED)]:
        page = page.replace('@@'+role+'@@',value)
    assert '@@' not in page
    assert not any(key in page for key in pd.read_csv(DATA/'roster.csv').fish.astype(str))
    assert json.loads(page.split('id="source">')[1].split('</script>')[0])==payload
    meta.update(source_manifest=parents,order=roster.index.tolist(),legend=DESCRIPTION,
                style_refs=styles,reference_measurements=measures,
                style='nature-main interactive study using the retained-walk roles. Larger Arial, blue peer band and green fish. The interactive surface uses SVG with repeated phase panels, no publication state.',
                typography=theme.contract['typography'],numerical_revision=DATA.name)
    files = {'review.html':page.encode(), 'producer.py':Path(__file__).read_bytes(),
             'template.html':TEMPLATE.read_bytes()}
    for path,h in {**parents,**meta['source_sha256']}.items():
        assert root.sha(path)==h,path
    assert root.git('rev-parse','HEAD')==meta['head']
    return files,json.loads(json.dumps(meta))


if __name__=='__main__':
    files,metadata=build()
    assert not OUT.exists()
    OUT.mkdir()
    for name,payload in files.items():
        path=OUT/name
        with path.open('xb') as f:
            f.write(payload)
        assert path.read_bytes()==payload
    record=dict(metadata,files={key:root.sha(OUT/key) for key in files},
                elapsed_end=run.r.START(),status='complete',revision=VERSION)
    with (OUT/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(record,f,indent=2)
    assert root.get(OUT/'manifest.json')==record
    print(OUT,root.sha(OUT/'manifest.json'))
