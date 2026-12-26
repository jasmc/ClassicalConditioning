"""Publish an exploratory G17 comparison from the authenticated Delay run, with no refit."""
import html
import json
import os
import re
import subprocess
import urllib.parse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from classical_conditioning.figure_workspace import Snapshot, sha
from classical_conditioning.protected_storage import require_writable_storage
from scripts.paper.shared.frozen_style import inspect_style, reference

ROOT = Path.cwd().parent
FIG = ROOT / 'Paper Figures/Workspace/Figures/figure-02'
RUN = ROOT / 'Processed Data/paper-behavioral-reanalysis/figure-02g-gamm-band-20261225-v1'
ORIGINAL = FIG / 'panel-g/studies/frozen-style-comparison'
OUT = ORIGINAL.parent / 'gamm-band-20261225-v1'
DEC = FIG / 'assembly/versions/figure-02-event-windows-20261207-v1'
NS = '{http://www.w3.org/2000/svg}'
ET.register_namespace('', NS[1:-1])
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
ORD = np.arange(5, 95)
X = np.linspace(47.55224, 148.055319, 90)


def read(path):
    return json.loads(path.read_bytes())


def element(node, name):
    item = node.find(".//*[@id='" + name + "']")
    if item is None:
        raise ValueError(name)
    return item


def load():
    snap = Snapshot([__file__, RUN/'manifest.json', ORIGINAL/'manifest.json'])
    ref = reference('2:G', snap)
    original = read(ORIGINAL/'manifest.json')
    if sha((ORIGINAL/'manifest.json').read_bytes()) != 'c1b32f87b17168eb4a171ea618960ea378109a68ef8f5dfd7eee3c1de71be28c':
        raise ValueError('Check the original study identity')
    snap.bind_hashes({str(ROOT/k): h for k,h in original['inputs'].items()})
    snap.bind_hashes({str(ORIGINAL/k): h for k,h in original['outputs'].items()})
    manifest = read(RUN/'manifest.json')
    snap.bind_hashes({str(RUN/k):h for k,h in manifest['outputs'].items()})
    snap.bind_hashes(read(RUN/'run.json')['inputs'])
    snap.check()
    table = pd.read_csv(RUN/'band.csv')
    saved = pd.read_csv(DEC/'delay/GAMM.csv')
    other = pd.read_csv(DEC/'delay/trial-contrasts.csv')
    for frame in (table, saved, other):
        np.testing.assert_array_equal(frame.acquisition_cs, ORD)
    data = pd.concat([other,table.drop(columns='acquisition_cs')],axis=1)
    with np.load(RUN/'draws.npz') as run, np.load(DEC/'delay/contrast-bootstrap-draws.npz') as old:
        fits = [json.loads(line) for line in (RUN/'refits.jsonl').read_text().splitlines()]
        ok = [r for r in fits if r['ok']]
        mask = np.isfinite(run['contrasts']).all(axis=1)
        np.testing.assert_array_equal(mask,[r['ok'] for r in fits])
        if len(fits)!=999 or len(ok)!=manifest['complete'] or len(ok)<950:
            raise ValueError('Insufficient refits')
        for method,draws in [('gamm',run['contrasts'][mask]),('mixed',old['mixed']),
                             ('unsmoothed',old['unsmoothed'])]:
            np.testing.assert_allclose(draws[:,90:],draws[:,:90]-draws[:,:10].mean(axis=1)[:,None],atol=1e-10)
            def pair(field):
                return np.concatenate([data[f'{method}_{q}_{field}'] for q in ('gap','change')])
            center = pair('estimate')
            if method == 'gamm':
                np.testing.assert_allclose(center,np.r_[saved.gamm_gap,saved.gamm_change],atol=1e-12)
            sd = draws.std(axis=0,ddof=1)
            maxima = np.max(abs(draws-center)/sd,axis=1)
            cutoff = np.percentile(maxima,95)
            np.testing.assert_allclose(pair('lower'),center-cutoff*sd,atol=1e-12)
            np.testing.assert_allclose(pair('upper'),center+cutoff*sd,atol=1e-12)
            np.testing.assert_array_equal(pair('marked'),abs(center)>cutoff*sd)
    theta = np.array([r['parameters'] for r in ok])
    diagnostics = dict(accepted=len(ok),failed=len(fits)-len(ok),critical=manifest['critical'],
                       penalty_bounds=int(((theta[:,3:]<=-14+1e-6)|(theta[:,3:]>=8-1e-6)).any(axis=1).sum()),
                       objective_spread_max=float(max(abs(r['objectives'][0]-r['objectives'][1]) for r in ok)),
                       starts_differ_over_one=sum(abs(r['objectives'][0]-r['objectives'][1])>1 for r in ok))
    return snap,ref,data,diagnostics


def points(x,y):
    return 'M '+' L '.join(f'{a:.6f} {b:.6f}' for a,b in zip(x,y))


def paint(parent, prefix, data, method, question, upper, limit):
    """Replace only the data and y scale, retaining the native display geometry."""
    group = element(parent,prefix+('trial-observed-g' if upper else 'trial-fitted-g'))
    if upper:
        for name in ('line2d_123','line2d_124','FillBetweenPolyCollection_1','FillBetweenPolyCollection_2','legend_1'):
            group.remove(element(group,prefix+name))
    else:
        group.remove(element(group,prefix+'line2d_140'))
        if not prefix:
            group.remove(element(group,'FillBetweenPolyCollection_3'))
    origin,half = (296.005039,24.55937) if upper else (378.731339,27.144567)
    def mapped(field):
        values = data[f'{method}_{question}_{field}'].to_numpy()
        ceiling = .31 if method=='gamm' and not upper and limit==.30 else limit
        if not np.isfinite(values).all() or min(values)<=-limit or max(values)>=ceiling:
            raise ValueError('Refuse to clip any estimate or interval')
        return origin-half*values/limit
    path = ET.Element(NS+'path',id=method+'-'+question+'-interval',style='fill:#842450;opacity:0.2;stroke:none',
                      d=points(np.r_[X,X[::-1]],np.r_[mapped('lower'),mapped('upper')[::-1]])+' Z')
    line = ET.Element(NS+'path',id=method+'-'+question+'-estimate',
                      style='fill:none;stroke:#842450;stroke-width:1;stroke-linecap:butt',
                      d=points(X,mapped('estimate')))
    group.insert(4,path)
    group.insert(5,line)
    axis = element(group,prefix+('matplotlib.axis_8' if upper else 'matplotlib.axis_10'))
    for tick,value in zip(list(axis)[:5],np.linspace(-limit,limit,5)):
        next(tick.iter(NS+'text')).text = f'{value:.2f}'.replace('-','−') if value else '0'
    if limit==.60:
        labels = list(axis[-1].iter(NS+'text'))
        for label,word in zip(labels,['Group gap' if upper else 'Change from Pre','(log units)']):
            label.text = word
            label.set('transform',re.sub(r' [0-9.]+\)',f' {origin})',label.get('transform'),count=1))
            label.set('style',label.get('style')+';text-anchor:middle')


def marks(column, prefix, data, method, paired):
    key = element(column,prefix+('gamm-key' if prefix else 'trial-marks-g'))
    key.clear()
    key.set('id',prefix+'test-rows')
    rows = [('Gap',method+'_gap'),('Change',method+'_change')] if paired else [
        ('GAMM','gamm_gap'),('Unsmoothed','unsmoothed_gap')]
    for j,(label,field) in enumerate(rows):
        y = 332.197795 if j==0 else 342.53858
        ET.SubElement(key,NS+'text',x='50.6571',y=str(y+1.6),
                      style='font-family:Arial;font-size:6px;fill:#000000;text-anchor:end').text = label
        for x,t in zip(X[data[field+'_marked']],ORD[data[field+'_marked']]):
            ET.SubElement(key,NS+'path',id=prefix+field+'-cs-'+str(t),
                          d=f'M {x:.6f} {y-1.44771} L {x:.6f} {y+1.44771}',
                          style='fill:none;stroke:#000000;stroke-width:0.7')


def build(data, paired):
    doc = ET.parse(ORIGINAL/'comparison.svg').getroot()
    doc.find(NS+'title').text = 'Figure 2g · Delay · '+('Matched December contrasts' if paired else 'GAMM with simultaneous band')
    col = element(doc,'G17-figure-02-layout-G')
    if not paired:
        # Keep the full ribbon visible even if it exceeds the original plotting range.
        limit = .30
        # The open upper edge is just above the 0.30 tick. Keep the same points per log unit.
        y_top = 378.731339 - 27.144567 * .31 / .30
        for name in ('G17-patch_19','G17-line2d_128','G17-line2d_129'):
            guide = element(col,name)[0]
            guide.set('d',guide.get('d').replace('351.586772',f'{y_top:.6f}'))
            guide.attrib.pop('clip-path',None)
        paint(col,'G17-',data,'gamm','gap',False,limit)
        marks(col,'G17-',data,'gamm',False)
        return ET.tostring(doc,encoding='utf-8'),limit
    historical = element(doc,'O01-figure-02-layout-G')
    third = deepcopy(col)
    third.set('transform',historical.get('transform'))
    for node in third.iter():
        if node.get('id'):
            node.set('id',node.get('id').replace('G17-','raw-'))
    # The G17 upper band definitions and uses in this copy are removed by paint.
    doc.remove(historical)
    doc.append(third)
    for prefix,method,heading in [('', 'mixed','Gaussian mixed model'),('G17-','gamm','GAMM'),
                                  ('raw-','unsmoothed','Unsmoothed means')]:
        column=element(doc,prefix+'figure-02-layout-G')
        column[-1].text=heading
        paint(column,prefix,data,method,'gap',True,.60)
        paint(column,prefix,data,method,'change',False,.60)
        marks(column,prefix,data,method,True)
    return ET.tostring(doc,encoding='utf-8'),.60

def raster(raw):
    renderer = os.environ.get('SHARP_MODULE','sharp')
    code = """const sharp=require(process.argv[1]);
    sharp(require('fs').readFileSync(0),{density:420}).resize(2200).flatten({background:'white'})
      .png().toBuffer().then(b=>process.stdout.write(b))"""
    return subprocess.run(['node','-e',code,renderer],input=raw,stdout=subprocess.PIPE,check=True).stdout


def page(ref, diagnostics, limit):
    def link(p, label):
        url = urllib.parse.quote(os.path.relpath(p,OUT).replace(os.sep,'/'),safe='/-.~_')
        return f'<a href="{url}">{html.escape(label)}</a>'
    scale = ' The GAMM band peaks at 0.302. The axis extends to 0.31 with the same tick spacing as F01.'
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figure 2g · Delay · GAMM band</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:2vw 3vw;max-width:1450px;font:16px/1.5 Arial,sans-serif;color:#181d25}}
h1,h2,p{{margin:.45em 0}}h1{{font-size:clamp(24px,3vw,36px);letter-spacing:-.03em}}h2{{font-size:21px}}
a{{color:#763251;text-underline-offset:3px}}nav,footer{{display:flex;flex-wrap:wrap;gap:8px 26px;align-items:center;font-size:15px}}
img{{display:block;width:100%;height:auto;min-width:940px}}figure{{overflow:auto;margin:1.1em 0}}
section{{display:grid;grid-template-columns:repeat(3,1fr);gap:2vw}}article,footer,aside{{border-top:1px solid #b3b7bd;padding-top:10px}}
footer,aside,details{{margin:24px 0}}summary{{cursor:pointer;font-weight:bold}}.native img{{width:173mm;min-width:0}}
@media(max-width:850px){{section{{grid-template-columns:1fr}}body{{padding:18px}}}}
@media print{{img{{width:173mm;min-width:0}}nav,footer,details{{display:none}}body{{font-size:10pt}}aside{{break-before:page}}}}
</style>
<main><h1>Figure 2g · Delay conditioning</h1>
<nav><a href="#matched">Compare the three estimators</a><a href="comparison.svg">Vector artwork</a>
{link(ORIGINAL/'study.html','Earlier comparison')}{link(Path(ref['legend']['path']),'Frozen legend')}</nav>
<figure><img src="comparison.svg" alt="F01 fixed spline, G17 GAMM with its own simultaneous band and O01 historical tests"></figure>
<section>
<article><b>F01 · Gaussian mixed model</b><p>The fixed cubic spline and its nominal 95% simultaneous band are unchanged. The black marks show where each indicated method’s band excludes zero.</p></article>
<article><b>G17 · Gaussian GAMM</b><p>The December gap now has its own nominal 95% simultaneous band. Each whole-fish resample re-estimates smoothness and fish covariance. The second strip repeats the same unsmoothed check as F01.{scale}</p></article>
<article><b>O01 · Historical tests</b><p>October used different windows and an earlier cohort. D tests block interactions, M local means and R slopes. The two staggered lines of trial stars form one BH-adjusted series for change from Pre. {link(ORIGINAL/'study.html','Historical key')}</p></article>
</section>
<p>The upper curves show medians of fish-level response minus baseline log vigor with pointwise 95% bootstrap intervals. December used 35 control and 40 Delay fish. October used 28 and 29. Contributors vary by trial.</p>
<aside id="matched"><h2>Same December fish, three estimators</h2>
<p>Top shows Control minus Delay. Bottom subtracts each method’s mean Pre gap over CS 5–14. All six axes use ±0.60 log units to show the full intervals. Black marks indicate exclusion of zero for the named row.</p>
<figure><img src="estimators.svg" alt="Control minus Delay gaps and changes from Pre for the three December estimators, each with simultaneous bands"></figure>
<p>The two models compare responses at a common baseline. The unsmoothed estimate compares group means of fish-level response minus baseline. A difference from either model can therefore reflect baseline adjustment as well as smoothing.</p>
<p>The models use a linear Pre phase and separate cubic splines for training and testing. G17 estimates how strongly to penalize curvature. Neither model requires monotonic learning or a plateau. Either may smooth out rapid changes.</p>
<a href="estimators.svg">Estimator comparison SVG</a></aside>
<details open><summary>Band calculation and limitations</summary>
<p>On the original acquisition schedule the GAMM gap band excludes zero at CS 26–63 and 65–68. The change band excludes zero at CS 23–59 and 65–67. Pre spans CS 5–14, training CS 15–64 and testing CS 65–94. Plot labels restart at each phase.</p>
<p>The primary 100 ms event margins gave 5,080 defined fish-trials of 6,750. Fish were sampled with replacement within condition, preserving missing trials. {diagnostics['accepted']} of 999 draws passed both optimizer starts. {diagnostics['failed']} were excluded and {diagnostics['penalty_bounds']} accepted fits reached a smoothing variance bound. The starts differed by over one objective unit in {diagnostics['starts_differ_over_one']} accepted fits.</p>
<p>The GAMM multiplier was {diagnostics['critical']:.4f}, the 95th percentile of each refit’s largest absolute standardized departure across 90 gaps and 90 changes. Each estimator has its own calibration. Coverage across methods is untested. These exploratory intervals assume independent fish within each group. Smoothing bias, shared day effects and missing outcomes may affect coverage. No inference of learning onset or extinction is implied.</p></details>
<details><summary>Native size and frozen reference</summary><figure class="native"><img src="comparison.svg" alt="Comparison at native size"><img src="{Path(ref['svg']['path']).as_uri()}" alt="Frozen G–I row at native size"></figure></details>
<footer>{link(RUN/'band.csv','GAMM estimates and limits')}{link(RUN/'manifest.json','Run manifest')}
{link(DEC/'delay/trial-contrasts.csv','Mixed and unsmoothed estimates')}{link(Path(ref['svg']['path']),'Frozen G–I')}</footer>
</main></html>""".encode()


def main():
    snap,ref,data,diagnostics=load()
    files={}
    reports={}
    for name in ('comparison','estimators'):
        raw,limit=build(data,name=='estimators')
        if name=='comparison':
            main_limit=limit
        report=inspect_style(raw,'2:G',snapshot=snap)
        if report['status']!='measured styles consistent':
            raise ValueError(report)
        reports[name]=report
        files[name+'.svg']=raw
        if name=='comparison':
            files['comparison.png']=raster(raw)
    files['study.html']=page(ref,diagnostics,main_limit)
    manifest=dict(study='Delay G17 simultaneous band, exploratory',entry='study.html',
                  command='python -B -m scripts.paper.figure_02.panel_g.build_delay_gamm_band',
                  inputs=snap.hashes,outputs={n:sha(b) for n,b in files.items()},style=reports,
                  diagnostics=diagnostics,annotation='December gaps and Pre changes use separate method-specific bands. Earlier F01 and O01 panels are retained. The matched comparison expands the vertical scale for full interval support.')
    files['manifest.json']=json.dumps(manifest,indent=2).encode()
    require_writable_storage(OUT)
    if OUT.resolve()!=OUT or OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        folder=Path(tmp)/'bundle'
        folder.mkdir()
        for name,raw in files.items():
            (folder/name).write_bytes(raw)
            if (folder/name).read_bytes()!=raw:
                raise IOError(name)
        snap.check()
        if OUT.exists():
            raise FileExistsError(OUT)
        folder.rename(OUT)
    snap.check()
    for name,raw in files.items():
        if (OUT/name).read_bytes()!=raw:
            raise IOError(name)
    print(OUT,diagnostics)


if __name__=='__main__':
    main()
