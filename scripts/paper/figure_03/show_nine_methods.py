"""One offline decision and trajectory reader built solely from verified study records."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts.paper.figure_03 import nine_study as n

TEMPLATE = Path(__file__).with_name('nine_methods.html')
DESCRIPTIONS = [
    ('Five-cue median', 'Start here for a simple check. The middle measured response in each scheduled block resists outliers. A response spanning two blocks can look weaker.'),
    ('Rolling median', 'Use up to two neighbors on either side within the phase. With fewer than three observations keep the measured point. Overlap can hide an interruption.'),
    ('Gaussian walk', 'Follow gradual changes in each fish with a fixed typical step and uncertain trial scatter. A single cue can influence nearby trials.'),
    ('Jump walk', 'Allow larger steps where the first fit changes sharply. This can preserve rapid fading and can also follow noise.'),
    ('LogMedian', 'Adapt the legacy method. Estimate each five-cue change from measured late Pre. Pull uncertain changes toward control changes. A noisy Pre affects multiple blocks.'),
    ('Epoch BLUP', 'Estimate related period levels together around controls. Ten-cue Training blocks stabilize sparse data but can hide a short response. Other blocks use five cues.'),
    ('Spline LME', 'Fit a smooth departure from the control curve with a fixed amount of flexibility. Fixed bends can miss a sudden change.'),
    ('Adaptive GAMM', 'Average four amounts of spline bending according to how well they explain this fish within each phase. Sparse observations give little information about flexibility.'),
    ('State space', 'Follow the departure from controls over time. Average four possible degrees of persistence. After a gap the estimate can move back toward controls.'),
]
RULE = ('Use late Pre as the anchor and check earlier drift. Seek repeated measured reductions in the last ten Training cues and first five Test cues, relative to own Pre and controls. '
        'The minimum is five measured late Training cues. A convincing Training response plus a measured Test 1 drop can qualify separately. '
        'Compare each fish with other unpaired fish, allowing for year and Pre. Lower tail indices indicate more unusual fitted reductions. They cannot establish learning. '
        'A low index alone cannot override missing or inconsistent evidence. All nine use the same raw control comparison. No recovery is required.')
INTERVAL = 'Fit ±1.96 working SD'
LEGEND = """Figure 3 · Joint expression of vigor suppression · Exploratory
The Trace response window includes the trace gap to the nominal or logged reinforcer endpoint.
Delay uses its own event window. Both use the inherited 100 ms margins.
Observed values are 100 × (exp(cue minus immediate baseline median log speed while swimming) − 1).
Observations show ±1 bout-based SE on the log scale. Fewer than 10% moving samples in either
window are marked in cue details. A gap does not count as a repetition. Bands are fitted values
±1.96 working SD, back-transformed. These are pointwise approximations conditional on the model.
Median bands use a normal approximation with a measurement-error floor and are descriptive.
Walk bands match marginal moments. Jump bands condition on estimated step sizes. Mixed-model
bands incorporate uncertainty in the control reference under a working covariance model.
Blue shows observed median and 10th–90th percentiles across other eligible controls at that
cue when at least three are measured. Prediction for classification adjusts for year and Pre.
The index compares fits to raw controls. It is not a calibrated significance probability.
Controls face the same screen. Their own values never enter their own reference. The displayed
Delay lead was chosen on the full development sample. Use the held-day table to check selection.
Each panel of the viewer uses a separate eligible protocol. A flag is evidence under an exploratory
rule. Neither an unclassified fish nor a fish below criterion is known to have failed to learn.
Whole-fish adjudication remains open. See rule.txt in the numerical run for exact criteria.
"""


def arr(x):
    return [float(round(v,6)) if np.isfinite(v) else None for v in x]


def note(row, assay):
    def percent(v):
        return f'{100*np.expm1(v):+.1f}%' if np.isfinite(v) else 'unknown'
    t = (f'Late Pre {percent(row.pre)}. Late Training {percent(row.train)} with '
         f'{row.train_hits}/{row.train_n} measured hits. Early Test {percent(row.early)} with '
         f'{row.initial_hits}/{row.initial_n} hits in the first three. ')
    if row.route == 'Variable or drifting Pre':
        t += f'Late Pre SD {row.pre_sd:.3f}, slope {row.slope:+.3f} log units per cue. '
    if row.train_n < 5 or row.end_n < 2:
        t += 'Late Training needs five observations including two in the final five. '
    elif not row.repeated_train:
        t += 'Late Training lacks repeated reductions or a net drop at the end. '
    if row.route == 'Test 1 + strong Training':
        t += 'Test 1 carried the early evidence. '
    elif not row.repeated_test:
        t += 'Fewer than two hits in Tests 1–3. '
    if assay=='delay' and row.label=='D41':
        t += 'Matching gaps left only one control with all five late cues. Treat this label cautiously.'
    return t.strip()


def payload(assay):
    meta, inv, a, obs = n.read(assay)
    checks = n.check(n.DATA/('development.json' if assay=='delay' else 'transfer.json'))
    assert checks['input_sha256']==n.digest(n.DATA/(assay+'-input.json'))
    def table(name):
        return pd.read_csv(n.DATA/(assay+'-'+name+'.csv'))
    d = table('decisions').query("setting == 'main'")
    summary = table('summary').query("setting == 'main'")
    pd.testing.assert_frame_equal(n.counts(d).reset_index(drop=True),summary.reset_index(drop=True))
    assert d.shape[0] == len(a)*len(n.METHODS)
    curves = {(f,k):x for (f,k),x in table('fits').groupby(['fish','method'])}
    ids = {x.fish:set(x.controls.split('|')) for x in table('references').itertuples()}
    peers = set(a[a.condition.eq('Control')].fish)
    fish = []
    for c in inv.sort_values(['condition','label'],ascending=[False,True]).itertuples():
        f = dict(id=c.fish, label=c.label, group=c.condition, series=int(c.series), day=int(c.day),
                 eligible=bool(c.eligible), reason='' if pd.isna(c.reason) else str(c.reason))
        fish.append(f)
        if not c.eligible:
            assert c.fish not in ids
            continue
        assert ids[c.fish] == peers-{c.fish}
        x = obs[obs.fish.eq(c.fish)]
        why = [r.reason+(' · <10% swimming' if r.low_motion else '') for r in x.itertuples()]
        f.update(raw=arr(x.raw),err=arr(x.error),y=arr(x.use),why=why,fits={})
        for r in d[d.fish.eq(c.fish)].itertuples():
            z = curves[c.fish,r.method]
            assert z.trial.tolist()==list(range(5,95))
            assert not (z.fitted.notna().to_numpy() & x.use.isna().to_numpy()).any()
            if 'ctrl' not in f:
                f.update(ctrl=arr(z.ctrl),clo=arr(z.clo),chi=arr(z.chi))
            f['fits'][r.method] = dict(v=arr(z.fitted),lo=arr(z.fitted-1.96*z.sd),hi=arr(z.fitted+1.96*z.sd),
                joint=r.joint, training=r.training, test=r.test, route=r.route, note=note(r,assay),
                score=float(r.score) if np.isfinite(r.score) else None)
        assert tuple(f['fits']) == n.METHODS
    return dict(id=assay, title='Delay' if assay=='delay' else '3 s Trace', fish=fish)


def build():
    from scripts.paper.figure_03 import test_vigor_methods as art
    src = []
    references, measures = art.style_review(src)
    lead = n.locked()['preferred']
    methods = [dict(key=k,name=name,detail=detail,step=k in ['fixed','legacy','epoch'])
               for k,(name,detail) in zip(n.METHODS,DESCRIPTIONS,strict=True)]
    data = dict(methods=methods,preferred=lead,run=n.RUN,rule=RULE,interval=INTERVAL,
                assays=[payload(a) for a in ('delay','trace')])
    content = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    tpl = TEMPLATE.read_text(encoding='utf8')
    assert tpl.count('__PAYLOAD__')==1
    page = tpl.replace('__PAYLOAD__',content).encode()
    return page, dict(references=references, style_inputs={str(k):n.digest(k) for k in src},
        style='Nature main. Screen type and interactive spacing enlarged. Blue descriptive controls and green/plum individual alternatives.',
        sources={s:n.digest(n.DATA/(s+'.json')) for s in n.STAGES}, preferred=lead,
        count={x['id']:len(x['fish']) for x in data['assays']})


TEST = r"""
 await page.evaluate(()=>document.fonts.ready);
 const snap=async name=>{output[name]=(await page.screenshot({type:'png'})).toString('base64')};
 await snap('classification.png');
 for(const id of ['delay','trace']){
  await $('button[data-assay="'+id+'"]').click();
  assert.equal(await $('#counts tbody tr').count(),9);
  const roster=await page.evaluate(id=>JSON.parse(document.querySelector('#payload').textContent).assays.find(a=>a.id===id).fish,id);
  assert.equal(await $('#matrix tr[data-fish]').count(),roster.length);
  for(const scope of ['training','test','joint']){
   await $('#target').selectOption(scope);
   const displayed=await page.evaluate(()=>Array.from(document.querySelectorAll('#counts tbody tr')).map(r=>[r.dataset.method,Array.from(r.cells).slice(1).map(c=>+c.innerText)]));
   for(const [key,values] of displayed){
    let target=[];
    for(const g of [id==='delay'?'Delay':'Trace','Control']){
     const v=roster.filter(f=>f.group===g&&f.eligible).map(f=>f.fits[key]);
     const pos=z=>['Convincing','Potential'].includes(z);
     target.push(v.filter(z=>z[scope]!=='Unknown').length);
     for(const label of ['Convincing','Potential','Below','Unknown'])target.push(v.filter(z=>z[scope]===label).length);
     if(scope==='test')target.push(v.filter(z=>pos(z.training)&&pos(z.test)).length);
    }
    assert.deepEqual(values,target);
   }
  }
  await $('#filter').selectOption('diff');
  assert(await $('#matrix tr[data-fish]').count()>0);
  await $('#reset').click();
  const label=id==='delay'?'D41':'U096';
  await $('#matrix tr[data-fish="'+label+'"] button.link').first().click();
  await $('#method').selectOption('gamm'); await $('#compare').selectOption('walk');
  assert.equal(await $('#chart rect.hoverSlot').count(),180);
  assert.equal(await $('#trialTable tbody tr').count(),90);
  assert.equal(await $('#strip button').count(),9);
  await snap(id+'-curves.png');
  await $('button[data-win=detail]').click();
  assert.equal(await $('#chart rect.hoverSlot').count(),50);
  await $('#chart rect.hoverSlot').last().hover();
  assert(await $('#tip').isVisible());
  for(const feature of ['scale','bands','peers','bars']){
   await $('#'+feature).click();await $('#'+feature).click();
  }
  await $('button[data-win=full]').click();
  await page.evaluate(()=>{
   const el=document.querySelector('#fish'),chart=document.querySelector('#chart');
   for(let j=0;j<el.options.length;j++){
    el.selectedIndex=j;el.dispatchEvent(new Event('change'));
    if(/NaN|Infinity|undefined/.test(chart.innerHTML))throw Error('invalid path '+j);
    if(!document.querySelector('#viz').hidden&&chart.querySelectorAll('.hoverSlot').length!==180)throw Error('incomplete chart '+j);
   }
  });
  await $('button[data-view=table]').click();
  await $('#filter').selectOption('excluded');
  await $('#matrix tr[data-fish] button.link').first().click();
  assert.equal(await $('#viz').isVisible(),false);
  await $('button[data-view=table]').click();
  await $('#reset').click();
 }
 assert.deepEqual(errors,[]);
 console.log(JSON.stringify(output));
 }finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
"""


def main():
    assert Path.cwd().resolve()==n.ROOT and __debug__
    for key in ['TEMP','TMP','MPLCONFIGDIR']:
        os.environ[key] = str(n.ROOT/'.cache')
    from scripts.paper.figure_03 import show_walk_evidence as art
    page, meta = build()
    script = art.CHECK.split(' await page.evaluate(()=>document.fonts.ready);')[0]+TEST
    dest = n.STUDY
    if '--verify' in sys.argv:
        n.check(dest/'manifest.json')
        assert page == (dest/'review.html').read_bytes()
        art.render(b'',path=dest/'review.html',check=script)
        print('Rebuild, checksums and offline interaction verified')
        return
    images = art.render(page,check=script)
    print('Browser checks complete', list(images),flush=True)
    pack = {'review.html':page,'legend.txt':LEGEND.encode(),'template.html':TEMPLATE.read_bytes(),
            'show_nine_methods.py':Path(__file__).read_bytes(), **images}
    dest.mkdir(exist_ok=False)
    for k,data in pack.items():
        n.save(dest/k,data)
    actual = art.render(b'',path=dest/'review.html',check=script)
    art.check_render(images,actual)
    n.save(dest/'manifest.json',n.encode(dict(meta, status='complete', run=n.RUN, chat=n.CHAT,
        command='python -B -X utf8 -m scripts.paper.figure_03.show_nine_methods',
        completed_utc=n.datetime.now(n.timezone.utc).isoformat(),
        checks='Rebuilt payload and all simultaneous counts, both assays, 3 evidence targets, all fish, bands, gaps, held rows, detail zoom, labels and offline Edge readback',
        files={k:n.digest(dest/k) for k in pack})))
    n.check(dest/'manifest.json')
    print('Verified', dest/'review.html')


if __name__ == '__main__':
    main()

