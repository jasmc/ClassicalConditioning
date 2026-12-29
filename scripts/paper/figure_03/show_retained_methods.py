"""Offline Figure 3 comparison. Draw saved fixed decisions without refitting."""
import json
from pathlib import Path
import subprocess
import sys
import os

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import compare_retained as cmp
from classical_conditioning.figures.presentation_profiles import load_presentation_profile

v, r, saved, gate = cmp.v, cmp.r, cmp.saved, cmp.gate
DATA, VIEW = cmp.DATA, cmp.VIEW
PIN = '388518eb306553eb4ca82cc62b3146f616f667caf039b1cc83cd912f8cbcb690'
TEMPLATE = Path(__file__).with_name('retained_methods.html')
LEGEND = """Exploratory individual Delay vigor. Labels D and U match the retained-walk viewer.
Green shows the selected fish. Blue is a descriptive trial median and interquartile range
of that method among available retained controls with a minimum of three, excluding the focal
control and, when selected, the focal day. It differs from the control prediction for scoring.
Fixed means and medians are drawn as separate levels in the decision periods with five-slot
blocks elsewhere, gaps left open. Walk pointwise 95% intervals, original whole-bout 95%
resampling intervals for supported trials. Amber means less than 10% moving in one or both
windows. Crosses are measured but excluded. Ticks at the bottom are unavailable. Negative
values denote slowing. Arrows mark off-scale values. No reader notes or changes to the earlier picker."""
CHECK = r"""
const {chromium}=require('C:/Users/joaquim/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true,
   args:['--disable-background-networking','--no-first-run','--disable-sync','--disable-crash-reporter','--no-default-browser-check']});
 try{
 const page=await b.newPage({viewport:{width:1420,height:1000},acceptDownloads:true});
 const errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());
 page.setDefaultTimeout(5000);
 if(process.env.VERIFY_PATH)await page.goto(pathToFileURL(process.env.VERIFY_PATH).href);
 else await page.setContent(require('node:fs').readFileSync(0,'utf-8'));
 const $=s=>page.locator(s);
 const output={};
 await page.evaluate(()=>document.fonts.ready);
 assert.equal(await $('.list tbody tr').count(),34);
 output['all-labels.png']=(await $('#main').screenshot()).toString('base64');
 await $('.list tr[data-fish="D07"] button').click();
 assert.match(await $('#fishTitle').textContent(),/D07/);
 await page.mouse.move(0,0);
 output['compare-D07.png']=(await $('#main').screenshot()).toString('base64');
 await $('#next').click();assert.match(await $('#fishTitle').textContent(),/D08/);
 await page.keyboard.press('ArrowLeft');assert.match(await $('#fishTitle').textContent(),/D07/);
 await $('#numbers summary').click(); assert.equal(await $('#scores tbody tr').count(),16);
 await $('#numbers summary').click();
 await $('[data-window=full]').click();
 await $('#fish').selectOption('D01');
 output['compare-D01.png']=(await $('#main').screenshot()).toString('base64');
 await page.evaluate(()=>{
  for(const id of ids){
   openFish(id);
   if(!svg.textContent.includes('Rolling median')||/NaN|undefined|Infinity/.test(svg.innerHTML))throw Error('Missing or invalid '+id);
   if(svg.getBBox().x < -3||svg.getBBox().x+svg.getBBox().width>1284)throw Error('SVG overflow '+id);
  }
  for(const mode of ['Main','Day out','Ranks']){
   $('scenario').value=mode;
   for(const stage of ['Overall','Test','Training','Together','Rapid']){
    $('target').value=stage;
    view='table';draw();
    if(document.querySelectorAll('.list tbody tr').length!==34)throw Error('Missing table rows');
    for(const id of ids){
     const chips=[...document.querySelectorAll('[data-fish="'+id+'"] .chip')];
     if(!chips.every((c,j)=>c.textContent===words[label(id,methods[j])]))throw Error('Incorrect cell');
    }
   }
  }
 });
 await $('#scenario').selectOption('Main');await $('#target').selectOption('Overall');
 await $('#filter').selectOption('diff');const n=await $('.list tbody tr').count();assert(n>0&&n<34);
 await $('#filter').selectOption('U');assert.equal(await $('.list tbody tr').count(),15);
 await $('[data-view=all]').click();await $('#method').selectOption('Rolling');
 assert.equal(await $('#caption button').count(),15);
 await $('[data-show=U15]').click();assert.match(await $('#fishTitle').textContent(),/U15/);
 await $('#filter').selectOption('all');await $('[data-view=table]').click();
 const dl=page.waitForEvent('download');await $('#export').click();
 const download=await dl; const stream=await download.createReadStream();let body='';
 for await(const part of stream)body+=part;assert.equal(body.trim().split('\n').length,137);
 const pdf=await page.pdf({preferCSSPageSize:true,printBackground:true});
 assert(pdf.length>20000);
 await page.setViewportSize({width:390,height:844});
 for(const view of ['table','one','all']){
  await $('[data-view='+view+']').click();
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile overflow '+view)
 }
 assert.deepEqual(errors,[]);
 console.log(JSON.stringify(output));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def render(page, path=None):
    import base64
    env = dict(os.environ)
    if path:
        env['VERIFY_PATH']=str(path)
    assert Path(env['TEMP']).resolve()==v.root/'.cache'
    p=subprocess.run(['node','-e',CHECK],env=env,input=page,capture_output=True,timeout=100)
    if p.returncode:
        raise RuntimeError(p.stderr.decode('utf-8','replace')[-1600:])
    return {k:base64.b64decode(value) for k,value in json.loads(p.stdout).items()}


def build():
    meta=saved.base()
    assert __debug__ and Path.cwd()==v.root and VIEW.parent.resolve(strict=True)==VIEW.parent
    pop = gate.DelayInputs(scope='exploratory')
    roster=pop.roster()
    pop.require_targets(roster)
    rec=v.get(DATA/'manifest.json')
    assert v.sha(DATA/'manifest.json')==PIN
    assert rec['revision']==cmp.RUN==DATA.name==VIEW.name and rec['status']=='complete'
    for k,h in rec['files'].items():
        assert v.sha(DATA/k)==h,k
    for k,h in {**rec['input_sha256'],**rec['source_sha256']}.items():
        assert v.sha(k)==h,k
    paths=[Path(__file__),Path(cmp.__file__),TEMPLATE,Path(gate.__file__),Path(saved.__file__),
           Path(v.__file__),v.root/'uv.lock']
    styles,measures=v.style_review(paths)
    theme=load_presentation_profile('nature-main')
    meta.update(source_sha256={str(k):v.sha(k) for k in paths},input_sha256={str(DATA/'manifest.json'):PIN},
                numerical_revision=cmp.RUN,style_refs=styles,reference_measurements=measures,
                typography=theme.contract['typography'],legend=LEGEND,rule=rec['scope'],
                style='Figure 3 and 2G reference colors and Arial. Larger labels and stacked SVG charts for interactive review. No artwork or freeze changes.')
    def read(name):
        return pd.read_csv(DATA/(name+'.csv'))
    t,d,e,s,f=map(read,['trials','decisions','evidence','summary','features'])
    assert set(roster.fish)==set(t.fish)==set(d.fish)
    full=pop.trials().sort_values(['fish','trial']).reset_index(drop=True)
    view=t.sort_values(['fish','trial']).reset_index(drop=True)
    pd.testing.assert_frame_equal(full[view.columns[:-1]],view.iloc[:,:-1],check_exact=False,atol=1.e-12)
    pd.testing.assert_frame_equal(cmp.counts(d).fillna(''),s.fillna(''))
    assert t.shape[0]==34*90
    f=f.set_index('label')
    d=d.set_index(['label','scenario','method'],verify_integrity=True)
    e=e.set_index(['label','day_out','method','phase'],verify_integrity=True)
    fish={}
    def pack(obj):
        return json.loads(obj.to_json(orient='index' if isinstance(obj,pd.Series) else 'records',double_precision=12))
    def seq(obj):
        return json.loads(obj.to_json(orient='values',double_precision=12))
    for label,z in t.groupby('label'):
        z=z.set_index('trial').sort_index()
        assert z.index.tolist()==list(range(5,95))
        item={key:seq(z[key]) for key in ['low','high','raw','lower','upper','low_motion','reason']}
        item.update(year=int(f.at[label,'series']),day=int(f.at[label,'day']),
                    n=[int(f.at[label,k+'N']) for k in ['Pre','Training','Test']])
        item['v']={'Walk':seq(z.walk),'Rolling':seq(z['rolling'])}
        for method in ('Mean','Median'):
            groups=pd.Series(z.index//5,index=z.index)
            groups.loc[55:64]=11
            sm=z.use.groupby(groups).transform(method.lower()).where(z.use.notna())
            item['v'][method]=seq(sm)
            for k,(lo,hi) in list(cmp.SLOTS.items())[:3]:
                np.testing.assert_allclose(sm.loc[lo:hi].mean(),f.at[label,k+method],equal_nan=True)
        item['d']={scenario:{m:pack(d.loc[(label,scenario,m),['Test','Training','Together','Rapid','Overall','route','corroborated']])
                             for m in cmp.METHODS} for scenario in ['Main','Ranks','Day out']}
        columns=['level','pre','prediction','peers','tail','rank','reason','repeated','below_both']
        item['e']={scenario:{m:{k:pack(e.loc[(label,scenario=='Day out',m,k),columns])
                          for k in ['Test','Training','Together','Rapid']} for m in cmp.METHODS}
                   for scenario in ['Main','Day out']}
        fish[label]=item
    data=dict(id=cmp.RUN,parent=gate.RUN.name,sha=PIN,fish=fish,methods=cmp.METHODS,rule=rec['scope'])
    page=TEMPLATE.read_text(encoding='utf8').replace('@@PAYLOAD@@',json.dumps(data,allow_nan=False,separators=(',',':')))
    assert not any(i in page for i in roster.fish)
    assert json.loads(page.split('id="data" type="application/json">')[1].split('</script>')[0])==data
    return page.encode(),json.loads(json.dumps(meta))


def main():
    assert not VIEW.exists()
    page,meta=build()
    images=render(page)
    meta['checks']='Desktop Edge. Every label, all trial charts, stage and sensitivity tables, picker, filters, overlay, CSV, phone widths and print generation. No user storage.'
    meta['review']='Compared desktop table and curves with frozen Figure 3 and 2G reference views and legends. Larger Arial, stacked phase views, green for the selected individual in either arm and blue for the control context as in the retained picker. The table uses tier colors. Gaps preserved. No final journal size or assembly checks.'
    files={'review.html':page,'producer.py':Path(__file__).read_bytes(),'template.html':TEMPLATE.read_bytes(),
           'legend.txt':(LEGEND+'\n'+meta['rule']).encode(),**images}
    for path,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        assert v.sha(path)==h
    cmp.publish(VIEW,files,meta)
    replay=render(b'',VIEW/'review.html')
    print('Saved file compared at desktop size', {k:replay[k]==v for k,v in images.items()})


if __name__=='__main__':
    main()
