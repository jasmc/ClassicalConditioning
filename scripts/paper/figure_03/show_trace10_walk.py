"""Build or verify the self-contained 10 s Trace reader from sealed numerical evidence."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
from scripts.paper.figure_03 import trace_walk as T, trace10_walk as Ten, show_walk_population as previous

I,v,b,g,art=T.I,T.v,T.b,T.g,previous.art
DATA,VIEW=Ten.DATA,Ten.A.VIEW
TEMPLATE=Path(__file__).with_name('trace10_walk.html')
LEGEND="""Figure 3 · 10 s Trace · Strict late
Start with Overall and inspect the paired Potential acquisitions. Compare the last ten Training cues with
the five early Test cues. Compare the control flag with and without same-day peers.
Use the inventory to check why other fish lack a verdict. Historical notes never select fish.

The vertical scale shows 100 × (exp(log contrast) − 1) percent. Zero means equal vigor
while moving. Pre uses acquisition cue numbers. Training and Test restart at one.
Green shows a phase-specific walk and pointwise 95% model band. Blue shows the median
and middle half of available control walks at each cue with at least three controls,
always excluding self and optionally the focal day. It is context for the individual
observations, separate from the predictive comparison. Black dots have central 95%
whole-bout intervals. Amber marks less than 10% movement on either side. A cross marks
a measured contrast excluded by the screen. A bottom tick marks an unavailable contrast.
Triangles mark clipping. The dark underline marks the last ten Training cues.
Historical flags require review. Quiescence can leave vigor undefined.
The score table shows control predictions on the percent scale and tails as fractions.
Tests 6–30 do not contribute. A positive overall call is a screening flag only.
"""


def pack(table):
    return json.loads(table.to_json(orient='records',double_precision=12))


def build(pin):
    assert __debug__ and Path.cwd()==v.root and VIEW.parent.resolve(strict=True)==VIEW.parent
    meta=b.saved.base()
    src=[Path(__file__),Path(Ten.__file__),Path(Ten.A.__file__),Path(T.__file__),Path(I.__file__),TEMPLATE,previous.TEMPLATE,art.TEMPLATE,
         Path(art.__file__),Path(v.__file__),v.root/'uv.lock']
    styles,measures=v.style_review(src)
    theme=art.load_presentation_profile('nature-main')
    log={}
    m=v.get(b.bind(log,DATA/'manifest.json',pin))
    assert m['status']=='complete' and m['revision']==Ten.A.RUN and m['method']==T.METHOD
    assert m['elapsed_end']>m['started_utc'] and m['checks']['delay_calls']==158
    for name,h in m['files'].items():
        b.bind({},DATA/name,h)
    assert m['files']['producer.py']==v.sha(Ten.__file__) and m['files']['inputs.py']==v.sha(Ten.A.__file__)
    prior=v.get(b.bind(log,I.VIEW/'manifest.json','e6b5b7b7c0412c4bde979627809c6680d11089ae605419e79e8646bb31833c4b'))
    for filename,path in [('walk-base.html',art.TEMPLATE),('review-base.html',previous.TEMPLATE)]:
        b.bind(log,path,prior['files'][filename])
    for mod in (T,I):
        b.bind(log,Path(mod.__file__),m['files'][Path(mod.__file__).name])
    assert max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
    b.bind(log,g.CATALOG/'manifest.json',g.CATALOG_SHA)
    def read(name):
        return pd.read_csv(DATA/(name+'.csv'))
    d=read('decisions')
    assert T.w.csv(T.totals(d).query("scope!='Both paired arms'"))==(DATA/'summary.csv').read_bytes()
    cols=['fish','Fish key','arm','stratum','scope','reason','shared','day','assignments','Source experiment',
          'historical','whole_fish_decision','training_check','terminal_check','min_gap_ms','max_gap_ms','protocol_sha256']
    fish={x['fish']:x for x in pack(read('inventory')[cols])}
    assert len(fish)==65
    for f in fish.values():
        f['eligibility']=f.pop('reason')
        lines=(f.pop('historical') or '').split(' | ')
        f['history']='\n'.join(dict.fromkeys(x.split(' · ')[0] if 'Discarded_fish_IDs.txt' in x else x for x in lines))
        f['calls']={'Year':[None,None]}
    for x in pack(d):
        f=fish[x['fish']]
        assert x['Fish key']==f['Fish key'] and x['stratum']==f['stratum']
        f['calls'][x['adjust']][int(x['omit'])]={**{k:x[k] for k in T.FIELDS+['route']},'scores':[]}
    for x in pack(read('evidence')):
        f=fish[x['fish']]
        call=f['calls'][x['adjust']][int(x['omit'])]
        assert call[x['phase']]==x['grade']
        for k in x['members'].split('|') if x['members'] else []:
            assert k!=f['fish'] and fish[k]['arm']=='Control' and fish[k]['scope']=='Screen'
            assert not x['omit'] or fish[k]['day']!=f['day']
        x.pop('slot_pool')
        call['scores'].append(x)
    for name in ['features','drift']:
        for x in pack(read(name)):
            fish[x['fish']].update(x)
    for key,p in read('pulse_checks').groupby('fish'):
        fish[key]['pulses']=p[['us','duration_ms','valid_nodes','moving_nodes']].values.tolist()
    columns='use raw low high lower upper low_motion reason response_fraction baseline_fraction baseline_bouts response_bouts lag_s singleton walk paired_us endpoint_ms_from_cue'.split()
    for key,x in read('trials').groupby('fish'):
        f=fish[key]
        assert x.trial.tolist()==list(range(5,95)) and f['scope']=='Screen'
        f.update({k:json.loads(x[k].to_json(orient='values',double_precision=10)) for k in columns})
        f['v']={'Walk':f.pop('walk')}
    variant=read('variants')[['fish','Source experiment','Assigned filename condition','reason']]
    legend=LEGEND+'\n'+(DATA/'rule.txt').read_text(encoding='utf8')
    counts=read('summary')
    expected=pack(counts[counts.scope.eq('Schedule')][['arm','stage','omit','adjust','total','Strong','Potential','Below','Unclassified']])
    data=dict(fish=fish,run=Ten.A.RUN,sha=pin,legend=legend,variants=variant.values.tolist(),expected=expected)
    base=art.TEMPLATE.read_text(encoding='utf8')
    css=base.split('<style>')[1].split('</style>')[0]
    panel=base[base.index('const svg='):base.index('const episode=')]
    panel=panel.replace("$('timing').value","'Late'").replace("py-3,'#9b909a',1.5);continue","py-3,'#9b909a',1.5);mark(px,f.raw[j],'#9b909a');continue")
    prior=previous.TEMPLATE.read_text(encoding='utf8')
    notes=prior[prior.index('function info('):prior.index('function route(')].replace('delay-review-','trace10-review-')
    page=TEMPLATE.read_text(encoding='utf8').replace('@@BASE@@',css).replace('@@PANEL@@',panel).replace('@@NOTES@@',notes)
    blob=json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    page=page.replace('@@JSON@@',blob)
    assert json.loads(page.split('id="data" type="application/json">')[1].split('</script>')[0])==data
    meta.update(source_sha256={str(k):v.sha(k) for k in src},input_sha256=log,revision=Ten.A.RUN,numerical_revision=Ten.A.RUN,
                style_refs=styles,reference_measurements=measures,typography=theme.contract['typography'],
                style='Delay walk viewer plot and colors, frozen 3 and 2G references. Screen typography and controls.',
                legend=legend)
    return page.encode(),json.loads(json.dumps(meta))


CHECK=art.CHECK.split(' await page.evaluate(()=>document.fonts.ready);')[0]+r"""
 page.setDefaultTimeout(20000);
 await page.evaluate(()=>document.fonts.ready);
 assert.deepEqual(errors,[]);
 assert.equal(await $('#cases tbody tr').count(),65);
 output['population.png']=(await $('#top').screenshot()).toString('base64');
 await $('#only').check();assert.equal(await $('#cases tbody tr').count(),50);await $('#only').uncheck();
 {
  for(const name of ['Training','Test','Supported','Together','Rapid','Overall']){
   await $('#stage').selectOption(name);
   for(const flag of [true,false]){
    await $('#omit').setChecked(flag);
    assert.equal(await $('#summary tbody tr').count(),3);
    await page.evaluate(()=>{
     for(const tr of document.querySelectorAll('#summary tbody tr')){
      const rec=src.expected.find(x=>x.arm===tr.cells[0].textContent&&x.stage===stage()&&x.adjust===adj()&&Number(x.omit)===omit());
      const cols=['total','Strong','Potential','Below','Unclassified'];
      if(!rec||cols.some((c,j)=>rec[c]!==Number(tr.cells[j+1].textContent)))throw Error('Displayed counts differ');
     }
    });
    assert(!/undefined|NaN/.test(await $('#summary').textContent()));
   }
  }
 }
 await $('#filter').selectOption('Flags');
 const count=await $('#cases tbody tr').count();assert(count>0);
 let pending=page.waitForEvent('download',{timeout:30000});await $('#export').click();
 const dl=await pending;
 assert.equal(require('node:fs').readFileSync(await dl.path(),'utf8').split('\n').length,count+1);
 await $('#filter').selectOption({index:0});
 await $('#query').fill('20230307_04');assert.equal(await $('#cases tbody tr').count(),1);
 await $('#query').fill('');
 await $('#query').fill('20230307_04');await $('#cases button').first().click();await $('#query').evaluate(x=>x.value='');assert.equal(await $('#chart rect[fill=transparent]').count(),90);
 output['individual.png']=(await $('#one').screenshot()).toString('base64');
 await $('#scale').click();await $('#window').click();assert.equal(await $('#chart rect[fill=transparent]').count(),20);
 await $('#chart rect[fill=transparent]').first().hover();assert(await $('#tooltip').isVisible());
 await $('#scale').click();await $('#window').click();
 await $('#picker').selectOption('20250715_08');assert(await $('#trace').isHidden());
 await $('#picker').selectOption('20230307_04');assert.equal(await $('#audit tbody tr').count(),90);
 await $('#prev').click();await $('#next').click();assert.match(await $('#case').textContent(),/20230307_04/);
 await $('#omit').check();
 assert.equal(await $('#scores tbody tr').count(),4);
 await $('#omit').uncheck();
 await $('#note').fill('sample');pending=page.waitForEvent('download',{timeout:30000});await $('#save').click();
 const saved=await pending;
 await page.evaluate(()=>{draft={};refresh()});
 await $('#upload').setInputFiles(await saved.path());
 await page.waitForFunction(()=>document.querySelector('#session').textContent.includes('Loaded matching'));
 await $('#upload').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});
 await page.waitForFunction(()=>document.querySelector('#session').textContent.includes('refused'));
 assert.equal(await $('#note').inputValue(),'sample');
 await page.evaluate(()=>{
  for(const i of ids){
   const f=fish[i], ok=f.scope==='Screen';
   openFish(i);
   if($('trace').hidden===ok||$('chart').querySelectorAll('rect[fill=transparent]').length!==(ok?90:0))throw Error(i+' plot');
   if(/NaN|undefined/.test($('one').textContent))throw Error(i+' display');
   for(const mode of ['Year'])for(const x of f.calls[mode]){
    if(x.scores.length!==(ok?4:0))throw Error(i);
   }
   if(ok&&f.v.Walk.some((x,j)=>(x!=null)!==(f.use[j]!=null&&!f.singleton[j])))throw Error(i);
  }
 });
 await $('#picker').selectOption('20230307_04');
 const pdf=await page.pdf({landscape:true});assert(pdf.length>5000);
 await page.setViewportSize({width:405,height:860});
 for(const id of ['one','methods','pop']){
  await page.evaluate(id=>show(id),id);
  assert(await page.evaluate(()=>document.documentElement.scrollWidth)<=406,'Mobile '+id);
 }
 assert.deepEqual(errors,[]);
 console.log(JSON.stringify(output));
 }finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
"""


def main(pin,publish):
    cache=v.root/'.cache'
    assert cache.resolve(strict=True)==cache
    os.environ.update(TEMP=str(cache),TMP=str(cache),MPLCONFIGDIR=str(cache))
    page,meta=build(pin)
    if publish:
        assert not VIEW.exists()
        images=art.render(page,check=CHECK)
        files={'review.html':page,'legend.txt':meta['legend'].encode(),'producer.py':Path(__file__).read_bytes(),
               'template.html':TEMPLATE.read_bytes(),'walk-base.html':art.TEMPLATE.read_bytes(),
               'review-base.html':previous.TEMPLATE.read_bytes(),**images}
        for path,h in {**meta['source_sha256'],**meta['input_sha256']}.items():
            b.bind({},Path(path),h)
        assert v.git('rev-parse','HEAD')==meta['head']
        VIEW.mkdir()
        hashes={k:I.write_new(VIEW/k,body) for k,body in files.items()}
        meta.update(files=hashes,status='complete',elapsed_end=b.saved.r.START(),
                    checks='Edge offline, counts, filters, acquisition search, hold, chart, hover, gaps, controls, CSV, notes, mobile width and print generation.')
        print(I.write_new(VIEW/'manifest.json',json.dumps(meta,indent=2).encode()),flush=True)
    m=v.get(VIEW/'manifest.json')
    assert m['input_sha256']==meta['input_sha256'] and m['source_sha256']==meta['source_sha256']
    saved={k:g._read(VIEW/k,h) for k,h in m['files'].items()}
    assert saved['review.html']==page and saved['legend.txt']==meta['legend'].encode()
    art.check_render({k:body for k,body in saved.items() if k.endswith('.png')},art.render(b'',VIEW/'review.html',check=CHECK))
    print('Saved file and browser checks passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    main(args.manifest,args.publish)
