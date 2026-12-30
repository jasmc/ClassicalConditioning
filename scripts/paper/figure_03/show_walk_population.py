"""Build the offline Figure 3 eligibility and fixed-rule comparison from verified tables."""
import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path

import pandas as pd

from scripts.paper.figure_03 import show_walk_evidence as art
from scripts.paper.figure_03 import walk_population as r

v, g = r.v, r.g
PIN = '02972cba7ea40d8efacb5c5ed8918c9d6d1a28cf4e4f716d742b23d93afc8602'
TEMPLATE = Path(__file__).with_name('walk_population.html')
LEGEND = """Figure 3 · Eligibility and Delay responses · Exploratory review, 30 December 2026
D = paired, U = unpaired. The inventory includes holds and separate schedules as unclassified
in the totals, with dashes in the roster. All whole-fish decisions are pending. The 79 standard
fish include recordings flagged historically. See each fish's evidence before interpretation.
The 39 and 34 options each use their own smaller reference pool. Potential counts are additional.
Strong or Potential is a flag. Below means below this screen. Neither Below nor Unclassified
rules out learning. Any counts the union of Training, early Test and Overall control flags.

Percent change in median positive angular speed during swimming, 100 × expm1(cue minus baseline
log contrast). Green shows the individual random walk with a pointwise 95% model band. Observed
trial dots carry 95% whole-bout resampling intervals. Amber marks less than 10% swimming on
either side. Crosses are measured but excluded, bottom ticks unavailable, triangles clipped.
The underline shows the last ten Training cues. Purple shows the highest positive 15-cue
score on that fish's own observations if the episode option is active. The paired searches
in the score use common support and may identify different windows. Blue shows the median and
middle half across available standard control walks in the chosen pool, at least three, excluding
self and optionally the focal day. It gives visual context. The decision uses the saved control
comparisons, not this band. Quiet counts cues without response movement. Moving fractions
summarize the observed windows, including windows with undefined vigor. Two separate schedules
have only archived descriptive observations. The Training US table also includes the terminal US.
Shared days, sparse movement, related tests and prior development on overlapping curves limit
inference. The day option tests sensitivity to peers. No independent false-positive rate.
The historical text after the whole-source protocol describes the earlier search. Its statement
about the impossibility of a Strong rank only applies to the small previous reference. With
more controls this can occur. Guarded explicitly limits extrapolation to Potential, including
D24 Test and D48 Training with the Drift anchor in the expanded comparison. Adjusted can
extrapolate. Check the range warning before interpreting an individual response.
"""
ORDER = ['Phase cautious','Strict late','Broad','Intermediate','Guarded','Guard + scan',
         'All three','Original']


def verify_inputs():
    m = json.loads(g._read(r.DATA/'manifest.json',PIN))
    assert m['revision']==r.RUN and m['status']=='complete' and m['checks']['tests']==37
    assert m['elapsed_end']>m['started_utc'] and m['methods']==r.RULES
    for p,h in {**m['input_sha256'],**m['source_sha256']}.items():
        r.b.bind({},Path(p),h)
    raw = {name:g._read(r.DATA/name,h) for name,h in m['files'].items()}
    assert max(g.DB.glob('fish-experiment-memberships-*/'))==g.CATALOG
    sheet,_,_,pulses = r.b.review({})
    def rows(data):
        return list(csv.DictReader(StringIO(data.decode())))
    expected = rows(r.w.csv(sheet.reset_index()))
    actual = rows(raw['inventory.csv'])
    assert len(actual)==len(expected)==94
    for x,y in zip(expected,actual):
        assert x=={k:y[k] for k in x}, x['fish']
    assert r.w.csv(pulses)==raw['pulse_checks.csv']
    return raw,sheet


def payload(raw,sheet):
    def read(name):
        return pd.read_csv(BytesIO(raw[name+'.csv']))
    d = read('decisions')
    for key,df in (('summary',r.totals(d)),('transitions',r.transitions(d))):
        assert r.w.csv(df)==raw[key+'.csv'], key
    assert set(ORDER)==set(r.RULES)
    pools = {k:r.Pool(sheet,k) for k in r.b.COHORTS}
    fish = {f['label']:f for f in art.pack(read('inventory').sort_values('label'))}
    for _,row in read('features').iterrows():
        fish[row.label].update(art.pack(row))
    pulses = read('pulse_checks')
    for i,f in fish.items():
        key = f['fish']
        assert i==sheet.at[key,'label'] and f['Fish key']==sheet.at[key,'Fish key']
        f['pulses'] = pulses.loc[pulses.fish==key,['us','duration_ms','valid_nodes','moving_nodes']].values.tolist()
        f['low_count'] = f.pop('low_motion')
        f['eligibilityReason'] = f.pop('reason')
    columns = ('use raw low high lower upper low_motion reason response_fraction baseline_fraction '
               'baseline_bouts response_bouts lag_s singleton walk').split()
    for name in ('trials','separate'):
        for i,t in read(name).groupby('label'):
            t = t.sort_values('trial')
            f = fish[i]
            assert t.fish.eq(f['fish']).all() and t.trial.tolist()==list(range(5,95))
            if name=='separate':
                assert f['scope']=='Separate schedule'
                t['low_motion'] = t[['baseline_fraction','response_fraction']].min(axis=1)<.1
            else:
                assert t.use.count()==f['used'] and t.walk.count()==f['fitted']
            cols = json.loads(t.reindex(columns=columns).to_json(orient='split',double_precision=12))
            f.update(dict(zip(columns,map(list,zip(*cols['data'])))))
            f['v'] = {'Walk':f.pop('walk')}
    def empty():
        return dict(calls={},pre={k:dict(evidence={}) for k in ('Fixed','Walk','Drift')})
    sets = {k:{i:[empty(),empty()] for i in pool.rows.label} for k,pool in pools.items()}
    for x in art.pack(d[d.cohort!='Inventory']):
        assert r.RULES[x['screen']]==x['method'] and x['label']==sheet.at[x['fish'],'label']
        slot = sets[x['cohort']][x['label']][int(x['omit'])]['calls']
        assert x['screen'] not in slot
        slot[x['screen']] = {k:x[k] for k in [*r.w.FIELDS,'route']}
    days,labels = sheet.day.to_dict(),sheet.label.to_dict()
    for name in ('episodes','evidence'):
        for x in art.pack(read(name)):
            cohort,key = x['cohort'],x['fish']
            label = labels[key]
            assert label==x['label']
            omit = int(x.get('omit',x.get('day_out')))
            pre = x['pre'] if name=='episodes' else x['pre_rule']
            slot = sets[cohort][label][omit]['pre'][pre]
            for k in ('members','slot_pool'):
                members = (x.pop(k,None) or '').split('|')
                members = [p for p in members if p]
                pools[cohort].require_controls(key,members)
                assert not omit or all(days[p]!=days[key] for p in members)
                if k=='members':
                    x[k] = ' '.join(sorted(labels[p] for p in members))
            if name=='episodes':
                slot['episode'] = x
            else:
                slot['evidence'][x['phase']] = x
    for cohort in sets.values():
        for pair in cohort.values():
            for case in pair:
                assert set(case['calls'])==set(ORDER)
                for scores in case['pre'].values():
                    assert 'episode' in scores and set(scores['evidence'])==set(r.w.PHASES)
    return dict(run=r.RUN,sha=PIN,methods={k:r.RULES[k] for k in ORDER},levels=r.s.LEVELS,
                fish=fish,sets=sets)


def build():
    assert __debug__ and Path.cwd()==v.root and r.VIEW.parent.resolve(strict=True)==r.VIEW.parent
    meta = r.b.saved.base()
    sources = [Path(m.__file__) for m in (r,r.b,g,art,v)]+[
        art.TEMPLATE,TEMPLATE,Path(__file__),v.root/'uv.lock']
    styles,measures = v.style_review(sources)
    theme = art.load_presentation_profile('nature-main')
    raw,sheet = verify_inputs()
    legend = LEGEND+'\n'+raw['rule.txt'].decode()
    data = payload(raw,sheet)
    data['legend'] = legend
    meta.update(source_sha256={str(k):v.sha(k) for k in sources},
        input_sha256={str(r.DATA/'manifest.json'):PIN,str(g.CATALOG/'manifest.json'):g.CATALOG_SHA},
        numerical_revision=r.RUN,style_refs=styles,reference_measurements=measures,
        typography=theme.contract['typography'],legend=legend,
        style='Frozen Figure 3 and 2G reference palettes, Arial and previous individual viewer. '
              'Screen labels and tabular review controls. Exploratory display only.')
    base = art.TEMPLATE.read_text(encoding='utf8')
    css = base.split('<style>')[1].split('</style>')[0]
    panel = base[base.index('const svg='):base.index('const episode=')]
    for old,new in (("const elig=controls.filter","const elig=ids.filter(x=>x[0]==='U'&&eligible(x)&&eligible(id)).filter"),
                    ("$('timing').value","active()[2]"),
                    ("py-3,'#9b909a',1.5);continue","py-3,'#9b909a',1.5);mark(px,f.raw[j],'#9b909a');continue"),
                    ("f.reason[j]!=='used'","f.reason[j]!=='used'&&f.scope!=='Separate schedule'"),
                    ("if(f.reason[j]==='used')","if(f.reason[j]==='used'||(f.scope==='Separate schedule'&&f.raw[j]!=null))"),
                    ("+f.baseline_bouts[j]+","+(f.baseline_bouts[j]??'—')+"),
                    ("+f.response_bouts[j]+","+(f.response_bouts[j]??'—')+")):
        assert panel.count(old)==1,old
        panel = panel.replace(old,new)
    blob = json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    page = TEMPLATE.read_text(encoding='utf8').replace('@@BASE@@',css).replace('@@PANEL@@',panel)
    assert page.count('@@JSON@@')==1
    return page.replace('@@JSON@@',blob).encode(),json.loads(json.dumps(meta))


CHECK = art.CHECK.split(' await page.evaluate(()=>document.fonts.ready);')[0]+r"""
 await page.evaluate(()=>document.fonts.ready);
 assert.deepEqual(errors,[]);
 const rows=()=>$('#rtable tbody tr').count();
 assert.equal(await rows(),94);
 assert.deepEqual(await $('#cards b').allTextContents(),['94 fish','13 fish','2 fish','79 fish']);
 output['eligibility.png']=(await $('#elig').screenshot()).toString('base64');
 await $('[data-card=holds]').click();assert.equal(await rows(),13);
 await $('[data-card=separate]').click();assert.equal(await rows(),2);
 await $('[data-card=all]').click();
 await $('[data-tab=results]').click();
 await page.mouse.move(0,0);
 assert.equal(await rows(),79);
 assert.deepEqual(await $('#summary .high').allTextContents(),['19','17','22','21','16','17','18','12']);
 assert.deepEqual(await $('#summary .tint').allTextContents(),Array(8).fill('0'));
 assert.deepEqual(await $('#flags button').allTextContents(),['U21','U27','U30']);
 output['comparison.png']=(await $('#snap').screenshot()).toString('base64');
 await $('#summary [data-screen=Broad] button').click();
 assert.deepEqual(await $('#flags button').allTextContents(),['U21','U27','U30','U02','U28']);
 await $('#filter').selectOption('ctrl');assert.equal(await rows(),5);
 let pending=page.waitForEvent('download',{timeout:20000});await $('#export').click();
 assert.deepEqual(errors,[]);
 const exported=await pending;
 assert.match(exported.suggestedFilename(),/Comparable-Broad.csv/);
 assert.equal(require('node:fs').readFileSync(await exported.path(),'utf8').split('\n').length,6);
 await $('#screen').selectOption('Strict late');assert.equal(await rows(),0);
 await $('#omit').check();assert.equal(await rows(),1);
 assert.deepEqual(await $('#flags button').allTextContents(),['U28']);
 await $('#omit').uncheck();
 await $('#screen').selectOption('Phase cautious');
 for(const [k,n] of Object.entries({Retained:34,Unlisted:39,Comparable:79,Inventory:94})){
   await $('#group').selectOption(k);assert.equal(await rows(),n);
   for(const stage of ['Training','Test','Supported','Together','Rapid','Late','Overall']){
     await $('#end').selectOption(stage);
     assert.equal(await $('#summary tbody tr').count(),8);
     assert(!/NaN|undefined/.test(await $('#snap').textContent()));
   }
 }
 await $('#query').fill('20221116_06');assert.equal(await rows(),1);
 await $('#rtable button').click();assert.match(await $('#case').textContent(),/D02/);
 await $('#query').evaluate(x=>x.value='');
 await $('#scale').click();await $('#window').click();
 assert.equal(await $('#chart rect[fill=transparent]').count(),20);
 await $('#chart rect[fill=transparent]').first().hover();
 assert(await $('#tooltip').isVisible());
 await $('#scale').click();await $('#window').click();
 await $('#quick [data-id=D14]').click();
 await page.keyboard.press('ArrowRight');assert.match(await $('#case').textContent(),/D15/);
 await $('#picker').selectOption('D17');
 await $('#mark').selectOption('Check evidence');await $('#note').fill('sample');
 pending=page.waitForEvent('download',{timeout:20000});await $('#save').click();
 assert.deepEqual(errors,[]);
 const saved=await pending;
 await $('#upload').setInputFiles(await saved.path());
 await page.waitForFunction(()=>document.querySelector('#session').textContent.includes('Loaded matching'));
 await $('#upload').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});
 await page.waitForFunction(()=>document.querySelector('#session').textContent.includes('refused'));
 assert.equal(await $('#note').inputValue(),'sample');
 await page.evaluate(()=>{
   for(const i of ids){
     openFish(i);
     const f=fish[i],chart=$('chart'),hold=f.scope==='Technical hold';
     if(!f.eligibilityReason||!$('titleInfo').textContent.startsWith(f.eligibilityReason))throw Error(i+' reason');
     if(i==='D33'&&!$('historyDetails').textContent.includes('498 ms from pulse table'))throw Error(i+' US');
     if($('panel').hidden!==hold||chart.querySelectorAll('rect[fill=transparent]').length!==(hold?0:90))
       throw Error('Panel '+i);
     for(const id of ['one','detailData','identity','audit']){
       if(/NaN|undefined|[+\-]Infinity/.test($(id).textContent))throw Error(i+' '+id+' contains an invalid entry');
     }
     if(!hold&&($('audit').querySelectorAll('tbody tr').length!==90||/NaN/.test(chart.innerHTML)))throw Error(i);
   }
   for(const s of Object.keys(methods)){
     $('screen').value=s;
     for(const omitDay of [true,false]){
       $('omit').checked=omitDay;
       for(const i of ['D02','D14','D17','D41','D48','U28']){
         openFish(i);
         if(s==='Phase cautious'&&i==='D14'&&!$('why').textContent.includes('adjusted extrapolation'))
           throw Error('Range warning');
         if(!document.querySelector('[data-switch="'+s+'"]')||!$('detailData').textContent.includes(methods[s]))
           throw Error('Rule '+s);
       }
     }
   }
 });
 assert.deepEqual(errors,[]);
 await page.setViewportSize({width:405,height:860});
 for(const k of ['review','results','one']){
   await page.evaluate(k=>switchPage(k),k);
   const full=await page.evaluate(()=>document.documentElement.scrollWidth);
   assert(full<=406,'Mobile '+k+' width '+full);
 }
 if(process.env.VERIFY_PATH){
   await page.goto(pathToFileURL(process.env.VERIFY_PATH).href+'#D14');
   await page.waitForFunction(()=>document.querySelector('#case').textContent.includes('D14'));
   await page.goto(pathToFileURL(process.env.VERIFY_PATH).href+'#results');
   await page.waitForFunction(()=>!document.querySelector('#results').hidden);
 }
 assert.deepEqual(errors,[]);
 console.log(JSON.stringify(output));
 }finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
"""


def verify_saved():
    assert __debug__ and Path.cwd()==v.root
    m = v.get(r.VIEW/'manifest.json')
    assert m['revision']==r.RUN and m['status']=='complete'
    assert m['input_sha256'][str(r.DATA/'manifest.json')]==PIN
    files = {k:g._read(r.VIEW/k,h) for k,h in m['files'].items()}
    assert m['files']['producer.py']==v.sha(Path(__file__))
    assert m['files']['template.html']==v.sha(TEMPLATE)
    page,meta = build()
    assert page==files['review.html'] and meta['legend'].encode()==files['legend.txt']
    assert meta['source_sha256']==m['source_sha256']
    images = {k:body for k,body in files.items() if k.endswith('.png')}
    art.check_render(images,art.render(b'',r.VIEW/'review.html',check=CHECK))
    print('Saved package, exact rebuild and offline browser checks passed.')


def main(write=False):
    assert not write or not r.VIEW.exists()
    page,meta = build()
    print('Inputs, inventory and decision totals verified.',flush=True)
    images = art.render(page,check=CHECK)
    print('Browser checks complete',len(page),flush=True)
    if write:
        meta.update(checks='Offline Edge, 94 acquisitions, 4 population options, 8 rules, two day '
                    'settings, 7 endpoints, measured gaps, pulse and cue tables, filters, navigation, '
                    'scales, window zoom, CSV, draft download, reimport and rejection, mobile width.',
                    review='Screen layout with individual walk, bands and matched rules. No freeze.')
        files = {'review.html':page,'producer.py':Path(__file__).read_bytes(),
                 'template.html':TEMPLATE.read_bytes(),'legend.txt':meta['legend'].encode(),**images}
        r.publish(r.VIEW,files,meta)
        art.check_render(images,art.render(b'',r.VIEW/'review.html',check=CHECK))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--publish',action='store_true')
    actions.add_argument('--verify-saved',action='store_true')
    args = parser.parse_args()
    if args.verify_saved:
        verify_saved()
    else:
        main(args.publish)
