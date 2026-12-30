"""Build the offline Figure 3 walk reader from the saved numerical comparison."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from scripts.paper.figure_03 import walk_evidence as run

gate, v = run.gate, run.v
DATA, VIEW = run.DATA, run.VIEW
PIN = '93d2523b2cd6d1975b4565f78da1f21637a9955a6d131938571e9ca50e0fe2d0'
TEMPLATE = Path(__file__).with_name('walk_evidence.html')
LEGEND = """Figure 3 • Exploratory retained Delay walks. D paired, U unpaired. Pending whole-fish review.
Percent change in median positive angular speed during swimming, 100 × expm1(cue minus baseline log contrast).
Green shows individual walk with pointwise 95% model band. Observed trial dots carry 95% whole-bout
resampling intervals. Amber marks less than 10% swimming on either side. Crosses are measured but excluded,
bottom ticks unavailable, triangles clipped. The dark underline marks the last ten Training cues. Purple
indicates the highest positive 15-cue score on that fish's own observations when the episode option is active.
Blue shows median and interquartile range across available retained control walks, at least three, excluding
self and optionally the focal day. It gives visual context. Thin reference sets, shared days, correlated
estimates and development on the same curves preclude validation. Read phase calls and support separately.
Original means v02 Walk Main. All three uses Walk, Guarded and Scan with same-day controls allowed.
Other days drops the focal day under the chosen rule. Continuity changes only the chosen timing rule.
Episode sensitivity recomputes only the win requirement from the saved wins, peers and series majority,
holding assessed fish fixed. Overall flag = strict overall flag or independent Test plus episode.
Episodes can include the first Training cue before the first pairing. No claim about onset.
"""
# Interpretation keyed by acquisition, displayed separately from the rule outputs.
NOTES = {
 '20221116_06': 'D02 · Slowing persists, but late Pre was already low. The original SD cutoff blocked scoring. With walk uncertainty, the adjusted joint rule alone can qualify it. The guarded comparison finds too little extra change in Test.',
 '20240624_04': 'D14 · Strong late Training originally, but early Test was Below. The adjusted prediction extends beyond the Pre values of comparable 2024 fish. Ranks support Potential. Omitting both July 2 controls weakens that call.',
 '20240702_01': 'D17 · A clear interruption matters. The best 15-cue stretch is earlier, and both final-five means return above Pre. Allow episode can pair that stretch with Test. Check continuity or exclude the focal day to see the limitation.',
 '20240607_01': 'D09 · The earlier Training stretch is worth inspecting separately. None of the first three Test cues passes both raw checks. The author later found no evidence at early Test.',
 '20240625_03': 'D15 · Retained and pending. Only CS10 and CS14 support late Pre vigor. CS11 and CS13 lack usable uncertainty, and CS12 lacks baseline movement. Recording eligibility and missing vigor are separate.',
 '20221117_04': 'U02 · The unpaired Test flag appears when removing the SD limit lets U08 enter the adjusted comparison. Rank and series checks do not confirm it. Training stays Below.',
 '20240702_06': 'D18 · The combined rule depends on joint evidence near the threshold. Only five of twelve single-day omissions retain the overall flag with all three changes.',
 '20221123_02': 'D05 · The Pre variance estimate changes how convincing late Training looks. Excluding its own day removes the Test flag and the overall support with all three changes.',
 '20221124_09': 'U08 · Removing the SD veto puts this control into other fish’s references. Its own raw Pre has no sufficiently close neighbors. It stays unclassified.',
 '20240612_07': 'U10 · With walk uncertainty this control beats six of seven comparable peers. That misses the 0.20 cutoff but passes when one miss is allowed for every fish. Its early Test stays Below.',
}


def pack(obj):
    return json.loads(obj.to_json(orient='index' if isinstance(obj,pd.Series) else 'records',
                                  double_precision=12))


def build():
    meta = run.saved.base()
    assert __debug__ and Path.cwd()==v.root and VIEW.parent.resolve(strict=True)==VIEW.parent
    rec = json.loads(gate._read(DATA/'manifest.json',PIN))
    assert rec['revision']==run.RUN and rec['status']=='complete' and rec['elapsed_end']>rec['started_utc']
    assert rec['checks']['tests']==26
    for p,h in {**rec['input_sha256'],**rec['source_sha256']}.items():
        gate._read(Path(p),h)
    raw = {name:gate._read(DATA/name,h) for name,h in rec['files'].items()}
    pop = gate.DelayInputs(scope='exploratory')
    roster,t = pop.roster(),pop.trials()
    pop.require_targets(roster)
    pop.require_trials(t)
    sources = [Path(__file__),Path(run.__file__),TEMPLATE,Path(gate.__file__),Path(v.__file__),
               Path(run.saved.__file__),v.root/'uv.lock']
    styles,measures = v.style_review(sources)
    theme = load_presentation_profile('nature-main')
    legend = LEGEND+'\n'+raw['rule.txt'].decode()
    meta.update(source_sha256={str(k):v.sha(k) for k in sources},
        input_sha256={str(DATA/'manifest.json'):PIN,str(gate.RUN/'manifest.json'):gate.MANIFEST_SHA},
        numerical_revision=run.RUN,style_refs=styles,reference_measurements=measures,
        typography=theme.contract['typography'],legend=legend,
        style='Figure 3 and 2G reference palettes, Arial and v02 viewer conventions. Larger screen labels, '
              'separate individual uncertainty and control context. No publication artwork or inferential marks.')
    def read(name):
        return pd.read_csv(BytesIO(raw[name+'.csv']))
    f,d,e,s,days = map(read,['features','decisions','evidence','episodes','influence'])
    pop.require_targets(f)
    for tab in (d,e,s,days):
        pop.require_targets(roster.merge(tab[['fish','label']].drop_duplicates(),on=['fish','label'],
                                        validate='one_to_one'))
    for table,key in [(e,'members'),(e,'slot_pool'),(s,'members'),(days,'members')]:
        for fish,members in table[['fish',key]].fillna('').drop_duplicates().itertuples(index=False):
            pop.require_controls(fish,members.split('|') if members else [])
    for table,key in zip(run.summarize(d),['summary','transitions']):
        pd.testing.assert_frame_equal(table.fillna(''),read(key).fillna(''))
    base = run.old.DATA
    source = v.get(base/'manifest.json')
    old = pd.read_csv(BytesIO(gate._read(base/'decisions.csv',source['files']['decisions.csv'])))
    run.check_replay(d,old[old.method.eq('Walk')])
    cross = roster.set_index('fish').label.to_dict()
    assert set(NOTES)<=set(cross)
    for table in (e,s):
        table['members'] = table.members.fillna('').map(
            lambda x:', '.join(cross[k] for k in x.split('|') if k))
    f = f.set_index('label')
    d = d.set_index(['label','omit','method'],verify_integrity=True).sort_index()
    e = e.set_index(['label','day_out','pre_rule','phase'],verify_integrity=True).sort_index()
    s = s.set_index(['label','omit','pre'],verify_integrity=True).sort_index()
    fish = {}
    methods = d.index.get_level_values('method').unique().tolist()
    for label,q in t.groupby('label'):
        z = q.set_index('trial').sort_index()
        assert z.index.tolist()==list(range(5,95))
        item = pack(f.loc[label])
        item['note'] = NOTES.get(item['fish'],'')
        for k in ['use','raw','low','high','lower','upper','low_motion','reason','response_fraction',
                  'baseline_fraction','baseline_bouts','response_bouts','lag_s']:
            item[k] = json.loads(z[k].to_json(orient='values',double_precision=12))
        item['v'] = {'Walk':json.loads(z.walk.to_json(orient='values',double_precision=12))}
        item['calls'] = [{m:pack(d.loc[(label,o,m),run.FIELDS+['route']]) for m in methods}
                         for o in (False,True)]
        item['episodes'] = [{p:pack(s.loc[label,o,p]) for p in run.PRES} for o in (False,True)]
        item['evidence'] = [{p:{k:pack(e.loc[label,o,p,k].drop(['fish','slot_pool']))
                                   for k in run.PHASES} for p in run.PRES} for o in (False,True)]
        item['days'] = {k:pack(days[(days.label==label)&(days.timing==k)][
            ['drop_day','dropped','Training','Test','Together','episode_rank','Overall']]) for k in run.TIMINGS}
        fish[label] = item
    data = dict(id=run.RUN,base=run.DEFAULT,baseline=run.old.RUN,parent=gate.RUN.name,sha=PIN,
                fish=fish,methods=methods,legend=legend)
    blob = json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    page = TEMPLATE.read_text(encoding='utf8').replace('@@PAYLOAD@@',blob)
    assert json.loads(page.split('id="data" type="application/json">')[1].split('</script>')[0])==data
    return page.encode(),json.loads(json.dumps(meta))

CHECK = r"""
const {chromium}=require('C:/Users/joaquim/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true,
   args:['--disable-background-networking','--no-first-run','--disable-sync','--disable-crash-reporter','--no-default-browser-check']});
 try{
 const page=await browser.newPage({viewport:{width:1420,height:1000},acceptDownloads:true});
 const errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());
 page.setDefaultTimeout(5000);
 if(process.env.VERIFY_PATH)await page.goto(pathToFileURL(process.env.VERIFY_PATH).href);
 else await page.setContent(require('node:fs').readFileSync(0,'utf-8'));
 const $=s=>page.locator(s);
 const output={};
 await page.evaluate(()=>document.fonts.ready);
 assert.deepEqual(errors,[]);
 assert.equal(await $('.list tbody tr').count(),34);
 await $('#fair summary').click();
 assert.match(await $('#affected').textContent(),/D09.*D17.*D19.*U10/);
 assert.deepEqual(await $('#sweep tr td:nth-child(4)').allTextContents(),['9/19','8/19','9/19']);
 assert.deepEqual(await $('#sweep tr td:nth-child(7)').allTextContents(),['0/15','0/15','0/15']);
 await $('#fair summary').click();
 await $('[data-view=three]').click();
 output['three-cases.png']=(await $('#picture').screenshot()).toString('base64');
 await $('#caseBtns [data-id=D17]').click();assert.match(await $('#fishTitle').textContent(),/D17/);
 await $('#prev').click();assert.match(await $('#fishTitle').textContent(),/D16/);
 await page.keyboard.press('ArrowRight');assert.match(await $('#fishTitle').textContent(),/D17/);
 await $('#numbers summary').click();assert.equal(await $('#scores tbody tr').count(),8);
 await $('#numbers summary').click();
 await $('#robust summary').click();assert.equal(await $('#days tbody tr').count(),12);
 await $('#robust summary').click();
 await $('[data-window=detail]').click();await $('#scale').click();
 await $('#fish').selectOption('D14');assert.match(await $('#fishTitle').textContent(),/D14/);
 await $('#omit').check();await $('#quick [data-id=U02]').click();
 assert.match(await $('#fishTitle').textContent(),/U02/);
 await $('[data-view=table]').click();
 await $('#filter').selectOption('U');assert.equal(await $('.list tbody tr').count(),15);
 await $('#filter').selectOption('all');await $('#omit').uncheck();
 await $('#filter').selectOption('diff');assert.equal(await $('.list tbody tr').count(),7);
 await $('#filter').selectOption('all');
 const dl=page.waitForEvent('download');await $('#export').click();
 const download=await dl;const stream=await download.createReadStream();let body='';
 for await(const part of stream)body+=part;assert.equal(body.trim().split('\n').length,69);
 await page.evaluate(()=>{
  const check=(ok,msg)=>{if(!ok)throw Error(msg)};
  const bad=/NaN|undefined|Infinity/;
  for(const id of ids){
   for(const size of ['full','detail']){
    win=size;wide=size==='detail';openFish(id);
    check(!bad.test(svg.innerHTML+$('oneInfo').textContent),'Missing value '+id);
    check(svg.getBBox().x>=-2&&svg.getBBox().x+svg.getBBox().width<=1282,'Chart bounds '+id);
    check($('audit').querySelectorAll('tbody tr').length===90,'Cue count');
    check(svg.querySelectorAll('rect[fill=transparent]').length===(size==='full'?90:20),'Tooltip count');
   }
  }
  view='table';
  for(const m of methods)for(const o of [0,1]){
    const [a,b,c]=m.split('-');$('pre').value=a;$('ref').value=b;$('timing').value=c;$('omit').checked=!!o;
    for(const k of Object.keys(names)){
     $('target').value=k;draw();
     const cells=[...document.querySelectorAll('#matrix tbody tr')];
     check(cells.length===34,'Roster missing');
     for(const row of cells){
      let id=row.dataset.id, actual=fish[id].calls[o][m];
      check(row.cells[2].textContent===words[actual[k]],'Phase error '+id);
      check(row.cells[1].textContent===words[fish[id].calls[0][src.base][k]],'Original changed');
     }
     const totals=[...document.querySelectorAll('#counts .selected td')].map(x=>Number(x.textContent));
     check(totals.length===8 && totals.slice(0,4).reduce((a,b)=>a+b)===19 && totals.slice(4).reduce((a,b)=>a+b)===15,'Totals');
     for(const [j,g] of ['D','U'].entries()){
       const scan=[a,b,'Scan'].join('-'), n=ids.filter(i=>i[0]===g&&positive(get(i,scan,o).Overall)).length;
       check(parseInt($('sweep').querySelector('tbody tr').cells[3+3*j].textContent)===n,'Search comparison');
     }
    }
  }
 });
 await $('#target').selectOption('Overall');await $('#omit').uncheck();await $('#presets [data-mode=Walk-Guarded-Scan]').click();
 await $('#matrix tr[data-id=D02] button').click();
 await $('[data-window=full]').click();await $('#scale').click();
 const pdf=await page.pdf({preferCSSPageSize:true,printBackground:true});assert(pdf.length>20000);
 await page.setViewportSize({width:390,height:844});
 for(const name of ['table','three','one']){
  await $('[data-view='+name+']').click();
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile '+name)
 }
 if(process.env.VERIFY_PATH){
   await page.goto(pathToFileURL(process.env.VERIFY_PATH).href+'#D14');await page.waitForFunction(()=>document.querySelector('#fishTitle').textContent.includes('D14'));
 }
 assert.deepEqual(errors,[]);
 console.log(JSON.stringify(output));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def render(page,path=None,check=CHECK):
    env = dict(os.environ)
    assert Path(env['TEMP']).resolve()==v.root/'.cache'
    if path:
        env['VERIFY_PATH'] = str(path)
    p = subprocess.run(['node','-e',check],env=env,input=page,capture_output=True,timeout=110)
    if p.returncode:
        raise RuntimeError(p.stderr.decode('utf-8','replace')[-1800:])
    return {k:base64.b64decode(value) for k,value in json.loads(p.stdout).items()}


def check_render(expected,actual):
    """Edge may round a few composited channel values differently on a fresh page."""
    import numpy as np
    from PIL import Image
    assert expected.keys()==actual.keys()
    for k,data in actual.items():
        a = np.asarray(Image.open(BytesIO(expected[k])),dtype=int)
        b = np.asarray(Image.open(BytesIO(data)),dtype=int)
        assert a.shape==b.shape
        delta = np.abs(a-b)
        changed = np.any(delta>0,axis=2)
        print(k,'pixels changed',changed.sum(),'of',changed.size,'max channel change',delta.max())
        assert delta.max()<=1 and changed.mean()<.001


def verify_saved():
    """Rebuild the exact HTML, verify all stored bytes and test the saved file offline."""
    assert __debug__ and Path.cwd()==v.root
    m = json.loads(gate._read(VIEW/'manifest.json',
        'd1bd137f4cab5ffcac95960b3feb810063343187dab4aa109b3e065ddb38c3c7'))
    assert m['revision']==run.RUN and m['status']=='complete'
    files = {k:gate._read(VIEW/k,h) for k,h in m['files'].items()}
    page,meta = build()
    assert page==files['review.html'] and meta['legend'].encode()==files['legend.txt']
    assert m['source_sha256'][__file__]==m['files']['producer.py']
    assert m['files']['template.html']==v.sha(TEMPLATE)
    check_render({'three-cases.png':files['three-cases.png']},render(b'',VIEW/'review.html'))
    print('Exact saved HTML, legend, source snapshots and member hashes. Offline interaction checks passed.')


def main(write=False):
    assert not write or not VIEW.exists()
    page,meta = build()
    images = render(page)
    print('Browser checks complete',len(page),flush=True)
    if write:
        meta.update(checks='Offline Edge, 34 fish, all 36 combinations, 2 day settings, 7 endpoints, '
                    'gaps and tooltip targets, 2 scales, 2 windows, filters, navigation, export, mobile width and print.',
                    review='Three-case panel and individual and table views checked against original readers and '
                    'frozen style references. Screen layout only, no publication-size or selection change.')
        files = {'review.html':page,'producer.py':Path(__file__).read_bytes(),'template.html':TEMPLATE.read_bytes(),
                 'legend.txt':meta['legend'].encode(),**images}
        run.publish(VIEW,files,meta)
        check_render(images,render(b'',VIEW/'review.html'))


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
