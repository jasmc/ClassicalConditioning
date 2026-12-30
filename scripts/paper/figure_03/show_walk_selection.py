"""Render and test one standalone reader for both retained walk comparisons."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import show_walk_evidence as art, walk_selection as s

w, gate, v = s.w, s.gate, s.v
PIN = '0792fdf1298c837077fcfe502aef060a0525378b1df75c9bc83e8724cae4fa45'
FIRST = 'd1bd137f4cab5ffcac95960b3feb810063343187dab4aa109b3e065ddb38c3c7'
VIEW = s.VIEW.with_name('delay-walk-evidence-20261229-v03')
PREVIOUS = '5d6274a3486604edbe20f79f1d66b63c83267a0142284e7c3a3ae4bbb60b64c2'
FRAGMENT = Path(__file__).with_name('walk_selection.html')
INTRO = """Candidate search • display v03 uses numerical v02. Explicit development objective.
Corrected the static three-case export and missing search description. No changes to the calls.
First tab compares the 240 rules and day checks. All other tabs retain the v01 comparisons.
The three-case snapshot shows the Broad choice with same-day controls allowed. Green bars
are Strong and gold additional Potential. Reselected means the fish's day was excluded from
selection and all references. The objectives use group totals in development only.
The v01 text on no tuning to flag rates describes its original rules, before this search.
The selected options cannot be used to estimate prevalence, sensitivity or a false positive rate.
"""
# Interpretation only. Identities must resolve against the same acquisition and fish key.
NOTES = {
    '20221116_06':'Late Pre was already low. The Broad rule passes only the joint check. The separate Test decline is small.',
    '20240624_04':'The original Test fell short. Under Broad the 2024 Pre range is narrow. Compare the rank check and the guarded choice.',
    '20240702_01':'Earlier slowing gives way to a return above Pre. Reselecting without July 2 favors strict late Training and loses this support.',
    '20240607_01':'Earlier Training merits review alone. The author corrected the original rating for early Test only, finding no evidence there.',
    '20240625_03':'Only two late Pre measurements. Recording eligibility remains separate from vigor availability.',
    '20240625_07':'Early Test is close to zero. The Broad joint result depends on the control fit and the permissive cutoff.',
    '20221117_04':'Early Test passes the Broad screen. The stricter cutoff requires a larger drop. Training provides no support.',
}
COLS = ('phase reason pre level peers same_n same_min same_max members outside series_ok rank tail '
        'series_tail z repeated below_both test_hits train_hits end_hits episode_wins episode_peers '
        'episode_same_wins episode_same_n').split()


def read_run(folder,pin):
    m = json.loads(gate._read(folder/'manifest.json',pin))
    assert m['revision']==folder.name and m['status']=='complete' and m['elapsed_end']>m['started_utc']
    return m, {k:gate._read(folder/k,h) for k,h in m['files'].items()}


def payload():
    m, files = read_run(s.DATA,PIN)
    assert m['checks']['tests']>=31 and m['checks']['folds']==51 and m['scope']==s.RULE
    for p,h in {**m['input_sha256'],**m['source_sha256']}.items():
        gate._read(Path(p),h)
    prior = s.verify_prior()
    pop = gate.DelayInputs(scope='exploratory')
    roster,t = pop.roster(),pop.trials()
    pop.require_targets(roster)
    pop.require_trials(t)
    keys = roster.set_index('fish').label.to_dict()
    ids = sorted(keys.values())
    assert set(NOTES)<=set(keys) and len(ids)==len(set(ids))==34
    def read(name):
        return pd.read_csv(BytesIO(files[name+'.csv']))
    full,other,held,ranks,drift,ev,pairs = map(read,(
        'decisions','day_out','held','ranking','drift','evidence','pairs'))
    ranks = ranks.set_index('method')
    pd.testing.assert_frame_equal(s.ranking(full),ranks)
    picks = {g:s.method_for(ranks,g) for g in s.OBJECTIVES}
    for d in (full,other,held,drift,ev):
        assert d.fish.map(keys).equals(d.label) and set(d.label)==set(ids)
    fields = w.FIELDS
    routes = sorted(set(full.route)|set(other.route))
    assert len(routes)<=36
    def encode(tab):
        codes = {}
        for rule,group in tab.groupby('method'):
            z = group.set_index('label').sort_index()
            assert z.index.tolist()==ids
            codes[rule] = [''.join(str(w.old.TIERS.index(x)) for x in row[:-1])+
                           np.base_repr(routes.index(row[-1]),36)
                           for row in z[fields+['route']].itertuples(index=False,name=None)]
        assert set(codes)==set(s.RULES)
        return codes
    selection = {}
    for g,h in held.groupby('objective'):
        selection[g] = h.set_index('label',verify_integrity=True).method.to_dict()
        assert set(selection[g])==set(ids)
        match = h[['label','method']].merge(other,validate='one_to_one')
        assert h[fields+['route']].reset_index(drop=True).equals(match[fields+['route']])
    assert set(selection)==set(s.OBJECTIVES)
    f = pd.read_csv(BytesIO(prior['features.csv'])).set_index('fish')
    assert f['Fish key'].to_dict()==roster.set_index('fish')['Fish key'].to_dict()
    assert f.label.to_dict()==keys
    drift = drift.set_index('label')
    ev = ev.set_index(['label','pre_rule','removed','phase'],verify_integrity=True).sort_index()
    index,windows = [{},{}],{}
    training = t[t.phase=='Training']
    for pre in s.PRES:
        windows[pre] = {}
        for side in index:
            side[pre] = {}
        for fish,case in f.iterrows():
            label = keys[fish]
            peek = {}
            if pre=='Drift':
                entry = drift.loc[label]
                target = case.copy()
                target.PreVar,target.PreWalk = entry.variance,entry.anchor
                curve = training[training.fish==fish].sort_values('trial')[['use','error','walk']].values.T
                if entry.ok:
                    peek = w.peak(curve,target,w.windows(np.isfinite(curve[0]))) or {}
                values = pairs.loc[(pairs.pre==pre)&(pairs.fish==fish),'full_target']
                if len(values):
                    np.testing.assert_allclose(values,peek['score'])
            else:
                peek = None
            if peek is not None:
                windows[pre][label] = {k:int(peek[k]) if k!='score' else float(peek[k])
                                       for k in ('score','start','end') if k in peek}
            rows = ev.loc[label,pre]
            for j,day in enumerate([0,case.day]):
                if day not in rows.index.get_level_values(0):
                    assert not ((f.condition=='Control')&(f.index!=fish)&(f.day==day)).any()
                    day = 0
                table = rows.loc[day].reindex(w.PHASES).reset_index()
                for col in ('members','slot_pool','episode_members'):
                    for subset in table[col].fillna('').unique():
                        members = subset.split('|') if subset else []
                        pop.require_controls(fish,members)
                        assert all(f.at[i,'day']!=day for i in members)
                table['members'] = table.members.fillna('').map(
                    lambda r:', '.join(keys[k] for k in r.split('|') if k))
                index[j][pre][label] = {r['phase']:r for r in art.pack(table[COLS])}
    assert list(w.old.TIERS)==['Strong','Potential','Below','Unknown']
    return dict(id=s.RUN,pin=PIN,rule=INTRO+'\n'+s.RULE,goals=s.OBJECTIVES,fields=fields,
                descriptions=routes,grade=[encode(full),encode(other)],picks=picks,
                held=selection,ev=index,windows=windows,levels={str(k):x for k,x in s.LEVELS.items()},
                drift={k:art.pack(row) for k,row in drift.iterrows()},
                rules=ranks.sort_values('Overall').index.tolist())


def build():
    first,previous = read_run(art.VIEW,FIRST)
    page,meta = art.build()
    assert page==previous['review.html'] and first['numerical_revision']==w.RUN
    data = payload()
    original = json.loads(page.split(b'id="data" type="application/json">')[1].split(b'</script>')[0])
    assert list(original['fish'])==sorted(data['drift'])
    for pre in w.PRES:
        data['windows'][pre] = {i:{k:f['episodes'][0][pre].get(k) for k in ['score','start','end']}
                                for i,f in original['fish'].items()}
    text = page.decode()
    extra,rs = FRAGMENT.read_text(encoding='utf8').split('<!-- SCRIPT -->')
    blob = json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    rs = rs.replace('@@SEARCH@@',blob).replace('@@NOTES@@',json.dumps(NOTES))
    for find,change in [
        ('<nav class="tabs">','<nav class="tabs"><button id="front">Candidate search</button>'
         '<span class="muted small"> &nbsp; Three changes → </span>'),
        ('<div id="bar" class="line box">','<div id="bar" class="line box">'
         '<strong>Fixed cutoff · 0.20</strong>'),
        ('<div id="bar"',extra+'<div id="bar"'),
        ('const ep=episode(focus);','const ep=window.reviewing?window.reviewing.peak(focus):episode(focus);'),
        ("ep.score>0&&$('timing').value!=='Late'", "ep.score>0&&(window.reviewing?window.reviewing.scan(focus):$('timing').value!=='Late')"),
        ('step, r=get(i),f=fish[i]', 'step, r=window.reviewing?window.reviewing.pick(i):get(i),f=fish[i]'),
        ('if(!three)inspect(focus);','if(!three&&!window.reviewing)inspect(focus);'),
        ('</body>',rs+'</body>')]:
        assert text.count(find)==1,find
        text = text.replace(find,change)
    assert json.loads(text.split('id="selection" type="application/json">')[1].split('</script>')[0])==data
    meta['input_sha256'].update({str(s.DATA/'manifest.json'):PIN,str(art.VIEW/'manifest.json'):FIRST})
    meta['source_sha256'].update({str(p):v.sha(p) for p in (Path(__file__),Path(s.__file__),FRAGMENT)})
    _,earlier = read_run(s.VIEW,PREVIOUS)
    saved = json.loads(earlier['review.html'].split(b'id="selection" type="application/json">')[1].split(b'</script>')[0])
    assert {k:d for k,d in saved.items() if k!='rule'}=={k:d for k,d in data.items() if k!='rule'}
    meta['input_sha256'][str(s.VIEW/'manifest.json')] = PREVIOUS
    meta.update(legend=data['rule']+'\n'+meta['legend'],numerical_revision=s.RUN)
    return text.encode(),meta


TESTS = r"""
 assert.deepEqual(errors,[]);
 assert.equal(await $('#summary tbody tr').count(),8);
 assert.deepEqual(await $('#summary tbody tr td:first-of-type').allTextContents(),['5','9','12','10','10','9','8','7']);
 assert.deepEqual(await $('#summary tbody tr td:last-child').allTextContents(),['0','1','1','1','0','1','0','1']);
 assert.equal(await $('#roster tbody tr').count(),34);
 assert.equal(await $('#chart rect[fill=transparent]').count(),270);
 assert.match(await $('#method').textContent(),/Broad.*Drift-Adjusted-Scan-25/);
 assert.deepEqual((await $('#chart text').allTextContents()).filter(t=>t.includes('→')),Array(3).fill('Unclassified → Potential'));
 output['comparison.png']=(await $('#search .box').first().screenshot()).toString('base64');
 output['three-cases.png']=(await $('#picture').screenshot()).toString('base64');
 await $('#goFish [data-jump=D02]').click();
 assert.match(await $('#focusLine').textContent(),/Joint periods/);
 for(const id of ['D12','D15']){
  await $('#pickFish').selectOption(id);
  assert.match(await $('#detailData').textContent(),/own search unavailable/);
 }
 await $('#pickFish').selectOption('D02');
 await $('#summary [data-row=Any][data-day="0"]').click();
 assert.match(await $('#focusLine').textContent(),/Late alone/);
 await $('#goFish [data-jump=D17]').click();await $('#more summary').click();
 assert.match(await $('#detailData').textContent(),/11–25/);
 await $('#check').selectOption('2');
 assert.match(await $('#focusLine').textContent(),/Late-15.*Test alone/);
 await $('#sy [data-jump=U02]').click();
 assert.match(await $('#focusLine').textContent(),/U02.*Test alone/);
 await $('#subset').selectOption('some');assert.equal(await $('#roster tbody tr').count(),1);
 await $('#check').selectOption('1');assert.equal(await $('#roster tbody tr').count(),0);
 await $('#subset').selectOption('all');await $('#bounds').click();await $('#zoomY').click();
 assert.equal(await $('#chart rect[fill=transparent]').count(),20);
 await $('#more summary').click();
 await $('#pickFish').selectOption('D14');assert.match(await $('#focusLine').textContent(),/D14.*Test \+ late/);
 const streamY=page.waitForEvent('download');await $('#downloadY').click();
 const gotY=await streamY;const rawY=await gotY.createReadStream();let bodyY='';
 for await(const part of rawY)bodyY+=part;assert(bodyY.trim().split('\n').length===69);
 await page.evaluate(()=>{
  const data=JSON.parse($('selection').textContent),check=(ok,m)=>{if(!ok)throw Error(m)};
  const select=(k,v)=>{$(k).value=v;$(k).onchange()};
  for(const g of ['Overall','Any','Conservative']){
    select('strategy',g);
    for(const mode of [0,1,2]){
      select('check',String(mode));
      for(const i of ids){
       select('pickFish',i);
       check(!/NaN|undefined|Infinity|null/.test($('yscope').textContent),'bad value '+i);
       check($('focusLine').textContent.includes(fish[i].fish),'wrong acquisition');
       const m=mode===2?data.held[g][i]:data.picks[g], c=data.grade[+!!mode][m][ids.indexOf(i)];
       check($('chart').querySelectorAll('text')[2].textContent.endsWith('→ '+words[tiers[+c[0]]]),'wrong plot');
      }
    }
  }
  select('check','0');
  for(const m of data.rules){
   select('strategy',m);
   const displayed=[...$('roster').querySelectorAll('tbody tr')];
   check(displayed.length===34,'Short roster');
   displayed.forEach((tr,j)=>{
    const code=data.grade[0][m][j];
    check(tr.cells[0].textContent===ids[j]&&tr.cells[2].textContent===words[tiers[+code[0]]],'wrong row');
   });
  }
  select('measure','Test');select('strategy','Any');
  check($('summary').querySelector('tr.selected td').textContent==='9','Test count');
 });
 await page.setViewportSize({width:390,height:844});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile search');
 await page.setViewportSize({width:1420,height:1000});
 await $('#measurements').click();
 assert.equal(await $('#audit tbody tr').count(),90);
 await $('[data-view=table]').click();
 await $('#front').click();
 await $('[data-view=table]').click();
"""
POINT = ' await page.evaluate(()=>document.fonts.ready);'
CHECK = art.CHECK.replace(" output['three-cases.png']=(await $('#picture').screenshot()).toString('base64');",
    " assert.match(await $('#method').textContent(),/Guard extrapolation/);").replace(POINT,POINT+TESTS).replace(
    " if(process.env.VERIFY_PATH){\n   await page.goto", """ if(process.env.VERIFY_PATH){
   await page.goto(pathToFileURL(process.env.VERIFY_PATH).href+'#yield-D17');
   await page.waitForFunction(()=>!document.querySelector('#search').hidden&&document.querySelector('#focusLine').textContent.startsWith('D17'));
   await page.goto""")


def publish(files,meta):
    assert VIEW.parent.resolve(strict=True)==w.VIEW.parent and VIEW!=s.VIEW
    assert meta['numerical_revision']==s.RUN and v.git('rev-parse','HEAD')==meta['head']
    for path,h in {**meta['input_sha256'],**meta['source_sha256']}.items():
        gate._read(Path(path),h)
    VIEW.mkdir()
    for name,payload in files.items():
        with (VIEW/name).open('xb') as f:
            f.write(payload)
        assert (VIEW/name).read_bytes()==payload
    target = VIEW/'manifest.json'
    meta.update(files={k:v.sha(VIEW/k) for k in files},elapsed_end=w.old.r.START(),
                status='complete',revision=VIEW.name)
    with target.open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    assert v.get(target)==meta
    print(target,v.sha(target),flush=True)


def main(write=False,verify=False):
    assert __debug__ and Path.cwd()==v.root and (not write or not VIEW.exists())
    assert CHECK.count("output['three-cases.png']")==1
    page,meta = build()
    print('Rebuilt verified reader',len(page),flush=True)
    if not verify:
        images = art.render(page,check=CHECK)
        print('Offline browser checks passed',flush=True)
    if write:
        meta.update(checks='Offline Edge, both screens, 240 methods, 34 fish, all three choices and '
                    'day settings, totals, phase comparison, gap table, plots, exports, mobile and print.',
                    review='Screen review against v01, original four-method reader, Figure 3 and 2G references. '
                    'Reuses verified v01 plot functions. Exploratory, no paper figure change.')
        publish({'review.html':page,'legend.txt':meta['legend'].encode(),
                  'producer.py':Path(__file__).read_bytes(),'extension.html':FRAGMENT.read_bytes(),
                  'base.html':art.TEMPLATE.read_bytes(),**images},meta)
    if write or verify:
        m,files = read_run(VIEW,v.sha(VIEW/'manifest.json'))
        assert m['input_sha256']==meta['input_sha256'] and m['source_sha256']==meta['source_sha256']
        assert page==files['review.html'] and files['legend.txt']==meta['legend'].encode()
        art.check_render({k:b for k,b in files.items() if k.endswith('.png')},
                         art.render(b'',VIEW/'review.html',check=CHECK))
        print('Verified saved files and offline behavior.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--publish',action='store_true')
    action.add_argument('--verify-saved',action='store_true')
    args = parser.parse_args()
    main(args.publish,args.verify_saved)
