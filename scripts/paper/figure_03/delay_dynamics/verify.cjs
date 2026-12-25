// Run with Node and Playwright in an isolated browser context.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const {spawnSync}=require('node:child_process');
const html=path.resolve(process.argv[2]),digest=require('node:crypto').createHash('sha256').update(fs.readFileSync(html)).digest('hex');
async function run(){
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const errors=[],report={sha256:digest,browser:browser.version()};
 try{
  const c=await browser.newContext({viewport:{width:1340,height:938},offline:true,acceptDownloads:true});
  const p=await c.newPage(),url=pathToFileURL(html).href;
  p.setDefaultTimeout(7500);p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
  const ready=async()=>{await p.goto(url);await p.waitForSelector('#loading',{state:'hidden'})};
  await ready();
  let select=(k,v)=>p.selectOption('#'+k,v);
  assert.equal(await p.locator('#fish option').count(),75);
  if(process.argv[3])await p.screenshot({path:process.argv[3]});
  report.first=await p.locator('#windows').innerText();
  report.first_estimate=await p.locator('#vigorval').innerText();
  assert.match(report.first_estimate,/robust 0\.403/);assert.match(report.first,/5\.160/);
  await p.fill('#guide-search','swimming');assert.ok(await p.locator('#search-results a').count()>0);
  await p.click('nav a[href="#individual"]');
  await p.check('#blind');assert.equal(await p.isVisible('#population'),false);
  assert.doesNotMatch(await p.innerText('#vigorval'),/control/);
  await p.uncheck('#blind');
  await select('cohort','all');assert.equal(await p.locator('#fish option').count(),94);
  await select('fish','20221116_11');assert.equal(await p.isVisible('#charts'),false);
  await select('cohort','broad');assert.equal(await p.locator('#fish option').count(),81);
  await select('fish','20221122_03');assert.match(await p.innerText('#warning'),/Clock/);
  await select('cohort','primary');await select('arm','Control');
  assert.equal(await p.locator('#fish option').count(),35);
  await select('arm','All');await select('compare','delta');
  for(const key of ['fit','layer']){
   const list=await p.locator('#'+key+' option').evaluateAll(a=>a.map(b=>b.value));
   for(const v of list)await select(key,v);
   report[key]=list.length;await select(key,list[0])
  }
  await select('compare','arms');
  await p.locator('#trial').press('Home');assert.equal(await p.innerText('#trialid'),'CS 5');
  report.cs5=await p.innerText('#windows');
  await p.locator('#trial').press('End');assert.equal(await p.innerText('#trialid'),'CS 94');
  await p.click('#next');await p.click('#prev');
  await p.locator('[data-go]').first().locator('..').locator('..').locator('summary').click();
  await p.locator('[data-go="20221117_05"]').click();assert.match(await p.innerText('#support'),/Pre 2\/10/);
  await p.locator('[data-go="20221115_01"]').click();assert.match(await p.innerText('#support'),/Pre 10\/10/);
  const box=p.locator('#individual .notebook');
  await box.locator('summary').click();await box.locator('textarea').first().fill('Review ε');
  await box.locator('select').selectOption('tentative');await box.locator('input').check();
  await ready();
  const download=async trigger=>{const [f]=await Promise.all([p.waitForEvent('download'),trigger()]);return JSON.parse(fs.readFileSync(await f.path(),'utf8'))};
  const notes=await download(()=>p.click('#export-notes'));let old=notes.sections.individual;
  assert.ok(old.understood&&old.understanding==='Review ε'&&old.position==='tentative');
  const send=async v=>p.setInputFiles('#import-file',{name:'notes.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(v))});
  const bad={...notes,sections:{individual:{understood:9}}};
  await send(bad);await p.waitForFunction(()=>document.querySelector('#import-message').textContent.includes('rejected'));
  notes.source_fingerprint='altered';old.understanding='<img src=x onerror=alert()>';
  await send(notes);await p.waitForSelector('#import-dialog[open]');assert.match(await p.innerText('#import-warning'),/fingerprint/);
  await p.click('#cancel-import');assert.equal(await box.locator('textarea').first().inputValue(),'Review ε');
  await send(notes);await p.waitForSelector('#import-dialog[open]');
  let backup=await download(()=>p.click('#confirm-import'));assert.equal(backup.sections.individual.understanding,'Review ε');
  assert.equal(await box.locator('textarea').first().inputValue(),old.understanding);
  assert.equal(await p.locator('.notebook img').count(),0);
  await p.evaluate(()=>{let a=window.AnalysisReviewNotebook,k=a.storageKey,n=JSON.parse(localStorage.getItem(k));n.guide_version='earlier';localStorage.setItem(k,JSON.stringify(n))});
  await ready();assert.match(await p.innerText('#save-status'),/earlier/);
  await p.setViewportSize({width:390,height:810});
  await p.waitForTimeout(100);
  report.overflow=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
  assert.equal(report.overflow,0);
  await p.setViewportSize({width:1340,height:938});await p.waitForTimeout(100);
  await p.addInitScript(()=>{Object.defineProperty(window,'localStorage',{get:()=>{throw new Error('test blocked')}})});
  await ready();assert.match(await p.innerText('#save-status'),/unavailable/);
  await download(()=>p.click('#export-notes'));
  await p.emulateMedia({media:'print'});
  const pdf=await p.pdf({format:'A4',printBackground:true,margin:{left:'12mm',right:'12mm',top:'12mm',bottom:'12mm'}});
  const py=path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe');
  const test=spawnSync(py,['-B','-c',[
    'import pypdfium2 as pdf,sys,json',
    'doc=pdf.PdfDocument(sys.stdin.buffer.read())',
    'pages=[p.get_textpage().get_text_bounded() for p in doc]',
    'print(json.dumps([len(t.strip()) for t in pages]))',
    'import unicodedata',
    'text="".join(unicodedata.normalize("NFKC","".join(pages)).lower().split())',
    'for needle in ["individualtrajectories","swimming","docategories","definitionsandevidence"]:',
    '    assert needle in text,(needle, [p[:70].encode("ascii","replace") for p in pages])'
  ].join('\n')],{input:pdf});
  report.printCharacters=JSON.parse(test.stdout.toString());
  if(test.status!==0)throw Error(test.stderr.toString());
  assert.ok(report.printCharacters.every(x=>x>0));
  assert.deepEqual(errors,[]);report.checks='offline, all roster sizes, hold, unavailable, masked, filters, models, heatmaps, navigation, notes persistence and import/export, disabled storage, mobile, printed text';
  console.log(JSON.stringify(report))
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
