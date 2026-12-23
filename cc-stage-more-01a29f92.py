from pathlib import Path
import sys,os,json,hashlib,collections as C,re,subprocess
repo=Path.cwd();home=repo.parent;p=home/'Paper Figures';w=p/'Workspace';l=w/'Review Library'
a=p/'Recovery/Scientific Archive';m=p/'Recovery/Maintenance Records'
g=a/'figures/figure-02/reviewed-history/payload/figures/figure-02/panel-g'
run=g/'versions/figure2-G-independent-review/20261014-analysis-02'
latest=run/'stages/report-7bb6bd520060'
def j(f):return json.loads(f.read_bytes())
def sha(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def k(s):return str(s).replace(chr(92),'/').lower()
def arc(f):return 'ClassicalConditioning-Archive/'+f.relative_to(a).as_posix()
pf=home/'.pc-working-storage.json';ptr=j(pf);mf=home/ptr['manifest'];man=j(mf)
pubf=l/'catalogue-publication.json';pub=j(pubf);vp=l/'versions.json';v=j(vp)
regf=repo/'records/repository-archive/verified-artifact-locations.json';reg=j(regf)
def art(b):return {r['path']:r['sha256'] for r in j(b/'artifact-manifest.json')['artifacts']}
missing={n:h for n,h in art(latest).items() if not (latest/n).is_file()}
act={k(r['relative_path']):r for r in man['files']}
ar=C.defaultdict(list)
for r in man['retired_source_files']:ar[k(r['target'])].append(r)

import urllib.parse as u
from urllib.request import url2pathname
from html import unescape
def dest(f,url):
 try:
  r=u.urlsplit(u.urljoin(f.as_uri(),unescape(url).replace(chr(92),'/')))
  if r.scheme=='file' and not r.netloc:return Path(url2pathname(r.path))
 except ValueError:pass
def links(f,t):
 for z in re.finditer(r"""(?i)\b(?:href|src|poster|data-src)\s*=\s*(["'])([^"']+)\1""",t):
  s=z[2]
  if not s.startswith(('#','data:','http:','https:','mailto:','javascript:')) and len(s)<1200:
   path=dest(f,s)
   if path:yield path
figview=w/'Figures/figure-02/INDEX.html';listf=next(l.glob('files-*.html'))

master=home/'START-HERE.html'
guide_root=g/'studies/analysis-guide'
readme=repo/'docs/paper/figures/figure-02/panel-g/README.md'
snap=w/pub['snapshot']
snapshot_readers={snap/'reading/docs/paper/figures/figure-02/panel-g/README.md.html',snap/'reading/docs/paper/figures/figure-02/panel-g/README.md'}
stale={guide_root/'history'/('figure-02-g-analysis-guide-20261017-preview0'+str(n)) for n in (1,2,3)}
ids={q.name for q in stale}
guardf=w/pub['source_guards']['path'];guards=j(guardf)
archive_mirror=m/'repository-history/2026-12-22-figure-02-archive-html-dedup/original-review-pages/Archive'
obsolete={b/'review.html' for b in stale}|{archive_mirror/(b/'review.html').relative_to(a) for b in stale}
assert len(obsolete)==6 and all(q.is_file() for q in obsolete)
htmlhashes={sha(f) for f in obsolete}
assert len(htmlhashes)==6
assert not any(any(n in str(r) for n in ids) for r in v['versions'])
assert not any(n.encode() in (guide_root/'evidence-manifest.json').read_bytes() for n in ids)
scan=subprocess.run(['rg','-l','--hidden','-g','*.html','-g','*.md','-g','!**/.git/**','|'.join(ids),str(p),str(repo/'docs'),str(repo/'Plans')],capture_output=True,check=True)
direct=set()
for raw in scan.stdout.decode('utf8').splitlines():
 f=Path(raw)
 if f in obsolete|{figview,listf,readme,snap/'ALL-REVIEWS.html'}|snapshot_readers or f.is_relative_to(m) or f.is_relative_to(a/'maintenance'):continue
 t=f.read_text('utf8',errors='ignore')
 direct.update(links(f,t))
 if f.suffix=='.md':
  direct.update(q for v0 in re.findall(r'\]\(<?([^<>)\n]+)>?\)',t) if (q:=dest(f,v0)))
assert not direct&obsolete,direct&obsolete
binding_ids={r['sha256'] for r in reg['entries'] if r['sha256'] not in htmlhashes}
chosen={}
guide_hashes={r['path']:r['sha256'] for r in j(guide_root/'evidence-manifest.json')['artifacts']}
for b in stale:
 for row in j(b/'evidence-manifest.json')['artifacts']:
  n=row['path'];f=b/n;q=guide_root/n
  if not f.is_file() or not q.is_file() or f in direct or re.search('(?i)legend|frozen|freeze|manifest|review\\.html',n):continue
  if row['sha256']!=guide_hashes.get(n) or row['sha256'] in binding_ids:continue
  if not act.get(k(arc(f))) or not act.get(k(arc(q))):continue
  if sha(q)!=sha(f):continue
  chosen[f]=q
verified={}
references={}
print('proposed',len(chosen),len(obsolete),C.Counter(f.relative_to(guide_root).parts[1] for f in chosen),flush=True)

from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from classical_conditioning.figure_workspace import state_lock
from classical_conditioning.protected_storage import require_writable_storage
from classical_conditioning.external_artifacts import resolve_artifact,ResolutionSession
from classical_conditioning.pc_working_storage import pc_destination,_retired_routes,LOGICAL_HOME
from scripts.reviews.browser_links import MODEL
from scripts.reviews.figure_shelf import guide
from scripts.paper.shared.working_copy import verify_state,display_target
prior=m/'repository-history/2026-12-20-paper-figures-workspace-cutover'
deps=j(prior/'rehearsal.json')['immediate_frozen_dependencies']+j(prior/'frozen-dependencies-recovery.json')['new_checks']
frozen=j(prior/'frozen-before.json')['package_files']
def pinned():
 keep={}
 assert len(deps)==458 and len(frozen)==64
 with ResolutionSession():
  for r in deps+frozen:
   val=r.get('reference',r.get('path'))
   if not Path(val).is_absolute() and not val.startswith('/Volumes/'):val=r.get('actual',r.get('resolved',val))
   f=resolve_artifact(val,expected_sha256=r['sha256'])
   if f not in keep:keep[f]=sha(f)
   assert keep[f]==r['sha256'],f
 return keep
def call(module,*args):
 r=subprocess.run([sys.executable,'-B','-m',module,*args],capture_output=True,check=True)
 return json.loads(r.stdout)
def browser():return call('scripts.reviews.browser_links')
def science():return call('scripts.reviews.evidence','review','figure2')['status']
def encode(z):return (json.dumps(z,indent=2,ensure_ascii=False)+'\n').encode()
def digest(z):return hashlib.sha256(z).hexdigest()
def stat(f):
 s=f.stat()
 return s.st_size,s.st_mtime_ns,s.st_ino
targets=set(chosen)|obsolete
sidecars=set()
for f in []:
 if not f.is_file() or 'legend' in k(f) or 'frozen' in k(f) or f in direct:continue
 if f.open('rb').read(4).hex()!='00051607':continue
 if sha(f) in binding_ids:continue
 if any(f.name.encode() in z.read_bytes() for z in g.rglob('*manifest.json')):continue
 if any(f.name.encode() in z.read_bytes() for z in (repo/'docs/paper/figures/figure-02').glob('*.json')):continue
 sidecars.add(f)
targets|=sidecars
print('sidecars',len(sidecars),flush=True)
pin=pinned()
assert targets and not targets&set(pin) and sha(mf)==ptr['sha256']
for parent in {f.parent for f in targets}:
 assert parent.is_relative_to(p) and parent.resolve()==parent and not parent.is_junction()
 require_writable_storage(parent)
before={f:stat(f) for f in targets}
assert all(f.resolve()==f and f.stat().st_nlink==1 and not f.is_symlink() for f in targets)
keep=set(chosen.values())|set(verified.values())|{b/'artifact-manifest.json' for b in (run/'stages').iterdir()}|{master,run/'analysis-state.json'}
keep|={f for d in (latest,run/'technical-followup',run/'technical-followup-02') for f in d.rglob('*') if f.is_file()}
assert not keep&targets
files=sorted(keep|targets)
with ThreadPoolExecutor(5) as pool:hashes=dict(zip(files,pool.map(sha,files)))
assert all(hashes[f]==hashes[g]==act[k(arc(f))]['sha256'] for f,g in chosen.items())
base=browser()
assert base['pages']==5 and not base['issues'] and len(base['selected'])==28 and science()=='supported'
old={};edit={}
def change(f,t):
 raw=f.read_bytes()
 if t!=raw:old[f]=raw;edit[f]=t
d=readme.read_bytes()
for n in (1,2,3):
 pat=rb'\[Preview 0'+str(n).encode()+rb'\]\(<file:///[^>]+>\)'
 d,snum=re.subn(pat,lambda _:('Preview 0'+str(n)+' (retired)').encode(),d)
 assert snum==1
change(readme,d)
for f in (figview,listf,w/'START-HERE.html'):
 t=f.read_text('utf8')
 match=MODEL.search(t)
 if match:
  for row in json.loads(match[1])['versions']:
   for field in ('url','source_url','legend_url'):
    if row.get(field):assert dest(f,row[field]) not in targets
 def trim(row):
  qs=set(links(f,row[0]))
  if qs&targets:
   assert qs<=targets,row[0][:180]
   return ''
  return row[0]
 updated=re.sub(r'<li(?:\s[^>]*)?>.*?</li>',trim,t,flags=re.I|re.S)
 assert not any(q in targets for q in links(f,updated)),f
 def rewire(x):
  if dest(f,x[2]) not in snapshot_readers:return x[0]
  newlink=u.quote(Path(os.path.relpath(readme,f.parent)).as_posix(),safe='/')
  return 'href='+x[1]+newlink+x[1]
 updated=re.sub(r"""href=(["'])([^"']+)\1""",rewire,updated)
 if t!=updated:change(f,updated.encode())
v['inventory']=[r for r in v['inventory'] if Path(r.get('path','')) not in targets]
for r in v['inventory']:
 f=Path(r.get('path',''))
 if f in edit and r.get('sha256')==digest(old[f]):r.update(sha256=digest(edit[f]),bytes=len(edit[f]))
change(vp,encode(v))
if vp in edit:pub['versions']['sha256']=digest(edit[vp])
for r in pub['generated_pages']+pub['payloads']:
 f=w/r['path'];assert sha(f)==r['sha256'] and f not in targets
 if f in edit:r.update(sha256=digest(edit[f]))

guards_new=[r for r in guards if not (r.get('sha256') in htmlhashes and any(n in r.get('path','') for n in ids))]
assert len(guards)-len(guards_new)==3
guard_bytes=encode(guards_new)
guard_new=guardf.with_name('inventory-guards-'+digest(guard_bytes)[:16]+'.json')
assert not guard_new.exists()
pub['source_guards']=dict(path=guard_new.relative_to(w).as_posix(),sha256=digest(guard_bytes))
change(pubf,encode(pub))
rrs=[r for r in reg['entries'] if not (r['sha256'] in htmlhashes and any(n in str(r) for n in ids) and r['relative_path']=='review.html')]
assert len(reg['entries'])-len(rrs)==6
reg['entries']=rrs
change(regf,encode(reg))
references={}
def address(f):
 for role,root in sorted(ptr['technical_roots'].items(),key=lambda z:-len(z[1])):
  directory=home/root
  if f.is_relative_to(directory):return 'ClassicalConditioning Technical/'+role+'/'+f.relative_to(directory).as_posix()
 return 'ClassicalConditioning Technical/'+f.relative_to(w).as_posix()
bykey={k(arc(f)):arc(q) for f,q in chosen.items()}
def original_address(f):
 if f.is_relative_to(a):return arc(f)
 return 'Maintenance/'+f.relative_to(m).as_posix()
discard={k(original_address(f)) for f in obsolete|sidecars}
removed={k(original_address(f)) for f in targets}
names=C.defaultdict(list); aliases=[]
for r in man['retired_source_files']:
 kk=k(r['target'])
 if kk in discard:continue
 if kk in bykey:
  assert r['sha256']==act[kk]['sha256'] and r['bytes']==act[kk]['bytes']
  r['target']=bykey[kk];names[kk].append(r['relative_path'])
 aliases.append(r)
index={k(r['relative_path']) for r in aliases}
for f,q in chosen.items():
 logical=arc(f)
 if k(logical) not in index:
  aliases.append(dict(relative_path=logical,target=arc(q),bytes=before[f][0],sha256=hashes[f]))
  names[k(logical)].append(logical)
 assert names[k(logical)]
man['retired_source_files']=aliases
routes,_=_retired_routes(aliases)
assert all(k(routes[k(n)][0])==k(arc(q)) and routes[k(n)][1]==(before[f][0],hashes[f])
 for f,q in chosen.items() for n in names[k(arc(f))])
man['files']=[r for r in man['files'] if k(r['relative_path']) not in removed]
for f,data in edit.items():
 if f.is_relative_to(w):act[k(address(f))].update(sha256=digest(data),bytes=len(data))
man['files'].append(dict(relative_path=address(guard_new),sha256=digest(guard_bytes),bytes=len(guard_bytes)))
change(mf,encode(man))
ptr['sha256']=digest(edit[mf])
change(pf,encode(ptr))
assert not set(edit)&(set(pin)|targets|keep)
def verify(full=False):
 assert sha(guard_new)==digest(guard_bytes)
 assert sha(mf)==j(pf)['sha256'] and browser()==base and science()=='supported' and pinned()==pin
 assert all(not os.path.lexists(f) for f in targets)
 assert {n for n in art(latest) if not (latest/n).is_file()}==set(missing)
 with ThreadPoolExecutor(5) as pool:
  ordered=sorted(keep)
  for f,h in zip(ordered,pool.map(sha,ordered)):assert h==hashes[f],f
 for r in pub['generated_pages']+pub['payloads']:assert sha(w/r['path'])==r['sha256']
 for n in range(5):guide(w,n,(w/(f'Figures/figure-{n:02}/INDEX.html' if n else 'START-HERE.html')).read_bytes())
 for f in [repo/f'docs/paper/figures/figure-0{i}/current-state.json' for i in (1,2)]+[repo/'docs/paper/figures/figure-02/panel-g/exploratory/current-state.json']:
  verify_state(f);display_target(f)
 assert all(f.exists() for f in links(master,master.read_text('utf8')))
 with ResolutionSession():
  for n,ss in references.items():
   for s in ss:assert resolve_artifact(s,expected_sha256=missing[n])==verified[n],(s,verified[n])
 if full:
  for f,q in chosen.items():
   for n in names[k(arc(f))]:assert pc_destination(LOGICAL_HOME+n,expected_sha256=hashes[f])==q,n
 print('verified',len(chosen),'paired copies',len(references),'recovered identities',flush=True)
def replace(f,prior,data):
 assert f.read_bytes()==prior
 t=f.with_name('.cc-stage-new-'+digest(str(f).encode())[:16])
 with t.open('xb') as s:s.write(data);s.flush();os.fsync(s.fileno())
 os.replace(t,f)
print('ready',len(targets),len(edit),flush=True)
held={};changed=[]
with ExitStack() as locks:
 for f in (pf,home/'pc-reader-publication',pubf):locks.enter_context(state_lock(f))
 try:
  with guard_new.open('xb') as z:z.write(guard_bytes)
  for f,b in edit.items():
   replace(f,old[f],b);changed.append(f)
  for f,st in before.items():
   q=f.with_name('.cc-four-stage-'+digest(str(f).encode())[:24]+'.pending')
   assert f.resolve()==f and q.parent==f.parent and not os.path.lexists(q) and stat(f)==st
   os.rename(f,q);held[f]=q
  print('trial',flush=True)
  verify(full=True)
  assert all(f.read_bytes()==t for f,t in edit.items())
  for f,q in held.items():assert q.resolve()==q and q.parent==f.parent and stat(q)==before[f]
 except BaseException:
  for f,q in held.items():os.rename(q,f)
  for f in reversed(changed):replace(f,edit[f],old[f])
  if guard_new.is_file() and guard_new.read_bytes()==guard_bytes:guard_new.unlink()
  print('trial restored',flush=True);raise
 for f,q in held.items():q.unlink()
 print('deleted',len(held),sum(t[0] for t in before.values()),flush=True)
 verify()

