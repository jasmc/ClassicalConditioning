"""Read the two independent raw collections once into verified local projects."""
import os, sys, json, csv, traceback, subprocess
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from classical_conditioning.artifacts import sha256_file as sha, write_json_atomic, load_and_verify_source_manifest
from classical_conditioning.intake import RecordingSources,intake_recording,condition_from_recording_name
from classical_conditioning.protected_storage import require_writable_storage
from classical_conditioning.config.spaced_delay import pairs

PROJECT=Path("F:/Analysis + Paper/Analysis")
ROOT=Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/untreated-spaced-delay-D-G-20261229-v1")
STUDY=Path("F:/Analysis + Paper/Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/untreated-spaced-delay-E-D-G-20261229-v1")
CAT=ROOT.parent/'fish-experiment-memberships-20261229-v04'
CHAT='01a2b8ca-7233-7e93-8775-7b43775441b2'
KNOWN='9d1d19317053390b1d5c065fa52d30987257b73d02febf3f636bbe4f56acb388'
READ=lambda p: json.loads(p.read_bytes())
NOW=lambda: datetime.now(timezone.utc).isoformat()
BOOKS={group:next(Path("F:/UPDATE Spreadsheets experiments").glob(f'{idx}. Experiments*.xlsx'))
       for group,idx in [('D',12),('G',19)]}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def workbook(g):
    out={}
    with ZipFile(BOOKS[g]) as book:
        strings=[''.join(t.itertext()) for t in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        tab=2 if g=='D' else 1
        sheet=ET.fromstring(book.read(f'xl/worksheets/sheet{tab}.xml'))
        for row in sheet.findall('.//{*}row'):
            n=int(row.get('r'))
            if not ((g=='D' and 3<=n<=34) or (g=='G' and 4<=n<=11)):continue
            rec={}
            for c in row.findall('{*}c'):
                val=c.findtext('{*}v')
                if val and c.get('t')=='s':val=strings[int(val)]
                if val:rec[c.get('r').rstrip('0123456789')]=val
            if 'B' in rec:day=rec['B']
            if 'D' not in rec:continue
            rid=f"{day}_{int(rec['D']):02d}"
            need(rid not in out,rid)
            out[rid]=dict(sheet=tab,row=n,label=rec['E'],setup=rec['F'])
    return out


def schedule(group,arm,k):
    if group=='D' or k==1:return pairs(k,arm=='delay')
    cues=[i for i in range(31,71 if arm=='delay' else 51) if i not in (45,56,65)]
    return dict(zip(cues,range(16,16+len(cues)),strict=True))


def screen(cs,us,group,arm,k):
    need((len(cs),len(us))==((64,64) if k==1 else (60,44) if group=='D' else (70,52)), 'event counts')
    for seq in [cs,us]:
        need(all(b>a for a,b in seq) and all(j[0]>=i[1] for i,j in zip(seq,seq[1:])), 'event order')
    need(all(abs(b-a-10000)<=200 for a,b in cs),'CS duration')
    need(sum(a<cs[0][0] for a,b in us)==4,'swim priming')
    expected=schedule(group,arm,k)
    actual=[(i,j) for i,(_,end) in enumerate(cs,1) for j,(at,_) in enumerate(us,1)
            if abs(at-end+1000)<=200]
    # The final 20 July control cues are outside the paired sequence.
    last=50 if group=='G' and k==2 and arm=='control' else len(cs)
    need([(i,j) for i,j in actual if i<=last]==list(expected.items()),('unexpected pair map',actual))
    if k==1:
        need(all(cs[i][0]-cs[i-1][0]>600000 for i in (24,34,44,54)), 'spacing')
    else:
        need(sum(a<cs[29][1] for a,b in us)==15 and min(expected)==31,'retention')
    return dict(first_cs=cs[0][0],last_end=cs[-1][1],pairs={str(i):j for i,j in expected.items()},
                later_nearby=[[i,j] for i,j in actual if i>last],cs=len(cs),us=len(us))


def select():
    path=CAT/'fish-catalogue.tsv'
    need(sha(path)==KNOWN and KNOWN in str(READ(CAT/'manifest.json')),'catalogue')
    books={g:workbook(g) for g in 'DG'}
    with path.open(encoding='utf-8-sig') as file:entries=list(csv.DictReader(file,delimiter='\t'))
    out={}
    for r in entries:
        rid=r['Fish ID']
        if r['Source experiment'].startswith('2023 10_Long-term memory spaced vs massed delay'):
            g='D'
            if r['Condition ID']!='delayspaced' or 'B1: Spaced pattern' not in r['Training schedule by block'] or 'B2:' not in r['CS count by block']:continue
            arm='delay'
        elif r['Source experiment'].startswith('2024 07_Long-term memory control, delay new') and rid[:8] in ('20240708','20240709'):
            g='G'
            arm=r['Condition ID']
        else:continue
        row=books[g][rid]
        need(row['setup'].lower() in r['Setup'].lower(),rid+' setup')
        need((row['label'].lower().endswith(' spaced') if g=='D' else
              row['label'].lower()==arm+' no puromycin'),(rid,row))
        need(not r['Discarded'] and rid not in out and arm in ['delay','control'],rid)
        blocks={}
        for k in (1,2):
            paths={}
            for kind,col in [('protocol','Stimulus log paths'),('tracking','Tail paths'),('camera','Camera paths')]:
                p,=[Path(s) for s in r[col].splitlines() if f'Block {k}' in Path(s).parts]
                need(p.drive==('D:' if g=='D' else 'E:') and p.resolve(strict=True)==p and
                     all(not a.is_junction() and not a.is_symlink() for a in [p,*p.parents]),str(p))
                paths[kind]=str(p)
            p=Path(paths['protocol'])
            name=p.name.removesuffix('_stim control.txt')
            cond=condition_from_recording_name(name)
            need(name.startswith(rid+'_') and cond==(f'delayspaced{k}' if g=='D' else f'{arm}-{k}'),rid)
            raw=[s.split() for s in p.read_text().splitlines()[1:] if s.strip()]
            cs,us=[[(int(a),int(b)) for z,a,b in raw if z==kind] for kind in ['Cycle','Reinforcer']]
            review=screen(cs,us,g,arm,k)
            blocks[str(k)]=dict(paths=paths,name=name,condition=cond,protocol_sha=sha(p),review=review)
        gap=blocks['2']['review']['first_cs']-blocks['1']['review']['last_end']
        need(gap>=10800000,rid)
        out[rid]=dict(group=g,arm=arm,key=r['Fish key'],sheet=row,age=r['Age (dpf)'],
                      strain=r['Genotype / strain'],gap_ms=gap,blocks=blocks)
    need(Counter((r['group'],r['arm']) for r in out.values())==
         {('D','delay'):14,('G','delay'):4,('G','control'):4},list(out))
    return out


def project(rid,k):
    return ROOT/'cases'/rid/f'block-{k}'


def setup():
    roster=select()
    print(len(roster),sorted(roster),flush=True)
    require_writable_storage(ROOT)
    need(ROOT.resolve()==ROOT and Path.cwd()==PROJECT,'location')
    pins=[Path(__file__),CAT/'fish-catalogue.tsv',CAT/'manifest.json',*BOOKS.values(),
          PROJECT/'uv.lock',*(PROJECT/'src/classical_conditioning').rglob('*.py')]
    manifest=dict(chat=CHAT,started=NOW(),roster=roster,inputs={str(p):sha(p) for p in pins},
        revision=subprocess.check_output(['git','-c','core.fsmonitor=false','rev-parse','HEAD'],text=True).strip(),
        command='python -B -m scripts.workflows.delay.untreated_intake init, then D and G separately',
        interpreter=sys.executable,versions={p:version(p) for p in ['pandas','numpy','pyarrow','scipy']},
        scope='D spaced labelled and logged, G July 8-9 only, two recordings, eligibility pending. D workbook Trace wording conflicts with logged Delay. No pooling.')
    ROOT.mkdir()
    write_json_atomic(ROOT/'manifest.json',manifest)


def verified():
    need(ROOT.resolve()==ROOT and Path.cwd()==PROJECT,'location')
    require_writable_storage(ROOT)
    manifest=READ(ROOT/'manifest.json')
    for p,h in manifest['inputs'].items():need(sha(Path(p))==h,p)
    return manifest['roster']


def convert(rid,k,b):
    dest=project(rid,k)
    need(dest.resolve()==dest,'location')
    src={n:Path(p) for n,p in b['paths'].items()}
    marker=dest/'Metadata'/f'{rid}_source_manifest.json'
    if not marker.exists():
        intake_recording(src['protocol'].parent,dest,recording_id=rid,
                         sources=RecordingSources(b['name'],rid,**src))
    doc=READ(marker)
    need(doc['recording_name']==b['name'] and doc['sources']['protocol']['sha256']==b['protocol_sha']
         and all(Path(doc['sources'][n]['path'])==p for n,p in src.items()),rid)
    return dict(receipt=sha(marker),raw={k:v['sha256'] for k,v in doc['sources'].items()},utc=NOW())


def intake(g):
    roster=verified()
    log=ROOT/f'intake-{g}.json'
    state=dict(pid=os.getpid(),start=NOW(),status='running',completed={},errors={},
               pin=sha(ROOT/'manifest.json'),group=g)
    for rid,row in sorted(roster.items()):
        if row['group']!=g:continue
        for k in (1,2):
            tag=f'{rid}/B{k}'
            state.update(active=tag,updated=NOW())
            write_json_atomic(log,state)
            print(NOW(),tag,flush=True)
            try: state['completed'][tag]=convert(rid,k,row['blocks'][str(k)])
            except Exception:
                state['errors'][tag]=traceback.format_exc()
                print(state['errors'][tag],flush=True)
            state.update(active=None,updated=NOW())
            write_json_atomic(log,state)
            if len(state['errors'])>=2:break
        if len(state['errors'])>=2:break
    state.update(status='review' if state['errors'] else 'complete',updated=NOW())
    write_json_atomic(log,state)


if __name__=='__main__':
    arg,=sys.argv[1:]
    if arg=='init':setup()
    elif arg in ('D','G'):intake(arg)
    else:raise ValueError(arg)
