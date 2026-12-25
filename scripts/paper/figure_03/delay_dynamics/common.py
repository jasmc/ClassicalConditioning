"""Immutable input identities and append-only stage receipts."""
import os, json, hashlib, sys, shutil, platform, subprocess, datetime, time
from pathlib import Path
from contextlib import contextmanager
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import pandas as pd
import numpy as np
import scipy

ROOT=Path.cwd()
assert (ROOT/'scripts/paper/figure_03/delay_score_inputs.py').exists()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
SRC=Path(__file__).resolve().parent
REV='delay-dynamics-20261224-v01'
DB=ROOT.parent/'Processed Data/paper-behavioral-reanalysis'
FIG=ROOT.parent/'Paper Figures/Workspace/Figures'
DEST=FIG/'figure-03/assembly/studies/learning-performance'/REV
OUT=DB/REV
SHARD=DB/'delay-cs-us-event-window-shard-20261207-v1'
F2=FIG/'figure-02/assembly/versions/figure-02-event-windows-20261207-v1'
F3=FIG/'figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1'
OLD=DB/'delay-expression-comparison-20261207-v1'
LED=DB/'cs-us-event-windows-20261207-v1'
SEED=241226
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def get(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
def check(p,h):
    if sha(p)!=h: raise ValueError(f'Binding mismatch {p}')
    return p
def git(*args):
    return subprocess.check_output(['git','-c','core.fsmonitor=false',*args],text=True).strip()
def verify(path):
    rec=get(path/'manifest.json')
    for n,h in rec['files'].items(): check(path/n,h)
    return rec
@contextmanager
def stage(name,sources,inputs):
    started=time.time()
    path=OUT/name if name!='atlas' else DEST
    if path.exists(): raise FileExistsError(path)
    if not OUT.exists(): OUT.mkdir()
    folder=path.with_name('.'+path.name+'-working')
    folder.mkdir()
    src=[SRC/(n+'.py') for n in ('__init__','common',*sources)]
    src+=[ROOT/'uv.lock']
    bindings={str(p):sha(p) for p in list(inputs)+src}
    meta=dict(stage=name,revision=REV,scientific_status='Exploratory. No selection, no learner labels.',
              started=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,executable=sys.executable,
              numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,platform=platform.platform(),
              command=sys.orig_argv,head=git('rev-parse','HEAD'),cwd=str(ROOT),bindings=bindings,seed=SEED)
    code=folder/'sources'
    code.mkdir()
    for p in src: shutil.copyfile(p,code/p.name)
    dump(folder/'start.json',meta)
    try:
        yield folder
        for p,h in bindings.items(): check(p,h)
        meta.update(elapsed_s=time.time()-started,files={p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file()})
        dump(folder/'manifest.json',meta)
        verify(folder)
        folder.rename(path)
        print(name,'published',path,sha(path/'manifest.json'),flush=True)
    except BaseException:
        import traceback
        (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        folder.rename(folder.with_name(folder.name+'-failed-'+str(time.time_ns())))
        raise
