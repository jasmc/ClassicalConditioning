"""Reproduce the December Delay GAMM and add a separate whole-fish simultaneous band.

Run from Analysis using the project interpreter and -m scripts.paper.figure_02.panel_g.run_delay_gamm_band.
No frozen files or selection pointers are changed.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from argparse import ArgumentParser
from pathlib import Path
import hashlib, json, os, sys, time, subprocess
import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import BSpline
from scipy.linalg import eigh, cho_factor, cho_solve, block_diag
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from classical_conditioning.analysis.inference import panel_g_review as review
from classical_conditioning.protected_storage import require_writable_storage
repo=Path.cwd()
home=repo.parent
base=home/'Processed Data/paper-behavioral-reanalysis'
v=home/'Paper Figures/Workspace/Figures/figure-02/assembly/versions/figure-02-event-windows-20261207-v1'
ledger=base/'cs-us-event-windows-20261207-v1'
source_file=ledger/'window-outcomes.parquet'
dest=base/'figure-02g-gamm-band-20261225-v1'
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    source=pd.read_parquet(source_file,filters=[('assay','==','Delay'),('figure2','==',True),('margin_ms','==',100)])
    source=source.rename(columns={'acquisition_cs':'trial_number','baseline_log_median':'baseline_logmedian',
                                  'response_log_median':'response_logmedian'})
    source['condition_id']=np.where(source.group.eq('Control'),'control','delay')
    return source,review.prepare_input(source)

from classical_conditioning.figure_workspace import Snapshot

SEED = 20261205
DRAWS = 999
LOCK = '50d0d68948bad5bc689a6b7fa04b1d5b421d1ae86ce153652b77c840e3e2f7fc'

def require(ok, message):
    if not ok:
        raise ValueError(message)


def authenticate():
    require(repo == Path(__file__).resolve().parents[4], 'Run from Analysis')
    lock = v/'version-lock.json'
    require(sha(lock) == LOCK, 'Wrong December package')
    bindings = read(lock)['files_relative_to_package']
    paths = [lock, Path(__file__).resolve(), repo/'uv.lock', Path(review.__file__).resolve()]
    for name in ('manifest.json','statistics_engine.py','fit_delay_gamm.py','build_event_window_candidate.py',
                 'roster.csv','delay/observed-trajectory.csv','delay/trial-contrasts.csv',
                 'delay/contrast-bootstrap-draws.npz','delay/GAMM-fit.json','delay/GAMM.csv'):
        require(sha(v/name) == bindings[name]['sha256'], name)
        paths.append(v/name)
    inputs = {Path(p).name:h for p,h in read(v/'manifest.json')['inputs_and_sources'].items()}
    for p in (ledger/'manifest.json',source_file):
        require(sha(p)==inputs[p.name],str(p))
        paths.append(p)
    for p in (Path(review.__file__), repo/'uv.lock'):
        hashes = [hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest(), sha(p)]
        require(inputs[p.name] in hashes,p.name)
    cm = read(ledger/'manifest.json')
    provenance = base/'delay-cs-us-event-window-shard-20261207-v1/input-provenance.json'
    require(sha(provenance) in cm['inputs'].values(),'Wrong Delay shard')
    paths.append(provenance)
    for name in ('window-summary.csv','window-inputs.json','replay-comparison.json'):
        require(sha(ledger/name)==cm['files'][name],name)
        paths.append(ledger/name)
    return Snapshot(paths)


# The original G17 model and both optimizer starts from the locked fit_delay_gamm.py.
def fit(df):
    t=np.arange(5,95);rows=[];pen=[];cell=[]
    for group in ['control','delay']:
     for a,b in [(5,14),(15,64),(65,94)]:
        sel=(t>=a)&(t<=b);u=(t[sel]-a)/(b-a)
        mask=np.zeros((180,));ii=np.flatnonzero(sel)+(90 if group=='delay' else 0);mask[ii]=1
        if a==5:
            line=mask.copy();line[ii]=u;rows.extend([mask,line]);continue
        k=8;knots=np.r_[[0]*4,np.linspace(0,1,k-2)[1:-1],[1]*4]
        basis=BSpline.design_matrix(u,knots,3).toarray()
        diff=np.diff(np.eye(k),n=2,axis=0);w,v=eigh(diff.T@diff)
        grid=np.zeros((180,k));grid[ii]=basis
        rows.extend((grid@v[:,:2]).T)
        pen.append(grid@v[:,2:]/np.sqrt(w[2:]))
    X=np.column_stack(rows);Z=np.column_stack(pen)
    idx=df.trial_number.to_numpy()-5+90*(df.condition_id.astype(str).to_numpy()=='delay')
    baseline=df.baseline_logmedian.to_numpy();xx=np.c_[X[idx],baseline-baseline.mean()]
    fish=pd.get_dummies(df.fish_key).to_numpy(float);nf=fish.shape[1];s=df.trial_scaled.to_numpy()
    zz=np.c_[fish,fish*s[:,None],Z[idx]]
    y=df.response_logmedian.to_numpy();A=np.c_[xx,y];ztz=zz.T@zz;zta=zz.T@A;ata=A.T@A;n=len(y);k=xx.shape[1]
    def calc(theta,full=False):
        a,b=np.exp(theta[:2]);r=np.tanh(theta[2]);mat=np.array([[a*a,r*a*b],[r*a*b,b*b]])
        vs=np.repeat(np.exp(theta[3:]),6)
        prec=block_diag(np.kron(np.linalg.inv(mat),np.eye(nf)),np.diag(1/vs))
        ch=cho_factor(ztz+prec);reduced=ata-zta.T@cho_solve(ch,zta)
        fx=cho_factor(reduced[:-1,:-1]);beta=cho_solve(fx,reduced[:-1,-1]);sigma=(reduced[-1,-1]-beta@reduced[:-1,-1])/(n-k)
        val=(n-k)*np.log(sigma)+nf*np.linalg.slogdet(mat)[1]+np.log(vs).sum()+2*(np.log(ch[0].diagonal()).sum()+np.log(fx[0].diagonal()).sum())
        if not full:return val
        ran=cho_solve(ch,zta[:,-1]-zta[:,:-1]@beta)
        return beta,ran,val,sigma
    with threadpool_limits(limits=1):
        sols=[minimize(calc,np.r_[[-1,-2,0],np.full(4,start)],method='L-BFGS-B',bounds=[(-7,4),(-7,4),(-4,4)]+[(-14,8)]*4,options={'ftol':1e-12,'maxiter':350}) for start in [-2.,0.]]
        if not all(v.success for v in sols):
            return None,dict(ok=False,reason=[str(s.message) for s in sols])
        sol=min(sols,key=lambda v:v.fun);beta,ran,val,sigma=calc(sol.x,True)
        estimates=X@beta[:-1]+Z@ran[2*nf:]
    gap=estimates[:90]-estimates[90:];chg=gap-gap[:10].mean()
    return np.r_[gap,chg],dict(ok=True,rows=n,fish=nf,objectives=[float(s.fun) for s in sols],
                              parameters=sol.x.tolist(),variance=float(sigma),iterations=[int(s.nit) for s in sols],
                              gradient=float(np.max(abs(sol.jac))))


def choices_and_check(source, df):
    roster=pd.read_csv(v/'roster.csv').query("assay=='Delay'")
    require(len(roster)==75 and roster.fish_id.is_unique, 'Delay roster')
    require(set(zip(roster.group,roster.fish_id))==set(zip(source.group,source.fish_id)), 'Membership mismatch')
    require(len(source)==6750 and set(source.trial_number)==set(range(5,95)), 'Unexpected schedule')
    require(len(df)==5080 and df.fish_key.nunique()==75, 'Analytic population')
    require(df.groupby('condition_id',observed=True).size().tolist()==[2342,2738], 'Defined counts')
    obs=pd.read_csv(v/'delay/observed-trajectory.csv')
    matrices=[]
    for group in ('control','delay'):
        table=df[df.condition_id==group].pivot(index='fish_id',columns='trial_number',values='z').sort_index()
        recorded=obs[obs.group==group].sort_values('acquisition_cs')
        np.testing.assert_array_equal(table.count(),recorded.contributing_fish)
        np.testing.assert_allclose(table.median(),recorded['median'],atol=1e-12)
        matrices.append(table.to_numpy())
    require([len(a) for a in matrices]==[35,40], 'Group sizes')
    rng=np.random.default_rng(SEED)
    samples=np.array([np.r_[rng.integers(35,size=35),35+rng.integers(40,size=40)] for _ in range(DRAWS)])
    # Verify the exact paired sampling order by reconstructing all unsmoothed draws.
    raw=np.array([np.nanmean(matrices[0][ix[:35]],axis=0)-np.nanmean(matrices[1][ix[35:]-35],axis=0)
                  for ix in samples])
    with np.load(v/'delay/contrast-bootstrap-draws.npz') as data:
        np.testing.assert_allclose(raw,data['unsmoothed'][:,:90],atol=1e-12,equal_nan=True)
    return samples


def setup(df):
    global records,fish_rows
    records=df.reset_index(drop=True)
    fish_rows=list(records.groupby(['condition_id','fish_id'],observed=True,sort=True).indices.values())


def resample(ix):
    # Duplicate fish are separate clusters, with a unique random-effect pair for each copy.
    rows=[fish_rows[j] for j in ix]
    sample=records.iloc[np.concatenate(rows)].copy()
    sample['fish_key']=np.repeat(np.arange(len(ix)),[len(r) for r in rows])
    return sample


def run_draw(ix):
    try:
        values,diag=fit(resample(ix))
        if values is not None and not np.isfinite(values).all():
            return None,dict(ok=False,reason='nonfinite predictions')
        return values,diag
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
        return None,dict(ok=False,reason=str(error))


def simultaneous(values, simulations):
    complete=simulations[np.isfinite(simulations).all(axis=1)]
    require(len(complete)>=950, 'Fewer than 950 complete refits')
    scale=complete.std(axis=0,ddof=1)
    require((scale>0).all(), 'Degenerate bootstrap scale')
    critical=float(np.quantile(np.max(np.abs((complete-values)/scale),axis=1),0.95))
    return values-critical*scale,values+critical*scale,critical


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output',type=Path,default=dest)
    args=parser.parse_args()
    require(1<=args.workers<=12, 'Invalid worker count')
    out=args.output.resolve()
    require(out.parent==base and out.name.startswith('figure-02g-gamm-band-'), 'Unexpected run location')
    require_writable_storage(out)
    require(not out.exists(), 'Choose a fresh run directory')
    snapshot=authenticate()
    source,df=load()
    samples=choices_and_check(source,df)
    with threadpool_limits(1):
        estimate,diagnostics=fit(df)
    frozen=pd.read_csv(v/'delay/GAMM.csv')
    original=np.r_[frozen.gamm_gap,frozen.gamm_change]
    np.testing.assert_allclose(estimate,original,atol=1e-8,rtol=0)
    np.testing.assert_allclose(diagnostics['objectives'],read(v/'delay/GAMM-fit.json')['REML_objectives'],atol=1e-6,rtol=0)
    snapshot.check()
    out.mkdir()
    def write(name,obj):
        with (out/name).open('x',encoding='utf-8') as stream:
            json.dump(obj,stream,indent=2,allow_nan=False)
    start=datetime.now(timezone.utc)
    write('run.json',dict(started=start.isoformat(),command=sys.orig_argv,head=subprocess.check_output(
        ['git','-c','core.fsmonitor=false','rev-parse','HEAD'],text=True).strip(),inputs=snapshot.hashes,
        environment=[sys.version,np.__version__,pd.__version__,scipy.__version__],original_fit=diagnostics,
        largest_absolute_replay_error=float(np.max(abs(estimate-original))),seed=SEED,draws=DRAWS,
        schedule='Delay CS 5-94, 100 ms margins, 35 control and 40 Delay, 5080 defined of 6750',
        method='Resample whole fish within condition, new key per copy, refit both REML starts per draw. Joint maximum over 90 Control minus Delay gaps and 90 changes from the first ten gaps. Exploratory, coverage not established.'))
    print('Authenticated inputs, reproduced G17 and all paired unsmoothed resamples.',flush=True)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    simulations=np.full((DRAWS,180),np.nan)
    with (out/'refits.jsonl').open('x',encoding='utf-8') as log:
        with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(df,)) as pool:
            for i,(pred,diag) in enumerate(pool.map(run_draw,samples,chunksize=2)):
                if pred is not None:
                    simulations[i]=pred
                log.write(json.dumps(dict(draw=i,**diag),allow_nan=False)+'\n')
                if (i+1)%50==0 or i+1==DRAWS:
                    log.flush()
                    print(i+1,'refits attempted,',np.isfinite(simulations[:,0]).sum(),'accepted',flush=True)
    snapshot.check()
    np.savez_compressed(out/'draws.npz',samples=samples,contrasts=simulations,fish=df.fish_key.unique().astype(str))
    lo,hi,critical=simultaneous(original,simulations)
    table=pd.DataFrame({'acquisition_cs':np.arange(5,95)})
    for name,part in [('gap',slice(90)),('change',slice(90,180))]:
        for key,vector in [('estimate',original),('lower',lo),('upper',hi),('marked',(lo>0)|(hi<0))]:
            table['gamm_'+name+'_'+key]=vector[part]
    table.to_csv(out/'band.csv',index=False,mode='x')
    complete=int(np.isfinite(simulations).all(axis=1).sum())
    snapshot.check()
    write('manifest.json',dict(finished=datetime.now(timezone.utc).isoformat(),complete=complete,
        critical=critical,nominal_level=.95,components=180,outputs={p.name:sha(p) for p in out.iterdir()}))
    print(read(out/'manifest.json'),flush=True)


if __name__=='__main__':
    main()
