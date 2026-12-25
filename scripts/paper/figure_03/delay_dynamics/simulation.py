"""Falsification on known trajectories with the observed schedule and availability patterns."""
from .models import *
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import lfilter
CASES=['null','small','gradual','abrupt','early','late','interrupted','hidden','test_only',
       'training_only','decay','opportunity','stops','inactive','vigor_only','both','informative','transferred']
def template(case,kind):
    t=np.arange(49)
    ramp=np.minimum(t/35,1.)
    train=ramp.copy();test=np.ones(5)
    if case=='abrupt' or case=='hidden':train=(t>=23)*1.
    if case=='early':train=np.minimum(t/6,1.)
    if case=='late':train=(t>=39)*1.
    if case=='interrupted':train[18:31]=0
    if case=='test_only':train*=0
    if case=='training_only':test*=0
    if case=='decay':test=np.exp(-np.arange(5))
    if case in ['null','inactive'] or (case in ['opportunity','stops'] and kind=='vigor') or (case=='vigor_only' and kind=='still'):
        train*=0;test*=0
    return np.r_[np.zeros(10),train,test]

def simulate(args):
    case,kind,arm,available,boot,overlap,days=args
    rng=np.random.default_rng([SEED,CASES.index(case),int(kind=='still')])
    N=len(arm);s=SCALE[kind]
    amp=(.07 if case=='small' else .25)*s/.17
    mu=template(case,kind); rows=[]
    nc=np.where(~arm)[0]
    batch=40
    for start in range(0,1000,batch):
        idx=np.tile(np.arange(N),batch);delay=arm[idx]
        shape=(len(idx),len(mu))
        ok=available[idx].copy();se=boot[idx]
        if case=='transferred':ok[delay]&=~overlap[rng.choice(nc,delay.sum())]
        if case=='hidden':ok[delay,26:42]=False
        if case=='inactive' and kind=='vigor':ok[delay,10:]=False
        if case=='stops' and kind=='vigor':ok[delay,30:]=False
        effect=delay[:,None]*amp*mu
        if case=='informative' and kind=='vigor':ok&=rng.random(shape)>effect/amp*.65
        # t5 innovations, stationary-scale AR(1) noise, common day drift.
        err=lfilter([np.sqrt(.6*(1-.35**2))],[1,-.35],rng.standard_t(5,shape),axis=1)
        drift=rng.normal(0,.15,(batch,max(days)+1))[np.arange(batch).repeat(N),days[idx]]
        noise=np.hypot(.78*s,np.where(np.isfinite(se),se,.6*s)) if kind=='vigor' else s
        y=effect+err*noise+s*drift[:,None]*np.linspace(0,1,len(mu))
        if case=='inactive' and kind=='still':y[delay,10:]=0
        y=np.where(ok,y,np.nan)
        base=med(y[:,:10],3)
        eps=s*1.253/np.sqrt(np.isfinite(y[:,:10]).sum(1).clip(1))
        obs=y[:,10:59]
        test=med(y[:,59:],3)-base
        for method in (['linear','robust','jumps','bout'] if kind=='vigor' else ['linear','robust','jumps']):
            a,b=fit(obs,method,s,se[:,10:59])
            a-=base[:,None];b=np.hypot(b,eps[:,None])
            latent=effect[:,10:59]
            valid=np.isfinite(a);diff=a-latent
            supported=valid&np.isfinite(obs)
            late=np.where(supported[:,-10:].sum(1)>=3,med(a[:,-10:]),np.nan)
            target=delay*amp*np.median(mu[49:59])
            hit=supported&(a>s)
            triple=np.logical_and.reduce([hit[:,i:i+47] for i in range(3)])
            onset=np.where(triple.any(1),triple.argmax(1),np.nan)
            above=np.flatnonzero(mu[10:59]*amp>s)
            true=np.where(delay,above[0] if len(above) else np.nan,np.nan)
            for cond,idx2 in [('Delay',delay),('Control',~delay)]:
                def total(x):return np.nansum(x[idx2])
                rows.append(dict(start=start,case=case,kind=kind,method=method,condition=cond,
                    fish=idx2.sum(),available=total(valid),scheduled=idx2.sum()*49,
                    sse=total(diff**2),inside=total(abs(diff)<=1.645*b),
                    late_n=total(np.isfinite(late)),late_sum=total(late-target),late_abs=total(abs(late-target)),
                    late_positive=total(late>s),test_n=total(np.isfinite(test)),test_positive=total(test>s),
                    onset_n=total(np.isfinite(onset)),timed=total(np.isfinite(onset+true)),
                    onset_abs=total(abs(onset-true)),within3=total(abs(onset-true)<=3)))
    return rows

def main():
    for path in [OBS,PREC,CAL]:verify(path)
    with stage('simulation',['models','simulation'],[p/'manifest.json' for p in (OBS,PREC,CAL)]+[STILL]) as out:
        ro,_,data=load_data('primary')
        def keep(x):return np.column_stack([x[:,:10],x[:,11:65]])
        tasks=[(c,k,ro.condition.eq('Delay').to_numpy(),keep(np.isfinite(data[k])),
               keep(data['bout']),keep(data['overlap'].astype(bool)),pd.factorize(ro.day)[0]) for c in CASES for k in SCALE]
        records=[]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for task,result in zip(tasks,pool.map(simulate,tasks)):
                records.extend(result);print(*task[:2],flush=True)
        a=pd.DataFrame(records)
        a.to_csv(out/'replicates.csv',index=False)
        b=a.groupby(['case','kind','method','condition']).sum().drop(columns='start')
        assert set(b.fish)=={40000,35000}
        b['coverage90']=b.inside/b.available
        b['estimated']=b.available/b.scheduled
        b['rmse']=np.sqrt(b.sse/b.available)
        b['onset_mae']=b.onset_abs/b.timed
        b['within3_per_fish']=b.within3/b.fish
        b['late_bias']=b.late_sum/b.late_n
        b['late_mae']=b.late_abs/b.late_n
        b['late_rate']=b.late_positive/b.late_n
        b['test_rate']=b.test_positive/b.test_n
        b.to_csv(out/'recovery.csv')
        dump(out/'design.json',dict(cohorts=1000,roster='primary fixed',cases=CASES,
             amplitude='0.25 ln, small 0.07 ln. Stillness scaled by 10/0.17 pp. Null Control. Truth applies to all simulated Delay unless null or channel off.',
             limitations='Simulation of contrasts. Does not recreate frame or bout generation. Marginals simulated separately. No estimates past measured span. Stops remove vigor after 20 Train opportunities. Inactive imposes zero movement contrast. Test median requires three. Onset is a stress probe, first three consecutive measured estimates above a working scale, never a learner definition.'))
if __name__=='__main__':main()
