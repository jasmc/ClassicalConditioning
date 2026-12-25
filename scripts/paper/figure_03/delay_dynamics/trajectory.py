"""Candidate estimates and blocked validation. Positive means stronger suppression."""
from .models import *
def reference(a,ro):
    # Hold the focal day out even when evaluating a control against its peers.
    avg=np.full_like(a,np.nan);n=np.zeros_like(a,dtype=int);nd=n.copy()
    for (group,day),ix in ro.groupby(['stratum','day']).indices.items():
        idx=(ro.stratum==group)&(ro.day!=day)&(ro.condition=='Control')
        if not idx.any():continue
        means=pd.DataFrame(a[idx]).groupby(ro.day[idx].to_numpy()).mean()
        avg[ix]=means.mean().to_numpy();nd[ix]=means.count().to_numpy()
        n[ix]=np.isfinite(a[idx]).sum(0)
    return avg,n,nd

def summaries(y,a,kind):
    post=a[:,TR];k=np.isfinite(post)
    f={'n_pre':np.isfinite(y[:,:10]).sum(1),'n_train':np.isfinite(y[:,TR]).sum(1),
       'n_test':np.isfinite(y[:,60:65]).sum(1)}
    # Feature support counts use measurements, including for smoothed methods.
    for name,i,j,m in [('early',11,21,3),('middle',30,40,3),('late',50,60,3),
                        ('test',60,65,3),('later',80,90,3),('train',11,60,10)]:
        f[name]=np.where(np.isfinite(y[:,i:j]).sum(1)>=m,med(a[:,i:j]),np.nan)
    f['attenuation']=f['test']-f['later']
    f['transfer']=f['test']-f['late']
    f['rate']=(f['late']-f['early'])/39
    f['peak']=np.where(f['n_train']>=10,np.where(k,post,-np.inf).max(1),np.nan)
    # No rectangular area credited to a missing trial.
    counts=np.isfinite(y[:,TR])&k
    f['mean_observed']=np.where(counts.sum(1)>=10,np.where(counts,post,0).sum(1)/counts.sum(1).clip(1),np.nan)
    f['positive_fraction']=np.where(counts.sum(1)>=10,((post>0)&counts).sum(1)/counts.sum(1).clip(1),np.nan)
    crossing=(post>SCALE[kind])&counts
    runs=np.logical_and.reduce([crossing[:,i:i+47] for i in range(3)])
    f['first_three_above_scale']=np.where(runs.any(1),runs.argmax(1)+16,np.nan)
    return pd.DataFrame(f)

def main():
    for path in [OBS,PREC,CAL]:verify(path)
    with stage('trajectories',['models','trajectory'],[p/'manifest.json' for p in (OBS,PREC,CAL)]+
            [STILL,ROOT/'scripts/paper/figure_03/delay_interpolated_vigor.py']) as out:
        checks=[];profiles=[];parts=[]
        for cohort in ['primary','broad']:
            ro,t,data=load_data(cohort)
            for kind in SCALE:
                print(cohort,kind,flush=True)
                checks.append(validate(data,ro,kind).assign(cohort=cohort))
                for name in ['raw']+BASIC+EXTRA[kind]:
                    y,a,b,base=curves(data,kind,name)
                    ref,n,nd=reference(a,ro)
                    d=t[['fish','trial','day','condition','series','segment']].copy()
                    d['pre']=base.repeat(90)
                    for key,v in dict(observed=y-base[:,None],source=y,estimate=a,std=b,reference=ref,
                             difference=a-ref,controls=n,days=nd,measured=np.isfinite(y)).items():
                        d[key]=v.ravel()
                    parts.append(d.assign(cohort=cohort,method=name,kind=kind))
                    profiles.append(summaries(y,a,kind).assign(fish=ro.index,kind=kind,method=name,cohort=cohort))
        cv=pd.concat(checks)
        cv.to_parquet(out/'held-out.parquet',index=False)
        score=scoreboard(cv)
        score.to_csv(out/'scores.csv',index=False)
        pd.concat(parts).to_parquet(out/'curves.parquet',index=False)
        pd.concat(profiles).to_csv(out/'profiles.csv',index=False)
        print(score.query("series.isna() & gap.isna() & subset=='common' & cohort=='primary'")[['kind','method','mae','day_se','cover90','fish']].to_string(index=False))
        dump(out/'methods.json',dict(scale=SCALE,ordered=BASIC,extra=EXTRA,heldout='For each width, centres CS24,34,45,55. Held measurement and its precision removed. Pre and constant model scales available. No Test information. Prediction bands use common working noise.',
            estimates='CS5-14 median subtracted, >=3 required. Positive toward suppression. Interpolate only inside measured span per segment. Model std includes approximate Pre uncertainty after Pre.'))
if __name__=='__main__':main()
