"""Aggregate with fish equal within matching cells. Repeat the two legacy rule targets."""
from .models import *
from scripts.paper.figure_03 import delay_test_comparison as test_rule
from scripts.paper.figure_03 import delay_training_comparison as train_rule
from classical_conditioning.analysis.cs_us_windows import event_windows,grid_edges
CUR=OUT/'trajectories'
def legacy(ro,t,cohort):
    assert t.shock_overlap_100ms.notna().all()
    b=test_rule.trials_at_margin(t.assign(shock_overlap_100ms=t.shock_overlap_100ms.astype(bool)),100)
    scale=test_rule.blinded_pre(b).set_index('fish').pre_mad
    prof=test_rule.build_profiles(ro.reset_index(),b,10)
    r=test_rule.classify(prof,scale).set_index('fish')
    z=t[t.trial.between(10,64)].copy()
    z.loc[z.trial==15,'strict_raw']=np.nan
    fits=train_rule.TrainingFits({k:x.strict_raw.to_numpy()[:,None] for k,x in z.groupby('fish')},['block'])
    fields=['training_assessable','training_flag','tail','reference_n','reference_ids']
    a=pd.DataFrame([dict(fish=d['fish'],**{k:d[k] if k=='reference_ids' else d[k][0] for k in fields})
        for d in train_rule.evaluate(ro,fits,['block'],['day'])]).set_index('fish')
    r=r.join(a,rsuffix='_train')
    r['joint_flag']=r.repeat_flag&r.training_flag
    r['joint_assessable']=r.repeat_assessable&r.training_assessable
    if cohort=='broad':
        old=pd.read_csv(OLD/'fish.csv').set_index('fish').loc[r.index]
        for k in ['repeat_assessable','repeat_flag','training_flag','training_assessable','joint_assessable','joint_flag']:
            np.testing.assert_array_equal(r[k],old[k])
    return r.reset_index().assign(cohort=cohort)
def matched(ro,x,rng):
    # Return equal-day difference, counts, bootstrap interval and deletion diagnostics.
    groups=[];days=[];n1=[];n0=[]
    for (stratum,day),ix in ro.groupby(['stratum','day']).indices.items():
        ind=ro.condition.iloc[ix].to_numpy()=='Delay'
        if not ind.any() or ind.all():continue
        one=x[ix[ind]];zero=x[ix[~ind]]
        n1.append(np.isfinite(one).sum(0));n0.append(np.isfinite(zero).sum(0))
        groups.append(np.nansum(one,0)/np.maximum(1,n1[-1])-np.nansum(zero,0)/np.maximum(1,n0[-1]))
        days.append(day)
    assert len(set(days))==len(days)
    ok=(np.array(n1)>0)&(np.array(n0)>0)
    d=np.where(ok,groups,0)
    n=ok.sum(0)
    draws=rng.multinomial(len(d),np.full(len(d),1/len(d)),3000)
    def ratio(a,b):return a/np.where(b>0,b,np.nan)
    loo=ratio(d.sum(0)-d,n-ok)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        lo,hi=np.nanpercentile(ratio(draws@d,draws@ok),[2.5,97.5],axis=0)
        res=pd.DataFrame(dict(days=n,delay=(ok*n1).sum(0),control=(ok*n0).sum(0),
            difference=ratio(d.sum(0),n),low=np.where(n>=3,lo,np.nan),high=np.where(n>=3,hi,np.nan),
            deletion_low=np.nanmin(loo,0),deletion_high=np.nanmax(loo,0)))
    return res,pd.DataFrame(loo,index=days)
def direct(x,pre):
    z=x-med(x[:,pre],3)[:,None]
    return np.column_stack([med(z[:,i:j],3) for i,j in [(11,21),(30,40),(50,60),(60,65),(80,90)]])
def period_table(z,blocks,fish,tags):
    # The analysis name and the numeric Test endpoint must never share a key.
    return pd.DataFrame(z,columns=blocks).assign(fish=fish,cohort=tags['cohort'],
                kind=tags['kind'],sensitivity=tags['test'])

def verify_replay(folder,roster):
    original=OUT/'comparison'
    for name in ['population','matched','contrasts','deletions','coverage','legacy','fractions']:
        check(folder/(name+'.csv'),sha(original/(name+'.csv')))
    cols=['cohort','kind','sensitivity','fish']
    new=pd.read_csv(folder/'direct.csv')
    old=pd.read_csv(original/'direct.csv')
    if 'sensitivity' not in old:old=old.rename(columns={'test':'sensitivity'})
    assert not new.duplicated(cols).any()
    pd.testing.assert_frame_equal(new[old.columns],old)
    c=pd.read_csv(original/'contrasts.csv')
    checked=0
    for (cohort,kind,variant),g in new.groupby(cols[:3]):
        tmp=g.join(roster[['condition','day','stratum']],on='fish')
        for period in ['early','middle','late','test','later']:
            a=tmp.groupby(['day','stratum','condition'])[period].agg(['mean','count']).unstack().dropna()
            d=a['mean'].Delay-a['mean'].Control
            row=c[(c.cohort==cohort)&(c.kind==kind)&(c.test==variant)&(c.period==period)].iloc[0]
            np.testing.assert_allclose([d.mean(),len(a),a['count'].Delay.sum(),a['count'].Control.sum()],
                                       [row.difference,row.days,row.delay,row.control],atol=1e-12)
            checked+=1
    assert checked==70
    dump(folder/'export-check.json',dict(corrected='Use this direct.csv for per-fish estimates. The earlier comparison/direct.csv analysis label occupied the Test column. Here sensitivity is the label and test is numeric CS65–69.',
         verified_periods=checked,rows=len(new),test_defined=int(new.test.count()),remaining_tables='Seven other CSVs byte-identical to comparison, including all group estimates.'))

def main(replay=False):
    for path in [OBS,PREC,CAL,CUR]:verify(path)
    scripts=ROOT/'scripts/paper/figure_03'
    extra=[]
    if replay:
        verify(OUT/'comparison')
        extra=[OUT/'comparison/manifest.json',ROOT/'tests/test_delay_dynamics.py']
    with stage('comparison-corrected' if replay else 'comparison',['comparison','models'],extra+[p/'manifest.json' for p in (OBS,PREC,CAL,CUR)]+
        [STILL,OLD/'fish.csv',scripts/'delay_test_comparison.py',scripts/'delay_training_comparison.py']) as out:
        rng=np.random.default_rng(SEED)
        cur=pd.read_parquet(CUR/'curves.parquet')
        records=[];rules=[];contrast=[];deletions=[];profiles=[];counts=[];details=[]
        for cohort in ['primary','broad']:
            ro,t,data=load_data(cohort)
            rules.append(legacy(ro,t,cohort))
            for (method,kind),g in cur[cur.cohort==cohort].groupby(['method','kind']):
                tags=dict(method=method,kind=kind,cohort=cohort)
                x=g.estimate.to_numpy().reshape(len(ro),90)
                assert np.array_equal(ro.index,g.fish.unique())
                a,_=matched(ro,x,rng)
                records.append(a.assign(**tags,trial=np.arange(5,95)))
                for cond in ['Control','Delay']:
                    y=pd.DataFrame(x[ro.condition.eq(cond)])
                    profiles.append(pd.DataFrame(dict(mean=y.mean(),fish=y.count(),trial=np.arange(5,95))).assign(condition=cond,**tags))
            # Rebuild no-trim opportunities with exactly the same valid-coverage and positive-speed checks.
            win=[event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,0) for r in t.itertuples()]
            keep=~t.shock_overlap_0ms.astype(bool)
            for i,side in enumerate(['baseline','response']):
                expect=np.array([np.diff(grid_edges(a,w[i]))[0] if pd.notna(a) else np.ceil((w[i][1]-w[i][0])*.7)
                                 for a,w in zip(t.capture_epoch_ms,win)])
                keep=keep&(t[side+'_valid_nodes_0ms']>=.9*expect)&(t[side+'_moving_nodes_0ms']>0)
            data['untrimmed']=-t.log_difference_0ms.where(keep).to_numpy().reshape(len(ro),90)
            blocks=['early','middle','late','test','later']
            cases=[('vigor','primary'),('vigor','latePre'),('strict','floor'),('untrimmed','untrimmed'),
                ('still','primary'),('still','latePre'),('still','both_observed')]
            # Apply complete observed overlap sequences from same-series controls to paired fish.
            for k,name in cases:
                x=data[k].copy()
                if name=='both_observed':x[~np.isfinite(data['vigor'])]=np.nan
                z=direct(x,slice(5,10) if name=='latePre' else slice(0,10))
                tags=dict(cohort=cohort,kind='still' if k=='still' else 'vigor',test=name)
                details.append(period_table(z,blocks,ro.index,tags))
                a,b=matched(ro,z,rng)
                contrast.append(a.assign(**tags,period=blocks))
                b.columns=blocks;deletions.append(b.rename_axis('removed_day').reset_index().assign(**tags))
            for k in ['vigor','still']:
                z=[]
                for i,row in enumerate(ro.itertuples()):
                    if row.condition!='Delay':
                        z.append(direct(data[k][i:i+1],slice(0,10))[0]);continue
                    refs=(ro.condition=='Control')&(ro.stratum==row.stratum)&(ro.day!=row.day)
                    if not refs.any():z.append(np.full(5,np.nan));continue
                    mask=data['overlap'][refs].astype(bool)
                    values=direct(np.where(mask,np.nan,data[k][i]),slice(0,10))
                    z.append(pd.DataFrame(values).mean().to_numpy())
                a,_=matched(ro,np.stack(z),rng)
                contrast.append(a.assign(cohort=cohort,kind=k,test='transfer_overlap',period=blocks))
            t=t.copy()
            t['overlap']=data['overlap'].ravel().astype(bool)
            t['still_both']=t.movement.notna()&(t.response_moving_nodes_100ms==0)&(t.baseline_moving_nodes_100ms==0)
            t['stop']=t.movement.notna()&(t.response_moving_nodes_100ms==0)&(t.baseline_moving_nodes_100ms>0)
            t['start']=t.movement.notna()&(t.response_moving_nodes_100ms>0)&(t.baseline_moving_nodes_100ms==0)
            counts.append(t.groupby(['condition','segment']).agg(scheduled=('trial','size'),overlaps=('overlap','sum'),
                moving_observable=('movement','count'),vigor=('raw','count'),floor=('strict_raw','count'),
                stopped=('stop','sum'),silent=('still_both','sum'),started=('start','sum')).reset_index().assign(cohort=cohort))
        legacy_all=pd.concat(rules)
        f=[]
        for rule in ['repeat','joint']:
            for (arm,k),g in legacy_all.groupby(['condition','cohort']):
                ok=g[rule+'_assessable'];pos=g[rule+'_flag']
                assert not (pos&~ok).any()
                m=g.assign(yes=pos,ok=ok).groupby('day')[['yes','ok']].sum()
                b=rng.multinomial(len(m),np.full(len(m),1/len(m)),5000)@m.to_numpy()
                lo,hi=np.percentile(b[b[:,1]>0,0]/b[b[:,1]>0,1],[2.5,97.5]) if ok.any() else (np.nan,np.nan)
                f.append(dict(condition=arm,cohort=k,rule=rule,n=len(g),assessed=ok.sum(),open=(~ok).sum(),
                    flagged=pos.sum(),per_arm=pos.mean(),per_assessed=pos.sum()/ok.sum() if ok.any() else np.nan,low=lo,high=hi))
        for name,df in dict(population=profiles,matched=records,contrasts=contrast,deletions=deletions,
                           coverage=counts,direct=details,legacy=rules,fractions=[pd.DataFrame(f)]).items():
            pd.concat(df).to_csv(out/(name+'.csv'),index=False)
        dump(out/'scope.json',dict(legacy='Re-ranked within each roster. Six broad flags/availability fields checked against prior rule outputs for all 81. Rank requires >=9 controls outside day.',
             population='Equal fish within arm. Matched differences first by day and stratum, then equal days. 3000 day resamples. Legacy 5000 day resamples conditional on fitted rules.',
             epochs='Observed fish medians >=3 each in Pre and early CS16–25, middle CS35–44, late CS55–64, Test CS65–69 and later CS85–94.'))
        if replay:
            verify_replay(out,pd.read_csv(OBS/'inventory.csv').set_index('fish'))
            run=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_delay_dynamics.py','-v'],
                               text=True,capture_output=True)
            dump(out/'unittest.json',dict(command=run.args,code=run.returncode,output=run.stderr))
            run.check_returncode()

if __name__=='__main__':main('--replay-export' in sys.argv)
