"""Verify retained inputs, project samples to trial windows and bins, preserve real bout identity."""
from .common import *
from scripts.paper.figure_03.delay_brief_bout_precision import load_fish
from scripts.paper.figure_03.delay_training_comparison import load_trials
from scripts.paper.figure_03.delay_interpolated_vigor import measurements
from classical_conditioning.analysis.cs_us_windows import grid_edges,event_windows
from classical_conditioning.pc_working_storage import canonical_pc_reference

def inputs():
    h={SHARD/'input-provenance.json':'5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767',
       F2/'manifest.json':'4018a087274275efb439445c23e0ebf0af788506cf064cb05f91a30b3c02adf4',
       F3/'preview.json':'ceb276c8a86e2aa8b407ac28f81294aeed9ad4768de9091beed3c7a4bbba72b8',
       LED/'manifest.json':'4ead9b0e8285ebe521c5ad9ed019e306fef18cf382f8d08accbfdbd257cd2c55',
       OLD/'precision-manifest.json':'2c576a26bcc0cee469d169104726b00c9c113c677ffdc6e9b64da0279cbd86a0',
       DB/(SHARD.name+'-replay.json'):'14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a'}
    for p,d in h.items(): check(p,d)
    prov=get(SHARD/'input-provenance.json')
    pool=DB/'delay-pooled-observations-20261205-v1/snapshots'/prov['snapshot']/'manifest.json'
    h[pool]=prov['manifest_sha256']
    for p,manifest,field in [(F2/'roster.csv','manifest.json','files'),(LED/'window-outcomes.parquet','manifest.json','files'),
                             (OLD/'precision-windows.csv','precision-manifest.json','files')]:
        h[p]=get(p.parent/manifest)[field][p.name]
    for k,d in prov['shard_sha256'].items(): h[SHARD/k]=d
    for a in get(F3/'preview.json')['artifacts']:
        if a['path'] in ('fish.csv','bins.parquet','trials.parquet'): h[F3/a['path']]=a['sha256']
    for p,d in h.items(): check(p,d)
    for k in ('delay_score_inputs','delay_brief_bout_precision','delay_training_comparison','delay_interpolated_vigor','delay_event_windows','classify_delay_vigor'):
        p=ROOT/f'scripts/paper/figure_03/{k}.py'
        h[p]=sha(p)
    p=ROOT/'src/classical_conditioning/analysis/cs_us_windows.py'
    h[p]=sha(p)
    return list(h),prov

def packet(rec,prov,rows,bins,dest):
    fish=rec['fish']
    for p,h in prov['trial_sources'][fish].items(): check(canonical_pc_reference(Path(p)),h)
    ids,logs,bout,epoch=load_fish(rec,prov)
    slices=[]; offsets=[]; lo=0
    for r in rows.itertuples():
        a,b=event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,100)
        t0=grid_edges(epoch,[r.cue_ms-20000])[0]
        cuts=np.searchsorted(ids,[t0,t0+28000,*grid_edges(epoch,a),*grid_edges(epoch,b)])
        i,j=cuts[:2]
        offsets.append([lo,lo+j-i,*list(cuts[2:]-i+lo)])
        slices.append((ids[i:j]-t0,logs[i:j],bout[i:j]))
        lo+=j-i
    pos,val,bi=[np.concatenate(v) for v in zip(*slices)]
    off=np.array(offsets)
    for k,col in enumerate(('baseline','response')):
        limits=off[:,2+2*k:4+2*k]
        np.testing.assert_array_equal(np.diff(limits).ravel(),rows[col+'_positive_vigor_nodes_100ms'])
        np.testing.assert_allclose([np.median(val[a:b]) if b>a else np.nan for a,b in limits],rows[col+'_vigor_log_median_100ms'],atol=1e-12,rtol=0,equal_nan=True)
    index=np.repeat(np.arange(90),off[:,1]-off[:,0])*40+pos//700
    N=np.bincount(index,minlength=3600)
    np.testing.assert_array_equal(N,bins.positive_vigor_nodes)
    # First and last frame contributions in each contiguous physical bout/bin group
    start=np.flatnonzero(np.r_[True,(np.diff(bi)!=0)|(np.diff(index)!=0)]) if len(bi) else np.array([],int)
    counts=np.diff(np.r_[start,len(bi)])
    nb=np.bincount(index[start],minlength=3600)
    dom=np.zeros(3600,int); np.maximum.at(dom,index[start],counts)
    sumsq=np.bincount(index[start],weights=counts**2,minlength=3600)
    boundaries=np.r_[0,N.cumsum()]
    med=np.array([np.median(val[i:j]) if i<j else np.nan for i,j in zip(boundaries,boundaries[1:])])
    np.testing.assert_allclose(med,bins.bin_log_vigor,atol=1e-11,rtol=0,equal_nan=True)
    bins=bins.copy()
    bins['bouts']=nb
    bins['dominance']=dom/np.where(N>0,N,np.nan)
    bins['duration_bouts']=N*N/np.where(sumsq>0,sumsq,np.nan)
    bins['swim_s']=bins.moving_nodes/700
    # Relative grid coordinates per scheduled trial plus stable within-recording IDs.
    np.savez(dest/(fish+'.npz'),pos=pos.astype('int16'),logs=val,bout=bi.astype('int32'),off=off)
    return bins

def main():
    bound,prov=inputs()
    roster,points,_=measurements(DB)
    trials=pd.read_parquet(SHARD/'trials.parquet').sort_values(['fish','trial'])
    bins=pd.read_parquet(F3/'bins.parquet').sort_values(['fish','trial','bin_start_s'])
    bench=pd.read_csv(F2/'roster.csv').query("assay=='Delay'").set_index('fish_id',verify_integrity=True)
    ledger=pd.read_parquet(LED/'window-outcomes.parquet').query("assay=='Delay' and margin_ms==100").sort_values(['fish_id','acquisition_cs'])
    assert set(ledger[ledger.figure2].fish_id)==set(bench.index)
    assert set(ledger[ledger.figure3].fish_id)==set(trials.fish)
    assert roster.loc[bench.index,'condition'].eq(bench.group).all()
    assert roster.loc[bench.index,'protocol_sha256'].eq(bench.protocol_sha256).all()
    keys=['fish','trial']
    led=ledger.loc[ledger.figure3].rename(columns={'fish_id':'fish','acquisition_cs':'trial'}).set_index(keys,verify_integrity=True)
    sr=trials.set_index(keys,verify_integrity=True)
    assert sr.index.equals(led.index)
    np.testing.assert_allclose(sr.log_difference_100ms,led.response_minus_baseline_log_median,equal_nan=True)
    for side in ['baseline','response']:
        for name in ['moving','valid']:
            k=side+('_detector_valid_samples' if name=='valid' else '_moving_samples')
            np.testing.assert_array_equal(sr[side+'_'+name+'_nodes_100ms'],led[k])
    roster['primary']=roster.index.isin(bench.index)
    roster['broad']=roster.index.isin(trials.fish)
    assert roster.primary.sum()==75 and roster.broad.sum()==81 and len(roster)==94
    assert len(bins)==291600 and not bins.duplicated(keys+['bin_start_s']).any()
    with stage('observations',['extract'],bound) as out:
        roster.reset_index().to_csv(out/'inventory.csv',index=False)
        merged=points.merge(trials.drop(columns='condition'),on=keys,how='left',validate='one_to_one')
        merged.to_parquet(out/'scheduled.parquet',index=False)
        parts=[]; sub=out/'samples'; sub.mkdir()
        for i,(fish,rows) in enumerate(trials.groupby('fish',observed=True)):
            print('Reading',i+1,fish,flush=True)
            parts.append(packet(dict(roster.loc[fish],fish=fish),prov,rows,bins.loc[bins.fish==fish],sub))
        pd.concat(parts).to_parquet(out/'bins.parquet',index=False)
        dump(out/'check.json',dict(primary=bench.group.value_counts().to_dict(),broad=trials.groupby('condition',observed=True).fish.nunique().to_dict(),verified_trials=len(trials),verified_bins=len(bins),snapshot=prov['snapshot']))
if __name__=='__main__': main()
