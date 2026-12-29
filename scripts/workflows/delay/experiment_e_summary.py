"""Descriptive Figure 2-style input tables for the provisional experiment E study."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scripts.workflows.delay import experiment_e_bins as source
from scripts.workflows.delay.experiment_e_bins import (
    inputs, trial_table, check, sha, read, write_json_atomic, CHAT, LEDGER, OUT, PROJECT)

TABLES = OUT/'display'
PHASES = {'baseline':(1,10),'retention_early':(2,1),'retention_late':(2,26)}
ARMS = ['control','delay']


def median(x,axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered')
        return np.nanmedian(x,axis=axis)


def summarize(ledger,roster):
    columns = ['recording_id','mg_l','arm','sheet','block','cs','display','phase',
               'log_median_difference','log_median_difference_zero_margin',
               'baseline_other_us','response_other_us','baseline_other_us_zero_margin',
               'response_other_us_zero_margin']
    trials = pd.concat([trial_table(tag,ledger,roster)[columns] for tag in sorted(ledger['blocks'])],
                       ignore_index=True)
    check(len(trials)==48*120 and not trials.duplicated(['recording_id','display']).any(), 'trials')
    rng = np.random.default_rng(10)
    summaries,curves = [],[]
    for (dose,arm),g in trials.groupby(['mg_l','arm'],sort=True):
        ids = sorted(g.recording_id.unique())
        draws = rng.integers(len(ids),size=(5000,len(ids)))
        for margin,suffix in [(100,''),(0,'_zero_margin')]:
            values = g.pivot(index='recording_id',columns='display',values='log_median_difference'+suffix)
            y = values.loc[ids,range(120)].to_numpy()
            for row,rid in zip(y,ids):
                for phase,(k,first) in PHASES.items():
                    j = first-5 if k==1 else 60+first-1
                    window = row[j:j+5]
                    n = int(np.isfinite(window).sum())
                    val = median(window) if n>=3 else np.nan
                    if margin==100:
                        saved = ledger['fish'][rid]['phase_summary'][phase]
                        check(n==saved['defined'] and (saved['median']==val if n>=3
                              else saved['median'] is None),rid)
                    summaries.append(dict(fish=rid,mg_l=dose,arm=arm,margin=margin,phase=phase,
                                          block=k,first_cs=first,defined=n,value=val))
            observed = median(y)
            overlap = (g['baseline_other_us'+suffix].gt(0)|g['response_other_us'+suffix].gt(0))
            defined = g['log_median_difference'+suffix].notna()
            counts = (overlap & defined).groupby(g.display).sum()
            for j in range(120):
                sample = median(y[:,j][draws],axis=1)
                finite = sample[np.isfinite(sample)]
                lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                curves.append(dict(mg_l=dose,arm=arm,margin=margin,display=j,block=1+j//60,
                                   cs=j+5 if j<60 else j-59,n=int(np.isfinite(y[:,j]).sum()),
                                   unrelated_us=int(counts.loc[j]),defined_draws=len(finite),
                                   median=observed[j],low=lo,high=hi))
    return trials,pd.DataFrame(summaries),pd.DataFrame(curves)


def heatmaps(roster,manifest):
    cells = []
    for dose in [0,5]:
        for arm in ARMS:
            ids = sorted(i for i,r in roster.items() if (r['dose_mg_l'],r['arm'])==(dose,arm))
            cube = []
            for rid in ids:
                pair = []
                for block in (1,2):
                    p = OUT/f'{rid}-B{block}.npz'
                    check(sha(p)==manifest['files'][p.name],str(p))
                    with np.load(p) as data:
                        v = data['logs']
                        check(np.array_equal(np.isfinite(v),data['counts']>0),p.name)
                        pair.append(v)
                cube.append(np.vstack(pair))
            x = np.stack(cube)
            # Seconds -15 through -1 are the 15 pre-onset bins.
            centered = x-median(x[:,:,5:20],axis=2)[:,:,None]
            n = np.isfinite(centered).sum(axis=0)
            mean = np.divide(np.nansum(centered,axis=0),n,out=np.full((120,40),np.nan),where=n>0)
            base = mean[:,5:20]
            loc = median(base,axis=1)[:,None]
            scale = median(np.abs(base-loc),axis=1)[:,None]/0.6744897501960817
            z = np.divide(mean-loc,scale,out=np.full_like(mean,np.nan),where=scale>0)
            cells.append(pd.DataFrame(dict(mg_l=dose,arm=arm,display=np.repeat(np.arange(120),40),
                         second=np.tile(np.arange(-20,20),120),n=n.ravel(),mean=mean.ravel(),
                         center=np.repeat(loc,40),scale=np.repeat(scale,40),z=z.ravel())))
    return pd.concat(cells,ignore_index=True)


def main():
    check(Path.cwd()==PROJECT and TABLES.resolve()==TABLES, 'location')
    ledger,roster = inputs()
    digest = sha(OUT/'manifest.json')
    bins = read(OUT/'manifest.json',digest)
    check(bins['source']==LEDGER and bins['producer']==sha(Path(source.__file__)), 'bin provenance')
    trials,fish,curves = summarize(ledger,roster)
    heat = heatmaps(roster,bins)
    TABLES.mkdir()
    manifest = dict(chat=CHAT,producer=sha(Path(__file__)),source=LEDGER,bin_manifest=digest,
                    method='Within-arm whole fish bootstrap, 5000 shared draws across all 120 cues and margins, seed 10',
                    status='descriptive, whole-fish eligibility pending',files={})
    for name,t in [('trials',trials),('fish',fish),('curves',curves),('heat',heat)]:
        path = TABLES/(name+'.csv')
        t.to_csv(path,index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path,float_precision='round_trip'),t,
                                      check_dtype=False,check_exact=True)
        manifest['files'][path.name] = sha(path)
    write_json_atomic(TABLES/'manifest.json',manifest)


if __name__=='__main__':
    main()
