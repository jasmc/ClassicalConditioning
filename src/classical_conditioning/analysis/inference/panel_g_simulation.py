"""Shared Panel G simulation scenarios and covariance draws for review and calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_g_review import prepare_input


def credible_envelope(mean,cov,rng,draws=2000):
    values,vectors=np.linalg.eigh((cov+cov.T)/2)
    if values.min() < -1e-7:raise ValueError("Invalid individual covariance")
    factor=vectors@np.diag(np.sqrt(np.maximum(values,0)))
    se=np.sqrt(np.maximum(np.diag(cov),1e-12))
    samples=rng.normal(size=(draws,len(mean)))@factor.T
    critical=np.quantile(np.max(abs(samples)/se,axis=1),.95)
    return mean-critical*se,mean+critical*se,float(critical)


SCENARIOS=("null","preexisting","abrupt","gradual","transient","unequal_coverage",
           "heavy_tail_serial","influential","informative_availability","tracking_gaps","singular_random_effect")


def simulate(seed,scenario,counts=(28,29)):
    rng=np.random.default_rng(seed);trials=np.arange(5,95);rows=[];individual_truth={}
    t=np.clip((trials-20)/25,0,1)
    effect=np.zeros(90)
    if scenario=="abrupt":effect=np.where((trials>=30)&(trials<65),.25,.20)
    elif scenario in {"gradual","unequal_coverage","heavy_tail_serial","influential",
                      "informative_availability","tracking_gaps"}:
        effect=.25*t;effect[trials>=65]=.25-.15*(trials[trials>=65]-65)/29
    elif scenario=="transient":effect=np.where(np.isin(trials,[30,31]),.25,0)
    effect[trials<15]=0
    if scenario=="abrupt":effect[trials<30]=0
    for c,n in zip(["control","delay"],counts):
        for i in range(n):
            intercept=rng.normal(0,.08);slope=rng.normal(0,.025)
            if scenario=="singular_random_effect":intercept=0.;slope=0.
            baseline=-5+rng.normal(0,.15)+.10*(trials-5)/89+rng.normal(0,.06,90)
            innovation=(rng.standard_t(5,90)/np.sqrt(5/3) if scenario=="heavy_tail_serial" else rng.normal(size=90))*.12
            residual=innovation.copy()
            for j in range(1,90):residual[j]+=.25*residual[j-1]
            z=intercept+slope*(trials-49.5)/26+residual
            if c=="delay":z-=effect
            if scenario=="preexisting" and c=="delay":z-=.25
            if scenario=="influential" and c=="delay" and i==0:z-=.4*np.maximum((trials-15)/49,0)
            individual_effect=(effect.copy() if c=="delay" else np.zeros(90))-slope*(trials-9.5)/26
            if scenario=="influential" and c=="delay" and i==0:
                individual_effect+=.4*np.maximum((trials-15)/49,0)
            individual_truth[f"{c}-{i:02d}"]=individual_effect[10:60].tolist()
            missing=rng.random(90)<(.25 if scenario=="unequal_coverage" and c=="control" else .06)
            if scenario=="informative_availability":
                from scipy.special import expit
                # Deliberate selection stress, not an imputation of undefined
                # bout vigor: availability depends on response and baseline.
                probability=expit(-2.4+5*(z-intercept)+2*(baseline+5)
                                  +(.8 if c=="control" else 0))
                missing=rng.random(90)<probability
            if scenario=="tracking_gaps" and i%4==0:
                start=int(rng.integers(15,55));missing[(trials>=start)&(trials<start+8)]=True
            for j,trial in enumerate(trials):
                rows.append({"fish_id":f"{c}-{i:02d}","condition_id":c,"trial_number":trial,
                    "baseline_logmedian":np.nan if missing[j] else baseline[j],
                    "response_logmedian":np.nan if missing[j] else baseline[j]+z[j]})
    if scenario=="influential":effect=effect+.4*np.maximum((trials-15)/49,0)/counts[1]
    result=prepare_input(pd.DataFrame(rows));result.attrs["individual_truth"]=individual_truth
    return result,effect
