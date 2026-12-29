"""Exploratory axial profile and prediction from surrounding tissue for one CA8 feature."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from scipy import ndimage as ndi, signal
import scipy

from scripts.reviews.imaging_visit_one import (
    ROOT, DATA, PILOT, PILOT_SHA, frames, inputs, peaks, read, rows, dump, write_csv,
    verify, ph, now, corr, H, W, OUT as PRIOR, DEPTH, REC,
)

OUT=DATA/"imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1"
PIN="628fa6500d3c912e45327a85f78c8ad8c8ade980cfe8c4d98e3e2a07436428a1"
CUES=(5,6,45,46)
STRIPS=((0,136),(208,345))
CENTER=np.array([180,169])  # zero-based raw row and column, selected at saved z60
MARGIN=40
WINDOW=range(44,69)


def strips(x, filtered=True, bounds=STRIPS):
    """Exclude the entire band containing A from both images before either is filtered."""
    parts=[]
    for lo,hi in bounds:
        p=np.array(x[lo:hi],dtype=float,copy=True)
        if filtered:
            p=ndi.gaussian_filter(p,2)-ndi.gaussian_filter(p,8)
        parts.append(p)
    return parts


def sums(x,h,w):
    p=np.pad(x.cumsum(0).cumsum(1),((1,0),(1,0)))
    return p[h:,w:]+p[:-h,:-w]-p[h:,:-w]-p[:-h,w:]


class Matcher:
    """Valid shifts for disjoint image strips. One correlation across strips."""
    def __init__(self, query, m=MARGIN):
        self.q,self.m=query,m
        shapes=[(x.shape[0]-2*m,x.shape[1]-2*m) for x in query]
        if not shapes or min(min(s) for s in shapes)<=0:
            raise ValueError("Insufficient support")
        self.n=sum(h*w for h,w in shapes)
        self.total=sum(sums(x,h,w) for x,(h,w) in zip(query,shapes))
        ss=sum(sums(x*x,h,w) for x,(h,w) in zip(query,shapes))
        self.variance=ss-self.total**2/self.n

    def fit(self,reference):
        m=self.m
        assert [x.shape for x in reference]==[x.shape for x in self.q]
        blocks=[x[m:-m,m:-m] for x in reference]
        y=np.concatenate([x.ravel() for x in blocks])
        v=np.sum((y-y.mean())**2)
        if v<=0 or np.min(self.variance)<=0:
            raise ValueError("Insufficient contrast")
        cross=sum(signal.fftconvolve(q,r[::-1,::-1],mode="valid") for r,q in zip(blocks,self.q))
        scores=(cross-self.total*y.mean())/np.sqrt(self.variance*v)
        i,j=np.unravel_index(scores.argmax(),scores.shape)
        target=np.concatenate([x[i:i+h,j:j+w].ravel() for x,(h,w) in
                               zip(self.q,[r.shape for r in blocks])])
        direct=corr(y,target)
        assert abs(direct-scores[i,j])<1e-8
        return np.array([int(i-m),int(j-m)]),float(direct)


def disk_values(image,radius=6,inner=15,outer=23):
    y,x=CENTER
    h=image[...,y-24:y+25,x-24:x+25]
    i,j=np.ogrid[-24:25,-24:25]
    radial=i*i+j*j
    core=h[...,radial<=radius**2].mean(-1)
    bg=np.median(h[...,(radial>=inner**2)&(radial<=outer**2)],axis=-1)
    return core,bg,core-bg


def raw_input():
    m=verify(PRIOR,PIN)
    assert m["execution"]["readback"]=="passed"
    assert ph(ROOT/"scripts/reviews/imaging_visit_one.py")==m["files"]["producer.py.txt"]
    c=rows(PRIOR/"candidates.csv")[0]
    assert c["id"]=="1" and c["z60"]==",".join(map(str,CENTER))
    stack,signals,evidence=frames()
    with np.load(PRIOR/"display.npz") as prev:
        for cs in CUES:
            assert np.array_equal(prev[f"cs{cs}"],signals[cs].mean(0))
        for z in range(58,66):
            assert np.array_equal(prev[f"z{z}"],stack[z])
    assert len(stack)==88
    files,_=inputs()
    xml=files["anatomy_xml"].read_text(encoding="utf-8-sig",errors="replace")
    steps=re.findall(r"<Name>Z step</Name>\s*<Val>([^<]+)",xml)
    assert list(map(float,steps))==[.001,.001]
    saved=rows(PILOT/"anatomy.csv")
    raw=[]
    for z,plane in enumerate(stack):
        r=saved[z+3]
        p=Path(r["file"])
        assert int(r["raw_index"])==z+3 and int(r["saved_index"])==z
        b=p.read_bytes()
        assert hashlib.sha256(b).hexdigest()==r["sha256"]
        x=np.frombuffer(b,dtype=">u2",offset=778).reshape(5,H,W)
        assert np.array_equal(x.mean(0),plane)
        raw.append(x)
    assert len(saved)==95
    return stack,np.stack(raw),signals,evidence,dict(
        raw_map=str(PILOT/"anatomy.csv"),movie=str(files["movie"]),stack=str(files["anatomy"]),
        stack_sha=ph(files["anatomy"]),settings=str(files["anatomy_xml"]),
        settings_sha=ph(files["anatomy_xml"]),z_step_fields=steps)


def profile(stack,raw):
    core,bg,value=disk_values(stack)
    _,_,reps=disk_values(raw)
    variants=[disk_values(stack,r,a,b)[-1] for r,a,b in [(4,15,23),(9,15,23),(6,13,19)]]
    result=[]
    for z,x in enumerate(stack):
        coords,_=peaks(x)
        distances=np.linalg.norm(coords-CENTER,axis=1)
        close=coords[distances<=25]
        nearest=None if not len(close) else coords[distances.argmin()]
        result.append(dict(saved=z,raw_index=z+3,bin=z//3 if z<84 else None,
            center_mean=float(core[z]),ring_median=float(bg[z]),contrast=float(value[z]),
            radius4=float(variants[0][z]),radius9=float(variants[1][z]),ring13_19=float(variants[2][z]),
            peaks25=len(close),nearest_row=int(nearest[0]) if nearest is not None else None,
            nearest_col=int(nearest[1]) if nearest is not None else None,
            **{f"repeat{j+1}":float(y) for j,y in enumerate(reps[z])}))
    return result


def score_region(x):
    """Use the original peak detector on the full frame for the position check."""
    coords,_=peaks(x)
    return coords[(coords[:,0]>=136)&(coords[:,0]<208)]


def prediction(stack,raw,signals):
    offsets=[]
    direct=[]
    screens=[]
    images={}
    # All means give the comparison with the prior masks. Refit using separate page sets.
    modes=["all","odd_even","even_odd","early_late","late_early","unfiltered","lower","upper"]
    for mode in modes:
        a,b=slice(None),slice(None)
        if mode=="odd_even": a,b=slice(0,None,2),slice(1,None,2)
        if mode=="even_odd": a,b=slice(1,None,2),slice(0,None,2)
        if mode=="early_late": a,b=slice(0,6),slice(6,12)
        if mode=="late_early": a,b=slice(6,12),slice(0,6)
        fit={k:s[a].mean(0) for k,s in signals.items()}
        test={k:s[b].mean(0) for k,s in signals.items()}
        bounds=STRIPS[1:] if mode=="lower" else STRIPS[:1] if mode=="upper" else STRIPS
        def prepare(image):
            return strips(image,mode!="unfiltered",bounds)
        queries={k:Matcher(prepare(v)) for k,v in fit.items()}
        actual={k:score_region(v) for k,v in test.items()}
        assert all(len(x)>0 for x in actual.values())
        for cs in CUES:
            screens.append(dict(mode=mode,cs=cs,n_fit=len(signals[cs][a]),n_test=len(signals[cs][b]),
                                n_peaks=len(actual[cs]),row=int(actual[cs][0,0]),col=int(actual[cs][0,1])))
        for first,last in ((5,45),(6,46)):
            delta,r=queries[last].fit(prepare(fit[first]))
            miss=np.linalg.norm(actual[first][0]+delta-actual[last][0])
            direct.append(dict(mode=mode,cs1=first,cs2=last,dy=int(delta[0]),dx=int(delta[1]),r=r,miss=float(miss)))
        if mode=="odd_even":
            for k in CUES:
                images[f"held{k}"]=test[k]
        for z in (range(len(stack)) if mode in ("all","odd_even","even_odd") else DEPTH):
            # For split checks, the reference used to fit XY and the one used for
            # local maxima are also built from disjoint anatomical repeats.
            split=mode in ("odd_even","even_odd")
            fit_z=raw[z,a].mean(0) if split else stack[z]
            test_z=raw[z,b].mean(0) if split else stack[z]
            ref=prepare(fit_z)
            local=score_region(test_z)
            local=local[np.linalg.norm(local-CENTER,axis=1)<=10]
            loc=local[0] if len(local)==1 else None
            for cs in CUES:
                delta,r=queries[cs].fit(ref)
                predicted=CENTER+delta
                distance=np.linalg.norm(actual[cs]-predicted,axis=1)
                row=dict(mode=mode,saved=z,cs=cs,dy=int(delta[0]),dx=int(delta[1]),r=r,
                    boundary=bool(np.abs(delta).max()==MARGIN),pred_row=int(predicted[0]),pred_col=int(predicted[1]),
                    test_row=int(actual[cs][0,0]),test_col=int(actual[cs][0,1]),
                    fixed_miss=float(distance[0]),next_peak=float(min(distance[1:])) if len(distance)>1 else None,
                    anatomical_peaks=len(local),a_row=int(loc[0]) if loc is not None else None,
                    a_col=int(loc[1]) if loc is not None else None,
                    observed_miss=float(np.linalg.norm(loc+delta-actual[cs][0])) if loc is not None else None)
                offsets.append(row)
    summary=[]
    for mode in ("all","odd_even","even_odd"):
        for z in range(len(stack)):
            subset=[r for r in offsets if r["mode"]==mode and r["saved"]==z]
            assert len(subset)==4
            summary.append(dict(mode=mode,saved=z,first=float(np.mean([r["r"] for r in subset[:2]])),
                                second=float(np.mean([r["r"] for r in subset[2:]])),
                                any_boundary=any(r["boundary"] for r in subset)))
    return dict(predictions=offsets,across=direct,screen=screens,slice_scores=summary),images

def axial_lobes(stack):
    result=[]
    for sz,xy in ((.75,2),(1,3),(1.5,2)):
        a=ndi.gaussian_filter(stack[:,130:231,119:220],(sz,xy,xy))
        maxima=np.argwhere((ndi.maximum_filter(a,(5,9,9))==a)&(a>200))
        for z,y,x in maxima:
            if np.hypot(y-50,x-50)<=15:
                result.append(dict(sigma_z=sz,sigma_xy=xy,saved=int(z),row=int(y+130),
                                   col=int(x+119),smoothed_counts=float(a[z,y,x])))
    return result


def run():
    assert not OUT.exists() and __debug__
    started=now()
    stack,raw,signals,windows,files=raw_input()
    print("Acquisition verified",flush=True)
    tables,images=prediction(stack,raw,signals)
    tables.update(axial_lobes=axial_lobes(stack),profile=profile(stack,raw),windows=windows)
    images.update(stack=stack[:,120:241,109:230],**{f"cs{k}":s.mean(0) for k,s in signals.items()})
    for k in ("all","odd_even","even_odd"):
        a=[r for r in tables["predictions"] if r["mode"]==k]
        print(k,[max((r for r in a if r["cs"]==cs),key=lambda r:r["r"])["saved"] for cs in CUES])
    print(tables["axial_lobes"])
    OUT.mkdir()
    with (OUT/"display.npz").open("xb") as f:
        np.savez_compressed(f,**images)
    with np.load(OUT/"display.npz") as v:
        assert all(np.array_equal(v[k],data) for k,data in images.items())
    for name,data in tables.items():
        path=OUT/(name+".csv")
        write_csv(path,data)
        assert rows(path)==[{k:"" if v is None else str(v) for k,v in r.items()} for r in data]
    (OUT/"producer.py.txt").write_bytes(Path(__file__).read_bytes())
    summary=dict(chat=os.getenv("CODEX_THREAD_ID"),run=OUT.name,
        scope="One selected CA8 feature, visit 1. No cell identity or calibrated physical position.",
        execution=dict(start=started,finish=now(),command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_candidate_a"],
            version=sys.version,numpy=np.__version__,scipy=scipy.__version__,
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),readback="passed",
            direct_xy_checks=len(tables["predictions"])+len(tables["across"]),raw_means_verified=len(raw)),
        inputs={PRIOR.name:PIN,PILOT.name:PILOT_SHA},sources=files,
        settings=dict(center=CENTER.tolist(),strips=[list(p) for p in STRIPS],margin=MARGIN,
            cue_order=list(CUES),previous_depths=list(DEPTH),raw_offset=3,repeats=5),
        files={f.name:ph(f) for f in OUT.iterdir()})
    dump(OUT/"manifest.json",summary)
    pin=ph(OUT/"manifest.json")
    print(pin,verify(OUT,pin)["execution"])


if __name__=="__main__":
    run()
