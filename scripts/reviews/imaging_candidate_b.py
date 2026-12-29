"""Evaluate the previously selected Visit 1 landmark B without assigning a cell ID."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
import scipy

from scripts.reviews import imaging_candidate_a as a

OUT = a.DATA / "imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2"
A_SHA = "f8e6dc78001c10a378958ba864ae830f4dc9852bd70a1b900036a6b1eb916934"
CENTER = np.array([491, 193])  # original peak 2, saved index 63 only
ALT = np.array([492, 196])  # alternative original fit at 60
BAND = (455, 527)
STRIPS = ((269, BAND[0]), (BAND[1], a.H))
CUES = a.CUES
MODES = ("all", "odd_even", "even_odd", "early_late", "late_early", "unfiltered",
         "lower", "upper", "full", "wide")
SPLITS = {"odd_even": (slice(None,None,2), slice(1,None,2)),
          "even_odd": (slice(1,None,2), slice(None,None,2)),
          "early_late": (slice(6), slice(6,12)), "late_early": (slice(6,12), slice(6))}


def source():
    previous = a.verify(a.OUT, A_SHA)
    assert previous["execution"]["readback"] == "passed"
    assert a.ph(Path(a.__file__)) == previous["files"]["producer.py.txt"]
    stack, raw, signals, windows, files = a.raw_input()
    original, = [r for r in a.rows(a.PRIOR/"candidates.csv") if r["id"]=="2"]
    assert original["z63"]=="491,193" and all(not original[f"z{i}"] for i in (60,61,62))
    assert any(r["variant"]=="withhold_strip" and r["row5"]=="478" and r["col5"]=="207"
               and r["z60"]=="492,196" for r in a.rows(a.PRIOR/"alternatives.csv"))
    assert all(len(signals[k])>=12 for k in CUES)
    for k in CUES:
        p = region(signals[k].mean(0))
        assert list(p[0]) == [int(original[f"row{k}"]), int(original[f"col{k}"])]
    return stack, raw, signals, windows, files


def crop(array, center, half):
    y,x = center
    tile = array[...,y-half:y+half+1,x-half:x+half+1]
    if tile.shape[-2:] != (2*half+1,)*2:
        raise ValueError("Incomplete crop")
    return tile


def disk(image, center=CENTER, radius=6, inner=15, outer=23):
    y,x = np.ogrid[-24:25,-24:25]
    d = x*x+y*y
    block = crop(image, center, 24)
    core = block[...,d<=radius**2].mean(-1)
    ring = np.median(block[...,(d>=inner**2)&(d<=outer**2)], axis=-1)
    return core, ring, core-ring


def profile(stack, raw):
    core,bg,values = disk(stack)
    reps = disk(raw)[2]
    variants = [disk(stack,CENTER,*v)[2] for v in [(4,15,23),(9,15,23),(6,13,19)]]
    alt = disk(stack,ALT)[2]
    for z,plane in enumerate(stack):
        pts,_ = a.peaks(plane)
        d = np.linalg.norm(pts-CENTER,axis=1)
        p = pts[d.argmin()] if np.any(d<=25) else None
        yield dict(saved=z, raw_index=z+3, bin=z//3 if z<84 else None,
                   center_mean=float(core[z]), ring_median=float(bg[z]), contrast=float(values[z]),
                   radius4=float(variants[0][z]),radius9=float(variants[1][z]),
                   ring13_19=float(variants[2][z]), alternate=float(alt[z]),
                   peaks25=int(sum(d<=25)), peaks10=int(sum(d<=10)),
                   nearest_row=int(p[0]) if p is not None else None,
                   nearest_col=int(p[1]) if p is not None else None,
                   **{f"repeat{j+1}":float(x) for j,x in enumerate(reps[z])})


def maxima(stack):
    block = crop(stack,CENTER,50)
    for sz,xy in ((.75,2),(1,3),(1.5,2)):
        sm = ndi.gaussian_filter(block,(sz,xy,xy))
        for z,y,x in np.argwhere((ndi.maximum_filter(sm,(5,9,9))==sm)&(sm>200)):
            if np.hypot(y-50,x-50)<=15:
                yield dict(sigma_z=sz,sigma_xy=xy,saved=int(z),row=int(y+CENTER[0]-50),
                           col=int(x+CENTER[1]-50),smoothed_counts=float(sm[z,y,x]))


def prepare(image, mode):
    bounds = {"lower": STRIPS[1:], "upper": STRIPS[:1],
              "full": ((0,455),(527,a.H)), "wide": ((269,435),(527,a.H))}.get(mode,STRIPS)
    return a.strips(image, mode!="unfiltered", bounds)


def region(image):
    pts,_ = a.peaks(image)
    return pts[(pts[:,0]>=BAND[0])&(pts[:,0]<BAND[1])]


def compare(points, delta, local):
    # Test the strongest remaining peak. Do not select the closest to the prediction.
    pred = CENTER + delta
    dist = np.linalg.norm(points-pred,axis=1)
    other = float(min(dist[1:])) if len(points)>1 else None
    unique, = local if len(local)==1 else [None]
    return dict(pred_row=int(pred[0]),pred_col=int(pred[1]),
                test_row=int(points[0,0]),test_col=int(points[0,1]),fixed_miss=float(dist[0]),
                next_peak=other, other_closer=bool(other is not None and other < dist[0]),
                nearby10=int(sum(dist<=10)), anatomical_peaks=len(local),
                b_row=None if unique is None else int(unique[0]),
                b_col=None if unique is None else int(unique[1]),
                observed_miss=None if unique is None else float(np.linalg.norm(unique+delta-points[0])),
                alternative_miss=float(np.linalg.norm(ALT+delta-points[0])))


def predict(stack, raw, signals):
    offsets,direct,screens,scores = [],[],[],[]
    images = {"stack":crop(stack,CENTER,60)}
    for mode in MODES:
        f,t = SPLITS.get(mode,(slice(None),slice(None)))
        fit = {k:s[f].mean(0) for k,s in signals.items()}
        test = {k:s[t].mean(0) for k,s in signals.items()}
        query = {k:a.Matcher(prepare(v,mode)) for k,v in fit.items()}
        actual = {k:region(v) for k,v in test.items()}
        for k in CUES:
            pts = actual[k]
            assert len(pts)>0
            screens.append(dict(mode=mode,cs=k,n_fit=len(signals[k][f]),n_test=len(signals[k][t]),
                                n_peaks=len(pts),row=int(pts[0,0]),col=int(pts[0,1])))
            if mode=="odd_even":
                images[f"held{k}"],images[f"fit{k}"] = test[k],fit[k]
        for first,last in ((5,45),(6,46)):
            delta,r = query[last].fit(prepare(fit[first],mode))
            miss = np.linalg.norm(actual[first][0]+delta-actual[last][0])
            direct.append(dict(mode=mode,cs1=first,cs2=last,dy=int(delta[0]),dx=int(delta[1]),
                               r=r,miss=float(miss),boundary=bool(np.abs(delta).max()==a.MARGIN)))
        split = mode in ("odd_even","even_odd")
        for z in range(len(stack)) if split or mode=="all" else a.DEPTH:
            ref = prepare(raw[z,f].mean(0) if split else stack[z],mode)
            pts = region(raw[z,t].mean(0) if split else stack[z])
            local = pts[np.linalg.norm(pts-CENTER,axis=1)<=10]
            for k in CUES:
                delta,r = query[k].fit(ref)
                offsets.append(dict(mode=mode,saved=z,cs=k,dy=int(delta[0]),dx=int(delta[1]),r=r,
                                    boundary=bool(np.abs(delta).max()==a.MARGIN),
                                    **compare(actual[k],delta,local)))
            values = [o["r"] for o in offsets[-4:]]
            scores.append(dict(mode=mode,saved=z,first=float(np.mean(values[:2])),
                               second=float(np.mean(values[2:])),
                               any_boundary=any(o["boundary"] for o in offsets[-4:])))
    return dict(predictions=offsets,across=direct,screen=screens,slice_scores=scores),images


def run():
    assert not OUT.exists() and __debug__
    start = a.now()
    stack,raw,signals,windows,files = source()
    print("Source and original selection verified",flush=True)
    tables,images = predict(stack,raw,signals)
    tables.update(axial_lobes=list(maxima(stack)),profile=list(profile(stack,raw)),windows=windows)
    assert len(tables["profile"])==88 and len(tables["predictions"])==4*(3*88+7*4)
    OUT.mkdir()
    with (OUT/"display.npz").open("xb") as f:
        np.savez_compressed(f,**images)
    with np.load(OUT/"display.npz") as v:
        assert all(np.array_equal(v[k],data) for k,data in images.items())
    for name,data in tables.items():
        p = OUT/(name+".csv")
        a.write_csv(p,data)
        assert a.rows(p)==[{k:"" if v is None else str(v) for k,v in r.items()} for r in data]
    (OUT/"producer.py.txt").write_bytes(Path(__file__).read_bytes())
    summary = dict(chat=os.getenv("CODEX_THREAD_ID"),run=OUT.name,
        scope="One previously selected feature, Visit 1. No cell identity or Z calibration.",
        execution=dict(start=start,finish=a.now(),command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_candidate_b"],
            version=sys.version,numpy=np.__version__,scipy=scipy.__version__,
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),readback="passed",
            direct_xy_checks=len(tables["predictions"])+len(tables["across"]),raw_means_verified=len(raw)),
        inputs={a.PRIOR.name:a.PIN,a.PILOT.name:a.PILOT_SHA,a.OUT.name:A_SHA},sources=files,
        settings=dict(center=CENTER.tolist(),saved=63,alternative=ALT.tolist(),alternative_saved=60,
                      strips=[list(p) for p in STRIPS],margin=a.MARGIN,band=list(BAND),peak_id=2,
                      cue_order=list(CUES),previous_depths=list(a.DEPTH),raw_offset=3,repeats=5),
        files={p.name:a.ph(p) for p in OUT.iterdir()})
    a.dump(OUT/"manifest.json",summary)
    pin = a.ph(OUT/"manifest.json")
    print(pin,a.verify(OUT,pin)["execution"])


if __name__=="__main__":
    run()
