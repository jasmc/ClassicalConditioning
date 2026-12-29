"""Descriptive recurrence of compact fluorescent features, CA8 20241015_01 visit 1."""
import hashlib
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
import scipy

from scripts.reviews.imaging_visit_comparison import (
    sources, rows, read, ph, verify, now, write_csv, dump, corr, Search, band,
    REC, ROOT, DATA, PILOT, PILOT_SHA, OUT as PRIOR, inputs, H, W, STRIDE,
)

OUT = DATA/"imaging-ca8-visit1-landmarks-20241015-01-20261229-v1"
PIN = "2d488c98cd9c29cbe4e43626b46804fca9016eae4d24b4c8a11da1e3998984d6"
CUES = (5,45,6,46)
DEPTH = (60,61,62,63)
RADIUS = 15
PARAM = dict(small=2, large=7, min_peak=65, min_value=180, separation=10,
             edge=18, radius=4, advantage=4, min_r=.6, stack_radius=5)


def peaks(x, param=PARAM):
    """Fixed intensity and contrast thresholds. Keep the larger peak in a close pair."""
    low = ndi.gaussian_filter(x.astype(float), param["small"])
    detail = low - ndi.gaussian_filter(x.astype(float), param["large"])
    pts = np.argwhere((detail == ndi.maximum_filter(detail, 7)) &
                      (detail >= param["min_peak"]) & (low >= param["min_value"]))
    keep = []
    for p in sorted(pts,key=lambda a:-detail[tuple(a)]):
        if min(*p,*(np.array(x.shape)-1-p)) < param["edge"]:
            continue
        if all(np.linalg.norm(p-q)>=param["separation"] for q in keep):
            keep.append(p)
    return np.array(keep,dtype=int).reshape(-1,2),detail


def motion(a,b):
    # Positive offset samples b at a later row or column in the unrotated original.
    r,i,j = Search(band(b),margin=40).peak(band(a))
    assert max(abs(i),abs(j))<40
    return np.array([i,j]), r


def frames():
    m = verify(PRIOR,PIN)
    assert m["execution"]["readback"]=="passed" and all(ph(ROOT/f)==v for f,v in m["code"].items())
    stack, meta, images, windows = sources()
    assert rows(PRIOR/"windows.csv")==[{k:str(v) for k,v in x.items()} for x in windows]
    files,_ = inputs()
    samples = {}
    evidence=[]
    with files["movie"].open("rb") as f:
        for cs in CUES:
            w, = [r for r in windows if r["cs"]==cs]
            assert meta[cs]["slot"]=="1" and int(meta[cs]["planned_um"])==-25
            f.seek(8+(w["first"]-1)*STRIDE)
            n=w["last"]-w["first"]+1
            buf=f.read(n*STRIDE)
            assert hashlib.sha256(buf).hexdigest()==w["sha256"]
            pages=np.array(list(map(int,w["clear"].split())))
            x=np.frombuffer(buf,">u2").reshape(n,-1)[:,77:].reshape(-1,H,W)[pages-w["first"]]
            assert np.array_equal(x.mean(0),images[cs])
            samples[cs]=x
            evidence.append(w)
    return stack,samples,evidence


def patch(x,p):
    y,z=p
    return x[y-RADIUS:y+RADIUS+1,z-RADIUS:z+RADIUS+1]


def reciprocal(a,b,offset,limit=4,gap=4):
    if not len(a) or not len(b):
        return {}
    dist=cdist(a+offset,b)
    pairs={}
    for i,j in enumerate(dist.argmin(1)):
        d=dist[i,j]
        alt=min(np.delete(dist[i],j).min(initial=np.inf),np.delete(dist[:,j],i).min(initial=np.inf))
        if d<=limit and dist[:,j].argmin()==i and alt-d>=gap:
            pairs[i]=(int(j),float(d),float(alt-d))
    return pairs


def align(images,stack):
    offsets, scores={},{}
    for a,b in [(5,45),(6,46),(5,6),(45,46)]:
        offsets[a,b],scores[a,b]=motion(images[a],images[b])
    for z in DEPTH:
        for cs in CUES:
            offsets[cs,-z],scores[cs,-z]=motion(stack[z],images[cs])
    return offsets,scores

EDGES=((5,45),(6,46),(5,6),(45,46))
CONTROLS=[(a*d,b*d) for d in (12,24) for a,b in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1))]


def find_links(images, offsets, param, perturb=(0,0)):
    pts,detail={},{}
    for k,img in images.items():
        pts[k],detail[k]=peaks(img,param)
    links={}
    for a,b in EDGES:
        shift=offsets[a,b] + (np.array(perturb) if a in (5,6) and b in (45,46) else 0)
        edges=reciprocal(pts[a],pts[b],shift,param["radius"],param["advantage"])
        links[a,b]={}
        for i,(j,d,g) in edges.items():
            r=corr(patch(detail[a],pts[a][i]),patch(detail[b],pts[b][j]))
            if r>=param["min_r"]:
                links[a,b][i]=dict(target=j,dist=d,gap=g,score=float(r))
    return pts,detail,links


def closed(links,i):
    a=links[5,45].get(i)
    b=links[5,6].get(i)
    if a and b:
        c=links[45,46].get(a["target"])
        d=links[6,46].get(b["target"])
        if c and d and c["target"]==d["target"]:
            return {5:i,45:a["target"],6:b["target"],46:d["target"]}
    return None


def stack_check(ids,pts,offsets,anatomy,param):
    # No local refitting. Require one common nearby anatomical peak for all four cues.
    trail=[]
    for z in DEPTH:
        coords=anatomy[z]
        predicted=[pts[k][i]-offsets[k,-z] for k,i in ids.items()]
        valid=coords[np.all(cdist(coords,predicted)<=param["stack_radius"],axis=1)]
        trail.append(valid[0] if len(valid)==1 else None)
    ok=all(p is not None for p in trail) and np.linalg.norm(np.diff(trail,axis=0),axis=1).max()<=param["stack_radius"]
    return bool(ok),trail


def evaluate(images,stack,param=PARAM,perturb=(0,0),fixed=None):
    offsets,scores=align(images,stack) if fixed is None else fixed
    pts,detail,links=find_links(images,offsets,param,perturb)
    anatomy={z:peaks(stack[z],param)[0] for z in DEPTH}
    data=[]
    for i,pt in enumerate(pts[5]):
        entry=dict(id=i+1,row5=int(pt[0]),col5=int(pt[1]),contrast=float(detail[5][tuple(pt)]))
        first=links[5,45].get(i)
        ids=closed(links,i)
        for k in (45,6,46):
            j=ids[k] if ids else first["target"] if first and k==45 else None
            entry[f"row{k}"]=int(pts[k][j][0]) if j is not None else None
            entry[f"col{k}"]=int(pts[k][j][1]) if j is not None else None
        entry.update(first=bool(first), repeated=bool(ids), d1=first["dist"] if first else None,
                     r1=first["score"] if first else None, d2=None,r2=None, min_gap=None,
                     min_within=None, other_r1=None, other_r2=None)
        ok=False
        trail=[None]*len(DEPTH)
        if ids:
            second=links[6,46][ids[6]]
            entry.update(d2=second["dist"],r2=second["score"],
                         min_gap=min(links[k,l][ids[k]]["gap"] for k,l in EDGES),
                         min_within=min(links[k,l][ids[k]]["score"] for k,l in EDGES[2:]))
            for a,b,label in [(5,45,"other_r1"),(6,46,"other_r2")]:
                entry[label]=float(max(corr(patch(detail[a],pts[a][ids[a]]),patch(detail[b],p))
                                for j,p in enumerate(pts[b]) if j!=ids[b]))
            ok,trail=stack_check(ids,pts,offsets,anatomy,param)
        for z,p in zip(DEPTH,trail):
            entry[f"z{z}"]=None if p is None else f"{p[0]},{p[1]}"
        entry.update(slices=sum(p is not None for p in trail),continuous=ok,
                     distinct=bool(ids and entry["r1"]>entry["other_r1"] and entry["r2"]>entry["other_r2"]))
        data.append(entry)
    counts=dict(peaks5=len(pts[5]),peaks45=len(pts[45]),peaks6=len(pts[6]),peaks46=len(pts[46]),
                initial=len(links[5,45]),second=len(links[6,46]),repeated=sum(r["repeated"] for r in data),
                continuous=sum(r["continuous"] for r in data),
                distinctive=sum(r["continuous"] and r["distinct"] for r in data))
    return data,counts,offsets,scores

def correspondence_controls(stack,samples):
    images={k:v.mean(0) for k,v in samples.items()}
    records,counts,offsets,scores=evaluate(images,stack)
    assert len(set(CUES))==4
    sensitivity=[]
    alternatives=[]
    def add(name,rows,totals):
        good=[r for r in rows if r["continuous"] and r["distinct"]]
        anchor=records[0]
        near=[r for r in rows if abs(r["row5"]-anchor["row5"])<=3 and abs(r["col5"]-anchor["col5"])<=3]
        assert len(near)<=1
        alternatives.extend(dict(variant=name,**r) for r in rows)
        sensitivity.append(dict(variant=name,**totals,
            anchor_repeats=bool(near and near[0]["repeated"]),
            anchor_supported=bool(near and near[0] in good),
            supported_row_col=" ".join(f"{r['row5']},{r['col5']}" for r in good)))
    add("all",records,counts)
    for name,p in [("radius3",dict(radius=3)),("radius5",dict(radius=5)),
                   ("stack4",dict(stack_radius=4)),("stack6",dict(stack_radius=6)),
                   ("contrast50",dict(min_peak=50)),("contrast80",dict(min_peak=80)),
                   ("shape0.75",dict(min_r=.75))]:
        data,summary,_,_=evaluate(images,stack,{**PARAM,**p},fixed=(offsets,scores))
        add(name,data,summary)
    for name,sl in [("first12",slice(0,12)),("odd_positions",slice(None,None,2)),
                    ("even_positions",slice(1,None,2))]:
        data,summary,_,_=evaluate({k:v[sl].mean(0) for k,v in samples.items()},stack)
        add(name,data,summary)
    # Refit every global alignment without the neighborhood of the most prominent CS5 peak.
    # Exclude an entire strip through it from the reference, not a local optimization.
    from scipy.signal import fftconvolve
    def masked(a,b,exclude,box):
        ref=band(a)[40:-40,40:-40]
        y,x=np.ogrid[40:H-40,40:W-40]
        # Fixed 81 x 81 pixel box also leaves neighboring structures on this side.
        keep=np.broadcast_to(((abs(y-exclude[0])>40)|(abs(x-exclude[1])>40))
                             if box else abs(y-exclude[0])>70,ref.shape).astype(float)
        y=(ref-(ref*keep).sum()/keep.sum())*keep
        x=band(b)
        def conv(img,template):
            return fftconvolve(img,template[::-1,::-1],mode="valid")
        denom=np.sqrt((y*y).sum()*(conv(x*x,keep)-conv(x,keep)**2/keep.sum()))
        r=conv(x,y)/denom
        d=np.array(np.unravel_index(r.argmax(),r.shape))-40
        xx=x[40+d[0]:H-40+d[0],40+d[1]:W-40+d[1]]
        assert abs(corr(xx[keep==1],ref[keep==1])-r.max())<1e-8
        return d,float(r.max())
    alternative_offsets={}
    for mode in ("withhold_strip","withhold_box"):
        no_anchor,alt_scores={},{}
        for a,b in offsets:
            peak=np.array([records[0][f"row{a}"],records[0][f"col{a}"]])
            if b>0:
                no_anchor[a,b],alt_scores[a,b]=masked(images[a],images[b],peak,mode=="withhold_box")
            else:
                no_anchor[a,b],alt_scores[a,b]=masked(stack[-b],images[a],peak-offsets[a,b],mode=="withhold_box")
        alternative_offsets[mode]=no_anchor
        data,summary,_,_=evaluate(images,stack,fixed=(no_anchor,alt_scores))
        add(mode,data,summary)
    checks=[]
    for dy,dx in CONTROLS:
        pts,detail,links=find_links(images,offsets,PARAM,(dy,dx))
        checks.append(dict(dy=dy,dx=dx,initial=len(links[5,45]),second=len(links[6,46]),
                           repeated=sum(closed(links,i) is not None for i in links[5,45])))
    motions=[dict(source=a if b>0 else f"slice{-b}",query=b if b>0 else a,
                  dy=int(d[0]),dx=int(d[1]),r=float(scores[a,b]),
                  strip_dy=int(alternative_offsets["withhold_strip"][a,b][0]),
                  strip_dx=int(alternative_offsets["withhold_strip"][a,b][1]),
                  box_dy=int(no_anchor[a,b][0]),box_dx=int(no_anchor[a,b][1])) for (a,b),d in offsets.items()]
    return dict(candidates=records,sensitivity=sensitivity,shifted=checks,motion=motions,alternatives=alternatives),images

def interface():
    import re
    from scripts.reviews.imaging_ca8_planes import CONTROLLER, REV, CA, PINS
    ard=CONTROLLER.parents[2]/"Arduino repo/arduino_learning"
    cs="C#/twoPhoton/twoPhoton/StimControl.xaml.cs"
    gt="learn_BP_singSR_gatPMT_fPWMUV_StatLatDoubleBrigDotIlum"
    bp="learn_BP_SR_fPWMUV_StaticLateralDoubleBrigDotIlum"
    tip="79f83f93f6f24e2584e6912994c0948eec5f255e"
    head="8d28e8738222618e28df747eae321e7eaaa65bf6"
    def git(root,*args):
        return subprocess.check_output(["git","-c","core.fsmonitor=false","-C",str(root),*args])
    def text(root,*args):
        return git(root,*args).decode().strip()
    source=[]
    def inspect(root,v,p):
        rev=text(root,"rev-parse",v)
        raw=git(root,"show",rev+":"+p)
        source.append(dict(repository=root.name,commit=rev,path=p,blob=text(root,"rev-parse",rev+":"+p),
                           sha256=hashlib.sha256(raw).hexdigest()))
        return raw.decode("utf-8-sig",errors="replace")
    ctl=inspect(CONTROLLER,REV,cs)
    assert inspect(CONTROLLER,"4f0744e",cs)==ctl
    assert "1/*currentTrial.Cycles*/" in ctl and 'case "b"' in ctl
    assert "else if (currentTrial.LR == -2)" in ctl
    assert "else if (currentTrial.LR == -2)" not in inspect(CONTROLLER,head,cs)
    assert "else if (currentTrial.LR == -2)" in inspect(CONTROLLER,head,cs.replace("twoPhoton/twoPhoton","twoPhoton"))
    named=inspect(ard,tip,f"2 P imaging experiments/{bp}/{bp}.ino")
    assert "STARTACQUISITION" in named and "delayGatingPMTBefPulse" not in named
    sketches=[]
    path=f"{gt}/{gt}.ino"
    for v in reversed(text(ard,"log","--format=%H",tip,"--",path).splitlines()[1:]):
        src=inspect(ard,v,path)
        def ms(part):
            return int(re.search(r"const int delayGatingPMT"+part+r"Pulse\s*=\s*(\d+)",src)[1])
        notices=[bool(re.search(r'^\s*Serial.println\("'+p+r'"\);',src,re.M)) for p in "pP"]
        assert notices[0]==notices[1]
        sketches.append(dict(commit=v,before_ms=ms("Bef"),after_ms=ms("Aft"),p_P=notices[0]))
    assert len(sketches)==7
    events=rows(PILOT/"protocol.csv")
    active=[r for r in events if r["event_ms"]]
    files,_=inputs()
    protocol=files["protocol"].read_bytes()
    assert hashlib.sha256(protocol).hexdigest()=="24e78716b6084eba2fcaf57744fcc17223a8315d02f4e6c116f52bcf32834f83"
    stim=files["stim"].read_text(encoding="utf-8-sig").splitlines()
    commands=[]
    for r in active:
        t,mode,lr,duration,power,delay,reps,isi=map(int,protocol.splitlines()[int(r["protocol_line"])-1].split())
        assert (t,lr,isi)==(int(r["trial"]),1,int(r["wait_ms"]))
        assert ["CS","paired","US"][mode]==r["kind"]
        def event(field,label):
            if not r[field]:
                return None
            name,beg,end=stim[int(r[field])-1].split()
            assert name==label and int(beg)<int(end)
            return int(beg)
        start=event("cs_line","Cycle")
        us=event("us_line","Reinforcer")
        commands.append(dict(line=r["protocol_line"],trial=t,cs=r["cs"],us=r["us"],cmd=f"STIM {mode} {lr} {duration} {power} {delay} 1",
              reps_in_file=reps,cs_line=r["cs_line"],us_line=r["us_line"],cs_ms=start,us_ms=us,
              us_since_cs_ms=us-start if us and start else None))
    ms=np.array([r["cs_ms"] or r["us_ms"] for r in commands])
    assert np.allclose(np.diff(ms),np.diff([float(r["event_ms"]) for r in active]),rtol=0,atol=1e-6)
    delta=np.diff(ms)-np.diff([int(r["elapsed_ms"]) for r in active])
    step=np.diff([int(r["kind"]=="US") for r in active])
    waits=[dict(wait_ms=w,n=len(step),mae_ms=float(np.abs(delta-step*w).mean()))
           for w in sorted({0,*[x["before_ms"] for x in sketches]})]
    transitions=[dict(from_line=a["line"],to_line=b["line"],direction=int(d),
                      signed_wait_ms=int(dt*d)) for a,b,dt,d in zip(commands,commands[1:],delta,step) if d]
    clock,=[r for r in rows(CA/"clock-summary.csv") if r["recording"]==REC]
    dark=[]
    for r in rows(CA/"clock-landmarks.csv"):
        if r["recording"]!=REC or r["bracketed"]!="True":
            continue
        length=(float(r["stop_page_exclusive"])-float(r["start_page"]))*float(clock["period_ms"])
        duration=int(r["end_unix_ms"])-int(r["start_unix_ms"])
        dark.append(dict(us=int(r["US"]),line=int(r["source_line"]),duration_ms=duration,
                         dark_ms=length,excess_ms=length-duration))
    assert len(dark)==int(float(clock["logged"]))==66
    return dict(revisions=source,sketches=sketches,commands=commands,waits=waits,transitions=transitions,dark=dark),{
        "stim":str(files["stim"]),"protocol":str(files["protocol"]),"controller":str(CONTROLLER),
        "arduino":str(ard),"clock":str(CA),"clock_pin":PINS[CA],"movie":str(files["movie"]),
        "stack":str(files["anatomy"]),"stim_sha":ph(files["stim"]),"protocol_sha":ph(files["protocol"])}


def run():
    assert __debug__ and not OUT.exists()
    start=now()
    stack,samples,evidence=frames()
    pages=[int(p) for w in evidence for p in w["clear"].split()]
    assert len(set(pages))==len(pages)==77
    tables,images=correspondence_controls(stack,samples)
    hardware,paths=interface()
    tables.update(hardware)
    tables["windows"]=evidence
    trials=[r for r in hardware["commands"] if r["cs"] in ("5","6","45","46")]
    assert [r["us"] for r in trials]==["","","37","38"]
    assert all(r["cmd"]=="STIM 1 1 100 50 9000 1" for r in trials[2:])
    assert all(r["cmd"]=="STIM 0 1 0 0 0 1" for r in trials[:2])
    paired=[r for r in hardware["commands"] if r["us"] and r["cs"]]
    assert len(paired)==40 and all(int(r["us_line"])+1==int(r["cs_line"]) for r in paired)
    stats=dict(coverage={str(k):len(v) for k,v in samples.items()},
               n_transitions=len(tables["transitions"]),
               median_dark_excess_ms=float(np.median([r["excess_ms"] for r in hardware["dark"]])),
               paired=len(paired),us_first_rows=len(paired))
    stats["waits"]=[float(f([r["signed_wait_ms"] for r in hardware["transitions"]])) for f in [min,np.median,max]]
    frames_out={f"cs{k}":images[k] for k in CUES}
    frames_out.update({f"z{z}":stack[z] for z in range(58,66)})
    frames_out.update({f"early{k}":samples[k][:12].mean(0) for k in CUES})
    OUT.mkdir()
    with (OUT/"display.npz").open("xb") as f:
        np.savez_compressed(f,**frames_out)
    with np.load(OUT/"display.npz") as saved:
        assert all(np.array_equal(saved[k],v) for k,v in frames_out.items())
    for name,data in tables.items():
        path=OUT/(name+".csv")
        write_csv(path,data)
        assert rows(path)==[{k:"" if v is None else str(v) for k,v in r.items()} for r in data]
    (OUT/"producer.py.txt").write_bytes(Path(__file__).read_bytes())
    pins={f.name:ph(f) for f in OUT.iterdir()}
    dump(OUT/"manifest.json",dict(chat=os.getenv("CODEX_THREAD_ID"),run=OUT.name,
        scope="One selected CA8 visit, descriptive peak recurrence and interface reconstruction. No cell assignments.",
        execution=dict(start=start,finish=now(),command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_visit_one"],
            version=sys.version,numpy=np.__version__,scipy=scipy.__version__,
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),readback="passed"),
        inputs={PILOT.name:PILOT_SHA,PRIOR.name:PIN},sources=paths,parameters=PARAM,
        settings=dict(pair_order=list(CUES),patch_width_px=2*RADIUS+1,translation_limit_px=40,
                      depth=list(DEPTH),local_exclusion_half_width=40,strip_exclusion_half_width=70),
        summary=stats,files=pins))
    pin=ph(OUT/"manifest.json")
    print(pin,verify(OUT,pin)["summary"])
    for r in tables["sensitivity"]:
        print(r["variant"],r["repeated"],r["continuous"],r["anchor_supported"])
    print("shifted", [x["repeated"] for x in tables["shifted"]])


if __name__ == "__main__":
    run()
