"""Evaluate feedback in the CS 35–44 interval, conditional on both first-page clocks."""
import argparse
from ast import literal_eval
import io
import json
from pathlib import Path
import subprocess
import sys
import os

import numpy as np
import pandas as pd
import scipy

from classical_conditioning.reviews.imaging_cue_trace import decode
from classical_conditioning.reviews.imaging_drift import (
    Profiles, filtered, old_peak, peak, request_um, saved_stack, small_band, split, stable_mask,
)
from scripts.reviews.imaging_cue_pair import anatomy
from scripts.reviews.imaging_cue_coverage import gate_mask, page_intervals
from scripts.reviews.imaging_drift_inputs import (
    FIRST, LAST, LEGACY, OUT, ROOT, SESSIONS, STRIDE, TOP, digest, dump, now, ph, read, sources, verify,
)
from scripts.reviews.imaging_recording import controller
from scripts.reviews.imaging_visit_comparison import band

EARLY="5379db8d7c6b962249b3291c5334b3084cff7f3e"
DIVERGENT="24591ede7cbd9a7e13be5b6a85dc31906ea17715"


def history():
    repo=Path(list(LEGACY)[2]).parents[1]
    result={}
    for revision,prefix in [(EARLY,""),(DIVERGENT,""),(DIVERGENT,"Python/")]:
        for filename in ["my_functions.py","my_parameters.py",
                         "2. Image several planes.py" if prefix else "Image several planes.py"]:
            key=revision+":"+prefix+filename
            buf=subprocess.check_output(["git","-C",str(repo),"show",key])
            result[key]=digest(buf)
    return result


def events(src,rec,raw):
    get=lambda name:pd.read_csv(src/(name+".csv"),float_precision="round_trip")
    info=read(src/"result.json")
    cues=get("cues").set_index("CS")
    assert cues.loc[35:44].planned_um.eq(0).all() and list(cues.loc[35:44].US)==list(range(27,37))
    gates=get("dark-intervals")
    mask=gate_mask(info["pages"],gates.to_numpy())
    with np.load(TOP/(rec+"-returns.npz")) as f:
        returns=f["ms"]
    a=4 if rec.endswith("02") else 2
    clocks=[page_intervals(returns,j,info["pages"],info["anchor_ms"],info["rate_ms_h"]) for j in (a,a+1)]
    base=pd.Timestamp(read(TOP/(rec+"-feedback.json"))["origin"]).value//1000-3600000000
    onset=(cues.onset*1000-base)/1000
    check=controller(Path(raw["movie"]),dict(zip((a,a+1),clocks)),onset.to_numpy(),cues.duration_ms.to_numpy())
    pd.testing.assert_frame_equal(check,get("controller"),check_dtype=False,atol=.00001,rtol=0)
    logs=check[check.file.str.startswith("Drift")].copy().reset_index(drop=True)
    loc=check[check.file.str.startswith("Where")].reset_index(drop=True)
    pd.testing.assert_frame_equal(logs[["page","stack_log"]],loc[["page","stack_log"]])
    logs["request_um"]=(logs.value.astype(float)*1000).round().astype(int)
    logs["legacy_xy"]=loc.value
    refs=[i for i in range(50) if all(request_um(v.stack_log,i)==v.request_um for v in logs.itertuples())]
    assert refs==[23]
    protocol=Path(raw["schedule"]).read_text(encoding="utf-8-sig").splitlines()
    def trial(n):
        return [int(x) for x in protocol[n-1].split()]
    assert trial(80)[:3]==[-78,int(-cues.loc[34,"planned_um"]),0]
    assert trial(81)[:3]==[-79,0,-1] and trial(81)[-1]==5000
    assert trial(90)[:3]==[-88,0,0] and trial(89)[-1]==10000
    assert trial(93)[:3]==[-91,int(cues.loc[45,"planned_um"]),0]
    assert list(get("commands").query("35<=CS<=44").template_line)==[*range(82,90),91,92]
    enabled=onset[35]-trial(81)[-1]
    disabled=onset[42]+trial(89)[-1]
    active=[]
    for start,stop in clocks:
        active.append((start[logs.page-1]>=enabled)&(stop[logs.page-1]<=disabled))
    np.testing.assert_array_equal(*active)
    assert sum(active[0])==(7 if a==4 else 6)
    logs["active"]=active[0]
    assert list(np.flatnonzero(~active[0]))==list(range(13))
    scans=get("scans")
    np.testing.assert_array_equal(scans.gate,mask[scans.page-1])
    for key,(start,stop) in zip((a,a+1),clocks):
        for label,values in (("begin",start),("end",stop)):
            np.testing.assert_allclose(scans[f"{label}_{key}"],values[scans.page-1]-onset.loc[scans.CS].to_numpy(),
                                       atol=.00001,rtol=0)
    return cues,scans,logs,mask,gates,clocks,onset,enabled,disabled,a


def study(rec,src,raw,tables,arrays):
    def record(table,**kw):
        tables.setdefault(table,[]).append(dict(recording=rec,**kw))
    def read_block(i,j):
        with Path(raw["movie"]).open("rb") as stream:
            stream.seek(8+(i-1)*STRIDE)
            data=stream.read((j-i+1)*STRIDE)
        assert len(data)==(j-i+1)*STRIDE
        return data
    cues,scans,logs,mask,gates,clocks,onset,enabled,disabled,origin=events(src,rec,raw)
    stack=anatomy(Path(raw["stack"]).read_bytes())
    fine=saved_stack(Path(raw["fine"]).read_bytes())
    for z,binned in enumerate(stack):
        np.testing.assert_array_equal(filtered(fine[3*z:3*z+3].mean(0)),binned)
    native=Profiles({z:band(fine[z]) for z in range(51,88)},60)
    binned=Profiles({z:small_band(stack[z]) for z in range(15,35)},18)
    record("schedule",origin=origin,alternate=origin+1,first_line=81,last_line=90,
           enable_ms=enabled,disable_ms=disabled,duration_s=(disabled-enabled)/1000,
           reference=23,n=int(logs.active.sum()),net_um=int(logs.request_um[logs.active].sum()))
    # Does the first successful startup read support the effective reference?
    # Give the measured-start model extra time by ignoring its final 20 s wait.
    first_poll=int(logs.page.iloc[0])
    candidates=np.flatnonzero((clocks[0][0][first_poll-1]-clocks[0][0]>=120000)&
                              (clocks[1][0][first_poll-1]-clocks[1][0]>=120000))+1
    candidates=candidates[candidates>=121]
    initial=read_block(1,first_poll)
    history=decode(initial,625,398,156)
    for count in candidates:
        hist=history[count-120:count-1][::-1]
        keep=stable_mask(hist)
        ids=np.sort(count-1-np.flatnonzero(keep))
        alt=int(logs.stack_log.iloc[0])
        score={}
        if keep.any():
            from classical_conditioning.reviews.imaging_drift import coefficient
            ref=filtered(hist[keep].mean(0))[19:-19,31:-31]
            score=dict(first=ids[0],last=ids[-1],ref_r=coefficient(stack[23],ref).max(),
                       alt_r=coefficient(stack[alt],ref).max())
        record("startup",count=count,earliest_poll=first_poll,alternative=alt,
               delay_s=(clocks[0][0][first_poll-1]-clocks[0][0][count-1])/1000,
               n=len(ids),region_sha256=digest(initial) if count==121 else "see 121",**score)
    # Keep only a float32 comparison image per window. Raw bytes stay on the original device.
    def window(name,ids,save=False,**info):
        assert len(ids)>0 and all(~mask[np.array(ids)-1])
        image=data[ids-FIRST].mean(0)
        return measure(name,image,ids,save,**info)
    def measure(name,image,ids,save=False,**info):
        prof=native.score(band(image))
        best=peak(native.z,prof)
        co=peak(binned.z,binned.score(small_band(image)))
        record("windows",name=name,first=ids[0],last=ids[-1],n=len(ids),pages=" ".join(map(str,ids)),
               **best,coarse=co["pos"],coarse_edge=co["edge"],**info)
        for z,(value,y,x) in zip(native.z,prof):
            record("profiles",name=name,z=z,r=value,dy=y,dx=x)
        if save:
            arrays[rec+"_"+name]=image.astype("f4")
        return best
    def safe(lo,hi):
        p=np.arange(lo,hi+1)
        assert p.min()>=FIRST and p.max()<=LAST
        return p[~mask[p-1]]
    # Read in chunks to keep memory independent of movie length.
    data=np.empty((LAST-FIRST+1,398,625),dtype=np.uint16)
    import hashlib
    h=hashlib.sha256()
    for i in range(FIRST,LAST+1,96):
        end=min(i+95,LAST)
        block=read_block(i,end)
        h.update(block)
        data[i-FIRST:end-FIRST+1]=decode(block,625,398,162)
    assert h.hexdigest()==raw["region_sha256"]
    print(now(),rec,"verified both stacks and TIFF region",flush=True)
    # All zero-offset cues, including the two visits to zero in the nominal passes.
    with np.load(src/"means.npz") as f:
        means=f["means"]
        np.testing.assert_array_equal(f["CS"],np.arange(1,75))
    for cs,c in cues[cues.planned_um.eq(0)].iterrows():
        pages=scans.page[scans.CS.eq(cs)&scans.matched].to_numpy()
        assert len(pages)==15 and not mask[pages-1].any()
        if 35<=cs<=44:
            np.testing.assert_array_equal(data[pages-FIRST].mean(0).astype("f4"),means[cs-1])
        measure("CS"+str(cs),means[cs-1],pages,True,cs=cs,role="cue",prior_z=c.matched)
    # Matched post-US timing controls at every inter-pass cue. Gate edges are fractional.
    last_dark={}
    for cs in range(35,45):
        gate=gates.iloc[int(cues.loc[cs,"US"])-1]
        assert gate.complete
        last=int(np.ceil(gate.stop_page)-1)
        last_dark[cs]=last
        assert mask[last-1] and not mask[last]
        for lo,hi in [(1,8),(25,32),(33,40),(41,48),(70,85)]:
            window(f"US{cs}_{lo}",safe(last+lo,last+hi),True,cs=cs,role="after_gate")
    for j in range(61,76):
        arrays[rec+"_stack"+str(j)]=fine[j].astype("f4")
    print(now(),rec,"verified cue means and post-gate controls",flush=True)

    # A stack-independent comparison with the actual zero request in each pass.
    for cs in range(35,45):
        query=band(means[cs-1])
        for block in (1,2):
            targets=cues.index[cues.planned_um.eq(0)&cues.block.eq(block)]
            assert len(targets)==2
            ref=Profiles({k:band(means[k-1]) for k in targets},60)
            for k,(score,y,x) in zip(ref.z,ref.score(query)):
                record("fields",CS=cs,block=block,target=k,r=score,dy=y,dx=x)
    # Calculate a local profile on each available physical image. No clock assignment enters XY or Z.
    positions={}
    def one(j,image):
        if not mask[j-1]:
            prof=binned.score(small_band(image))
            val=peak(binned.z,prof)
            positions[j]=val
            record("trace",page=j,**val)
    bounds=[int(cues.loc[35,"first"])-125,int(cues.loc[44,"last"])+100]
    for j in range(bounds[0],bounds[1]+1):
        one(j,data[j-FIRST])
    print(now(),rec,"per-image profile complete",flush=True)
    for i,entry in enumerate(logs.itertuples()):
        n=entry.page
        # The 26 earlier rows form a post hoc comparison with both signs and with no request.
        if not entry.active:
            block=read_block(n-12,n+33)
            record("control_blocks",count=n,sha256=digest(block))
            for j,image in enumerate(decode(block,625,398,162),n-12):
                one(j,image)
        def local(low,high):
            x=[k for k in range(low,high+1) if n+k in positions]
            return x,[positions[n+k]["pos"] for k in x]
        lags,z=local(-12,33)
        fit=split(lags,z)
        prev_dark=int(np.ceil(gates.stop_page[gates.stop_page<=n].max())-1)
        record("calibration",count=n,active=entry.active,um=entry.request_um,
               pages_used=len(lags),since_last_gate=n-prev_dark,
               edges=sum(positions[n+k]["edge"] for k in lags),
               expected_direction=np.sign(fit["change"])==-np.sign(entry.request_um),**fit)
        if not entry.active:
            continue
        row=dict(count=n,log_line=entry.line,logged=entry.stack_log,logged_xy=entry.legacy_xy,
                 um=entry.request_um,origin=origin,alternate=origin+1)
        # Reproduce the local legacy read as a separate comparator. Timing evidence
        # and all new spatial measurements retain the physical strip offset.
        buf=read_block(n-119,n-1)
        np.testing.assert_array_equal(decode(buf,625,398,162),data[n-119-FIRST:n-FIRST])
        old=decode(buf,625,398,156)[::-1]
        logged_xy=literal_eval(entry.legacy_xy)
        prior=int(logs.stack_log.iloc[i-1])
        for variant in ["current","earlier","strict","symmetric","physical","global"]:
            hist=data[n-119-FIRST:n-FIRST][::-1] if variant=="physical" else old
            if variant=="earlier":
                hist=hist[:79]
            keep=stable_mask(hist,"current" if variant in ("physical","global") else variant)
            sec=dict(count=n,variant=variant,selected=int(keep.sum()))
            if keep.any():
                ids=np.sort(n-1-np.flatnonzero(keep))
                match=old_peak(hist[keep].mean(0),stack,prior,{"earlier":5,"global":50}.get(variant,10))
                sec.update(first=ids[0],last=ids[-1],zg=match["z"]==entry.stack_log,
                           xyg=(match["x0"],match["x1"])==logged_xy,**match)
                if variant=="current":
                    row.update(first=ids[0],last=ids[-1],projected_um=request_um(match["z"],23),
                               matches=sec["zg"] and sec["xyg"],**match)
                    assert not mask[ids-1].any()
                    window(f"N{n}_selection",ids,True,count=n,role="selection")
                    for label,(start,stop) in zip(("main","alt"),clocks):
                        overlap=(start[ids-1,None]<np.asarray(onset+cues.duration_ms)) & (stop[ids-1,None]>np.asarray(onset))
                        by_cs=np.where(overlap.any(axis=0))[0]+1
                        assert len(by_cs)<=1
                        row.update({label+"_measure_CS":by_cs[0] if len(by_cs) else 0,
                                    label+"_measure_overlap":int(overlap.sum()),
                                    label+"_from_enable_s":(start[n-1]-enabled)/1000,
                                    label+"_age_first_s":(start[n-1]-start[ids[0]-1])/1000,
                                    label+"_age_last_s":(start[n-1]-stop[ids[-1]-1])/1000})
            record("variants",**sec)
        assert "matches" in row
        for label,j in zip(("main","alt"),(origin,origin+1)):
            for key in ("nearest_CS","overlap_CS"):
                row[label+"_"+key]=getattr(entry,key+"_"+str(j))
            row[label+"_relative_s"]=getattr(entry,"start_"+str(j)+"_ms")/1000
        for key,lo,hi in [("before",-20,-5),("early",6,21),("after",12,27),("late",41,56),("later",60,75)]:
            p=safe(n+lo,n+hi)
            v=window(f"N{n}_{key}",p,True,count=n,role=key)
            row[key+"_n"]=len(p)
            row[key+"_z"]=v["z"]
            row[key+"_pos"]=v["pos"]
        lags,z=local(-20,39)
        extended=split(lags,z)
        point=n+extended["first"]
        row.update(first_new=point,lag=extended["first"],change=extended["change"],
                   step_rmse=extended["step_rmse"],line_rmse=extended["line_rmse"],
                   short_lag=fit["first"],short_change=fit["change"],
                   after_gate=point-prev_dark)
        for label,(start,stop) in zip(("main","alt"),clocks):
            row[label+"_lag_s"]=(start[point-1]-start[n-1])/1000
        record("requests",**row)
    print(now(),rec,"controller replay and checks finished",flush=True)


def run(dest,pin):
    assert __debug__ and ROOT==Path.cwd().resolve() and dest.resolve()==OUT
    started=now()
    assert ph(dest/"inputs.json")==pin and list(dest.iterdir())==[dest/"inputs.json"]
    stage=read(dest/"inputs.json")
    inputs,raw=sources()
    assert inputs==stage["inputs"] and stage["legacy"]==LEGACY
    code=stage["code"].copy()
    for path in [Path(__file__),ROOT/"src/classical_conditioning/reviews/imaging_drift.py",
                 ROOT/"tests/test_imaging_drift.py"]:
        code[path.relative_to(ROOT).as_posix()]=ph(path)
    assert all(ph(ROOT/p)==v for p,v in code.items())
    variants=history()
    tables,arrays={},{}
    for rec,(src,_) in SESSIONS.items():
        row=stage["raw"][rec]
        assert all(row[k]==v for k,v in raw[rec].items())
        study(rec,src,row,tables,arrays)
    frames={k:pd.DataFrame(v) for k,v in tables.items()}
    for name,df in frames.items():
        pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(df.to_csv(index=False))),df,check_dtype=False,
                                      rtol=0,atol=.000001,obj=name)
    r=frames["requests"]
    assert len(r)==13 and len(frames["calibration"])==39
    assert len(frames["fields"])==80 and len(frames["variants"])==78
    assert not frames["trace"].duplicated(["recording","page"]).any()
    assert all(ph(ROOT/p)==v for p,v in code.items())
    assert all(ph(Path(p)/"manifest.json")==v for p,v in inputs.items())
    for name,df in frames.items():
        file=dest/(name+".csv")
        df.to_csv(file,mode="x",index=False)
        pd.testing.assert_frame_equal(pd.read_csv(file),df,check_dtype=False,rtol=0,atol=.000001)
    with (dest/"images.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    with np.load(dest/"images.npz") as f:
        assert set(f.files)==set(arrays)
        for k,v in arrays.items():
            np.testing.assert_array_equal(f[k],v)
    for path in code:
        with (dest/(Path(path).stem+"-"+ph(ROOT/path)[:8]+".py.txt")).open("xb") as source:
            source.write((ROOT/path).read_bytes())
    summary=dict(rows={k:len(v) for k,v in frames.items()},images=len(arrays),
                 joint_log_matches=int(r.matches.sum()),edge_peaks=int(frames["windows"].edge.sum()),
                 trace_edges=int(frames["trace"].edge.sum()))
    data=dict(run=dest.name,chat=os.getenv("CODEX_THREAD_ID"),summary=summary,inputs=inputs,
        code=code,legacy=LEGACY,older_git_blobs=variants,raw=stage["raw"],
        status="Exploratory. Retain all events. No calibration of actual motor travel, region acceptance or fish exclusion.",
        scope="Two recordings, CS 35 to 44. Earlier controller observations as a post hoc check only.",
        execution=dict(start=stage["start"],analysis_start=started,finish=now(),readback="passed",
             python=sys.version,scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
             head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             commands=[stage["command"],[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_drift",*sys.argv[1:]]]),
        files={p.name:ph(p) for p in dest.iterdir()})
    dump(dest/"manifest.json",data)
    key=ph(dest/"manifest.json")
    print(key,verify(dest,key)["summary"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    cli.add_argument("--inputs-pin",required=True)
    args=cli.parse_args()
    run(args.destination,args.inputs_pin)
