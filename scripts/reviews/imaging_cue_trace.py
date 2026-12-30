"""Audit one paired cue against the historical trial, physical TIFF and both origins."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy

from classical_conditioning.reviews.imaging_cue_trace import (
    archived_pages, decode, legacy_filter, page_time, selected_pairs, span,
)
from classical_conditioning.reviews.imaging_startup import batches, digest, save
from classical_conditioning.preprocessing.uniform_tracking_grid import INTERVAL_MS
from scripts.reviews.imaging_blanking import dark_intervals
from scripts.reviews.imaging_cue_coverage import cue_support, page_intervals, gate_mask
from scripts.reviews.imaging_startup import ROOT, DATA, REC, STEM, PRIOR, PIN, read, dump, verify, now, save_arrays

START = DATA/"imaging-top-startup-20240910-02-20261229-v1"
HISTORY = DATA/"imaging-top-neuron-history-20261229-v1"
TOP = DATA/"imaging-top-visits-20261229-v1"
COVERAGE = DATA/"imaging-top-cue-coverage-20261229-v1"
PINS = {START:"adde19b19462c446ff9cadcca788a36d5a32c83a83dbdbbe549ddde54170c479",
        HISTORY:"315e7c7599223f86262c970a80cd3dcccca82e8c7eb9610c533476aa37b6e000",
        COVERAGE:"1b748b1df5488b3f1de30152085546af3d245589dcc43ace01978bcd7f168262",
        TOP:"b26493bfb1d38abe09203f0ada091ef54a94b97382c8805693bfcdc269afac45", PRIOR:PIN}
LIBRARY = ROOT/"src/classical_conditioning/reviews/imaging_cue_trace.py"
TEMPLATE = "e1f7f9bb6222994dc2c187caf34afb82057cf47c8a08410d264c7824a931aad6"


def history_arrays(source, group, dll):
    """Read only fixed-size, numeric HDF5 datasets with the history review's DLL."""
    import ctypes as c
    lib = c.CDLL(str(dll))
    ID, INT, PTR = c.c_int64, c.c_int, c.c_void_p

    def bind(name, result, *args):
        f = getattr(lib,name)
        f.argtypes, f.restype = args,result
        def call(*values):
            out = f(*values)
            if out < 0:
                raise ValueError(name)
            return out
        return call

    bind("H5open",INT)()
    native = ID.in_dll(lib,"H5T_NATIVE_DOUBLE_g").value
    file = bind("H5Fopen",ID,c.c_char_p,c.c_uint,ID)(str(source).encode(),0,0)

    def array(key, shape):
        ds = bind("H5Dopen2",ID,ID,c.c_char_p,ID)(file,(group+"/"+key).encode(),0)
        space = bind("H5Dget_space",ID,ID)(ds)
        try:
            rank = bind("H5Sget_simple_extent_ndims",INT,ID)(space)
            size = (c.c_ulonglong*rank)()
            bind("H5Sget_simple_extent_dims",INT,ID,PTR,PTR)(space,size,None)
            if tuple(size)!=shape:
                raise ValueError((key,tuple(size),shape))
            values = np.empty(shape,dtype=np.float64)
            bind("H5Dread",INT,ID,ID,ID,ID,ID,PTR)(ds,native,0,0,0,c.c_void_p(values.ctypes.data))
            return values
        finally:
            bind("H5Sclose",INT,ID)(space)
            bind("H5Dclose",INT,ID)(ds)
    try:
        cols = ("Time (ms)","index","mask good frames","shift correction in X","shift correction in Y")
        coords = {col:array("images/coords/"+col,(160,)) for col in cols}
        return coords,array("protocol/values",(4,5)),array("images/data",(160,398,625))
    finally:
        bind("H5Fclose",INT,ID)(file)


def records(folder, name):
    frame = pd.read_csv(folder/(name+".csv"))
    return frame.loc[frame.recording.eq(REC)].reset_index(drop=True)


def checks():
    m = {folder:verify(folder,pin) for folder,pin in PINS.items()}
    assert m[START]["execution"]["readback"]=="passed" and m[START]["stem"]==STEM
    assert m[PRIOR]["execution"]["exit_codes"]==[0]*4
    assert m[HISTORY]["execution"]["checks"]=="passed through file publication"
    assert m[TOP]["execution"]["returncode"]==0 and m[COVERAGE]["execution"]["exit_codes"]==[0]*3
    code = {}
    for folder in (START,PRIOR,COVERAGE,TOP):
        for key,pin in m[folder]["code"].items():
            path = ROOT/key
            if path.name=="imaging_startup.py" and path.parent.parent.name=="classical_conditioning":
                # Maintained first-after lookup was separately rechecked in atlas v06.
                assert digest(START/"reviews-library.py.txt")==pin
                pin = "c333d831c5fe16e8c27a6e4cb651f284b8e4a3a5c46e5f1df9b23169b907f527"
            assert digest(path)==pin,path
            code[path.relative_to(ROOT).as_posix()]=pin
    for p in (LIBRARY,Path(__file__)):
        code[p.relative_to(ROOT).as_posix()] = digest(p)
    return m,code


def compute(m):
    # Rebuild ordering by event kind, keeping original source lines.
    raw = {Path(p):h for p,h in m[START]["raw"].items()}
    stim, = [p for p in raw if p.name.endswith("stim control.txt")]
    movie, = [p for p in raw if p.name==STEM+"_green.tif"]
    assert digest(stim)==raw[stim]
    protocol = pd.concat(batches(stim,"protocol"),ignore_index=True)
    protocol["line"] = protocol.index+2
    cs,us = [protocol[protocol.Type==kind].sort_values("Beg",kind="stable").reset_index(drop=True)
             for kind in ("Cycle","Reinforcer")]
    trials = records(HISTORY,"trial-windows")
    intervals = [list(zip(df.Beg,df.End)) for df in (cs,us)]
    pairs,targets = selected_pairs(*intervals,trials.target_CS.tolist())
    cue,pulse = targets[0]
    assert (cue,pulse)==(45,37) and pairs[0]==(35,27)
    tr = trials.loc[trials.target_CS.eq(cue)].iloc[0]
    assert (tr.plane,tr.local_trial)==(0,2) and tr.target_seen
    joins = pd.read_csv(HISTORY/"join-comparison.csv")
    assert joins.selected_CS.iloc[0]=="5 6 45 46" and joins.absolute_lookup_CS.iloc[0]=="30 31"
    literal, = [r.plane for r in joins.itertuples() if str(cue) in r.absolute_lookup_CS.split()]
    c,u = cs.iloc[cue-1],us.iloc[pulse-1]
    events = pd.read_csv(START/"edges.csv")
    clock = read(START/"clock.json")["results"]
    assert digest(START/"edges.csv")==clock["edge_digest"]
    original = pd.read_csv(PRIOR/"behavior-edges.csv")
    pd.testing.assert_frame_equal(events,original[events.columns],check_dtype=False,rtol=0,atol=1e-6)
    assert len(events)==2*len(protocol) and not events.duplicated(["type","event","edge"]).any()
    for e in events.itertuples():
        row = (cs if e.type=="Cycle" else us).iloc[e.event-1]
        assert row.line==e.source_line and row["Beg" if e.edge=="onset" else "End"]==e.logged_event_absolute_ms
        assert e.grid_status==e.tracking_clock_status=="supported"
        index = e.capture_first_id-clock["first_native"]
        assert (index-1)*clock["interval_ms"] < e.relative_ms <= index*clock["interval_ms"]
        assert (e.grid_id-1)*INTERVAL_MS < e.relative_ms <= e.grid_id*INTERVAL_MS
    trace = events[events.source_line.isin([c.line,u.line])].sort_values("relative_ms").copy()
    assert len(trace)==4 and trace.logged_event_absolute_ms.tolist()==[c.Beg,u.Beg,u.End,c.End]
    grid = pd.read_csv(PRIOR/"cue-grid-support.csv").iloc[cue-1]
    assert grid.CS==cue and grid.line==c.line and grid.weak==grid.breaks==0
    assert grid.expected_rows==grid.grid_rows==trace.grid_id.iloc[-1]-trace.grid_id.iloc[0]
    trace["relative_to_CS_ms"] = trace.logged_event_absolute_ms-c.Beg
    epoch = int(clock["epoch_ms"])
    assert c.Beg < u.Beg < u.End < c.End
    meta = read(TOP/(REC+"-feedback.json"))
    start_us = pd.Timestamp(meta["origin"]).value//1000-3600000000
    zero = (int(c.Beg)*1000-start_us)/1000
    length = int(c.End-c.Beg)
    on,off = int(u.Beg-c.Beg),int(u.End-c.Beg)

    # Read the trial coordinates and actual pixels. Preserve the old timing convention.
    archive = m[HISTORY]["source_files"][REC+"_activity"]
    path = Path(archive["path"])
    dll = Path(m[HISTORY]["hdf5"]["path"])
    assert digest(dll)==m[HISTORY]["hdf5"]["sha256"]
    assert path.parent.name==STEM and path.stat().st_size==archive["bytes"]
    assert path.stat().st_mtime_ns==archive["modified_ns"]
    with path.open("rb") as f:
        for pos,field in [(0,"first_64KiB"),(-65536,"last_64KiB")]:
            f.seek(pos,2 if pos else 0)
            assert hashlib.sha256(f.read(65536)).hexdigest()==archive[field]
    group = f"planes/plane_{int(tr.plane)}/trials/trial_{int(tr.local_trial)}"
    coords,edges,images = history_arrays(path,group,dll)
    np.testing.assert_array_equal(edges,np.array(json.loads(tr.saved_protocol_ms_and_codes)))
    assert edges[:,1:].tolist()==[[cue,0,0,0],[0,0,pulse,0],[0,0,0,pulse],[0,cue,0,0]]
    trace["legacy_relative_ms"] = edges[:,0]-zero
    trace["legacy_minus_log_ms"] = trace.legacy_relative_ms-trace.relative_to_CS_ms
    ledger = pd.read_csv(START/"pages.csv")
    times = coords["Time (ms)"]
    old_ids = archived_pages(times,ledger.legacy_ms.to_numpy())
    window = ledger.legacy_ms.between(edges[0,0]-45000,edges[0,0]+35000)
    np.testing.assert_array_equal(old_ids,ledger.page[window])
    selected = (times>=zero)&(times<zero+length)
    assert np.array_equal(selected,(times>=edges[0,0])&(times<edges[-1,0]))
    assert np.isin(coords["mask good frames"],[0,1]).all()
    good = coords["mask good frames"].astype(bool)
    historical = pd.DataFrame(dict(page=old_ids,local_index0=np.arange(len(times)),
        merged_index=coords["index"].astype(int), legacy_relative_ms=times-zero,
        in_cue=selected, good=good, shift_X=coords["shift correction in X"],
        shift_Y=coords["shift correction in Y"]))
    print("history",cue,pulse,old_ids[[0,-1]],flush=True)

    # Reuse the full-scan detector and check every physical row in this archive window.
    info = read(START/"movie.json")["results"]
    assert info["raw_sha256"]==raw[movie] and info["first_pixel"]==162
    stride = info["stride"]
    with movie.open("rb") as f:
        f.seek(8+(int(old_ids[0])-1)*stride)
        block = f.read(len(times)*stride)
    frames = decode(block,625,398)
    with np.load(COVERAGE/"row-maxima.npz",allow_pickle=False) as data:
        maxima = data["maxima"]
    np.testing.assert_array_equal(frames.max(axis=2),maxima[old_ids-1])
    sampled = read(TOP/(REC+"-windows.json"))
    for w in sampled["windows"]:
        if old_ids[0]<=w["start"] and w["last"]<=old_ids[-1]:
            piece = block[(w["start"]-old_ids[0])*stride:(w["last"]-old_ids[0]+1)*stride]
            assert hashlib.sha256(piece).hexdigest()==w["sha256"]
    for address in (156,162):
        decoded = decode(block,625,398,address)
        errors = []
        for k in range(0,len(times),8):
            predicted = legacy_filter(decoded[k:k+8])
            errors.extend(np.count_nonzero(predicted!=images[k:k+8],axis=(1,2)))
        historical[f"unequal_pixels_{address}"]=errors
    means = images.mean(axis=(1,2))
    historical["stored_mean"]=means
    historical["light_only"]=abs(means/np.median(means)-1)<.1
    assert historical.loc[selected,"unequal_pixels_156"].eq(0).all()
    assert historical.loc[selected,"unequal_pixels_162"].gt(0).all()
    print("pixels",historical.unequal_pixels_156.eq(0).sum(),flush=True)
    historical["drop_only"]=(1-means/np.median(means))<.1
    historical["change_percent"]=100*(means/np.median(means)-1)
    summary = records(TOP,"clock-summary").iloc[0]
    landmarks = records(TOP,"clock-landmarks")
    anchor = float(landmarks.start_rel_ms.iloc[0])
    rate = float(summary.rate_ms_h)
    assert abs(rate-read(START/"compare.json")["results"]["alternatives"]["4"]["slope_ms_h"])<1e-6
    with np.load(TOP/(REC+"-returns.npz")) as data:
        returns = data["ms"]
    gates = dark_intervals(maxima,1,info["period_for_gate_detection_ms"])
    complete = [g for g in gates if g[2]]
    assert len(complete)==len(us) and landmarks.matched.all() and len(gates)==len(us)+1
    gate = complete[pulse-1]
    recorded = pd.read_csv(COVERAGE/"gate-check.csv").iloc[pulse-1]
    assert recorded.prior_gate_US==pulse and recorded.complete
    np.testing.assert_allclose(gate[:2],[recorded.start_page,recorded.stop_page_exclusive],atol=1e-6,rtol=0)
    n = len(ledger)
    mask = gate_mask(n,gates)
    clocks = [page_intervals(returns,i,n,anchor,rate) for i in (4,5)]
    limits = (anchor,landmarks.end_rel_ms.iloc[-1])
    keep = cue_support(clocks,(zero,zero+length),limits,mask)
    reference = records(COVERAGE,"cue-coverage").iloc[cue-1]
    assert reference.CS==cue and reference.source_line==c.line and reference.overlapping_logged_US==pulse
    for name in ("common","dark","clear","boundary"):
        assert keep[name]==list(map(int,reference[name+"_pages"].split()))
    context = np.arange(old_ids[selected][0]-2,old_ids[selected][-1]+3)
    idx = context-1
    comparison = historical.set_index("page").loc[context].reset_index()
    comparison["masked"]=mask[idx]
    comparison["dark_rows"] = np.rint(398*np.clip(np.minimum(gate[1],context+1)
                                                   - np.maximum(gate[0],context),0,1)).astype(int)
    comparison["common_clear"]=comparison.page.isin(keep["clear"])
    measured = pd.read_csv(COVERAGE/"pages.csv")
    candidate = {}
    for a,(start,stop),ids in zip((4,5),clocks,keep["by_clock"],strict=True):
        assert ids==list(map(int,reference[f"pages_origin{a}"].split()))
        np.testing.assert_allclose(start[idx],measured[f"origin{a}_start_rel_ms"].to_numpy()[idx],rtol=0,atol=.00001)
        np.testing.assert_array_equal(start[idx],anchor+(ledger["feedback_ms" if a==4 else "alternative_feedback_ms"].to_numpy()[idx]-anchor)/(1+rate/3600000))
        left,right = start-zero,stop-zero
        clear = [p for p in ids if not mask[p-1]]
        footprint = span(keep["clear"],left,right)
        assert abs(footprint[1]-footprint[0]-reference[f"clear_duration_origin{a}_ms"])<.002
        lo,hi = [page_time(edge,left,right) for edge in gate[:2]]
        comparison[f"start_{a}_ms"]=left[idx]
        comparison[f"stop_{a}_ms"]=right[idx]
        comparison[f"full_{a}"]=comparison.page.isin(ids)
        comparison[f"US_{a}"]=(left[idx]<off)&(right[idx]>on)
        comparison[f"overlap_{a}_ms"]=np.maximum(0,np.minimum(length,right[idx])-np.maximum(0,left[idx]))
        assert abs(comparison[f"overlap_{a}_ms"].sum()-length)<1e-6
        inside = comparison.loc[comparison[f"US_{a}"],"page"].tolist()
        assert len(inside)==1 and left[inside[0]-1]<=on and right[inside[0]-1]>=off
        candidate[str(a)] = dict(full=ids,clear=clear,common_span=footprint,
            own_span=span(clear,left,right),blank_ms=[lo,hi],before_ms=on-lo,after_ms=hi-off,
            pulse_page=inside[0],masked_cue_ms=min(hi,length)-max(lo,0))
    assert digest(START/"edges.csv")==clock["edge_digest"]
    bounds = [x["common_span"] for x in candidate.values()]
    shared = [max(x[0] for x in bounds),min(x[1] for x in bounds)]

    # Planned commands and recorded logs are distinct sources.
    commands = records(TOP,"planned-commands")
    plans = commands.loc[commands.CS.eq(cue)].copy()
    assert plans.template.tolist()==[9,171]
    for r in plans.itertuples():
        p = Path(r.path)
        assert digest(p)==TEMPLATE
        lines = p.read_text(encoding="utf-8-sig").splitlines()
        assert list(map(int,lines[r.CS_template_line-1].split()))==[92,1,1,100,50,9000,1,117421]
        assert int(lines[r.prev_template_line-1].split()[1])==r.at_CS_um==-10
        assert int(lines[int(r.next_template_line)-1].split()[1])==r.next_command_um==70
    logs = {}
    for name in ("Where is the plane.txt","Drift correction log.txt"):
        log = movie.parent/name
        assert digest(log)==sampled["logs"][name]["sha256"]
        numbers = [int(s.split()[0]) for s in log.read_text(encoding="utf-8-sig").splitlines()[1:] if s.strip()]
        logs[name] = dict(last=max(numbers),sha256=digest(log))
        assert max(numbers)<context[0]
    visit = records(TOP,"visits").iloc[cue-1]
    assert visit.CS==cue and visit.block==2 and visit.slot==1
    result = dict(recording=REC,stem=STEM,cs=cue,us=pulse,first_pair=pairs[0],
        group=group,cs_line=c.line,us_line=u.line,eligible_archived_pairs=len(targets),
        duration_ms=length,pulse_ms=[on,off],cs_epoch_ms=c.Beg,grid_rows=grid.grid_rows,
        epoch_ms=epoch,feedback_zero_to_cs_ms=zero,rate_ms_h=rate,anchor_ms=anchor,
        gate_fraction=gate[:2],shared_time_ms=shared,models=candidate,
        shared_ids=keep["common"],shared_clear=keep["clear"],dark=keep["dark"],
        stored_starts=old_ids[selected],stored_good=old_ids[selected & good],
        archive_count=len(times),archive_first_last=old_ids[[0,-1]],literal_slot=literal,
        n_exact_156=historical.unequal_pixels_156.eq(0).sum(),
        unequal_162_cue=historical.unequal_pixels_162[selected].sum(),
        light_disagreement=old_ids[historical.light_only!=good],
        drop_disagreement=old_ids[historical.drop_only!=good],
        mask_rejected=old_ids[~good],logs=logs,planned_um=visit.planned_relative_um,
        six_page_check=[visit.page_first,visit.page_last,visit.estimated_stack_index,visit.wide_stack_index])
    inputs = {str(stim):raw[stim],str(movie):raw[movie],str(path):digest(path),str(dll):digest(dll),
              **{r.path:TEMPLATE for r in plans.itertuples()},
              **{str(movie.parent/k):x["sha256"] for k,x in logs.items()}}
    result["window_sha256"]=hashlib.sha256(block).hexdigest()
    print("full raw TIFF identity check",flush=True)
    assert digest(movie)==raw[movie]
    return (result,inputs,dict(edges=trace,archive=historical,pages=comparison,plans=plans),
            dict(ids=context,frames=frames[context-old_ids[0]],maxima=maxima[idx]))


def clean(obj):
    return json.loads(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


def run(out):
    start = now()
    if (not __debug__ or Path.cwd().resolve()!=ROOT or out.parent!=DATA or out.exists()
            or not out.name.startswith("imaging-top-cue-20240910-02-")):
        raise ValueError("Run from Analysis with a new pilot data folder and checks enabled")
    manifests,code = checks()
    result,inputs,tables,arrays = compute(manifests)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert all(digest(d/"manifest.json")==pin for d,pin in PINS.items())
    out.mkdir()
    for name,table in tables.items():
        save(out/(name+".csv"),table.reset_index(drop=True))
    save_arrays(out,"images.npz",**arrays)
    dump(out/"result.json",clean(result))
    for src,name in [(Path(__file__),"producer"),(LIBRARY,"methods")]:
        with (out/(name+".py.txt")).open("xb") as f:
            f.write(src.read_bytes())
        assert digest(out/(name+".py.txt"))==digest(src)
    manifest = dict(recording=REC,run=out.name,chat=os.getenv("CODEX_THREAD_ID"),raw=inputs,
        code=code,inputs={str(k):v for k,v in PINS.items()},
        selection="First chronological logged cue with a contained overlapping pulse and an archived target in the two positional blocks",
        status="Exploratory. A whole logged cue and its historical window. No neural or behavioral response, phase adoption, eligibility or exclusion.",
        execution=dict(start=start,finish=now(),readback="passed",python=sys.version,scipy=scipy.__version__,
            numpy=np.__version__,pandas=pd.__version__,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_cue_trace","--destination",str(out)]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin = digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination.resolve())
