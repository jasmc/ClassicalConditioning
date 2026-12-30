"""Trace two nominated visits through the positional join, raw TIFF and both origins."""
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

from classical_conditioning.reviews.imaging_cue_pair import before, shared_interval, binned, bin3, capped
from classical_conditioning.reviews.imaging_cue_trace import (
    archived_pages, decode, legacy_filter, page_time, selected_pairs, span,
)
from scripts.reviews.imaging_cue_trace import (
    checks, records, START, HISTORY, TOP, COVERAGE, PRIOR, PINS, TEMPLATE, ROOT, DATA, REC, STEM,
    batches, digest, save, INTERVAL_MS, read, dump, verify, now, save_arrays, clean,
    dark_intervals, cue_support, page_intervals, gate_mask,
)
from scripts.reviews.imaging_visit_comparison import Search, band, corr, crop, MARGIN
from scripts.reviews.imaging_visits import match_depth

TRACE = DATA/"imaging-top-cue-20240910-02-20261229-v01"
SOURCES = {**PINS, TRACE:"55212b4677a6138eeab115474b5cb9773445b3d3aa3568d6723be233aefef72e"}
LIBRARY = ROOT/"src/classical_conditioning/reviews/imaging_cue_pair.py"
CUES = (5,45)
ORIGINS = (4,5)


def history_arrays(source, group, dll, n_edges):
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
        return coords,array("protocol/values",(n_edges,5)),array("images/data",(160,398,625))
    finally:
        bind("H5Fclose",INT,ID)(file)


def protocol(stim):
    """Repeat the order and edge checks without applying an imaging correction to behavior."""
    protocol = pd.concat(batches(stim,"protocol"),ignore_index=True)
    protocol["line"] = protocol.index+2
    cs,us = [protocol[protocol.Type==kind].sort_values("Beg",kind="stable").reset_index(drop=True)
             for kind in ("Cycle","Reinforcer")]
    trials = records(HISTORY,"trial-windows")
    intervals = [list(zip(df.Beg,df.End)) for df in (cs,us)]
    pairs,targets = selected_pairs(*intervals,trials.target_CS.tolist())
    assert targets[0]==(45,37) and 5 not in dict(pairs)
    joins = pd.read_csv(HISTORY/"join-comparison.csv")
    assert joins.selected_CS.iloc[0]=="5 6 45 46" and joins.absolute_lookup_CS.iloc[0]=="30 31"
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
    return cs,us,trials,joins,events,dict(pairs)


def history(tr, c, u, zero, ledger, movie, hdf, dll, info, maxima, sampled):
    cue = int(tr.target_CS)
    group = f"planes/plane_{int(tr.plane)}/trials/trial_{int(tr.local_trial)}"
    coords,edges,images = history_arrays(hdf,group,dll,2 if u is None else 4)
    np.testing.assert_array_equal(edges,np.array(json.loads(tr.saved_protocol_ms_and_codes)))
    mid = [] if u is None else [[0,0,37,0],[0,0,0,37]]
    assert edges[:,1:].tolist()==[[cue,0,0,0],*mid,[0,cue,0,0]]
    length = c.End-c.Beg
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
    print("history",cue,old_ids[[0,-1]],flush=True)

    stride = info["stride"]
    with movie.open("rb") as f:
        f.seek(8+(int(old_ids[0])-1)*stride)
        block = f.read(len(times)*stride)
    frames = decode(block,625,398)
    np.testing.assert_array_equal(frames.max(axis=2),maxima[old_ids-1])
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
    assert historical.unequal_pixels_156.eq(0).all() and historical.unequal_pixels_162.gt(0).all()
    historical.insert(0,"CS",cue)
    return historical,frames,edges[:,0]-zero,group,hashlib.sha256(block).hexdigest()


def acquisition():
    prior = read(TRACE/"manifest.json")
    raw = {Path(p):h for p,h in prior["raw"].items()}
    stim, = [p for p in raw if p.name.endswith("stim control.txt")]
    movie, = [p for p in raw if p.name==STEM+"_green.tif"]
    hdf, = [p for p in raw if p.suffix==".h5"]
    dll, = [p for p in raw if p.suffix==".dll"]
    for p in raw:
        if p!=movie:
            assert digest(p)==raw[p],p
    assert hdf.parent.name==STEM
    cs,us,trials,joins,events,pairs = protocol(stim)
    info = read(START/"movie.json")["results"]
    assert info["raw_sha256"]==raw[movie] and info["first_pixel"]==162
    sampled = read(TOP/(REC+"-windows.json"))
    assert digest(Path(sampled["anatomy"]))==sampled["anatomy_hash"]
    raw[Path(sampled["anatomy"])] = sampled["anatomy_hash"]
    meta = read(TOP/(REC+"-feedback.json"))
    start_us = pd.Timestamp(meta["origin"]).value//1000-3600000000
    ledger = pd.read_csv(START/"pages.csv",float_precision="round_trip")
    with np.load(COVERAGE/"row-maxima.npz",allow_pickle=False) as data:
        maxima = data["maxima"]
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
    mask = gate_mask(len(ledger),gates)
    clocks = [page_intervals(returns,i,len(ledger),anchor,rate) for i in ORIGINS]
    limits = (anchor,landmarks.end_rel_ms.iloc[-1])
    measured = pd.read_csv(COVERAGE/"pages.csv")
    cutoff = int(us.iloc[pairs[45]-1].Beg-cs.iloc[44].Beg)
    assert cutoff==8996
    logs = {}
    for name in ("Where is the plane.txt","Drift correction log.txt"):
        log = movie.parent/name
        assert raw[log]==sampled["logs"][name]["sha256"]
        logs[name] = [int(s.split()[0]) for s in log.read_text(encoding="utf-8-sig").splitlines()[1:] if s.strip()]
    summary = dict(recording=REC,stem=STEM,cutoff_ms=cutoff,rate_ms_h=rate,anchor_ms=anchor,cues={})
    tables = {k:[] for k in ("edges","archive","pages","plans")}
    arrays = {}
    for cue in CUES:
        tr, = list(trials.loc[trials.target_CS.eq(cue)].itertuples())
        assert (tr.plane,tr.local_trial)==(0,0 if cue==5 else 2) and tr.target_seen
        literal, = [r.plane for r in joins.itertuples() if str(cue) in r.absolute_lookup_CS.split()]
        c = cs.iloc[cue-1]
        pulse = pairs.get(cue)
        u = None if pulse is None else us.iloc[pulse-1]
        length = int(c.End-c.Beg)
        zero = (int(c.Beg)*1000-start_us)/1000
        lines = [c.line] if u is None else [c.line,u.line]
        trace = events[events.source_line.isin(lines)].sort_values("relative_ms").copy()
        trace.insert(0,"CS",cue)
        trace["relative_to_CS_ms"] = trace.logged_event_absolute_ms-c.Beg
        grid = pd.read_csv(PRIOR/"cue-grid-support.csv").iloc[cue-1]
        assert grid.CS==cue and grid.line==c.line and grid.weak==grid.breaks==0
        assert grid.expected_rows==grid.grid_rows==trace.grid_id.iloc[-1]-trace.grid_id.iloc[0]
        old,frames,arch,group,sha = history(tr,c,u,zero,ledger,movie,hdf,dll,info,maxima,sampled)
        trace["legacy_relative_ms"] = arch
        trace["legacy_minus_log_ms"] = arch-trace.relative_to_CS_ms
        old["matched_start"] = old.in_cue & old.legacy_relative_ms.lt(cutoff)
        old["nominal_start"] = old.in_cue & old.legacy_relative_ms.lt(9000)
        if cue==45:
            assert sha==read(TRACE/"result.json")["window_sha256"]
            saved = pd.read_csv(TRACE/"archive.csv")
            pd.testing.assert_frame_equal(old[saved.columns],saved,rtol=0,atol=1.e-7)
        keep = cue_support(clocks,(zero,zero+length),limits,mask)
        ref = records(COVERAGE,"cue-coverage").iloc[cue-1]
        assert ref.CS==cue and ref.source_line==c.line
        assert (pd.isna(ref.overlapping_logged_US) if u is None else ref.overlapping_logged_US==pulse)
        for k in ("common","dark","clear","boundary"):
            field = ref[k+"_pages"]
            assert keep[k]==([] if pd.isna(field) else list(map(int,field.split())))
        ids = old.page[old.in_cue].to_numpy()
        context = np.arange(ids[0]-2,ids[-1]+3)
        idx = context-1
        table = old.set_index("page").loc[context].reset_index()
        table["masked"] = mask[idx]
        table["common_clear"] = table.page.isin(keep["clear"])
        table["rows_below_200"] = (maxima[idx]<200).sum(1)
        local = [g for g in gates if g[0]<context[-1]+1 and g[1]>context[0]]
        assert local==([] if u is None else [complete[pulse-1]])
        models = {}
        for a,(start,stop),full in zip(ORIGINS,clocks,keep["by_clock"],strict=True):
            assert full==list(map(int,ref[f"pages_origin{a}"].split()))
            np.testing.assert_allclose(start[idx],measured[f"origin{a}_start_rel_ms"].to_numpy()[idx],rtol=0,atol=.00001)
            left,right = start-zero,stop-zero
            clear = [p for p in full if not mask[p-1]]
            pre = before(clear,left,right,cutoff)
            common_pre = before(keep["clear"],left,right,cutoff)
            table[f"start_{a}_ms"],table[f"stop_{a}_ms"] = left[idx],right[idx]
            table[f"full_{a}"],table[f"pre_{a}"] = table.page.isin(full),table.page.isin(pre)
            dark = [] if not local else [page_time(x,left,right) for x in local[0][:2]]
            models[a] = dict(full=full,clear=clear,pre=pre,common_pre=common_pre,blank_ms=dark,
                             common_ms=span(keep["clear"],left,right),pre_ms=span(pre,left,right))
            if cue==45:
                other = read(TRACE/"result.json")["models"][str(a)]
                assert clear==other["clear"] and dark==other["blank_ms"]
        plans = records(TOP,"planned-commands")
        plans = plans[plans.CS==cue]
        assert plans.template.tolist()==[9,171]
        for r in plans.itertuples():
            p = Path(r.path)
            assert raw[p]==TEMPLATE
            lines = p.read_text(encoding="utf-8-sig").splitlines()
            cmd = [23,0,1,0,0,0,1,68547] if cue==5 else [92,1,1,100,50,9000,1,117421]
            assert list(map(int,lines[r.CS_template_line-1].split()))==cmd
            assert int(lines[r.prev_template_line-1].split()[1])==r.at_CS_um==-10
            assert int(lines[int(r.next_template_line)-1].split()[1])==r.next_command_um==70
        visit = records(TOP,"visits").iloc[cue-1]
        assert visit.CS==cue and visit.block==(1 if cue==5 else 2) and visit.slot==1
        bookends = {}
        for name,nums in logs.items():
            assert not any(context[0]<=n<=context[-1] for n in nums)
            bookends[name] = [max(n for n in nums if n<context[0]),min((n for n in nums if n>context[-1]),default=None)]
        summary["cues"][cue] = dict(group=group,line=c.line,us=pulse,duration_ms=length,grid_rows=grid.grid_rows,
            onset_ms=c.Beg,literal_slot=literal,window_sha256=sha,logs=bookends,planned_um=visit.planned_relative_um,
            shared=keep["common"],clear=keep["clear"],models=models,legacy_starts=ids,
            legacy_good=old.page[old.in_cue & old.good].tolist(),absolute_disagreement=old.page[old.good!=old.light_only].tolist(),
            drop_disagreement=old.page[old.good!=old.drop_only].tolist())
        for name,frame in zip(tables,(trace,old,table,plans),strict=True):
            tables[name].append(frame)
        arrays[f"ids{cue}"] = context
        arrays[f"frames{cue}"] = frames[context-old.page.iloc[0]]
    return summary,raw,{k:pd.concat(v,ignore_index=True) for k,v in tables.items()},arrays,sampled


def anatomy(buf):
    """Read the verified top stack at its stored resolution. Zero-based order."""
    import struct
    assert buf[:4]==b'II*\0'
    pos = struct.unpack_from('<I',buf,4)[0]
    stack,seen = [],set()
    while pos:
        assert pos not in seen
        seen.add(pos)
        count = struct.unpack_from('<H',buf,pos)[0]
        tags = {tag:v for tag,fmt,num,v in struct.iter_unpack('<HHII',buf[pos+2:pos+2+count*12]) if num==1}
        w,h = tags[256],tags[257]
        assert (w,h)==(625,398) and tags[258]==64 and tags[259]==1 and tags[339]==3 and tags[279]==w*h*8
        stack.append(np.frombuffer(buf,dtype='<f8',count=h*w,offset=tags[273]).reshape(h,w))
        pos = struct.unpack_from('<I',buf,pos+2+count*12)[0]
    assert len(stack)==50
    return np.array(stack)


def compare(summary, tables, arrays, sampled):
    cues = summary["cues"]
    summary["intersection_ms"] = shared_interval([m["common_ms"] for c in cues.values() for m in c["models"].values()])
    stable = [sorted(set.intersection(*(set(m["common_pre"]) for m in c["models"].values()))) for c in cues.values()]
    n = min(map(len,stable))
    assert n>=6
    tab = tables["pages"]
    stack = anatomy(Path(sampled["anatomy"]).read_bytes())
    with np.load(TOP/(REC+"-samples.npz")) as raw:
        np.testing.assert_array_equal(bin3(stack).astype("f4"),raw["stack"])
        survey,ref = raw["images"],raw["stack"]
    depth,match,groups,rows = [],[],{},[]
    for cue,ids in zip(CUES,stable,strict=True):
        page,raw = arrays[f"ids{cue}"],arrays[f"frames{cue}"]
        v, = [w for w in sampled["windows"] if w["kind"]=="CS" and w["id"]==cue]
        samples = binned(raw[v["start"]-page[0]:v["last"]-page[0]+1])
        np.testing.assert_array_equal(samples,survey[v["image"]])
        cues[cue]["survey"] = [v["start"],v["last"]]
        group = tab[tab.CS.eq(cue)].set_index("page")
        assert np.all(np.diff(ids)==1) and not group.loc[ids].masked.any()
        cues[cue]["stable_before_cutoff"] = ids
        ids = ids[:n]
        cues[cue]["matched"] = ids
        frames = raw[np.asarray(ids)-page[0]]
        groups[cue] = frames
        for a,m in cues[cue]["models"].items():
            m["matched_ms"] = [group.at[ids[0],f"start_{a}_ms"],group.at[ids[-1],f"stop_{a}_ms"]]
            for t in (1000,4000,7000,8250,summary["cutoff_ms"],9750):
                lo,hi = group[f"start_{a}_ms"],group[f"stop_{a}_ms"]
                p, = group.index[(lo<=t)&(hi>t)]
                rows.append(dict(CS=cue,origin=a,elapsed_ms=t,page=p,begin_ms=lo[p],end_ms=hi[p],
                                 gate_contact=group.at[p,"masked"],common_clear=group.at[p,"common_clear"]))
        for radius,file in ((12,"bounded"),(30,"wide")):
            query = np.concatenate((samples,bin3(frames.mean(0))[None]))
            sc,sh = match_depth(capped(query),capped(ref),radius=radius,fine=1.1,coarse=5)
            with np.load(TOP/(REC+"-"+file+".npz")) as prior:
                np.testing.assert_allclose(sc[:2],prior["scores"][v["image"]],atol=1.e-6,rtol=0)
            for i,series in enumerate(("survey_first","survey_last","matched")):
                for z,score in enumerate(sc[i]):
                    depth.append(dict(CS=cue,series=series,method=file,index0=z,score=score,
                        dy=sh[i,z,0],dx=sh[i,z,1],limit=radius,unit="3px"))
        for key,piece in (("matched",frames),("first_half",frames[:n//2]),("last_half",frames[-(n//2):])):
            search = Search(band(piece.mean(0)))
            for z,image in enumerate(stack):
                score,dy,dx = search.peak(band(image))
                depth.append(dict(CS=cue,series=key,method="native",index0=z,score=score,
                                  dy=dy,dx=dx,limit=MARGIN,unit="px"))
    arrays["stack25_26"] = stack[25:27]
    tables["depth"] = pd.DataFrame(depth)
    tables["selected"] = pd.DataFrame(rows)
    for cue in CUES:
        part = groups[cue]
        match.append((f"within_CS{cue}",part[:n//2],part[-(n//2):],None))
    x,y = groups[5],groups[45]
    match.append(("across",x,y,None))
    for k in (0,1):
        match.append((f"train_offset_{k}",x[k::2],y[k::2],(x[1-k::2],y[1-k::2])))
    fits = []
    for key,p,q,test in match:
        a,b = band(p.mean(0)),band(q.mean(0))
        score,dy,dx = Search(b).peak(a)
        ref,moving = (a,b) if test is None else [band(t.mean(0)) for t in test]
        fits.append(dict(comparison=key,n_fit=len(p),fit=score,dy=dy,dx=dx,
                         held_out=test is not None,n_eval=len(p) if test is None else len(test[0]),
                         unshifted=corr(crop(ref),crop(moving)),shifted=corr(crop(ref),crop(moving,dy,dx))))
    tables["translation"] = pd.DataFrame(fits)
    for a in ORIGINS:
        def mid(cue):
            t = tab.loc[tab.CS.eq(cue) & tab.page.isin(cues[cue]["matched"])]
            return (t[f"start_{a}_ms"]+t[f"stop_{a}_ms"]).to_numpy()/2
        diff = mid(45)-mid(5)
        summary[f"lag_{a}_ms"] = [diff.min(),diff.max()]


def run(out):
    start = now()
    if (not __debug__ or Path.cwd().resolve()!=ROOT or out.parent!=DATA or out.exists()
            or not out.name.startswith("imaging-top-pair-20240910-02-")):
        raise ValueError("Run from Analysis with a new pair folder and checks enabled")
    _,code = checks()
    pilot = verify(TRACE,SOURCES[TRACE])
    assert pilot["execution"]["readback"]=="passed" and code==pilot["code"]
    for p in (LIBRARY,Path(__file__),ROOT/"tests/test_imaging_cue_pair.py"):
        code[p.relative_to(ROOT).as_posix()] = digest(p)
    result,inputs,tables,arrays,sampled = acquisition()
    compare(result,tables,arrays,sampled)
    print(tables["translation"].to_string(index=False),flush=True)
    for p,h in inputs.items():
        if p.suffix==".tif" and p.name.endswith("_green.tif"):
            print("checking whole movie",flush=True)
            assert digest(p)==h
    inputs = {str(k):v for k,v in inputs.items()}
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert all(digest(d/"manifest.json")==pin for d,pin in SOURCES.items())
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
        code=code,inputs={str(k):v for k,v in SOURCES.items()},
        selection="Nominated CS 5 and 45, slot 1. First equal count of clear whole pages before the logged US latency under both models",
        status="Exploratory. Two visits, historical windows and image correspondence. No neural or behavioral response, phase adoption, eligibility or exclusion.",
        execution=dict(start=start,finish=now(),readback="passed",python=sys.version,scipy=scipy.__version__,
            numpy=np.__version__,pandas=pd.__version__,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_cue_pair","--destination",str(out)]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin = digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination.resolve())
