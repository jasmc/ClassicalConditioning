"""Check the older dense trial schema separately from 02's sparse coordinate archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter

from classical_conditioning.reviews.imaging_cue_trace import decode, legacy_filter
from classical_conditioning.reviews.imaging_startup import replay
from scripts.reviews.imaging_top_inputs import (
    REC, STEM, PRIOR, TOP, HISTORY, DATA, ROOT, digest, save, verify, read, dump, clean, now, inputs, PINS,
)
from scripts.reviews.imaging_visit_comparison import Search

ARCH = DATA/"imaging-top-archive-20240910-03-20261230-v01"


def dense(source,group,dll):
    """Fixed numeric datasets only. Bound every shape before allocating."""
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

    def array(key,allowed):
        ds = bind("H5Dopen2",ID,ID,c.c_char_p,ID)(file,(group+"/"+key).encode(),0)
        space = bind("H5Dget_space",ID,ID)(ds)
        try:
            rank = bind("H5Sget_simple_extent_ndims",INT,ID)(space)
            size = (c.c_ulonglong*rank)()
            bind("H5Sget_simple_extent_dims",INT,ID,PTR,PTR)(space,size,None)
            if not allowed(tuple(size)):
                raise ValueError((key,tuple(size)))
            values = np.empty(tuple(size),dtype=np.float64)
            bind("H5Dread",INT,ID,ID,ID,ID,ID,PTR)(ds,native,0,0,0,c.c_void_p(values.ctypes.data))
            return values
        finally:
            bind("H5Sclose",INT,ID)(space)
            bind("H5Dclose",INT,ID)(ds)
    try:
        table = array("protocol",lambda s:len(s)==2 and 0<s[0]<80000 and s[1]==3)
        mask = array("mask_bad_frames",lambda s:len(s)==1 and 0<s[0]<250)
        images = array("images",lambda s:s==(len(mask),398,625))
        position = array("position_anatomical_stack",lambda s:s in ((),(1,))).item()
        number = array("trial_number",lambda s:s in ((),(1,))).item()
        return table,mask,images,position,number
    finally:
        bind("H5Fclose",INT,ID)(file)


def highpass(frame):
    # Diagnostic for frame-specific texture. Avoid the padded edges of the processed movie.
    x=frame[110:282,200:430].astype(float)
    return x-gaussian_filter(x,1.3)


def compare(job):
    """Do the exact old filter test first, then compare textures with temporal neighbors."""
    stored,old,physical,window=job
    mismatches=[]
    for raw in (old,physical):
        mismatches.append(np.count_nonzero(legacy_filter(raw)!=stored,axis=(1,2)))
    rows=[]
    for i,frame in enumerate(stored):
        r=dict(unequal_pixels_156=mismatches[0][i],unequal_pixels_162=mismatches[1][i],
               stored_hash=hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest(),
               noninteger=np.count_nonzero(frame!=np.rint(frame)),minimum=frame.min())
        # Missing contrast has no identifiable displacement.
        try:
            search=Search(highpass(frame),margin=24)
            values=[]
            for j in range(5):
                ref=window[i+j]
                if not np.any(ref[24:-24,24:-24]!=ref[24,24]):
                    raise ValueError("Flat reference")
                values.append(search.peak(ref))
            scores=np.array([v[0] for v in values])
            if not np.isfinite(scores).all():
                raise ValueError("Flat comparison")
        except ValueError as exc:
            r.update(check=str(exc))
        else:
            score,dy,dx=values[2]
            r.update(check="measured",r=score,dy=dy,dx=dx,boundary=max(abs(dx),abs(dy))==24,
                     best_delta=int(scores.argmax())-2,margin=score-np.max(scores[[0,1,3,4]]),
                     **{k:s for k,s in zip(("minus2","minus1","plus1","plus2"),scores[[0,1,3,4]],strict=True)})
        rows.append(r)
    return rows


def run(out):
    start=now()
    assert __debug__ and Path.cwd().resolve()==ROOT and out==ARCH.resolve() and not out.exists()
    old,code,paths,_=inputs()
    code[Path(__file__).relative_to(ROOT).as_posix()]=digest(Path(__file__))
    history=read(HISTORY/"manifest.json")
    record=history["source_files"]["previous_depths"]
    path=Path(record["path"])
    dll=Path(history["hdf5"]["path"])
    assert digest(dll)==history["hdf5"]["sha256"] and path.stem==STEM.lower()
    def check_file():
        assert (path.stat().st_size,path.stat().st_mtime_ns)==(record["bytes"],record["modified_ns"])
        with path.open("rb") as f:
            assert hashlib.sha256(f.read(65536)).hexdigest()==record["first_64KiB"]
            f.seek(-65536,2)
            assert hashlib.sha256(f.read()).hexdigest()==record["last_64KiB"]
    check_file()
    previous=read(PRIOR/"galvo.json")
    strict=pd.read_csv(PRIOR/"returns-and-peaks.csv").legacy_strict_peak_ms.dropna().to_numpy(dtype=np.int64)
    t0=pd.Timestamp(previous["first_local"]).value
    times,lead=replay(strict,previous["first_quick_sample_index0"],t0)
    assert len(times)==previous["absolute_ms_replay"]["total_before_cap"]
    events=pd.read_csv(PRIOR/"behavior-edges.csv")
    cs=events[events.type.eq("Cycle")].pivot(index="event",columns="edge",values="logged_event_absolute_ms")
    us=events[events.type.eq("Reinforcer")].pivot(index="event",columns="edge",values="logged_event_absolute_ms")
    joins=pd.read_csv(HISTORY/"join-comparison.csv")
    depths=pd.read_csv(HISTORY/"depth-comparison.csv")
    assert set(depths.recording)=={REC}
    movie=paths["movie"]
    stride=154+398*625*2
    frames,windows=[],[]
    with np.load(PRIOR/"row-maxima.npz") as f:
        maxima=f["maxima"]
    with ThreadPoolExecutor(max_workers=5) as pool, movie.open("rb") as stream:
        sha=pool.submit(digest,path)
        for group in joins.itertuples():
            plane=group.plane
            for local,target in enumerate(map(int,group.selected_CS.split())):
                key=f"planes/plane_{plane}/trial_{local}"
                protocol,bad,images,depth,number=dense(path,key,dll)
                assert np.isin(bad,[0,1]).all() and number==plane*4+local
                assert np.isfinite(images).all() and np.isfinite(protocol).all() and np.all(np.diff(protocol[:,0])>0)
                assert np.all(protocol[:,1]==target)
                hist=depths[(depths.plane==plane)&(depths.early_trial==local%2)].iloc[0]
                assert depth==(hist.archived_early if local<2 else hist.archived_later)
                c=cs.loc[target]
                pulse=us[(us.onset<c.end)&(us.end>c.onset)]
                actual=protocol[:,2]
                assert len(pulse)<=1
                u=int(pulse.index[0]) if len(pulse) else 0
                assert np.array_equal(np.unique(actual),[0,u] if u else [0])
                zero=(int(c.onset)*1000-(t0//1000-3600000000))/1000
                beg=protocol[0,0]
                stop=protocol[actual>0,0][0] if u else beg+9000
                ids=np.flatnonzero((times>=beg-45000)&(times<=beg+35000))+1
                assert len(ids)==len(images) and (np.diff(ids)==1).all()
                stream.seek(8+(int(ids[0])-3)*stride)
                context=stream.read((len(ids)+4)*stride)
                pixels=decode(context,625,398,162)
                np.testing.assert_array_equal(pixels.max(2),maxima[ids[0]-3:ids[-1]+2])
                legacy=decode(context,625,398,156)
                hp=[highpass(frame) for frame in legacy]
                jobs=[(images[i:i+8],legacy[i+2:i+2+len(images[i:i+8])],
                       pixels[i+2:i+2+len(images[i:i+8])],hp[i:i+12]) for i in range(0,len(ids),8)]
                data=pd.DataFrame([entry for part in pool.map(compare,jobs) for entry in part])
                labels=times[ids-1]
                data.insert(0,"CS",target)
                data.insert(1,"page",ids)
                data.insert(2,"index0",np.arange(len(ids)))
                data["legacy_relative_ms"]=labels-zero
                data["bad"]=bad.astype(bool)
                data["strict_start"]=(labels>beg)&(labels<stop)
                data["in_cue"]=(labels>=zero)&(labels<zero+int(c.end-c.onset))
                data["stored_mean"]=images.mean(axis=(1,2))
                frames.append(data)
                windows.append(dict(CS=target,US=u,slot=plane+1,local=local,trial=int(number),group=key,
                     depth=int(depth),first=ids[0],last=ids[-1],entries=len(ids),bad=int(bad.sum()),
                     rows=len(protocol),first_ms=beg,last_ms=protocol[-1,0],begin_minus_log_ms=beg-zero,
                     US_minus_log_ms=stop-zero-(int(pulse.onset.iloc[0])-int(c.onset)) if u else np.nan,
                     strict_count=data.strict_start.sum(),good_count=(data.strict_start&~data.bad).sum(),
                     end_ms=stop,window_sha256=hashlib.sha256(context[2*stride:-2*stride]).hexdigest()))
                print(now(),target,len(ids),int(bad.sum()),data.check.value_counts().to_dict(),flush=True)
        full_hash=sha.result()
    check_file()
    table=pd.concat(frames,ignore_index=True)
    windows=pd.DataFrame(windows)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert len(windows)==60 and not table.duplicated(["CS","page"]).any()
    assert all(digest(folder/"manifest.json")==pin for folder,pin in PINS.items())
    out.mkdir()
    save(out/"windows.csv",windows)
    save(out/"archive.csv",table)
    with (out/"producer.py.txt").open("xb") as f:
        f.write(Path(__file__).read_bytes())
    summary=dict(entries=len(table),pages=table.page.nunique(),bad=int(table.bad.sum()),
                 exact156=int((table.unequal_pixels_156==0).sum()),exact162=int((table.unequal_pixels_162==0).sum()),
                 measured=int(table.margin.notna().sum()),preferred=int(table.margin.gt(0).sum()))
    dump(out/"result.json",summary)
    manifest=dict(run=out.name,recording=REC,chat=os.getenv("CODEX_THREAD_ID"),code=code,
        inputs={str(p):h for p,h in PINS.items()},raw={str(path):full_hash,str(dll):digest(dll),
        str(movie):old["inputs"][str(movie)]},
        status="Historical digital image replay. Page labels inferred. Verify window hashes during full recording comparison.",
        execution=dict(start=start,finish=now(),readback="passed",python=sys.version,scipy=scipy.__version__,
            numpy=np.__version__,pandas=pd.__version__,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_dense_trials","--destination",str(out)]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin=digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"],summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination.resolve())
