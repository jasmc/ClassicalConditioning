"""Full historical replay for a nominated top recording, preserving per-trial observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy

from classical_conditioning.reviews.imaging_cue_slot import historical_start, history_arrays
from classical_conditioning.reviews.imaging_cue_trace import archived_pages, decode, legacy_filter
from scripts.reviews.imaging_cue_pair import protocol
from scripts.reviews.imaging_cue_trace import (
    START, HISTORY, TOP, COVERAGE, ROOT, DATA, REC, STEM, digest, save, read, dump, verify, now, clean,
)

SLOT = DATA/"imaging-top-slot-20240910-02-20261230-v01"
PIN = "44461046d0c42df83d4616418e1b73189bf920557fff133ff43e765c27980e15"
DEST = DATA/"imaging-top-archive-20240910-02-20261230-v01"


def sources():
    m = verify(SLOT,PIN)
    assert m["recording"]==REC
    assert m["execution"]["readback"]=="passed" and read(SLOT/"result.json")["stem"]==STEM
    assert all(digest(ROOT/k)==h for k,h in m["code"].items())
    assert all(digest(Path(k)/"manifest.json")==h for k,h in m["inputs"].items())
    return m


def differences(job):
    """Use exactly the two pixel readers and historical filter from the single-slot check."""
    raw,stored = job
    return np.count_nonzero(legacy_filter(raw)!=stored,axis=(1,2))


def replay(tr, c, pulse, zero, ledger, movie, hdf, dll, info, maxima, sampled, pool):
    cue = int(tr.target_CS)
    group = f"planes/plane_{int(tr.plane)}/trials/trial_{int(tr.local_trial)}"
    replay = np.array(json.loads(tr.saved_protocol_ms_and_codes))
    window = ledger.legacy_ms.between(replay[0,0]-45000,replay[0,0]+35000)
    coords,edges,images = history_arrays(hdf,group,dll,len(replay),int(window.sum()))
    np.testing.assert_array_equal(edges,replay)
    mid = [] if pulse is None else [[0,0,pulse,0],[0,0,0,pulse]]
    assert edges[:,1:].tolist()==[[cue,0,0,0],*mid,[0,cue,0,0]]
    length = c.End-c.Beg
    times = coords["Time (ms)"]
    old_ids = archived_pages(times,ledger.legacy_ms.to_numpy())
    np.testing.assert_array_equal(old_ids,ledger.page[window])
    selected = (times>=zero)&(times<zero+length)
    assert np.isin(coords["mask good frames"],[0,1]).all()
    good = coords["mask good frames"].astype(bool)
    historical = pd.DataFrame(dict(page=old_ids,local_index0=np.arange(len(times)),
        merged_index=coords["index"].astype(int), legacy_relative_ms=times-zero,
        in_cue=selected, good=good, shift_X=coords["shift correction in X"],
        shift_Y=coords["shift correction in Y"]))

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
        decoded = decode(block,625,398,address) if address==156 else frames
        jobs = ((decoded[j:j+6],images[j:j+6]) for j in range(0,len(times),6))
        historical[f"unequal_pixels_{address}"] = np.concatenate(list(pool.map(differences,jobs)))
    means = images.mean(axis=(1,2))
    historical["stored_mean"]=means
    historical["light_only"]=abs(means/np.median(means)-1)<.1
    print("CS",cue,len(times),"images, exact at 156",historical.unequal_pixels_156.eq(0).sum(),flush=True)
    historical["drop_only"]=(1-means/np.median(means))<.1
    historical["change_percent"]=100*(means/np.median(means)-1)
    historical["stored_hash"] = [hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images]
    historical["saved_cue"] = (times>=edges[0,0])&(times<edges[-1,0])
    historical.insert(0,"CS",cue)
    historical["slot"] = int(tr.plane)+1
    historical["local_trial"] = int(tr.local_trial)
    historical["strict_start"],end = historical_start(times,edges[:,0])
    historical["log_start"] = selected & (times < zero+8996)
    historical["post_onset"] = times>end
    historical["post_offset"] = times>(edges[2,0] if pulse else end+100)
    historical["max_below_200"] = np.sum(maxima[old_ids-1]<200,axis=1)
    xy = historical[["shift_X","shift_Y"]].to_numpy()
    center = np.median(xy,axis=0)
    distance = np.linalg.norm(xy-center,axis=1)
    historical["centered_px"] = distance
    historical["raw_px"] = np.linalg.norm(xy,axis=1)
    for name,metric,lim in (("center45",distance,4.5),("center49",distance,4.9),
                            ("center50",distance,5),("center51",distance,5.1),
                            ("perturbed",np.linalg.norm(xy-center-.1,axis=1),5),
                            ("uncentered",historical.raw_px,5)):
        historical[name] = historical.drop_only & (metric<=lim)
    historical["absolute_motion"] = historical.light_only & (distance<=5)
    strict = historical.strict_start
    summary = dict(CS=cue,slot=int(tr.plane)+1,trial=int(tr.local_trial),group=group,
        first=old_ids[0],last=old_ids[-1],entries=len(times),median_x=center[0],median_y=center[1],
        no_match_156=historical.unequal_pixels_156.ne(0).sum(),no_match_162=historical.unequal_pixels_162.ne(0).sum(),
        saved_edge_ms=edges[0,0]-zero,strict_end_ms=end-zero,legacy_n=strict.sum(),good_n=good[strict].sum(),
        log_n=historical.log_start.sum(),diff_membership=(strict!=historical.log_start).sum(),
        **{"diff_"+name:(historical[name]!=good).sum() for name in
           ("light_only","drop_only","center45","center49","center50","center51","perturbed","uncentered","absolute_motion")},
        window_sha256=hashlib.sha256(block).hexdigest())
    return historical,summary


def run(out):
    start=now()
    if not __debug__ or Path.cwd().resolve()!=ROOT or out.parent!=DATA or out.exists() or not out.name.startswith("imaging-top-archive-20240910-02-"):
        raise ValueError("Require a new pilot replay in Processed Data")
    m=sources()
    code={**m["code"],Path(__file__).relative_to(ROOT).as_posix():digest(Path(__file__))}
    raw = {Path(p):h for p,h in m["raw"].items()}
    stim, = [p for p in raw if p.name.endswith("stim control.txt")]
    movie, = [p for p in raw if p.name==STEM+"_green.tif"]
    hdf, = [p for p in raw if p.suffix==".h5"]
    dll, = [p for p in raw if p.suffix==".dll"]
    for path in (hdf,dll,stim):
        assert digest(path)==raw[path]
    cs,us,trials,joins,events,pairs=protocol(stim)
    assert len(trials)==60 and len(cs)==74 and len(us)==66 and trials.target_seen.all()
    info=read(START/"movie.json")["results"]
    assert info["first_pixel"]==162 and info["raw_sha256"]==raw[movie]
    sampled=read(TOP/(REC+"-windows.json"))
    start_us=pd.Timestamp(read(TOP/(REC+"-feedback.json"))["origin"]).value//1000-3600000000
    ledger=pd.read_csv(START/"pages.csv",float_precision="round_trip")
    with np.load(COVERAGE/"row-maxima.npz",allow_pickle=False) as data:
        maxima=data["maxima"]
    records,checks=[],[]
    # HDF access stays on this thread. Independent batches share only read-only NumPy inputs.
    with ThreadPoolExecutor(max_workers=5) as pool:
        for tr in trials.sort_values("target_CS").itertuples():
            cue=int(tr.target_CS)
            c=cs.iloc[cue-1]
            zero=(int(c.Beg)*1000-start_us)/1000
            df,entry=replay(tr,c,pairs.get(cue),zero,ledger,movie,hdf,dll,info,maxima,sampled,pool)
            join=joins.loc[joins.plane.eq(tr.plane)].iloc[0]
            assert int(join.selected_CS.split()[int(tr.local_trial)])==cue
            entry["literal_match"]=str(cue) in join.absolute_lookup_CS.split()
            entry["literal_slots"]=" ".join(str(int(r.plane)+1) for r in joins.itertuples()
                                                if str(cue) in r.absolute_lookup_CS.split()) or "absent"
            if cue in (5,6,45,46):
                assert entry["window_sha256"]==read(SLOT/"result.json")["cues"][str(cue)]["window_sha256"]
            checks.append(entry)
            records.append(df)
    rows=pd.concat(records,ignore_index=True)
    windows=pd.DataFrame(checks)
    prev=pd.read_csv(SLOT/"archive.csv")
    cols=prev.columns.intersection(rows.columns)
    pd.testing.assert_frame_equal(rows.loc[rows.CS.isin(prev.CS),cols].reset_index(drop=True),
                                  prev[cols],check_dtype=False,rtol=0,atol=1.e-6)
    repeats=rows[rows.duplicated("page",keep=False)].sort_values(["page","CS"])
    summary=dict(entries=len(rows),unique_pages=rows.page.nunique(),repeated_pages=repeats.page.nunique(),
                 pixel_conflicts=(repeats.groupby("page").stored_hash.nunique()>1).sum(),
                 flag_conflicts=(repeats.groupby("page").good.nunique()>1).sum(),
                 matches_156=rows.unequal_pixels_156.eq(0).sum(),matches_162=rows.unequal_pixels_162.eq(0).sum(),
                 windows=len(windows),mask_disagreements=windows.filter(regex="^diff_").sum().to_dict())
    print(clean(summary),flush=True)
    assert digest(SLOT/"manifest.json")==PIN and all(digest(ROOT/k)==h for k,h in code.items())
    out.mkdir()
    for name,table in (("archive",rows),("windows",windows),("overlap",repeats)):
        save(out/(name+".csv"),table.reset_index(drop=True))
    dump(out/"result.json",clean(summary))
    with (out/"producer.py.txt").open("xb") as f:
        f.write(Path(__file__).read_bytes())
    assert digest(out/"producer.py.txt")==digest(Path(__file__))
    manifest=dict(run=out.name,recording=REC,chat=os.getenv("CODEX_THREAD_ID"),code=code,
        inputs={**m["inputs"],str(SLOT):PIN},raw={str(p):raw[p] for p in (stim,hdf,dll,movie)},
        status="Historical replay only. Validate physical window hashes against the full TIFF scan before use. No archive mask adopted.",
        execution=dict(start=start,finish=now(),readback="passed",python=sys.version,scipy=scipy.__version__,
            numpy=np.__version__,pandas=pd.__version__,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_trial_replay","--destination",str(out)]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin=digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination.resolve())
