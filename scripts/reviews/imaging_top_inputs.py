"""Verify the second top session from raw clocks and physical TIFF before transfer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

from classical_conditioning.reviews.imaging_startup import (
    behavior, read_trace, returns, legacy_peaks, replay, page_candidates, gate_check, save,
)
from scripts.reviews.imaging_cue_coverage import read_row_maxima
from scripts.reviews.imaging_blanking import dark_intervals
from scripts.reviews.imaging_cue_trace import TOP, HISTORY, ROOT, DATA, read, dump, digest, verify, now, clean

REC = "20240910_03"
STEM = REC + "_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf"
PRIOR = DATA/"imaging-top-clock-origin-03-20261229-v1"
BASE = DATA/"imaging-top-recording-20240910-02-20261230-v01"
DEST = DATA/"imaging-top-recording-20240910-03-20261230-v01"
PINS = {PRIOR:"9114faacbaa125ed97c7525f20b2796cbce8e33428dba377ce4535cad321822b", BASE:"612d6cf4c3b0b15f0413045daddafbd409a7490219e66c0d056f4f93bab75a9b",
        TOP:"b26493bfb1d38abe09203f0ada091ef54a94b97382c8805693bfcdc269afac45",
        HISTORY:"315e7c7599223f86262c970a80cd3dcccca82e8c7eb9610c533476aa37b6e000"}
ORIGINS = (2,3)


def inputs():
    result = {folder:verify(folder,pin) for folder,pin in PINS.items()}
    old = result[PRIOR]
    assert old["recording"]==REC and old["execution"]["exit_codes"]==[0]*7
    assert result[BASE]["execution"]["readback"]=="passed" and result[BASE]["recording"]=="20240910_02"
    assert result[TOP]["execution"]["returncode"]==0
    assert result[HISTORY]["execution"]["checks"]=="passed through file publication"
    code = {}
    for case in (old,result[BASE]):
        for key,pin in case["code"].items():
            path=ROOT/key
            assert digest(path)==pin,path
            code[path.relative_to(ROOT).as_posix()]=pin
    code[Path(__file__).relative_to(ROOT).as_posix()]=digest(Path(__file__))
    raw = {Path(p):h for p,h in old["inputs"].items() if Path(p).name!="manifest.json"}
    ends = ("_cam.txt","_mp tail tracking.txt","_stim control.txt","signalsfeedback.xls","_green.tif")
    paths = {}
    for key,suffix in zip(("camera","tracking","protocol","feedback","movie"),ends,strict=True):
        paths[key], = [p for p in raw if p.name.lower().endswith(suffix)]
    folder=paths["movie"].parent
    assert folder.name==STEM and folder.parent.name=="Neurons"
    assert folder.parents[1].name=="2024 03_Delay 2-P 15 planes top part"
    assert paths["movie"].name==STEM+"_green.tif" and paths["feedback"].parent==folder
    for name in ("camera","tracking","protocol"):
        assert paths[name].parent==folder.parents[1]/"Tail" and paths[name].name.lower().startswith(STEM.lower()+"_")
    for p in raw:
        if p not in paths.values():
            assert digest(p)==raw[p]
    return old,code,paths,raw


def scan(movie):
    saved = read(PRIOR/"scan.json")
    sampled = read(TOP/(REC+"-windows.json"))
    assert Path(saved["movie"])==movie==Path(sampled["path"])
    with movie.open("rb") as f:
        header=f.read(162)
    maxima,sha=read_row_maxima(movie,header,625,398,saved["pages"],sampled["windows"])
    assert sha==saved["movie_sha256"]
    with np.load(PRIOR/"row-maxima.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(maxima,data["maxima"])
    gates=dark_intervals(maxima,1,read(PRIOR/"galvo.json")["mean_return_period_ms"])
    before=pd.read_csv(PRIOR/"gate-check.csv")
    np.testing.assert_allclose(np.array(gates,float),before.iloc[:,:3].to_numpy(float),rtol=0,atol=1e-8)
    return dict(raw_sha256=sha,pages=len(maxima),verified_windows=len(sampled["windows"]),
                stride=154+2*625*398,first_pixel=162), gates


def feedback(path,old):
    prev=read(PRIOR/"galvo.json")
    start,y,_=read_trace(path,prev["samples"])
    assert digest(path)==old["inputs"][str(path)]==prev["sha256"]
    assert pd.Timestamp(start,unit="ns")==pd.Timestamp(prev["first_local"])
    marker,skip,strict=legacy_peaks(y)
    ret=returns(y)
    before=pd.read_csv(PRIOR/"returns-and-peaks.csv")
    np.testing.assert_array_equal(ret,before.return_ms)
    np.testing.assert_array_equal(strict,before.legacy_strict_peak_ms.dropna())
    period=float(np.diff(ret).mean())
    assert period==prev["mean_return_period_ms"]
    n=prev["pages"]
    first=n-len(ret)+1
    assert first==1+round((ret[0]-marker)/period)==ORIGINS[0]
    table=pd.DataFrame(dict(page=np.arange(1,n+1)))
    for k,values in (("legacy_ms",replay(strict,marker,start)),("integer_ms",replay(strict,marker))):
        series,lead=values
        ref=prev["absolute_ms_replay" if k=="legacy_ms" else "integer_ms_replay"]
        assert lead==ref["leading_count"] and len(series)==ref["total_before_cap"]<=n
        np.testing.assert_array_equal(series[:lead],ref["reconstructed_ms"])
        assert series[lead]==ref["peak_reference_ms"]
        table[k]=np.pad(series.astype(float),(0,n-len(series)),constant_values=np.nan)
        table[k+"_backfill"]=table.page.le(lead)
    stats=dict(first_local=prev["first_local"],marker=int(marker),skipped_to=skip,first_regular=int(ret[0]),
               returns=len(ret),first_page=first,period_ms=period,last_return_ms=int(ret[-1]),
               tail_ms=int(len(y)-1-ret[-1]),strict=len(strict),legacy_missing=table.legacy_ms.isna().sum(),
               absolute=prev["absolute_ms_replay"],integer=prev["integer_ms_replay"])
    for a in ORIGINS:
        table[f"feedback_{a}_ms"]=page_candidates(n,ret,a,marker if a==first else None)
    return table,stats,ret,start


def run(out):
    start=now()
    assert __debug__ and Path.cwd().resolve()==ROOT and out==DEST.resolve() and not out.exists()
    old,code,paths,raw=inputs()
    stats={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    out.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=pool.submit(scan,paths["movie"])
        galvo=pool.submit(feedback,paths["feedback"],old)
        clock=behavior(out,old,paths,PRIOR)
        print(now(),"behavior",clock["edge_count"],flush=True)
        table,results,ret,ns=galvo.result()
        info,gates=future.result()
    assert info["raw_sha256"]==raw[paths["movie"]] and info["pages"]==len(table)
    edges=pd.read_csv(out/"edges.csv")
    pairs=edges[edges.type.eq("Reinforcer")].pivot(index="event",columns="edge",values="logged_event_absolute_ms")
    pulses=(pairs[["onset","end"]].to_numpy()*1000-(ns//1000-3600000000))/1000
    assert len(gates)==len(pulses)+1 and not gates[-1][2] and all(g[2] for g in gates[:-1])
    fits={}
    rows=[]
    for a in ORIGINS:
        frame,fit=gate_check(np.array([g[:2] for g in gates[:-1]]),pulses,ret,a)
        fits[str(a)]=fit
        before=pd.read_csv(PRIOR/"pmt-comparison.csv").query("first_return_page==@a")
        for col in ("US","raw_start_delta_ms","raw_stop_delta_ms"):
            np.testing.assert_allclose(frame[col],before[col],atol=.001,rtol=0)
        rows.append(frame)
    save(out/"pages.csv",table)
    save(out/"pmt.csv",pd.concat(rows,ignore_index=True))
    save(out/"dark-intervals.csv",pd.DataFrame(gates,columns=["start_page","stop_page","complete"]))
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert stats=={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    report=clean(dict(start=start,finish=now(),recording=REC,code=code,clock=clock,feedback=results,
                      movie=info,fits=fits,files={p.name:digest(p) for p in out.iterdir()},
                      inputs={str(p):h for p,h in PINS.items()},raw={str(p):h for p,h in raw.items()},
                      command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_top_inputs","--destination",str(out)]))
    dump(out/"inputs.json",report)
    assert read(out/"inputs.json")==report
    print(report["finish"],digest(out/"inputs.json"),fits)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",required=True,type=Path)
    run(cli.parse_args().destination.resolve())
