"""Run the 20240910_02 startup checkpoint, keeping unsupported pages in the record.

Run as a module with a new --destination under Processed Data. Run 'movie'
then 'clock' then 'compare' in the same folder. Earlier stages are reopened
and hash checked. Only the final stage publishes the manifest.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter

from scripts.reviews.imaging_cue_coverage import read_row_maxima
from scripts.reviews.imaging_blanking import dark_intervals
from scripts.reviews.imaging_visit_comparison import DATA, ROOT, ph, read, rows, write_csv, dump, verify

REC = "20240910_02"
STEM = REC + "_delay_2p-1_mitfaMinusMinus,elavl3H2BGCaMP6f_6dpf"
PRIOR = DATA/"imaging-top-clock-origin-20261229-v1"
PIN = "2e2cf2425e22dbe2aa419c2ccf05c215a45675c011df9fa2bfa1e6733c43a72c"
FILES = ("camera", "tracking", "protocol", "feedback", "movie")
REVIEW = ROOT/"src/classical_conditioning/reviews/imaging_startup.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def input_set():
    old = verify(PRIOR, PIN)
    assert old["recording"] == REC and old["execution"]["exit_codes"] == [0]*4
    for name,pin in old["code"].items():
        assert ph(ROOT/name) == pin, name
    inputs = {Path(p):h for p,h in old["inputs"].items()}
    def single(end):
        path, = [p for p in inputs if p.name.lower().endswith(end)]
        return path
    paths = dict(zip(FILES, map(single, ("_cam.txt", "_mp tail tracking.txt", "_stim control.txt",
                                          "signalsfeedback.xls", "_green.tif")), strict=True))
    base = paths["movie"].parents[3]
    assert base.name == "2024 03_Delay 2-P 15 planes top part"
    imaging = base/"Neurons"/STEM/"Imaging"
    assert paths["movie"] == imaging/(STEM+"_green.tif")
    assert paths["feedback"] == imaging/"signalsfeedback.xls"
    for kind,ending in zip(FILES[:3], ("_cam.txt","_mp tail tracking.txt","_stim control.txt")):
        assert paths[kind] == base/"Tail"/(STEM+ending)
    for p,pin in inputs.items():
        if p not in paths.values():
            assert ph(p) == pin, p
    assert "20240910_03" in (imaging/"Settings.xml").read_text(encoding="utf-8-sig",errors="replace")
    return old, paths


def dependency(old, name, *members):
    folder = DATA/name
    assert ph(folder/"manifest.json") == old["inputs"][str(folder/"manifest.json")]
    m = read(folder/"manifest.json")
    for f in members:
        assert ph(folder/f) == m["files"][f], f
    return folder


def save_arrays(out, name, **arrays):
    with (out/name).open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(out/name, allow_pickle=False) as stored:
        assert set(stored.files) == set(arrays)
        for k,values in arrays.items():
            np.testing.assert_array_equal(stored[k], values)


def movie(out, old, paths):
    """Scan all physical TIFF headers and pixels once. Recheck all historical windows."""
    wfile = REC+"-windows.json"
    top = dependency(old, "imaging-top-visits-20261229-v1", wfile)
    cue = dependency(old, "imaging-top-cue-coverage-20261229-v1", "gate-check.csv", "row-maxima.npz")
    win = read(top/wfile)
    path = paths["movie"]
    assert win["recording"] == REC and Path(win["path"]) == path
    width,height = 625,398
    stride = 154+2*width*height
    pages,extra = divmod(path.stat().st_size-8,stride)
    assert extra == 0 and pages == win["n_pages"]
    with path.open("rb") as f:
        buf = f.read(8+30*stride)
    assert hashlib.sha256(buf).hexdigest() == read(PRIOR/"corroboration.json")["head_sha256"]
    maxima,digest = read_row_maxima(path,buf[:162],width,height,pages,win["windows"])
    assert digest == old["inputs"][str(path)]
    with np.load(cue/"row-maxima.npz") as prev:
        np.testing.assert_array_equal(maxima,prev["maxima"])
    frames = np.frombuffer(buf,">u2",offset=8).reshape(30,-1)[:,77:].reshape(-1,height,width).astype("uint16")
    with np.load(PRIOR/"startup-images.npz") as prev:
        np.testing.assert_array_equal(frames[:6],prev["pages"])
    period = read(PRIOR/"galvo.json")["mean_return_period_ms"]
    gates = dark_intervals(maxima,1,period)
    saved = rows(cue/"gate-check.csv")
    assert len(gates)==len(saved)
    for (lo,hi,complete),r in zip(gates,saved):
        assert abs(lo-float(r["start_page"]))<1e-6 and abs(hi-float(r["stop_page_exclusive"]))<1e-6
        assert complete == (r["complete"]=="True")
    write_csv(out/"dark-intervals.csv",[dict(start_page=x,stop_page=y,complete=bool(z)) for x,y,z in gates])
    save_arrays(out,"early-pages.npz",pages=frames)
    profile = frames[1].mean(axis=1)
    cuts = {}
    for w in (1,3,5,10,20):
        smoothed = np.convolve(profile,np.ones(w)/w,mode="valid")
        cuts[str(w)] = int(abs(smoothed[w:]-smoothed[:-w]).argmax()+w)
    similarities = {}
    for sigma in (0,2):
        x = gaussian_filter(frames.astype(float),(0,sigma,sigma))
        ref = x[9:30].mean(axis=0).ravel()
        similarities[str(sigma)] = [float(np.corrcoef(f.ravel(),ref)[0,1]) for f in x[:6]]
    return dict(pages=pages,width=width,height=height,stride=stride,first_pixel=162,
                wraps=[i+1 for i in range(1,pages) if (162+i*stride)//2**32 != (162+(i-1)*stride)//2**32],
                windows=len(win["windows"]),raw_sha256=digest,step_rows=cuts,
                similarity=similarities,period_for_gate_detection_ms=period,
                complete=sum(bool(g[2]) for g in gates),clipped=sum(not g[2] for g in gates))


def verify_stage(out, name, code):
    report = read(out/(name+".json"))
    assert report["stage"] == name and report["recording"] == REC and report["readback"]
    assert all(code[k]==v for k,v in report["code"].items())
    for k,v in report["files"].items():
        assert ph(out/k) == v
    return report["results"]


def run(stage, out):
    if not __debug__ or Path.cwd().resolve()!=ROOT or out.parent!=DATA or not re.fullmatch(
            "imaging-top-startup-20240910-02-[0-9]{8}-v[0-9]+",out.name):
        raise ValueError("Run from Analysis with checks enabled and a fresh pilot destination")
    start = now()
    old,paths = input_set()
    scripts = ["imaging_startup","imaging_cue_coverage","imaging_blanking","imaging_origin",
               "imaging_feedback","imaging_visit_comparison"]
    code = {**old["code"], **{f"scripts/reviews/{s}.py":ph(ROOT/f"scripts/reviews/{s}.py") for s in scripts}}
    if stage!="movie":
        from classical_conditioning.reviews.imaging_startup import behavior, compare
        code[REVIEW.relative_to(ROOT).as_posix()]=ph(REVIEW)
    if stage=="movie":
        out.mkdir()
    assert out.is_dir() and not (out/"manifest.json").exists() and not (out/(stage+".json")).exists()
    before = {p.name:ph(p) for p in out.iterdir()}
    stats = {k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()}
    if stage=="movie":
        result = movie(out,old,paths)
    else:
        info = verify_stage(out,"movie",code)
        if stage=="clock":
            result = behavior(out,old,paths,PRIOR)
        else:
            clock = verify_stage(out,"clock",code)
            result = compare(out,old,paths,PRIOR,info,clock)
    assert stats == {k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()}
    assert all(ph(ROOT/p)==v for p,v in code.items())
    assert all(ph(out/p)==v for p,v in before.items())
    cmd = [sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_startup",stage,"--destination",str(out)]
    report = dict(stage=stage,recording=REC,command=cmd,start=start,finish=now(),code=code,readback=True,
                  files={p.name:ph(p) for p in out.iterdir() if p.name not in before},results=result)
    dump(out/(stage+".json"),json.loads(json.dumps(report,allow_nan=False)))
    verify_stage(out,stage,code)
    print(stage,start,now(),result,flush=True)
    if stage=="compare":
        for path in (Path(__file__), REVIEW):
            with (out/(path.parent.name+"-"+("cli" if path==Path(__file__) else "library")+".py.txt")).open("xb") as f:
                f.write(path.read_bytes())
        records = [read(out/(s+".json")) for s in ("movie","clock","compare")]
        manifest = dict(recording=REC,stem=STEM,chat=os.getenv("CODEX_THREAD_ID"),run=out.name,
            status="Review only. Preserve alternatives and unknown behavior support. No adopted phase, exclusions or response estimates.",
            inputs={str(PRIOR):PIN},raw={str(p):old["inputs"][str(p)] for p in paths.values()},
            metadata="Settings.xml names 20240910_03. Excluded from the timing evidence.",
            code=code,execution=dict(start=records[0]["start"],finish=now(),commands=[r["command"] for r in records],
                head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),readback="passed",
                python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
            files={p.name:ph(p) for p in out.iterdir()})
        dump(out/"manifest.json",manifest)
        pin = ph(out/"manifest.json")
        print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["movie","clock","compare"])
    cli.add_argument("--destination",required=True,type=Path)
    args = cli.parse_args()
    run(args.stage,args.destination.resolve())
