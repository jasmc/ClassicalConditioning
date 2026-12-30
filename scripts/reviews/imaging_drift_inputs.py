"""Bind full movies to the two completed clock runs and hash the CS 35–44 regions."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from scripts.reviews.imaging_visit_comparison import DATA, ROOT, now, verify, read, dump, ph

OUT = DATA/"imaging-top-drift-20240910-20261230-v01"
SESSIONS = {
    "20240910_02": (DATA/"imaging-top-recording-20240910-02-20261230-v01", "612d6cf4c3b0b15f0413045daddafbd409a7490219e66c0d056f4f93bab75a9b"),
    "20240910_03": (DATA/"imaging-top-recording-20240910-03-20261230-v01", "b77e9e8fbf91fdd3dca4afce8a50a5518685ee10eda57a27a6e5d11d9579072b"),
}
FINE = {"20240910_02":"0ed0bec3847b9234c25029a8d4c9ddaeca5179c1826c49afa1a0dce0223fbc71",
        "20240910_03":"e86bdcec9d5fa255fde43477e27a1c95d71c6b1b021e07a66bd8b58690917a33"}
TOP = DATA/"imaging-top-visits-20261229-v1"
TOP_SHA = "b26493bfb1d38abe09203f0ada091ef54a94b97382c8805693bfcdc269afac45"
SETTINGS = DATA/"imaging-raw-settings-20261229-v1"
SETTINGS_SHA = "3ecfc0acf5baf502129f96457f7f8c79a1cbbf545db8fa3d1ab1b6b90cd52f4b"
LEGACY = {
    "I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/C#/twoPhoton/StimControl.xaml.cs": "3cadabef0414faa53555b60b0a923f7be53492ab728cb06738452fecfa304fbe",
    "I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/C#/twoPhoton/twoPhoton/StimControl.xaml.cs": "6ad3e2e5ad96b320bcb464370eb0524e54597470a4ed50cef1cd6703b43e20e6",
    "I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/Python/my_functions.py": "d7337cc86405a197dabca127b83001f9b81de3e4bf7a7d2727985361db9335a4",
    "I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/Python/Image several planes.py": "f7bf611cb0aeb82f8198e68457cc2a00c65a81f2b30b83d0db55cd0c2e1cda5e",
    "I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/ToRunExperiments_2 P imaging with behavioral tracking experiments/Repos to run 2 P imaging with behavioral tracking experiments/2Photon/Python/my_parameters.py": "7b43b3e9aec3fdc5ebb271957caf1e7e733e6f49c3e31e2ea837b3b35942028c"
}
STRIDE = 497654
FIRST, LAST = 10831, 13400


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    inputs = {str(TOP):TOP_SHA,str(SETTINGS):SETTINGS_SHA}
    settings=verify(SETTINGS,SETTINGS_SHA)
    verify(TOP,TOP_SHA)
    for k,h in LEGACY.items():
        p=Path(k)
        assert ph(p)==h
        if p.suffix==".cs" or p.name=="Image several planes.py":
            assert settings["inputs"][str(p)]==h
    rows={}
    for rec,(src,pin) in SESSIONS.items():
        m=verify(src,pin)
        assert m["recording"]==rec and m["execution"]["readback"]=="passed"
        assert m["inputs"][str(TOP)]==TOP_SHA
        assert all(ph(ROOT/k)==v for k,v in m["code"].items())
        inputs[str(src)]=pin
        raw={Path(p):v for p,v in m["raw"].items()}
        movie,=[p for p in raw if p.name.endswith("_green.tif")]
        stack,=[p for p in raw if p.name=="Anatomical stack 1 binned and filtered.tif"]
        assert movie.name.startswith(rec+"_") and stack.parent.name.startswith(rec+"_")
        fine=stack.with_name("Anatomical stack 1.tif")
        raw[fine]=FINE[rec]
        schedule,=[p for p in raw if p.drive.upper()=="D:" and p.name.startswith("Delay 2P multiple")]
        stim,=[p for p in raw if p.name.endswith("stim control.txt")]
        used=[movie,stack,fine,schedule,stim,movie.parent/"Where is the plane.txt",movie.parent/"Drift correction log.txt"]
        assert all(ph(p)==raw[p] for p in used if p!=movie)
        for p in used[-2:]:
            duplicate=stack.parent/p.name
            if duplicate!=p and duplicate.is_file():
                assert ph(duplicate)==raw[p]
                raw[duplicate]=raw[p]
                used.append(duplicate)
        rows[rec]=dict(movie=str(movie),fine=str(fine),stack=str(stack),schedule=str(schedule),stim=str(stim),
                       raw={str(p):raw[p] for p in used},pages=read(src/"result.json")["pages"])
    return inputs,rows


def scan(row):
    # Hash the complete movie and retained region in the same pass.
    p=Path(row["movie"])
    start=8+(FIRST-1)*STRIDE
    stop=8+LAST*STRIDE
    assert stop<p.stat().st_size==8+row["pages"]*STRIDE
    h=hashlib.sha256()
    block=hashlib.sha256()
    pos=0
    with p.open("rb") as f:
        while buf:=f.read(8*1024**2):
            h.update(buf)
            next_pos=pos+len(buf)
            if pos<stop and next_pos>start:
                block.update(buf[max(0,start-pos):stop-pos])
            pos=next_pos
    assert pos==p.stat().st_size and h.hexdigest()==row["raw"][str(p)]
    return dict(first=FIRST,last=LAST,region_sha256=block.hexdigest(),movie_bytes=pos)


def run(dest):
    assert __debug__ and ROOT==Path.cwd().resolve() and dest.resolve()==OUT and not dest.exists()
    started=now()
    source=ph(Path(__file__))
    inputs,rows=sources()
    print(now(),"verified both sessions and legacy sources",flush=True)
    for rec,row in rows.items():
        row.update(scan(row))
        print(now(),rec,row["movie_bytes"],flush=True)
    assert source==ph(Path(__file__))
    data=dict(start=started,finish=now(),chat=os.getenv("CODEX_THREAD_ID"),inputs=inputs,raw=rows,
              code={Path(__file__).relative_to(ROOT).as_posix():source},legacy=LEGACY,
              head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_drift_inputs",*sys.argv[1:]])
    dest.mkdir()
    dump(dest/"inputs.json",data)
    print(ph(dest/"inputs.json"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination)
