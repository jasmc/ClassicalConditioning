"""Recompute the native and 700 Hz behavior clocks before the imaging join."""
import argparse
from pathlib import Path
import sys

from classical_conditioning.reviews.imaging_startup import behavior, compare
from scripts.reviews.imaging_startup import input_set, now, PRIOR
from scripts.reviews.imaging_trial_replay import sources
from scripts.reviews.imaging_cue_trace import START, ROOT, DATA, read, dump, digest, verify, clean

DEST = DATA/"imaging-top-recording-20240910-02-20261230-v01"


def run(out):
    start=now()
    assert __debug__ and out==DEST.resolve() and not out.exists()
    parent=sources()
    previous=verify(START,parent["inputs"][str(START)])
    old,paths=input_set()
    # Startup used ceil at exact boundaries. Pin the later slot version using searchsorted,
    # and demand identical saved page IDs on this recording.
    assert {k for k,h in previous["code"].items() if digest(ROOT/k)!=h}=={
        "src/classical_conditioning/reviews/imaging_startup.py"}
    code={**previous["code"],**old["code"],**parent["code"],
          Path(__file__).relative_to(ROOT).as_posix():digest(Path(__file__))}
    assert all(digest(ROOT/k)==h for k,h in code.items())
    stats={k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()}
    out.mkdir()
    clock=behavior(out,old,paths,PRIOR)
    assert clock==read(START/"clock.json")["results"]
    print("Behavior checked",clock["edge_count"],flush=True)
    gates="dark-intervals.csv"
    with (out/gates).open("xb") as f:
        f.write((START/gates).read_bytes())
    result=compare(out,old,paths,PRIOR,read(START/"movie.json")["results"],clock)
    assert clean(result)==read(START/"compare.json")["results"]
    files={p.name:digest(p) for p in out.iterdir()}
    assert all(v==digest(START/k) for k,v in files.items())
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert stats=={k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()}
    report=dict(code=code,start=start,finish=now(),clock=clock,files=files,
        raw={str(p):old["inputs"][str(p)] for p in paths.values()},
        checks="Native IDs, grid IDs, raw tracking support, feedback, archived and candidate clocks",
        gates="Copied from verified startup scan. Recheck against the full movie at the next stage.",
        command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_recording_inputs","--destination",str(out)])
    dump(out/"inputs.json",report)
    assert read(out/"inputs.json")==report
    print(report["finish"],files,digest(out/"inputs.json"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",required=True,type=Path)
    run(cli.parse_args().destination.resolve())
