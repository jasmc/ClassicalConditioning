"""CA8 pilot, descriptive image comparison at native sampling. No cell assignments."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import subprocess
import sys

import numpy as np
from scipy import fft, ndimage
import scipy

from scripts.reviews.imaging_ca8_planes import (
    CA, DATA, H, W, ROOT, REC, STRIDE, OUT as PILOT, anatomy, inputs, ph, read, rows, select,
)

STUDY = ROOT.parent/"Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference"
ATLAS = STUDY/"recording-atlas-20261229-v01"
OUT = DATA/"imaging-ca8-visit-comparison-20241015-01-20261229-v1"
CAT = DATA/"fish-experiment-memberships-20261229-v03"
ORDER = (1, 2, 11, 3)
MARGIN = 60
PILOT_SHA = "b009f371da5f9da61a78f11cdef5864b29b72d4ed8c9dd9781cf0b3681860f11"
CAT_SHA = "1e0fb77c01f4641ac59a241a605cac7ae884223445120fa9c405f3d177a7ed65"


def now():
    return datetime.now(timezone.utc).isoformat()


def verify(path, pin):
    assert ph(path/"manifest.json") == pin
    m = read(path/"manifest.json")
    assert all(ph(path/file) == sha for file, sha in m["files"].items())
    return m


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, indent=2, ensure_ascii=False)
    assert read(path) == obj


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    assert len(rows(path)) == len(records)


def band(a):
    x = np.minimum(a, np.percentile(a, 99.5)).astype("f8")
    return ndimage.gaussian_filter(x, 2)-ndimage.gaussian_filter(x, 14)


def crop(x, dy=0, dx=0, margin=MARGIN):
    if max(abs(dy), abs(dx)) > margin:
        raise ValueError("Shift beyond common image support")
    return x[margin+dy:x.shape[0]-margin+dy, margin+dx:x.shape[1]-margin+dx]


def corr(a, b):
    x, y = a-a.mean(), b-b.mean()
    return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))


class Search:
    """Linear, valid normalized correlation. Sample the query at (y+dy, x+dx)."""
    def __init__(self, query, margin=MARGIN):
        self.margin = margin
        self.x = query
        h, w = crop(query, margin=margin).shape
        def sums(a):
            p = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            return p[h:, w:]-p[:-h, w:]-p[h:, :-w]+p[:-h, :-w]
        self.scale = np.sqrt(np.maximum(0, sums(query**2)-sums(query)**2/(h*w)))
        if np.any(self.scale == 0):
            raise ValueError("No contrast")
        self.ft = fft.rfft2(query)

    def peak(self, target):
        ref = crop(target, margin=self.margin)
        y = ref-ref.mean()
        size = 2*self.margin+1
        spec = fft.rfft2(y, s=self.x.shape)
        block = fft.irfft2(self.ft*spec.conj(), s=self.x.shape)[:size, :size]
        scores = block/(np.sqrt(np.sum(y*y))*self.scale)
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        dy, dx = int(i-self.margin), int(j-self.margin)
        check = corr(crop(self.x, dy, dx, self.margin), ref)
        assert abs(check-scores[i, j]) < 1e-8
        return check, dy, dx


def sources():
    pilot = verify(PILOT, PILOT_SHA)
    assert all(ph(ROOT/p)==v for p, v in pilot["code"].items())
    assert pilot["execution"]["test_exit"] == 0
    catalog = verify(CAT, CAT_SHA)
    assert catalog["execution"]["saved_readback"] == "passed"
    files, _ = inputs()
    assert ph(files["anatomy"]) == read(PILOT/"extraction.json")["inputs"][str(files["anatomy"])]
    ref = anatomy(files["anatomy"].read_bytes())
    assert ref.shape == (88, H, W)
    metadata = {int(r["cs"]):r for r in rows(PILOT/"cue-depths.csv")}
    gates = {int(r["CS"]):r for r in select("cue-coverage.csv")}
    windows = {z["id"]:z for z in read(CA/f"{REC}-windows.json")["windows"] if z["kind"] == "CS"}
    images = {}
    evidence = []
    with files["movie"].open("rb") as f:
        for cs, item in metadata.items():
            if not item["slot"] or int(item["slot"]) not in ORDER:
                continue
            w = windows[cs]
            assert not w["bad_header"]
            n = w["last"]-w["start"]+1
            f.seek(8+(w["start"]-1)*STRIDE)
            buf = f.read(STRIDE*n)
            assert hashlib.sha256(buf).hexdigest() == w["sha256"]
            pages = np.array(list(map(int, gates[cs]["clear_pages"].split())))
            assert len(pages)==int(item["clear_count"]) and w["start"]<=min(pages)<=max(pages)<=w["last"]
            data = np.frombuffer(buf, ">u2").reshape(n, -1)[:, 77:].reshape(-1, H, W)
            images[cs] = data[pages-w["start"]].mean(0)
            evidence.append(dict(cs=cs, first=w["start"], last=w["last"], clear=gates[cs]["clear_pages"],
                                 sha256=w["sha256"], prior_flag=item["evidence"]))
    assert len(images)==16
    return ref, metadata, images, evidence


def calculate():
    ref, meta, images, evidence = sources()
    banded = [band(z) for z in ref]
    curves = {}
    by_cue = []
    scores = []
    for cs, img in images.items():
        matcher = Search(band(img))
        curve = [matcher.peak(z) for z in banded]
        curves[cs] = curve
        best = int(np.argmax([q[0] for q in curve]))
        for z, (score, dy, dx) in enumerate(curve):
            scores.append(dict(cs=cs, stack_index=z, ncc=score, dy=dy, dx=dx))
        by_cue.append(dict(cs=cs, visit=int(meta[cs]["slot"]), phase=meta[cs]["phase"],
                           prior=int(meta[cs]["stack_index"]), alternate=int(meta[cs]["all_clear_raw_index"])-3,
                           native=best, ncc=curve[best][0], previous_flag=meta[cs]["evidence"]))
    bins = {}
    summary = []
    for slot in ORDER:
        for sweep in (1, 2):
            cue = sorted(k for k in images if int(meta[k]["slot"])==slot and meta[k]["phase"]==f"pass {sweep}")
            assert len(cue)==2
            s = np.mean([[q[0] for q in curves[cs]] for cs in cue], 0)
            best = int(s.argmax())
            shifts = [curves[cs][best][1:] for cs in cue]
            aligned = [crop(images[cs], *shift) for cs, shift in zip(cue, shifts)]
            assert all(max(map(abs, shift)) < MARGIN for shift in shifts)
            bins[slot, sweep] = dict(mean=np.mean(aligned, axis=0), ref=crop(ref[best]),
                                     original=np.mean([images[k] for k in cue], axis=0),
                                     fields=aligned, z=best, cues=cue, scores=s)
            summary.append(dict(recording=REC, visit=slot, sweep=sweep,
                                planned_um=int(meta[cue[0]]["planned_um"]), cs1=cue[0], cs2=cue[1],
                                clear1=int(meta[cue[0]]["clear_count"]), clear2=int(meta[cue[1]]["clear_count"]),
                                prior1=int(meta[cue[0]]["stack_index"]), prior2=int(meta[cue[1]]["stack_index"]),
                                best=best, raw=best+3, peak=float(s[best]),
                                other_gap=float(s[best]-max(s[np.abs(np.arange(88)-best)>1])),
                                dy1=shifts[0][0], dx1=shifts[0][1], dy2=shifts[1][0], dx2=shifts[1][1],
                                within=corr(*map(band, aligned))))
    pairwise = []
    with np.load(PILOT/"matching.npz") as npz:
        across = npz["across"]
    for a,b in [((j,1),(j,2)) for j in ORDER]+[((2,i),(11,i)) for i in (1,2)]:
        u,v = bins[a], bins[b]
        x,y = band(u["original"]), band(v["original"])
        score, dy, dx = Search(y).peak(x)
        row = dict(visit_a=a[0], pass_a=a[1], visit_b=b[0], pass_b=b[1],
                   zero_xy=corr(crop(x),crop(y)), best_xy=score, dy=dy, dx=dx,
                   aligned_to_stack=corr(band(u["mean"]),band(v["mean"])),
                   anatomical_slices=corr(band(u["ref"]),band(v["ref"])),
                   index_a=u["z"], index_b=v["z"], previous_ncc=None, previous_rank=None, previous_best=None)
        if a[0]==b[0]:
            old = across[a[0]-1]
            row.update(previous_ncc=float(old[b[0]-1]), previous_rank=int(1+(old>old[b[0]-1]).sum()),
                       previous_best=int(old.argmax()+1))
        pairwise.append(row)
    arrays = {}
    for key in ("mean","ref","fields","scores"):
        arrays[key] = np.stack([r[key] for r in bins.values()])
    return dict(windows=evidence, scores=scores, cues=by_cue, visits=summary, pairs=pairwise), arrays


def run():
    start = now()
    data, arrays = calculate()
    assert not OUT.exists()
    OUT.mkdir()
    for name, records in data.items():
        write_csv(OUT/f"{name}.csv", records)
    with (OUT/"display.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    with np.load(OUT/"display.npz") as check:
        assert all(np.array_equal(a,check[k]) for k,a in arrays.items())
    src = Path(__file__)
    (OUT/"producer.py.txt").write_bytes(src.read_bytes())
    files = {f.name:ph(f) for f in OUT.iterdir()}
    dump(OUT/"manifest.json",dict(chat=os.getenv("CODEX_THREAD_ID"), run=OUT.name,
        scope="One CA8 fish, selected visits only. Descriptive spatial correspondence. No tracked cells.",
        inputs={PILOT.name:PILOT_SHA, CAT.name:CAT_SHA, CA.name:ph(CA/"manifest.json")},
        execution=dict(start=start,finish=now(), command=[sys.executable,"-B","-X","utf8",*sys.argv],
                       version=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                       head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                       readback="passed", independent_dot_products=len(data["scores"])),
        code={f:ph(ROOT/f) for f in ("scripts/reviews/imaging_visit_comparison.py",
             "scripts/reviews/imaging_ca8_planes.py","scripts/reviews/imaging_cue_coverage.py")},
        files=files))
    print(ph(OUT/"manifest.json"))
    for name in ("visits","pairs"):
        print((OUT/(name+".csv")).read_text())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this review")
    run()
