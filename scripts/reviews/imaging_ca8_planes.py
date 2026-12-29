"""Read-only, exploratory reconstruction for 20241015_01. Run extract then analyze.

The movie is checked byte for byte against the prior full scan. All page numbers
are 1-based, anatomical array indices 0-based. No depth is a motor readback.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from scipy import ndimage, signal
import scipy

from scripts.reviews.imaging_catalogue import DATA, ROOT, digest, read, rows
from scripts.reviews.imaging_visits import match_depth
from scripts.reviews.imaging_cue_coverage import gate_mask, page_intervals

REC = "20241015_01"
CAT = DATA / "fish-experiment-memberships-20261229-v02"
CA = DATA / "imaging-ca8-clock-origin-20261229-v1"
OUT = DATA / "imaging-ca8-planes-20241015-01-20261229-v1"
PINS = {CAT: "f9e14fe8f4e8922de6bfd32f4d75f9bb878f7ff6943f758e93edbd50a8afc7c0",
        CA: "2b6c739a34ffc6088116b12b08294631ebd4f3786ddd9f7b0001e19afeb8dfad"}
H, W, N = 614, 350, 25789
STRIDE = 154 + H*W*2
CONTROLLER = Path("I:/My Drive/PhD/WIP_Joaquim's legacy/HowToExperiments/"
                  "ToRunExperiments_2 P imaging with behavioral tracking experiments/"
                  "Repos to run 2 P imaging with behavioral tracking experiments/2Photon")
REV = "4cefa245778fe5a9a798c88b61d8962c1d1b9cab"


def now():
    return datetime.now(timezone.utc).isoformat()


def ph(path):
    return digest(path.read_bytes())


def save(name, value):
    with (OUT/name).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    assert read(OUT/name) == value


def table(name, data):
    with (OUT/name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    assert len(rows(OUT/name)) == len(data)


def inputs():
    for path, pin in PINS.items():
        assert ph(path/"manifest.json") == pin
        m = read(path/"manifest.json")
        assert all(ph(path/file) == sha for file, sha in m["files"].items())
    assert m["execution"]["exit_codes"] == [0]*8
    for p, sha in m["code"].items():
        if Path(p).name in ("imaging_visits.py", "imaging_cue_coverage.py"):
            assert ph(ROOT/p) == sha
    def entry(name):
        r, = [r for r in rows(CAT/f"imaging-{name}.tsv") if r["Recording"] == REC]
        return r
    s, p = entry("sources"), entry("protocols")
    assert s["Fish key"] == p["Fish key"] and s["Source scope"] == "Main"
    assert p["Template IDs"] == "101" and s["Catalog evidence"] == "Both paths"
    root = Path(s["Acquisition folder"])
    files = dict(movie=Path(s["Green TIFF"]), planes=Path(s["Plane log"]),
                 drift=root/"Drift correction log.txt", stim=Path(s["Stimulus log"]),
                 protocol=Path(p["Best file for comparison"]), xml=Path(s["Settings XML"]),
                 anatomy_xml=root/"Anatomical stack 1"/"Settings.xml",
                 anatomy=root/"Anatomical stack 1.tif", binned=root/"Anatomical stack 1 binned and filtered.tif")
    assert ph(files["stim"]) == read(CA/"behavior.json")["files"][str(files["stim"])]
    assert files["movie"] == Path(read(CA/"pilot-scan.json")["source"])
    return files, p


def anatomy(buf):
    """Single-strip, uncompressed float64 anatomy as in the top visit check."""
    assert buf[:4] == b"II*\0"
    pos = struct.unpack_from("<I", buf, 4)[0]
    stack, seen = [], set()
    while pos:
        assert pos not in seen
        seen.add(pos)
        n = struct.unpack_from("<H", buf, pos)[0]
        tags = {t: v for t, _, count, v in struct.iter_unpack("<HHII", buf[pos+2:pos+2+n*12]) if count == 1}
        assert (tags[256], tags[257], tags[258], tags[259], tags[339], tags[279]) == (W, H, 64, 1, 3, W*H*8)
        stack.append(np.frombuffer(buf, "<f8", H*W, tags[273]).reshape(H, W))
        pos = struct.unpack_from("<I", buf, pos+2+n*12)[0]
    return np.stack(stack)


def reference(files):
    full, small = [anatomy(files[k].read_bytes()) for k in ("anatomy", "binned")]
    assert len(full) == 88 and len(small) == 28
    paths = sorted(files["anatomy_xml"].parent.glob("*.tif"))
    assert len(paths) == 95
    records = []
    for i, p in enumerate(paths):
        assert p.stem.endswith(f"green{i:05d}")
        raw = p.read_bytes()
        assert raw[:4] == b"MM\0*" and len(raw) == 778 + 5*H*W*2
        pos = struct.unpack_from(">I", raw, 4)[0]
        frames = []
        for j in range(5):
            n = struct.unpack_from(">H", raw, pos)[0]
            tags = {t: v for t, _, _, v in struct.iter_unpack(">HHII", raw[pos+2:pos+2+12*n])}
            assert (tags[256], tags[257], tags[273], tags[279]) == (W, H, 778+j*H*W*2, H*W*2)
            frames.append(np.frombuffer(raw, ">u2", H*W, tags[273]).reshape(H, W))
            pos = struct.unpack_from(">I", raw, pos+2+12*n)[0]
        idx = i-3
        if 0 <= idx < len(full):
            assert np.array_equal(np.mean(frames, axis=0), full[idx]), i
        records.append(dict(raw_index=i, file=str(p), sha256=digest(raw),
                            saved_index=idx if 0 <= idx < 88 else None,
                            binned_index=idx//3 if 0 <= idx < 84 else None))
    for j in range(28):
        z = full[j*3:j*3+3].mean(0).astype("f4")
        assert np.array_equal(ndimage.median_filter(z, size=3), small[j]), j
    return full, small.astype("f4"), records


def stable_indices(images):
    """Reproduce 4cefa24 my_functions.py 100–153 in reverse page order."""
    means = images.mean(1).mean(1)
    good = np.abs(means / means.mean() - 1) < .06
    good[:3] = good[-3:] = False
    run = 0
    for i, flag in enumerate(good[::-1]):
        run = run+1 if flag else 0
        if run == 42:
            return np.arange(len(good)-i, len(good)-i+40)
    raise ValueError("No matching 42-frame run")


def corr_map(ref, image):
    """Normalized sliding correlation, independent SciPy replay of TM_CCOEFF_NORMED."""
    x = image[30:-30, 17:-17].astype(float)
    x -= x.mean()
    h, w = x.shape
    def box(a):
        s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return s[h:, w:]-s[h:, :-w]-s[:-h, w:]+s[:-h, :-w]
    z = ref.astype(float)
    norm = np.sqrt((box(z*z)-box(z)**2/x.size)*np.sum(x*x))
    return signal.fftconvolve(z, x[::-1, ::-1], mode="valid") / norm


def match_legacy(images, stack, prev, wide=False):
    ix = stable_indices(images)
    avg = ndimage.median_filter(images[ix].mean(0).astype("f4"), size=3)
    a, b = (0, len(stack)) if prev is None else (max(prev-5, 0), min(prev+6, len(stack)))
    first, last = (0, len(stack)) if wide else (a, b)
    maps = np.stack([corr_map(r, avg) for r in stack[first:last]])
    scores = maps.max(axis=(1, 2))
    peak = int(np.argmax(scores[a-first:b-first]))+a
    local = maps[peak-first]
    xy = tuple(int(np.argmax(l)) for l in local[:2])
    unconstrained = int(np.argmax(scores))+first
    return peak, xy, ix, float(local.max()), unconstrained, float(scores.max())


def replay(files, stack):
    logs = {}
    for key in ("planes", "drift"):
        logs[key] = [(n, int(a), int(b), c) for n, line in enumerate(files[key].read_text().splitlines(), 1)
                     if len(fields := line.split("\t")) == 3 for a, b, c in [fields] if a.isdigit()]
    assert len(logs["planes"]) == len(logs["drift"]) == 39
    prev = corrected = None
    data = []
    with files["movie"].open("rb") as f:
        for (line, pg, z, xy), (dline, other, dz, move) in zip(logs["planes"], logs["drift"]):
            assert (pg, z) == (other, dz)
            f.seek(8+(pg-80)*STRIDE)
            buf = f.read(79*STRIDE)
            def view(offset):
                return np.frombuffer(buf, ">u2").reshape(79, -1)[::-1, offset:offset+H*W].reshape(79, H, W)
            prev, oldxy, ix, score, broad, broad_score = match_legacy(view(74), stack, prev, True)
            corrected = match_legacy(view(77), stack, corrected)[0]
            request = int(np.clip((z-13)*3, -5, 5))
            assert abs(float(move)*1000-request) < .00001
            data.append(dict(plane_line=line, drift_line=dline, page_count=pg, logged_bin=z,
                             xy_text=xy, request_um=request, first_page=pg-1-int(ix[-1]),
                             last_page=pg-1-int(ix[0]), legacy_bin=prev, legacy_xy=str(oldxy),
                             legacy_score=score, full_search_bin=broad, full_search_score=broad_score,
                             tag_offset_bin=corrected))
    return data


def spatial(x, factor):
    h, w = H//factor, W//factor
    return x[..., :h*factor, :w*factor].reshape(*x.shape[:-2], h, factor, w, factor).mean((-3, -1))


def bounded(images):
    return np.minimum(images, np.percentile(images, 99.5, axis=(-1, -2), keepdims=True))


def select(name):
    return [r for r in rows(CA/name) if r["recording"] == REC]


def movie(path, clear):
    """Use the verified LabVIEW layout. Keep thumbnail rasters only in memory."""
    assert path.stat().st_size == 8+N*STRIDE
    small = np.empty((N, H//6, W//6), dtype="f4")
    chosen = {}
    sha = hashlib.sha256()
    pages = set(int(i) for group in clear for i in group)
    with path.open("rb") as f:
        sha.update(f.read(8))
        for i in range(0, N, 64):
            n = min(64, N-i)
            buf = f.read(n*STRIDE)
            sha.update(buf)
            x = np.frombuffer(buf, ">u2").reshape(n, -1)[:, 77:].reshape(-1, H, W)
            small[i:i+n] = spatial(x, 6)
            for k, image in enumerate(x, i+1):
                if k in pages:
                    chosen[k] = spatial(image, 3).astype("f4")
    assert sha.hexdigest() == read(CA/"pilot-scan.json")["movie_sha256"]
    return small, chosen, sha.hexdigest()


def extract():
    start = now()
    files, _ = inputs()
    hashes = {str(v): ph(v) for k, v in files.items() if k != "movie"}
    code = {}
    for p in ("0.0.13_Protocol maker_2P multiple planes.py", "Image several planes.py", "my_parameters.py", "my_functions.py",
              "C#/twoPhoton/twoPhoton/StimControl.xaml.cs"):
        raw = subprocess.check_output(["git", "-c", "core.fsmonitor=false", "-C", CONTROLLER, "show", f"{REV}:{p}"])
        code[p] = digest(raw)
    full, stack, raw = reference(files)
    print("Anatomy matched", len(raw), flush=True)
    data = replay(files, stack)
    print("Drift rows", len(data), flush=True)
    clear = [list(map(int, c["clear_pages"].split())) for c in select("cue-coverage.csv")]
    assert len(clear) == 74 and sum(map(len, clear)) == 1435
    gates = [(float(r["start_page"]), float(r["stop_page_exclusive"]), r["complete"] == "True")
             for r in rows(CA/"pilot-gates.csv")]
    mask = gate_mask(N, gates)
    assert not any(mask[p-1] for group in clear for p in group)
    small, chosen, sha = movie(files["movie"], clear)
    hashes[str(files["movie"])] = sha
    print("Movie verified", sha, flush=True)
    # Use the first and last six clear pages, separated into three-page means.
    parts = np.array([[np.mean([chosen[j] for j in group], axis=0)
                       for group in (p[:3], p[3:6], p[-6:-3], p[-3:])] for p in clear])
    ref3 = spatial(full, 3)
    batch = parts.reshape(-1, *ref3.shape[1:])
    arrays = {}
    for which, radius, clip in (("primary", 30, True), ("narrow", 12, True), ("plain", 30, False)):
        img, ref = (bounded(batch), bounded(ref3)) if clip else (batch, ref3)
        score, shift = match_depth(img, ref, radius=radius, fine=1.1 if clip else .7, coarse=5 if clip else 3.2)
        arrays[which] = score.reshape(74, 4, 88)
        arrays[which+"_shift"] = shift.reshape(74, 4, 88, 2)
    averaged = np.array([np.mean([chosen[j] for j in p], axis=0) for p in clear])
    ii = [np.arange(k, k+30) for k in (4, 44)]
    for num, keys in enumerate(ii, 1):
        arrays[f"repeat{num}"] = match_depth(bounded(averaged[keys[1::2]]), bounded(averaged[keys[::2]]),
                                                 radius=30, fine=1.1, coarse=5)[0]
    pairs = [bounded((averaged[k[::2]]+averaged[k[1::2]])/2) for k in ii]
    arrays["across"] = match_depth(*pairs, radius=30, fine=1.1, coarse=5)[0]
    print("Cue matching complete", flush=True)
    # Match the entire session on a separate fixed time grid, without using the protocol.
    starts = np.arange(0, N-5, 6)
    valid = starts[~mask[:len(starts)*6].reshape(-1, 6).any(1)]
    blocks = np.array([small[i:i+6].mean(0) for i in valid])
    keep = np.ptp(blocks, axis=(1, 2)) > 0
    valid = valid[keep]
    scores, shifts = match_depth(bounded(blocks[keep]), bounded(spatial(full, 6)),
                                 radius=14, fine=.65, coarse=2.5, chunk=12)
    # Pooled before/after differences around every possible change boundary.
    # Suppress local mean and scale differences. Do not bridge a masked page.
    def normalize(x):
        diff = ndimage.gaussian_filter(x, (0, .65, .65))-ndimage.gaussian_filter(x, (0, 2.5, 2.5))
        diff = diff.reshape(len(x), -1)
        return diff/np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), .001)
    change = np.full(N, np.nan)
    for i in range(6, N-5, 256):
        stop = min(N-5, i+256)
        x = small[i-6:stop+5]
        cum = np.concatenate([np.zeros_like(x[:1]), x.cumsum(0)], axis=0)
        av = normalize(cum[6:]-cum[:-6])
        change[i:stop] = 1-(av[:-6]*av[6:]).sum(1)
    change[np.convolve(mask.astype(int), np.ones(12), mode="same") > 0] = np.nan
    assert all(ph(v) == hashes[str(v)] for k, v in files.items() if k != "movie")
    OUT.mkdir()
    table("anatomy.csv", raw)
    table("drift-replay.csv", data)
    with (OUT/"matching.npz").open("xb") as f:
        np.savez_compressed(f, starts=valid+1, scores=scores, shifts=shifts, change=change, **arrays)
    save("extraction.json", dict(start=start, finish=now(), inputs=hashes, controller=code,
                                 revision=REV, location=str(CONTROLLER), versions=[np.__version__, scipy.__version__],
                                 command=sys.argv, upstream={p.name:v for p,v in PINS.items()},
                                 extraction_code=digest(Path(__file__).read_bytes().split(b"# SECOND STAGE")[0]),
                                 files={f.name:ph(f) for f in OUT.iterdir()}))
    print("Extracted", len(valid), "unmasked blocks", flush=True)


# SECOND STAGE
def archived(files):
    """Read HDF5 fields via the local HDFView runtime. Never unpickle objects."""
    import ctypes as c
    dll = Path("C:/Users/joaquim/AppData/Local/HDFView/app/bin/hdf5.dll")
    assert ph(dll) == "4f31da006e6596834d4e61f31a23ff793d43996379f16b265f5380f755d5a45c"
    root = files["planes"].parent
    path = Path("H:/2-P imaging") / root.parent.parent.name / root.name / f"{REC}_4. Activity_maps_data.h5"
    before = path.stat()
    lib = c.CDLL(str(dll))
    idx, integer, string, ptr = c.c_int64, c.c_int, c.c_char_p, c.c_void_p
    def call(name, args=(), values=(), result=integer):
        fn = getattr(lib, "H5"+name)
        fn.argtypes, fn.restype = args, result
        v = fn(*values)
        if v < 0:
            raise ValueError(name)
        return v
    call("open")
    double = idx.in_dll(lib, "H5T_NATIVE_DOUBLE_g").value
    f = call("Fopen", (string, c.c_uint, idx), (str(path).encode(), 0, 0), idx)
    def group(name, count=None):
        g = call("Gopen2", (idx, string, idx), (f, name.encode(), 0), idx)
        if count:
            n = c.c_uint64()
            call("Gget_num_objs", (idx, ptr), (g, c.byref(n)))
            assert n.value == count
        return g
    def attribute(g, key):
        a = call("Aopen", (idx, string, idx), (g, key.encode(), 0), idx)
        s = call("Aget_space", (idx,), (a,), idx)
        assert call("Sget_simple_extent_npoints", (idx,), (s,), idx) == 1
        val = c.c_double()
        call("Aread", (idx, idx, ptr), (a, double, c.byref(val)))
        call("Sclose", (idx,), (s,))
        call("Aclose", (idx,), (a,))
        assert val.value.is_integer()
        return int(val.value)
    def dataset(key, cols=False):
        ds = call("Dopen2", (idx, string, idx), (f, key.encode(), 0), idx)
        s = call("Dget_space", (idx,), (ds,), idx)
        n = call("Sget_simple_extent_npoints", (idx,), (s,), idx)
        rank = call("Sget_simple_extent_ndims", (idx,), (s,))
        dims = (c.c_uint64*rank)()
        call("Sget_simple_extent_dims", (idx, ptr, ptr), (s, dims, None))
        assert 0 < n <= H*W
        args = (idx, idx, idx, idx, idx, ptr)
        if cols:
            assert n == 5
            t = call("Dget_type", (idx,), (ds,), idx)
            width = call("Tget_size", (idx,), (t,), c.c_size_t)
            assert width < 200
            var = call("Tis_variable_str", (idx,), (t,))
            buf = (string*n)() if var else c.create_string_buffer(n*width)
            call("Dread", args, (ds, t, 0, 0, 0, c.byref(buf)))
            if var:
                vals = [b.decode() for b in buf]
                call("Treclaim", (idx, idx, idx, ptr), (t, s, 0, c.byref(buf)))
            else:
                vals = [buf.raw[i*width:(i+1)*width].rstrip(b"\0").decode() for i in range(n)]
            call("Tclose", (idx,), (t,))
        else:
            vals = np.empty(tuple(dims), dtype='f8')
            call("Dread", args, (ds, double, 0, 0, 0, vals.ctypes.data))
        call("Sclose", (idx,), (s,))
        call("Dclose", (idx,), (ds,))
        return vals
    result = []
    images = []
    try:
        call("Gclose", (idx,), (group("planes", 15),))
        for slot in range(15):
            base = f"planes/item_{slot}/trials"
            call("Gclose", (idx,), (group(base, 4),))
            for j in range(4):
                key = f"{base}/item_{j}"
                g = group(key)
                z = attribute(g, "position_anatomical_stack")
                trial = attribute(g, "trial_number")
                call("Gclose", (idx,), (g,))
                assert dataset(key+"/protocol/columns/columns_values", True) == [
                    "Time (ms)", "CS beg", "CS end", "US beg", "US end"]
                data = dataset(key+"/protocol/values")
                cs, = data[data[:, 1] > 0]
                img = dataset(key+"/template_image")
                assert img.shape == (H, W)
                images.append(spatial(img, 3))
                result.append(dict(group=key, slot=slot+1, trial=trial, cs=int(cs[1]), time_ms=cs[0],
                                   position_anatomical_stack=z, protocol_hash=digest(data.tobytes()),
                                   template_hash=digest(img.tobytes())))
    finally:
        call("Fclose", (idx,), (f,))
    after = path.stat()
    assert before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
    with path.open("rb") as f:
        first = digest(f.read(65536))
        f.seek(-65536, 2)
        last = digest(f.read())
    ref = anatomy(files["anatomy"].read_bytes())
    sc, _ = match_depth(bounded(np.stack(images)), bounded(spatial(ref, 3)), radius=30, fine=1.1, coarse=5)
    for r, line in zip(result, sc):
        r.update(rematched_template=int(line.argmax()), rematch_score=float(line.max()))
    return result, dict(path=str(path), size=before.st_size, modified_ns=before.st_mtime_ns,
                        start64KiB=first, end64KiB=last, runtime=str(dll), runtime_sha256=ph(dll),
                        scope="Read only 60 template images, protocols and attributes. No producer execution record.")


def slot_id(cs):
    for k, first in enumerate((5, 45), 1):
        if first <= cs < first+30:
            return k, (cs-first)//2+1
    return 0, None


def schedule(files, template):
    assert ph(files["protocol"]) == "24e78716b6084eba2fcaf57744fcc17223a8315d02f4e6c116f52bcf32834f83"
    stim = [(i, *line.split()) for i, line in enumerate(files["stim"].read_text().splitlines()[1:], 2)]
    cues, pulses = select("cue-coverage.csv"), select("clock-landmarks.csv")
    for kind, data in (("Cycle", cues), ("Reinforcer", pulses)):
        source = [(i, start, end) for i, name, start, end in stim if name == kind]
        assert source == [(int(r["source_line"]), r["start_unix_ms"], r["end_unix_ms"]) for r in data]
    rows_ = []
    elapsed = depth = cs = us = 0
    for line, text in enumerate(files["protocol"].read_text().splitlines()[2:], 3):
        trial, value, lr, _, _, latency, _, wait = map(int, text.split())
        assert abs(trial) == line-2
        if trial < 0:
            kind = {-1:"enable", -2:"disable", 0:"step"}[lr]
            depth += value
        else:
            kind = ["CS", "paired", "US"][value]
        has_cs, has_us = kind in ("CS", "paired"), kind in ("US", "paired")
        cs += int(has_cs)
        us += int(has_us)
        r = cues[cs-1] if has_cs else pulses[us-1] if has_us else None
        rows_.append(dict(protocol_line=line, trial=trial, kind=kind, wait_ms=wait, elapsed_ms=elapsed,
                          delta_um=value if trial < 0 else None, planned_um=depth,
                          cs=cs if has_cs else None, us=us if has_us else None,
                          cs_line=int(cues[cs-1]["source_line"]) if has_cs else None,
                          us_line=int(pulses[us-1]["source_line"]) if has_us else None,
                          event_ms=float(r["start_rel_ms"]) if r else None))
        elapsed += wait
    assert cs == 74 and us == 66
    assert [r["planned_um"] for r in rows_ if r["cs"]] == [int(x) for x in template["Planned relative depth by CS (µm)"].split(",")]
    active = [r for r in rows_ if r["event_ms"] is not None]
    errors = {}
    for delay in (0, 175, 500):
        delta = np.diff([r["event_ms"]-r["elapsed_ms"]-delay*(r["kind"] == "US") for r in active])
        errors[str(delay)] = dict(intervals=len(delta), mae=float(np.abs(delta).mean()), largest=float(abs(delta).max()))
    # Approximate dispatch from surrounding logged events. The clock supplies
    # a search neighborhood, never an assertion that the stage moved.
    for r in rows_:
        bounds = [a for a in active if a["trial"] < abs(r["trial"])]
        left = bounds[-1:] or []
        right = [a for a in active if a["trial"] >= abs(r["trial"])][:1]
        estimates = [a["event_ms"]-500*(a["kind"]=="US")+r["elapsed_ms"]-a["elapsed_ms"] for a in left+right]
        r["estimate_ms"] = float(np.mean(estimates))
        r["neighbor_spread_ms"] = float(np.ptp(estimates))
    return rows_, errors


def grouping():
    selected = [*range(5, 35), *range(45, 75)]
    out = []
    for slot in range(15):
        offsets = [slot*2+p for p in (0, 1, 30, 31)]
        out.append(dict(slot=slot+1, positional=[selected[p] for p in offsets],
                        march=[p for p in offsets if p in selected]))
    return out


def mean_peak(a, dim=-1):
    return int(np.argmax(a.mean(axis=0), axis=dim))


def nearest_change(change, start, end):
    a = change[start-1:end]
    if not np.any(np.isfinite(a)):
        return None, None
    j = int(np.nanargmax(a))
    return start+j, float(a[j])


def transition(q, data, page, delta, drift):
    starts = data["starts"]
    ids = data["best"]
    lo, hi = (page, page+95) if drift else (page-36, page+35)
    center, score = nearest_change(data["change"], lo, hi)
    if center is None:
        return dict(q, candidate_page=None)
    def side(a, b):
        ix = (starts >= a) & (starts+5 <= b)
        return float(np.median(ids[ix])) if ix.any() else None
    before, after = side(center-36, center-6), side(center+6, center+36)
    sign_ok = None if None in (before, after) or not delta else bool((before-after)*delta > 0)
    return dict(q, search_first=lo, search_last=hi, candidate_page=center, change_score=score,
                lag_pages=center-page, before_index=before, after_index=after, sign_agrees=sign_ok)


def alternative(files, cue):
    """Use every shared clear page and all 95 raw references."""
    ref = []
    for r in rows(OUT/"anatomy.csv"):
        buf = Path(r["file"]).read_bytes()
        assert digest(buf) == r["sha256"]
        # The extraction checked all five strip addresses.
        ref.append(spatial(np.frombuffer(buf, ">u2", offset=778).reshape(5, H, W).mean(0), 4))
    windows = {z["id"]:z for z in read(CA/f"{REC}-windows.json")["windows"] if z["kind"] == "CS"}
    images = []
    with files["movie"].open("rb") as f:
        for c in cue:
            w = windows[int(c["CS"])]
            count = w["last"]-w["start"]+1
            f.seek(8+(w["start"]-1)*STRIDE)
            buf = f.read(count*STRIDE)
            assert digest(buf) == w["sha256"]
            x = np.frombuffer(buf, ">u2").reshape(count, -1)[:, 77:].reshape(-1, H, W)
            ids = np.array(list(map(int, c["clear_pages"].split())))-w["start"]
            assert min(ids) >= 0 and max(ids) < count
            images.append(spatial(x[ids].mean(0), 4))
    def match(a, b):
        return match_depth(bounded(a), bounded(b), radius=20, fine=.93, coarse=4)[0]
    images = np.array(images)
    raw = match(images, np.stack(ref)).argmax(1)
    group = [images[i:i+30] for i in (4, 44)]
    repeats = [match(g[1::2], g[::2]).argmax(1)+1 for g in group]
    between = match(*[(g[::2]+g[1::2])/2 for g in group])
    return raw, repeats, between


def analyze(save_files=False):
    started = now()
    files, p = inputs()
    ext = read(OUT/"extraction.json")
    assert ext["extraction_code"] == digest(Path(__file__).read_bytes().split(b"# SECOND STAGE")[0])
    assert all(ph(OUT/key) == sha for key, sha in ext["files"].items())
    assert all(ph(v) == ext["inputs"][str(v)] for k, v in files.items() if k != "movie")
    assert ext["inputs"][str(files["movie"])] == read(CA/"pilot-scan.json")["movie_sha256"]
    protocol, mae = schedule(files, p)
    ar, history = archived(files)
    mappings = grouping()
    old = {r["cs"]: r for r in ar}
    march = {cs: r["slot"] for r in mappings for cs in r["march"]}
    assert len(old) == 60 and len(march) == 45
    for m in mappings:
        group = [r for r in ar if r["slot"] == m["slot"]]
        assert [r["cs"] for r in group] == m["positional"]
        assert [r["trial"] for r in group] == [4*(m["slot"]-1)+j for j in range(4)]
    cue, us = select("cue-coverage.csv"), select("clock-landmarks.csv")
    raw, repeats, between = alternative(files, cue)
    cs_event = {r["cs"]:r for r in protocol if r["cs"]}
    rate = read(CA/"pilot-verification.json")["rate_ms_h"]
    ms = np.load(CA/(REC+"-returns.npz"))["ms"]
    clocks = [page_intervals(ms, i, N, float(us[0]["start_rel_ms"]), rate)[0] for i in (5, 6)]
    with np.load(OUT/"matching.npz") as pack:
        data = {k:pack[k] for k in pack.files}
    data["best"] = data["scores"].argmax(axis=1)
    starts = data["starts"]
    grid = []
    for i in range(1, N+1, 6):
        j = int(np.searchsorted(starts, i))
        valid = j < len(starts) and starts[j] == i
        best = int(data["best"][j]) if valid else None
        grid.append(dict(first_page=i, last_page=min(i+5, N), index=best,
                         peak=float(data["scores"][j, best]) if valid else None,
                         status="candidate" if valid else "incomplete" if i+5>N else "masked or no contrast"))
    moves = []
    for r in protocol:
        if r["kind"] != "step":
            continue
        pg, alt = [int(np.nanargmin(abs(clock-r["estimate_ms"])))+1 for clock in clocks]
        q = dict(protocol_line=r["protocol_line"], trial=r["trial"], delta_um=r["delta_um"],
                 planned_um=r["planned_um"], predicted_page=pg, alternate_page=alt)
        move = transition(q, data, pg, q["delta_um"], False)
        _, control = nearest_change(data["change"], pg-111, pg-40)
        move["earlier_control_max"] = control
        moves.append(move)
    drift = []
    for row in rows(OUT/"drift-replay.csv"):
        pg = int(row["page_count"])
        req = int(row["request_um"])
        q = dict(drift_line=row["drift_line"], observation_page=pg, request_um=req)
        drift.append(transition(q, data, pg, req, True))
    moves_in_cue = {}
    for move in drift:
        if not move["request_um"] or move["candidate_page"] is None:
            continue
        page = move["candidate_page"]
        for r in cue:
            if page in map(int, r["clear_pages"].split()):
                moves_in_cue[int(r["CS"])] = page
    timeline = []
    for i, c in enumerate(cue):
        cs = i+1
        assert int(c["CS"]) == cs
        a = cs_event[cs]
        block, slot = slot_id(cs)
        clear = [int(x) for x in c["clear_pages"].split()]
        parts = data["primary"][i]
        peak = mean_peak(parts)
        score = parts.mean(0)
        gap = float(score[peak]-max(score[abs(np.arange(len(score))-peak)>1]))
        early, late = mean_peak(parts[:2]), mean_peak(parts[2:])
        narrow, plain = [mean_peak(data[k][i]) for k in ("narrow", "plain")]
        flags = []
        if cs in moves_in_cue:
            flags.append("change inside cue")
        if abs(early-late)>1:
            flags.append("early/late disagreement")
        if gap < .02:
            flags.append("weak slice separation")
        if score[peak] < .15:
            flags.append("low score")
        if abs(peak-plain)>1 or abs(peak-narrow)>1:
            flags.append("method sensitivity")
        if np.max(abs(data["primary_shift"][i, :, peak])) >= 30 or peak in (0, 87):
            flags.append("search limit")
        phase = f"pass {block}" if block else "initial reference" if cs < 5 else "middle reference"
        hist = old.get(cs, {})
        timeline.append(dict(recording=REC, cs=cs, phase=phase, slot=slot, planned_um=a["planned_um"],
                             stack_index=peak, raw_file_index=peak+3, all_clear_raw_index=int(raw[i]), early=early, late=late,
                             evidence=", ".join(flags) or "consistent", change_page=moves_in_cue.get(cs),
                             first_clear=clear[0], last_clear=clear[-1], clear_count=len(clear),
                             protocol_line=a["protocol_line"], stimulus_line=c["source_line"],
                             cue_start_ms=c["start_rel_ms"], score=float(score[peak]), gap=gap,
                             narrow_index=narrow, plain_index=plain, archive_slot=hist.get("slot"),
                             archived_index=hist.get("position_anatomical_stack"),
                             template_rematch=hist.get("rematched_template"), march_slot=march.get(cs)))
    visits = []
    for m in mappings:
        first1, second1, first2, second2 = m["positional"]
        sequence = [timeline[i-1] for i in m["positional"]]
        assert len({r["planned_um"] for r in sequence}) == 1
        a, b, c, d = [r["stack_index"] for r in sequence]
        j = m["slot"]-1
        visits.append(dict(slot=j+1, code_plane=8+sequence[0]["planned_um"]//5,
                           planned_um=sequence[0]["planned_um"], pass1_cs=f"{first1}, {second1}",
                           pass1_first=a, pass1_second=b, pass2_cs=f"{first2}, {second2}",
                           pass2_first=c, pass2_second=d, shift_slices=(c+d-a-b)/2,
                           best_in_pass1=int(data["repeat1"][j].argmax()+1),
                           best_in_pass2=int(data["repeat2"][j].argmax()+1),
                           best_in_pass2_for_pass1=int(data["across"][j].argmax()+1),
                           best_in_pass1_for_pass2=int(data["across"][:, j].argmax()+1),
                           alt_in_pass1=int(repeats[0][j]), alt_in_pass2=int(repeats[1][j]),
                           alt_other_pass=int(between[j].argmax()+1),
                           archive=" ".join(str(r["archived_index"]) for r in sequence),
                           march_cs=" ".join(map(str, m["march"]))))
    series = []
    for key in ("stack_index", "narrow_index", "plain_index", "all_clear_raw_index", "archived_index", "template_rematch"):
        for block, first in ((1, 5), (2, 45)):
            z = np.array([r[key] for r in timeline[first-1:first+29]], float).reshape(15, 2)
            step = np.diff([r["planned_um"] for r in visits])
            series.append(dict(measure=key, sweep=block, signs=int((np.diff(z.mean(1))*step < 0).sum()),
                               pairs_within_one=int((abs(z[:, 0]-z[:, 1])<=1).sum()),
                               distinct_pair_means=len(set(z.mean(1)))))
    replay_rows = rows(OUT/"drift-replay.csv")
    controls = {}
    for nonzero in (False, True):
        effects = [abs(r["after_index"]-r["before_index"]) for r in drift if bool(r["request_um"]) == nonzero
                   and r["after_index"] is not None and r["before_index"] is not None]
        controls["nonzero" if nonzero else "zero"] = dict(n=len(effects), median=float(np.median(effects)),
                                                          at_least_two=sum(d >= 2 for d in effects))
    elapsed = np.diff(ms[np.array([r["observation_page"] for r in drift])-5])/1000
    elapsed = elapsed[elapsed < 120]
    report = dict(recording=REC, intervals=mae, correction_windows=controls,
                  page_count_gaps=dict(n=len(elapsed), median_seconds=float(np.median(elapsed)),
                                       below_60=int((elapsed < 60).sum())), scheduled_steps=len(moves),
                  step_signs=sum(r["sign_agrees"] is True for r in moves),
                  lag_pages=[min(r["lag_pages"] for r in moves), max(r["lag_pages"] for r in moves)],
                  exceeds_earlier=sum(r["change_score"]>r["earlier_control_max"] for r in moves
                                      if r["earlier_control_max"] is not None),
                  available_controls=sum(r["earlier_control_max"] is not None for r in moves),
                  n_drift=len(drift), nonzero=sum(r["request_um"] != 0 for r in drift),
                  drift_signs=sum(r["sign_agrees"] is True for r in drift),
                  within_cue={str(k):v for k,v in moves_in_cue.items()},
                  replay={k:sum(r[k]==r["logged_bin"] for r in replay_rows)
                          for k in ("legacy_bin", "tag_offset_bin", "full_search_bin")},
                  xy_matches=sum(r["xy_text"]==r["legacy_xy"] for r in replay_rows),
                  cues=len(timeline), archive_slots=len(old), march_retained=len(march),
                  same_march_slot=sum(old[cs]["slot"]==slot for cs,slot in march.items()),
                  clear=sum(r["clear_count"] for r in timeline), blocks=len(starts),
                  methods=series, direct={k:sum(r[k]==r["slot"] for r in visits)
                                          for k in visits[0] if k.startswith(("best_", "alt_"))},
                  consistent=[r["cs"] for r in timeline if r["evidence"]=="consistent"])
    print(json.dumps(report))
    if save_files:
        artifact = {"protocol.csv":protocol, "archive.csv":ar, "cue-depths.csv":timeline,
                    "visits.csv":visits, "scheduled-steps.csv":moves, "drift-changes.csv":drift,
                    "movie-blocks.csv":grid}
        for name, records in artifact.items():
            table(name, records)
        save("summary.json", report)
        save("analysis.json", dict(start=started, finish=now(), archive=history, command=sys.argv,
                                    analysis_sha256=ph(Path(__file__)), versions=[np.__version__, scipy.__version__]))
        print("Saved", OUT)
    return report, history


def finalize():
    """Reopen the saved evidence, run synthetic checks and publish provenance last."""
    if (OUT/"manifest.json").exists():
        raise FileExistsError(OUT)
    inputs()
    test = [sys.executable, "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-p", "test_imaging*.py"]
    check = subprocess.run(test, capture_output=True, text=True, check=True)
    stats = read(OUT/"summary.json")
    ext = read(OUT/"extraction.json")
    ana = read(OUT/"analysis.json")
    assert ana["analysis_sha256"] == ph(Path(__file__))
    assert all(ph(OUT/k)==v for k, v in ext["files"].items())
    def records(name):
        return rows(OUT/(name+".csv"))
    visits = records("visits")
    timeline = records("cue-depths")
    steps = records("scheduled-steps")
    archive = records("archive")
    assert len(visits) == 15 and len(timeline) == 74 and len(steps) == 31
    assert len(records("protocol")) == 135 and len(records("anatomy")) == 95
    assert [int(r["cs"]) for r in timeline] == list(range(1, 75))
    assert {int(r["cs"]) for r in archive} == set(range(5,35)) | set(range(45,75))
    assert len(archive)==60 and len(records("drift-changes")) == 39
    for v in visits:
        for i in [1, 2]:
            a,b = map(int, v[f"pass{i}_cs"].split(", "))
            assert [v[f"pass{i}_first"], v[f"pass{i}_second"]] == [timeline[k-1]["stack_index"] for k in (a,b)]
            assert all(timeline[k-1]["archive_slot"] == v["slot"] for k in (a,b))
    assert sum((float(r["before_index"])-float(r["after_index"]))*int(r["delta_um"])>0
               for r in steps) == stats["step_signs"]
    grid = records("movie-blocks")
    assert sum(int(x["last_page"])-int(x["first_page"])+1 for x in grid) == N
    files = {f.name:ph(f) for f in OUT.iterdir()}
    save("manifest.json", dict(run=OUT.name, chat=os.environ.get("CODEX_THREAD_ID"), created=now(),
        scope="I00 exploratory. Signed protocol offsets and candidate zero-based anatomical indices. "
              "No motor readback, accepted exclusions, absolute orientation or adopted clock.",
        inputs=ext["upstream"], raw_hashes="extraction.json and anatomy.csv", archive=ana["archive"],
        execution=dict(stages=["extraction.json","analysis.json"], commands=[
            "python -B -X utf8 -c 'from scripts.reviews.imaging_ca8_planes import extract; extract()'",
            "python -B -X utf8 -m scripts.reviews.imaging_ca8_planes analyze"],
            saved_readback="passed", interpreter=sys.executable, tests=test, test_exit=check.returncode,
            test_output=check.stdout+check.stderr),
        code={f:ph(ROOT/f) for f in ("scripts/reviews/imaging_ca8_planes.py",
            "scripts/reviews/imaging_cue_coverage.py","scripts/reviews/imaging_visits.py",
            "tests/test_imaging_ca8_planes.py")}, files=files))
    print("Verified", len(files), "files", ph(OUT/"manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "check", "analyze", "finalize"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.stage == "extract":
        extract()
    elif args.stage == "finalize":
        finalize()
    else:
        analyze(args.stage == "analyze")
