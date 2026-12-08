"""Read-only replay of the selected 40 Hz detector on its five frozen input blocks.

Usage: python verify_butterworth_bout_freeze.py STUDY [--output verification.json]
STUDY is the 2026-12-04-guided-detector-review directory. Existing source
artifacts are only read. An output receipt is written only if --output is set.
"""
import argparse
import ast
import csv
import hashlib
import json
import runpy
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
from scipy.signal import butter, savgol_filter, sosfiltfilt, sosfreqz

REPO = Path(__file__).resolve().parents[3]
KERNEL = REPO / "records/frozen-analyses/shared/bout-detector-20261204/detector.py"
REVIEW = Path("bw60-max-only-merge-10-vs-20/butterworth-40-60-merge20")
AUDIT = Path("butterworth-event-rule-audit")
DT = 1000 / 700
BOUND_INPUTS = {
    REVIEW / "provenance.json": "00a2e0e2cc6861726e3d77895029d045b2b3a13e68a4c56ebb617f3fa000cd7f",
    AUDIT / "replay-manifest.json": "6c16baea012f98e085d0f2493254d276afdfa6b0a3980250a2d4e27929fe17c1",
    Path("cases.json"): "2e5a061b2bf3a44e3044d80a39ed81f8611a3557a73e90addacb6780183c25d1",
    Path("replay-record.json"): "48d838ea59657f09b476f051b1819cdfbe6020bd3e02f80f9c1b6cebce8c4343",
    Path("gap-record.json"): "4f34dcb7a815f7baa041764a0c28a330599f4a108f42ddae6941b16e41fb3198",
    Path("visual-labels-butterworth-60hz-review/window-check.csv"):
        "44de3c429ff725eb618053c5431d9e6bccadb36191cdd8634ee6942e6babd75f",
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_bytes(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, found {actual}")
    return actual


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def saved_definitions(path, names, context):
    """Load only named functions. The historical review builders write on import."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in tree.body} != set(names):
        raise ValueError(f"Missing historical function in {path}")
    exec(compile(tree, str(path), "exec"), context)
    return {k: context[k] for k in names}


def original_detector(study, historical):
    # Check all executable bytes before using them as the independent oracle.
    selected = read_json(study / REVIEW / "provenance.json")
    audit = read_json(study / AUDIT / "replay-manifest.json")
    source = study / REVIEW / "build.py"
    check_bytes(source, selected["assets"]["build.py"])
    recipe = study / AUDIT / "replay_variants.py"
    check_bytes(recipe, audit["builder_sha256"])
    legacy_source = REPO / "legacy/helpers/analysis_utils.py"
    digest, = [v for k, v in audit["source_files_absolute"].items() if k.endswith("analysis_utils.py")]
    check_bytes(legacy_source, digest)
    config = SimpleNamespace(tail_angle_label="reference angle", expected_framerate=700)
    legacy = saved_definitions(legacy_source,
                               ["calculate_vigor_fast_pure_numpy", "find_beg_and_end_of_bouts"],
                               dict(np=np, pd=pd, config=config))
    legacy.update(spans=runs, config=config, calculate_vigor_fast=legacy["calculate_vigor_fast_pure_numpy"])
    methods = saved_definitions(recipe, ["design", "signals"],
                                dict(np=np, pd=pd, FS=700, butter=butter, sosfreqz=sosfreqz))
    # Execute just the original numerical inner loop. Exclude its top-level
    # filesystem and chart operations. The 60 Hz comparator uses saved inputs.
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    blocks, = [n for n in tree.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
               and n.target.id == "block"]
    numeric, = [n for n in blocks.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                and n.target.id == "hz"]
    code = compile(ast.Module(body=[numeric], type_ignores=[]), str(source), "exec")
    historical.update(selected_builder_sha256=sha(source), archived_methods_sha256=sha(recipe),
                      legacy_helper_sha256=digest)
    def reference(data):
        variables = dict(np=np, pd=pd, sosfiltfilt=sosfiltfilt, leg=legacy, kernel=methods,
                         products={}, raw=data["spatial_deg"], angle60=data["bw60_nomin_angle"],
                         env60=data["bw60_nomin_env"])
        exec(code, variables)
        return variables["products"][40]
    return reference


def verify_sg(spatial, reference_mask, ids, observed):
    # Independent least-squares Savitzky–Golay implementation on entire spans.
    # Require both 7-node fits to be within the same positive ID (8-node union).
    sg = np.full(len(spatial), np.nan)
    for i, j in runs(np.isfinite(spatial)):
        if j-i >= 7:
            sg[i+3:j-3] = savgol_filter(spatial[i:j], 7, 3)[3:-3]
    footprint = np.zeros(len(sg), bool)
    windows = np.lib.stride_tricks.sliding_window_view(ids, 8)
    footprint[4:-3] = (windows[:,0] > 0) & np.all(windows == windows[:,:1], axis=1)
    np.testing.assert_array_equal(np.isfinite(observed), footprint)
    np.testing.assert_array_equal(ids > 0, reference_mask)
    angular_step = np.angle(np.exp(1j * np.diff(sg, prepend=np.nan)))
    expected = np.abs(angular_step[footprint]) / DT
    np.testing.assert_allclose(observed[footprint], expected, rtol=0, atol=1e-12)
    return footprint, float(np.max(np.abs(observed[footprint] - expected), initial=0))


def main(study):
    for path, digest in BOUND_INPUTS.items():
        check_bytes(study/path, digest)
    review = read_json(study/REVIEW/"provenance.json")
    for filename in ("events.csv","scores.csv"):
        check_bytes(study/REVIEW/filename, review["assets"][filename])
    cases = read_json(study/"cases.json")
    assert [c["id"] for c in cases] == list(range(1,27))
    fixed = rows(study/"visual-labels-butterworth-60hz-review/window-check.csv")
    saved_edges = [r for r in rows(study/REVIEW/"events.csv") if r["hz"]=="40"]
    saved_scores = [r for r in rows(study/REVIEW/"scores.csv") if r["hz"]=="40"]
    assert sorted(int(r["excerpt"]) for r in saved_scores)==list(range(1,27))
    originals = read_json(study/"replay-record.json") + [read_json(study/"gap-record.json")]
    digests = {r["file"]:r["sha256"] for r in originals}
    assert set(review["blocks"])==set(digests)=={c["block"] for c in cases}
    helpers = {}
    replay = original_detector(study, helpers)
    detect = runpy.run_path(str(KERNEL))["detect_bouts"]
    verified_blocks, verified_views = {}, []
    group_events = defaultdict(set)
    totals = defaultdict(lambda: defaultdict(int))
    for name in sorted(review["blocks"]):
        check_bytes(study / name, digests[name])
        archive = study/AUDIT/"blocks"/name
        check_bytes(archive, review["blocks"][name])
        with np.load(study/name, allow_pickle=False) as raw:
            grid = np.arange(raw["grid"][0], raw["grid"][-1]+1)
            spatial = np.full(len(grid), np.nan)
            spatial[raw["grid"]-grid[0]] = np.where(raw["tracking"],raw["spatial"],np.nan)
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["grid"],grid)
            np.testing.assert_array_equal(data["spatial_deg"],np.rad2deg(spatial))
            angle, env, mask, event_indices = replay(data)
        result = detect(grid, spatial)
        np.testing.assert_array_equal(result.grid, grid)
        np.testing.assert_array_equal(result.detector_angle_deg, angle)
        expected_speed = np.full(len(angle), np.nan, np.float32)
        for i,j in runs(np.isfinite(angle)):
            values = angle[i:j].astype(np.float32)
            expected_speed[i:j] = np.abs(np.diff(values, prepend=values[0])) * 0.7
        np.testing.assert_array_equal(result.detector_speed_deg_per_ms, expected_speed)
        np.testing.assert_array_equal(result.envelope_deg_per_ms, env)
        np.testing.assert_array_equal(result.detector_valid, np.isfinite(env))
        ids = np.zeros(len(grid),np.int32)
        for event_id,(i,j) in enumerate(event_indices,1):
            ids[i:j] = event_id
        intervals = event_indices+grid[0]
        np.testing.assert_array_equal(result.bout_id, ids)
        np.testing.assert_array_equal(result.intervals, intervals)
        footprint, max_error = verify_sg(spatial,mask,ids,result.sg_vigor_rad_per_ms)
        verified_blocks[name] = dict(raw_sha256=digests[name], review_input_sha256=review["blocks"][name],
            grid_nodes=len(grid), detector_supported_nodes=int(result.detector_valid.sum()), n_events=len(intervals),
            moving_nodes=int(mask.sum()), sg_vigor_nodes=int(footprint.sum()), max_abs_sg_error_rad_per_ms=max_error,
            absolute_half_open_interval_sha256=hashlib.sha256(intervals.astype("<i8").tobytes()).hexdigest(),
            sg_footprint_sha256=hashlib.sha256(footprint.astype("u1").tobytes()).hexdigest())
        for c in [c for c in cases if c["block"]==name]:
            n, start = c["id"], c["start"]
            i = int(start-grid[0])
            assert 0<=i<=len(grid)-1400
            sl = slice(i,i+1400)
            events = intervals[(intervals[:,1]>start) & (intervals[:,0]<start+1400)]
            inclusive = [(int(a),int(b-1)) for a,b in events]
            old = [r for r in saved_edges if int(r["excerpt"])==n]
            assert all(r["block"]==name for r in old)
            assert inclusive==[(int(r["first_grid"]),int(r["last_grid"])) for r in old]
            for (first,last), row in zip(inclusive,old):
                np.testing.assert_allclose([(first-start)*DT,(last-start)*DT],
                    [float(row["start_ms"]),float(row["last_ms"])],rtol=0,atol=1e-9)
            scores=dict(count=len(events),moving=int(mask[sl].sum()),supported=int(result.detector_valid[sl].sum()),
                        clear=0,baseline=0)
            for w in [w for w in fixed if int(w["excerpt"])==n]:
                a,b=(i+round(float(w[k])/DT) for k in ("start_ms","stop_exclusive_ms"))
                assert b-a==112 and result.detector_valid[a:b].all()
                scores[w["label"]]+=int(mask[a:b].sum())
            saved,=[r for r in saved_scores if int(r["excerpt"])==n]
            assert scores=={k:int(saved[k]) for k in scores}
            group=saved["group"]
            for a,b in inclusive: group_events[group].add((name,a,b))
            for k,value in scores.items():
                if k!="count": totals[group][k]+=value
            vigor_nodes=int(footprint[sl].sum())
            totals[group]["sg_vigor_nodes"]+=vigor_nodes
            verified_views.append(dict(excerpt=n,block=name,group=group,first_grid_in_view=start,
                events_first_and_last_inclusive=inclusive,sg_vigor_nodes=vigor_nodes,**scores))
    for group,events in group_events.items():
        totals[group]["unique_events"]=len(events)
    assert len(verified_blocks)==5 and len(verified_views)==26
    return dict(schema_version=1,selected_parameters=dict(effective_lowpass_hz=40,
        threshold_deg_per_ms=2,gap_first_minus_previous_last_strictly_less_than=20,
        minimum_last_minus_first=40,min_internal_peak_deg_per_ms=1,grid_hz=700),
        frozen_kernel_path=KERNEL.relative_to(REPO).as_posix(), frozen_kernel_sha256=sha(KERNEL),
        verifier_path=Path(__file__).resolve().relative_to(REPO).as_posix(), verifier_sha256=sha(Path(__file__)),
        reference_manifest_sha256=BOUND_INPUTS[REVIEW/"provenance.json"],reference_dependencies=helpers,
        versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        independently_checked="Historical numerical loop replayed without writes on five complete source blocks. All detector channels, support, bout IDs and absolute boundaries matched. All 26 saved event lists, score rows and fixed-label occupancies matched. SG support and values checked against a separate global Savitzky-Golay calculation within eight-node same-event footprints.",
        digest_encoding="Full-block interval pairs are absolute [start,stop), in order, as row-major little-endian int64. Full-grid SG footprint is one uint8 (0 or 1) per grid node.",
        full_blocks=verified_blocks,excerpt_groups=totals,excerpts=sorted(verified_views,key=lambda c:c["excerpt"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--output",type=Path,help="Create a new JSON verification receipt")
    args=parser.parse_args()
    receipt=main(args.study)
    rendered=json.dumps(receipt,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="\n") as file:
            file.write(rendered)
    print(rendered,end="")
