"""Replay the December 6 Figure 2 cohort under the selected event windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from importlib.metadata import version
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from types import SimpleNamespace

from classical_conditioning.analysis.cs_us_windows import (
    evaluate_margin, pulse_bounds, resolve_endpoint, resolve_pairs,
)
from classical_conditioning.config.protocols import SESSION

VIGOR = "legacy_distal_angular_speed_rad_per_ms"
PARENT_MANIFEST = "manifest.json"
PARENT_LOCK_SHA256 = "19a3f71aeca1dcce3fc4ae2a36ec534c10bf2331ad566e88b078112a0da27030"
PHASE_MAP = Path(
    "F:/Analysis + Paper/Processed Data/behavioral-reanalysis-review-20261204/"
    "training-first-20261205/phase-resolution-v1/resolved-phases.json"
)
KEY = ["fish_id", "assay", "group", "acquisition_cs"]
MEASURES = ["baseline_log_median", "response_log_median", "response_minus_baseline_log_median"]


def read_checked(path, expected, read):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path}: saved identity differs")
        stream.seek(0)
        return read(stream)


def replay(parent, output):
    # Authenticate the starting Figure 2 manifest via its version lock.
    lock_path = parent / "version-lock.json"
    lock = read_checked(lock_path, PARENT_LOCK_SHA256, json.load)
    parent_manifest_path = parent / PARENT_MANIFEST
    manifest = json.loads(parent_manifest_path.read_bytes())
    files = manifest["files"]
    for name in ("roster.csv", "fish-trials.parquet", "provenance/fish-dispositions.csv",
                 "provenance/clock-applicability.csv", "provenance/timing-inputs.json"):
        if files[name] != lock["files_relative_to_package"][name]["sha256"]:
            raise ValueError(f"{name}: manifest and locked digest differ")

    def parent_file(name, read):
        return read_checked(parent / name, files[name], read)

    from scripts.paper.figure_02.population import require_roster

    roster = require_roster(parent_file("roster.csv", pd.read_csv))
    start = execution_snapshot(Path(__file__), output / "timing-execution.json")
    prior = parent_file("fish-trials.parquet", pd.read_parquet)
    dispositions = parent_file("provenance/fish-dispositions.csv", pd.read_csv).query("accepted")
    clocks = parent_file("provenance/clock-applicability.csv", pd.read_csv).set_index("fish_id")
    timing = parent_file("provenance/timing-inputs.json", json.load)
    memberships = dict(tuple(roster.groupby("fish_id", sort=False)))
    trials = dict(tuple(prior.groupby("fish_id", sort=False)))
    if not (set(dispositions.recording_id) == memberships.keys() == trials.keys() == set(clocks.index) == timing.keys()):
        raise ValueError("Selected cohort identities disagree")

    mapped_receipts = dispositions.loc[dispositions.lineage.eq("fresh mapped whole source")]
    phase_digests = {
        read_checked(Path(row.selected_receipt), row.selected_receipt_sha256, json.load)["phase_map_sha256"]
        for row in mapped_receipts.itertuples(index=False)
    }
    phase_digest, = phase_digests
    phase_maps = read_checked(PHASE_MAP, phase_digest, json.load)["recordings"]

    def fish(row):
        rid = row.recording_id
        bindings = {}

        def bound(path, expected, read):
            bindings[str(path)] = expected
            return read_checked(path, expected, read)

        receipt = Path(row.selected_receipt)
        doc = bound(receipt, row.selected_receipt_sha256, json.load)
        products = {Path(key).name: (receipt.parent / key, value) for key, value in doc["files"].items()}
        phase = None
        clock = clocks.loc[rid]
        if clock.unsupported_displayed_cs_memberships:
            raise ValueError(f"{rid}: displayed CS support unresolved")
        if "phase_map_sha256" in doc:
            phase = phase_maps[rid]
            if doc["phase_map_sha256"] != phase_digest:
                raise ValueError(f"{rid}: mapped receipt uses a different phase map")
            epoch = bound(Path(clock.clock_report), clock.clock_sha256, json.load)["capture_clock"]["epoch_ms"]
            sample_path, sample_digest = products["positive-bout-vigor.parquet"]
        else:
            info = bound(*products["figure-inputs.json"], json.load)
            epoch = info["capture_epoch_ms"]
            sample_path, sample_digest = products["figure-positive-bout-vigor.parquet"]
            if sample_digest != info["files"][sample_path.name]:
                raise ValueError(f"{rid}: figure-input sample disposition differs")
        event = timing[rid]
        events = bound(Path(event["path"]), event["sha256"], pd.read_parquet)
        cs = events.loc[events.Type.eq("Cycle")]
        cues = cs.Beg.to_numpy(dtype=np.int64)
        cue_ends = cs.End.to_numpy(dtype=np.int64)
        pulse = events.loc[events.Type.eq("Reinforcer")]
        starts, stops = (pulse[edge].to_numpy(dtype=np.int64) for edge in ("Beg", "End"))
        expected_cs = phase["full_log_cs"] if phase else SESSION.cs_count
        expected_us = phase["full_log_us"] if phase else SESSION.complete_us_count
        if len(cues) != expected_cs or len(starts) != expected_us:
            raise ValueError(f"{rid}: unsupported event schedule")
        if np.any(np.diff(cues) <= 0) or np.any(np.diff(starts) <= 0) or np.any(starts >= stops):
            raise ValueError(f"{rid}: invalid logged event sequence")

        pulses = [SimpleNamespace(Beg=begin, End=end) for begin, end in zip(starts, stops, strict=True)]
        if clock.begin_quantum_ms > 1 or clock.end_quantum_ms > 1:
            alignment_path, alignment_hash = next(
                (Path(path), sha) for path, sha in doc["generation_inputs"].items()
                if Path(path).name == "grid700_stimulus_alignment.parquet"
            )
            alignment = bound(alignment_path, alignment_hash, pd.read_parquet)
            coarse = alignment.loc[alignment.type.eq("Reinforcer") & alignment.status.eq("coarse_timestamp")]
            for edge in coarse.itertuples(index=False):
                setattr(pulses[edge.event - 1], "GridStartStatus" if edge.edge == "onset" else "GridEndStatus",
                        "coarse_timestamp")
        pulse_intervals = pulse_bounds(pulses)
        if phase and phase["protocol_sha256"] != memberships[rid].protocol_sha256.iloc[0]:
            raise ValueError(f"{rid}: mapped event source disagrees with roster")
        sample = bound(sample_path, sample_digest, lambda file: pd.read_parquet(file, columns=["FrameID", VIGOR]))
        ids = sample.FrameID.to_numpy(dtype=np.int64)
        vigor = sample[VIGOR].to_numpy(dtype=float)
        if np.any(np.diff(ids) <= 0) or not np.all(np.isfinite(vigor) & (vigor > 0)):
            raise ValueError(f"{rid}: invalid positive moving grid")
        results = []
        for member in memberships[rid].itertuples(index=False):
            pairs = resolve_pairs(rid, member.group != "Control", member.protocol_sha256, len(cues), len(starts))
            if pairs is None:
                raise ValueError(f"{rid}: unresolved pairing map")
            old_trials = trials[rid].loc[trials[rid].assay.eq(member.assay)]
            for trial in old_trials.itertuples(index=False):
                cs_id = trial.acquisition_cs
                cue = int(cues[cs_id - 1])
                paired = pairs.get(cs_id)
                endpoint = resolve_endpoint(cue, cue_ends[cs_id - 1], member.response_end_ms,
                                            starts[paired - 1] if paired is not None else None)

                def compute(end, margin):
                    _, _, (base_us, response_us), metrics = evaluate_margin(
                        ids, vigor, epoch, cue, end, margin, pulse_intervals, paired,
                    )
                    selected = {
                        "baseline_positive_samples": metrics["baseline_positive_samples"],
                        "response_positive_samples": metrics["response_positive_samples"],
                        "baseline_log_median": metrics["baseline_log_median"],
                        "response_log_median": metrics["response_log_median"],
                        "response_minus_baseline_log_median": metrics["log_median_difference"],
                    }
                    return base_us, response_us, selected

                _, _, historical = compute(cue + member.response_end_ms, 0)
                np.testing.assert_allclose(
                    [historical[name] for name in MEASURES], [getattr(trial, name) for name in MEASURES],
                    rtol=0, atol=1e-12, equal_nan=True, err_msg=f"{rid}, {member.assay}, CS {cs_id}",
                )
                for margin in (100, 0):
                    base_us, response_us, metrics = compute(endpoint, margin)
                    results.append({
                        "fish_id": rid, "assay": member.assay, "group": member.group, "acquisition_cs": cs_id,
                        "cue_ms": cue, "paired_us": paired, "endpoint_ms_from_cue": endpoint - cue, "margin_ms": margin,
                        "baseline_unrelated_us_ids": ",".join(map(str, base_us)),
                        "response_unrelated_us_ids": ",".join(map(str, response_us)), **metrics,
                    })
        return rid, results, bindings

    rows, input_bindings = [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (rid, result, bindings) in enumerate(pool.map(fish, dispositions.itertuples(index=False)), 1):
            rows.extend(result)
            input_bindings[rid] = bindings
            if i % 25 == 0:
                print(f"Verified and replayed {i}/{len(dispositions)} acquisitions", flush=True)
    windows = pd.DataFrame(rows)
    windows["paired_us"] = windows.paired_us.astype("Int64")
    if len(windows) != 2 * len(prior) or windows.duplicated(KEY + ["margin_ms"]).any():
        raise ValueError("Window rows do not match selected membership and trial count")
    for field in ("response_minus_baseline_log_median",):
        wide = windows.pivot(index=KEY, columns="margin_ms", values=field)
        wide[field + "_defined_both"] = wide[0].notna() & wide[100].notna()
        wide[field + "_100ms_minus_0ms"] = wide[100] - wide[0]
        windows = windows.merge(wide.iloc[:, -2:].reset_index(), on=KEY, validate="many_to_one")
    if any(file_hash(Path(path)) != sha for path, sha in start["sources"].items()):
        raise ValueError("A bound source changed during timing replay")
    windows.to_parquet(output / "window-outcomes.parquet", index=False)
    (output / "window-inputs.json").write_text(json.dumps({
        "parent": str(parent),
        "parent_manifest_sha256": hashlib.sha256(parent_manifest_path.read_bytes()).hexdigest(),
        "parent_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "parent_lock_status": lock.get("status"),
        "phase_map": str(PHASE_MAP), "phase_map_sha256": phase_digest,
        "inputs": input_bindings,
    }, indent=2), encoding="utf-8")
    return windows


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def execution_snapshot(producer, manifest):
    source_dir = manifest.with_name(manifest.stem + "-sources")
    source_dir.mkdir(exist_ok=True)
    repo = Path.cwd()
    sources = [producer, repo / "src/classical_conditioning/analysis/cs_us_windows.py",
               repo / "src/classical_conditioning/config/reviewed_cs_us_pairs.json",
               repo / "src/classical_conditioning/preprocessing/bout_detector.py", repo / "uv.lock"]
    files = {}
    for path in sources:
        raw = path.read_bytes()
        files[str(path)] = hashlib.sha256(raw).hexdigest()
        (source_dir / path.name).write_bytes(raw)
    record = {"command": sys.orig_argv, "python": sys.version, "sources": files,
              "repository_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "versions": {lib: version(lib) for lib in ("numpy", "pandas", "pyarrow")}}
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record



def window_summary(windows):
    display = windows.loc[windows.acquisition_cs.between(5, 94)].copy()
    display["baseline_overlap"] = display.baseline_unrelated_us_ids.ne("")
    display["response_overlap"] = display.response_unrelated_us_ids.ne("")
    display["ratio_defined"] = display.arithmetic_ratio.notna()
    display["log_difference_defined"] = display.response_minus_baseline_log_median.notna()
    return display.groupby(["assay", "group", "margin_ms"], sort=True).agg(
        fish_trials=("acquisition_cs", "size"), paired=("paired_us", "count"),
        ratio_defined=("ratio_defined", "sum"), ratio_common_defined=("arithmetic_ratio_defined_both", "sum"),
        log_difference_defined=("log_difference_defined", "sum"),
        baseline_overlap=("baseline_overlap", "sum"), response_overlap=("response_overlap", "sum"),
        median_common_ratio_delta=("arithmetic_ratio_100ms_minus_0ms", "median"),
    ).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    replay(args.parent, args.output)
