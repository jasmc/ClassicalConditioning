"""Authenticate finite moving-vigor samples and complete Figure 2's ratio ledger."""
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

from classical_conditioning.analysis.cs_us_windows import (
    counts_in_runs, evaluate_margin, finite_support, grid_slice, ratio_comparison, validate_finite_support,
)
from classical_conditioning.preprocessing.bout_detector import DETECTOR_SETTINGS
from scripts.paper.figure_02.assembly.replay_event_windows import KEY, VIGOR, read_checked, window_summary

FRAMES = "frame_activity_candidates-grid700.parquet"
MOVEMENT = "movement_state_candidates-grid700.parquet"


def resolve_grid(receipt_path, receipt, rid, bindings):
    folder = receipt_path.parent / "processed" / "Processed data" / rid
    if "generation_inputs" in receipt:
        inputs = {Path(key).name: digest for key, digest in receipt["generation_inputs"].items()}
        return folder / FRAMES, inputs[FRAMES], folder / MOVEMENT, inputs[MOVEMENT]
    info, = [(Path(name), digest) for name, digest in bindings.items() if Path(name).name == "figure-inputs.json"]
    manifest = read_checked(*info, json.load)
    inputs = manifest["candidate_trial_input_hashes"]
    return folder / FRAMES, inputs["candidate_frames"], folder / MOVEMENT, inputs["movement_state"]


def dense_inputs(grid):
    frame_path, frame_hash, state_path, state_hash = grid
    raw = read_checked(frame_path, frame_hash,
                       lambda file: pd.read_parquet(file, columns=["FrameID", VIGOR, "CaptureEpochMs"]))
    state = read_checked(state_path, state_hash,
                         lambda file: pd.read_parquet(file, columns=["FrameID", "valid", "moving"]))
    if not np.array_equal(raw.FrameID, state.FrameID) or np.any(np.diff(raw.FrameID) <= 0):
        raise ValueError(f"{frame_path}: movement and signal grids differ")
    epoch, = raw.CaptureEpochMs.unique()
    valid = state.valid.to_numpy()
    moving = state.moving.to_numpy() & valid
    values = raw[VIGOR].to_numpy(dtype=float)
    finite = moving & np.isfinite(values)
    ids = raw.FrameID.to_numpy(dtype=np.int64)
    return ids[finite], values[finite], epoch, ids[valid], moving[valid]


def exact_ratios(compact, output, assays):
    start = execution_snapshot(Path(__file__), output / "trace-execution.json")
    trials = pd.read_parquet(compact / "window-outcomes.parquet")
    prior_bindings = json.loads((compact / "window-inputs.json").read_bytes())["inputs"]
    selected = trials.loc[trials.assay.isin(assays)]
    ordinary = {rid for rid, bindings in prior_bindings.items()
                if any("standard-observation-20261205-v1" in path and "figure-inputs.json" in path
                       for path in bindings)}
    representatives = set(selected.loc[selected.fish_id.isin(ordinary)].groupby(["assay", "group"]).fish_id.first())

    def acquisition(item):
        rid, rows = item
        bindings = prior_bindings[rid]
        receipt_path, = [Path(name) for name in bindings
                         if Path(name).name in ("qc-receipt.json", "verified.json")]
        receipt = read_checked(receipt_path, bindings[str(receipt_path)], json.load)
        products = {Path(key).name: (receipt_path.parent / key, sha) for key, sha in receipt["files"].items()}
        grid = resolve_grid(receipt_path, receipt, rid, bindings)

        def product(name, read):
            path, sha = products[name]
            bindings[str(path)] = sha
            return read_checked(path, sha, read)

        use_compact = all(name in products for name in (
            "figure-positive-bout-vigor.parquet", "whole-recording-bouts.parquet",
            "detector-valid-runs.parquet", "candidate-grid700_activity_summary.json", "figure-inputs.json",
        ))
        full = None
        if not use_compact or rid in representatives:
            full = dense_inputs(grid)
            bindings.update({str(grid[0]): grid[1], str(grid[2]): grid[3]})
        if use_compact:
            info = product("figure-inputs.json", json.load)
            epoch = info["capture_epoch_ms"]
            summary = product("candidate-grid700_activity_summary.json", json.load)
            if (summary["tracking_support_version"] != DETECTOR_SETTINGS["id"] or
                    summary["detector"]["sg_vigor_support_relative_to_node_inclusive"] !=
                    DETECTOR_SETTINGS["sg_vigor_support_relative_to_node_inclusive"]):
                raise ValueError(f"{rid}: incompatible detector and SG support")
            series = product("figure-positive-bout-vigor.parquet",
                             lambda file: pd.read_parquet(file, columns=["FrameID", VIGOR]))
            ids = series.FrameID.to_numpy(dtype=np.int64)
            speed = series[VIGOR].to_numpy(dtype=float)
            run_columns = ["first_grid_id", "last_grid_id"]
            bouts = product("whole-recording-bouts.parquet",
                            lambda file: pd.read_parquet(file, columns=run_columns))
            valid_runs = product("detector-valid-runs.parquet",
                                 lambda file: pd.read_parquet(file, columns=run_columns))
            validate_finite_support(rid, ids, bouts, require_full=False)
            support = finite_support(bouts)
            if full is not None:
                full_ids, full_vigor, full_epoch, _, _ = full
                positive = full_vigor > 0
                validate_finite_support(rid, full_ids, bouts, require_full=True)
                if epoch != full_epoch:
                    raise ValueError(f"{rid}: compact and full capture epochs differ")
                np.testing.assert_array_equal(ids, full_ids[positive])
                np.testing.assert_array_equal(speed, full_vigor[positive])
            finite_count = lambda bounds: counts_in_runs(support, bounds, epoch)
        else:
            ids, speed, epoch, motion_ids, motion = full
            finite_count = None
        if np.any(np.diff(ids) <= 0) or np.any(speed < 0):
            raise ValueError(f"{rid}: invalid finite grid")
        result = []
        for row in rows.itertuples(index=False):
            # Pulse overlaps were bound and evaluated during compact event replay.
            window, _, _, metrics = evaluate_margin(ids, speed, epoch, row.cue_ms,
                row.cue_ms + row.endpoint_ms_from_cue, row.margin_ms, (), finite_count=finite_count)
            if use_compact and full is not None:
                full_ids, full_vigor, _, _, _ = full
                _, _, _, direct = evaluate_margin(full_ids, full_vigor, epoch, row.cue_ms,
                    row.cue_ms + row.endpoint_ms_from_cue, row.margin_ms, ())
                np.testing.assert_allclose(list(metrics.values()), list(direct.values()), rtol=0, atol=1e-12,
                                           equal_nan=True, err_msg=f"{rid}: compact and full window outcomes differ")
            expected = (row.baseline_positive_samples, row.response_positive_samples)
            counts = tuple(metrics[name + "_positive_samples"] for name in ("baseline", "response"))
            if counts != expected:
                raise ValueError(f"{rid}: timed positive counts disagree with compact replay")
            np.testing.assert_allclose(metrics["log_median_difference"],
                                       row.response_minus_baseline_log_median, rtol=0, atol=1e-12, equal_nan=True)
            result_row = {name: getattr(row, name) for name in KEY + ["margin_ms"]}
            result_row["arithmetic_ratio"] = metrics["arithmetic_ratio"]
            for name, bounds in zip(("baseline", "response"), window, strict=True):
                if use_compact:
                    valid_count = counts_in_runs(valid_runs, bounds, epoch)
                    moving_count = counts_in_runs(bouts, bounds, epoch)
                else:
                    motion_part = motion[grid_slice(motion_ids, epoch, bounds)]
                    valid_count, moving_count = len(motion_part), int(motion_part.sum())
                if use_compact and full is not None:
                    _, _, _, full_motion_ids, full_motion = full
                    motion_part = full_motion[grid_slice(full_motion_ids, epoch, bounds)]
                    if (valid_count, moving_count) != (len(motion_part), int(motion_part.sum())):
                        raise ValueError(f"{rid}: compact and full detector exposure differ")
                finite_vigor = metrics[name + "_finite_samples"]
                if not finite_vigor <= moving_count <= valid_count:
                    raise ValueError(f"{rid}: inconsistent finite, moving and valid counts")
                result_row.update({
                    f"{name}_arithmetic_mean": metrics[name + "_mean"],
                    f"{name}_finite_vigor_samples": finite_vigor,
                    f"{name}_detector_valid_samples": valid_count,
                    f"{name}_moving_samples": moving_count,
                })
            result.append(result_row)
        route = "compact-full-crosschecked" if full is not None and use_compact else "compact" if use_compact else "full"
        return rid, result, {"files": bindings, "finite_support_route": route,
                             "upstream_frame_sha256": grid[1], "upstream_movement_sha256": grid[3]}

    rows, input_bindings = [], {}
    acquisitions = selected.groupby("fish_id", sort=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (rid, result, bindings) in enumerate(pool.map(acquisition, acquisitions), 1):
            rows.extend(result)
            input_bindings[rid] = bindings
            if i % 10 == 0:
                print(f"Authenticated finite vigor for {i}/{len(acquisitions)} acquisitions", flush=True)
    if any(file_hash(Path(path)) != sha for path, sha in start["sources"].items()):
        raise ValueError("A bound source changed during Trace calculation")
    pd.DataFrame(rows).to_parquet(output / "finite-ratios.parquet", index=False)
    (output / "finite-ratio-inputs.json").write_text(json.dumps(input_bindings, indent=2), encoding="utf-8")



def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def execution_snapshot(producer, manifest):
    source_dir = manifest.parent / "execution-sources"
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


def delay_shard(path, preview):
    metadata = json.loads((path / "input-provenance.json").read_bytes())
    original = read_checked(path / "trials.parquet", metadata["shard_sha256"]["trials.parquet"], pd.read_parquet)
    original = original.rename(columns={
        "fish": "fish_id", "condition": "group", "trial": "acquisition_cs",
        "endpoint_relative_ms": "endpoint_ms_from_cue", "paired_us_ordinal": "paired_us",
    })
    original["assay"] = "Delay"
    identifiers = KEY + ["cue_ms", "paired_us", "endpoint_ms_from_cue"]
    outputs = []
    for margin in (100, 0):
        part = original[identifiers].copy()
        part["margin_ms"] = margin
        names = {
            "arithmetic_ratio": "arithmetic_ratio",
            "log_difference": "response_minus_baseline_log_median",
        }
        for label in ("baseline", "response"):
            for source, dest in (
                ("vigor_log_median", "log_median"), ("vigor_mean", "arithmetic_mean"),
                ("unrelated_us_ordinals", "unrelated_us_ids"), ("valid_nodes", "detector_valid_samples"),
                ("moving_nodes", "moving_samples"), ("finite_vigor_nodes", "finite_vigor_samples"),
                ("positive_vigor_nodes", "positive_samples"),
            ):
                names[f"{label}_{source}"] = f"{label}_{dest}"
        for from_name, to_name in names.items():
            source_column = f"{from_name}_{margin}ms"
            part[to_name] = original[source_column] if source_column in original else pd.NA
            if from_name.endswith("unrelated_us_ordinals"):
                part[to_name] = part[to_name].map(lambda values: ",".join(map(str, values)))
        outputs.append(part)
    delay = pd.concat(outputs, ignore_index=True)
    identity = KEY + ["margin_ms"]
    shared = preview[identity].merge(delay, on=identity, validate="one_to_one", how="left", indicator=True)
    if not shared._merge.eq("both").all():
        raise ValueError("Figure 2 Delay roster is missing from the authenticated Delay shard")
    shared = shared.drop(columns="_merge")
    bound = preview.set_index(identity).sort_index()
    generated = shared.set_index(identity).sort_index()
    for col in ("cue_ms", "paired_us", "endpoint_ms_from_cue", "baseline_log_median",
                "response_log_median", "response_minus_baseline_log_median"):
        np.testing.assert_allclose(bound[col].to_numpy(dtype=float), generated[col].to_numpy(dtype=float),
                                   rtol=0, atol=1e-12, equal_nan=True, err_msg=f"Delay cross-check: {col}")
    for col in ("baseline_unrelated_us_ids", "response_unrelated_us_ids"):
        if not bound[col].eq(generated[col]).all():
            raise ValueError(f"Delay cross-check: {col}")
    for label in ("baseline", "response"):
        name = f"{label}_positive_samples"
        index = delay.set_index(identity).index
        delay[name] = delay[name].fillna(bound[name].reindex(index).reset_index(drop=True))
    delay["figure3"] = True
    keyed = delay[identity].merge(preview[identity].assign(figure2=True), how="left", on=identity,
                                 validate="one_to_one")
    delay["figure2"] = keyed.figure2.eq(True)
    return delay, metadata


def finalize(compact, output, ratios_folder, delay_folder):
    trials = pd.read_parquet(compact / "window-outcomes.parquet")
    replay_check = json.loads((compact / "replay-comparison.json").read_bytes())
    if (replay_check["sha256_locked"] != file_hash(compact / "window-outcomes.parquet")
            or replay_check["identical_rows"] != len(trials)):
        raise ValueError("Timing replay comparison does not bind the exact locked rows")
    compact_trace = trials.loc[~trials.assay.eq("Delay")]
    delay, delay_bindings = delay_shard(delay_folder, trials.loc[trials.assay.eq("Delay")])
    ratios = pd.read_parquet(ratios_folder / "finite-ratios.parquet")
    trace = compact_trace.merge(ratios, how="outer", on=KEY + ["margin_ms"], validate="one_to_one", indicator=True)
    if not trace._merge.eq("both").all():
        raise ValueError("Finite vigor ratios and Trace event-window rows disagree")
    trace = trace.drop(columns="_merge").assign(figure2=True, figure3=False)
    final = pd.concat([delay, trace], ignore_index=True)
    final["paired_us"] = final.paired_us.astype("Int64")
    for field in ("arithmetic_ratio", "response_minus_baseline_log_median"):
        final = final.drop(columns=[name for name in final if name.startswith(field + "_")])
        wide = final.pivot(index=KEY, columns="margin_ms", values=field)
        wide[field + "_defined_both"] = wide[0].notna() & wide[100].notna()
        wide[field + "_100ms_minus_0ms"] = wide[100] - wide[0]
        final = final.merge(wide.iloc[:, -2:].reset_index(), on=KEY, validate="many_to_one")
    for label in ("baseline", "response"):
        final[f"{label}_positive_samples"] = final[f"{label}_positive_samples"].astype("Int64")
    # Apply Figure 2 eligibility before writing either margin or calculating
    # summaries. Figure 3 has its own flag and keeps its original contributors.
    from scripts.paper.figure_02.population import flag_figure2

    final["figure2"] = flag_figure2(final)
    final.to_parquet(output / "window-outcomes.parquet", index=False)
    summaries = []
    for scope in ("figure2", "figure3"):
        subset = final.loc[final[scope] & final.acquisition_cs.between(5, 94)].copy()
        for label in ("baseline", "response"):
            subset[f"{label}_us_overlap"] = subset[f"{label}_unrelated_us_ids"].ne("").astype(int)
        rows = []
        for (assay, group), part in subset.groupby(["assay", "group"]):
            fields = KEY + ["arithmetic_ratio", "baseline_us_overlap", "response_us_overlap"]
            primary = part.loc[part.margin_ms.eq(100), fields]
            zero = part.loc[part.margin_ms.eq(0), fields].rename(columns={
                field: field + "_zero_margin" for field in fields if field not in KEY
            })
            summary = ratio_comparison(primary.merge(zero, on=KEY, validate="one_to_one"))
            rows.append({"assay": assay, "group": group,
                         "crossed_one_on_common": summary["crossed_one_on_common"],
                         "overlap_trials_100ms": summary["overlap_trials_100ms"],
                         "overlap_trials_0ms": summary["overlap_trials_0ms"]})
        summaries.append(window_summary(subset).merge(pd.DataFrame(rows), on=["assay", "group"],
                                                       validate="many_to_one").assign(scope=scope))
    pd.concat(summaries, ignore_index=True).to_csv(output / "window-summary.csv", index=False)
    bindings = json.loads((compact / "window-inputs.json").read_bytes())
    for rid, route in json.loads((ratios_folder / "finite-ratio-inputs.json").read_bytes()).items():
        bindings["inputs"][rid].update(route["files"])
        bindings.setdefault("finite_support_routes", {})[rid] = {k: v for k, v in route.items() if k != "files"}
    bindings["delay_shard"] = {
        "path": str(delay_folder / "input-provenance.json"),
        "sha256": file_hash(delay_folder / "input-provenance.json"),
        "sample_sources": delay_bindings["sample_sources"],
    }
    bindings["arithmetic_ratio"] = "Response mean divided by baseline mean across finite valid moving nodes, including zero."
    (output / "window-inputs.json").write_text(json.dumps(bindings, indent=2), encoding="utf-8")
    repo = Path.cwd()
    sources = [Path(__file__), Path(__file__).with_name("replay_event_windows.py"),
               repo / "src/classical_conditioning/analysis/cs_us_windows.py",
               repo / "src/classical_conditioning/config/reviewed_cs_us_pairs.json", repo / "uv.lock"]
    for script in sources[:-1]:
        (output / script.name).write_bytes(script.read_bytes())
    (output / "replay-comparison.json").write_bytes((compact / "replay-comparison.json").read_bytes())
    for folder, name, snapshots in (
        (compact, "timing-execution", "timing-execution-sources"),
        (ratios_folder, "trace-execution", "execution-sources"),
    ):
        record = folder / (name + ".json")
        (output / record.name).write_bytes(record.read_bytes())
        target = output / (name + "-sources")
        target.mkdir(exist_ok=True)
        for path, digest in json.loads(record.read_bytes())["sources"].items():
            saved = folder / snapshots / Path(path).name
            (target / saved.name).write_bytes(read_checked(saved, digest, lambda stream: stream.read()))
    manifest = {
        "version": "cs-us-event-windows-20261207-v1",
        "operation": "Canonical trial-window ledger for Figure 2 G–I and Figure 3 Delay",
        "command": sys.orig_argv, "python": sys.version,
        "package_versions": {lib: version(lib) for lib in ("numpy", "pandas", "pyarrow")},
        "repository_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": {
            str(delay_folder / "input-provenance.json"): bindings["delay_shard"]["sha256"],
            str(Path(bindings["parent"]) / "version-lock.json"): bindings["parent_lock_sha256"],
        },
        "sources": {str(path): file_hash(path) for path in sources},
        "files": {p.relative_to(output).as_posix(): file_hash(p) for p in output.rglob("*")
                  if p.is_file() and p.name != "manifest.json"},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("calculate", "finalize"))
    parser.add_argument("compact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assay", nargs="+", choices=("Delay", "3 s trace", "10 s trace"))
    parser.add_argument("--ratios", type=Path)
    parser.add_argument("--delay-shard", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    if args.step == "calculate":
        exact_ratios(args.compact, args.output, args.assay)
    else:
        finalize(args.compact, args.output, args.ratios, args.delay_shard)
