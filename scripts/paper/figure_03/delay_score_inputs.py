"""Reproduce the individual expression scores from the 5 December Delay pool."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scripts.paper.figure_03.delay_event_windows import (
    FRAME, STATE, VIGOR, replay_event_windows,
)
from classical_conditioning.analysis.cs_us_windows import counts_in_runs, pulse_bounds, validate_finite_support
from classical_conditioning.pc_working_storage import canonical_pc_reference
from classical_conditioning.preprocessing.bout_detector import DETECTOR_SETTINGS

# These workflow entry points import sibling modules by executable-script name.
WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows" / "metrics"
sys.path.insert(0, str(WORKFLOWS))
import pool_delay_observations as pool
from replay_stimulus_gates import measurements


SNAPSHOT = "81029c7f57a870f747d4eefe45f6f9cf6969b49f1c630eb52f8cd1546095466e"
MANIFEST_SHA = "9d5f961462f6e60f6353688fe166da1ce1ee3f63783c2cff12e387ff8862ab4e"


def stimulus_windows(row):
    """Audit logged US intervals against each CS window on the original clock."""
    events = measurements(pool.checked(Path(row["protocol_path"]), row["protocol_sha256"]))
    if len(events["CS"]) != 94 or len(events["US"]) != 79:
        raise ValueError(f"{row['recording_id']}: unexpected event count")
    bounds = pulse_bounds([SimpleNamespace(Beg=begin, End=end) for begin, end in events["US"].values()])
    if any(begin >= end for begin, end in bounds):
        raise ValueError("Nonpositive logged pulse duration")
    result = []
    for trial, (cue, _) in events["CS"].items():
        if cue is None:
            raise ValueError("No exact CS onset for overlap audit")
        result.append((trial, cue))
    return pd.DataFrame(result, columns=["trial", "cue_ms"]), events, bounds


def physical_samples(row, bindings, *, verify_full_grid=False):
    """Resolve the exact sample grid, using compact state runs only when necessary."""
    receipt = Path(row["receipt"])
    data = pool.checked(receipt, row["receipt_sha256"])
    folder = Path(row["cs_results"]).parent

    def checked_json(path, digest):
        bindings[str(path)] = digest
        return json.loads(pool.checked(path, digest))

    def checked_columns(path, digest, columns):
        bindings[str(path)] = digest
        with canonical_pc_reference(path).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"{path}: sample file digest differs")
            handle.seek(0)
            return pd.read_parquet(handle, columns=columns)

    if receipt.name == "manifest.sha256":
        hashes = {name: h for h, name in (line.split(None, 1) for line in data.decode().splitlines())}
        summary = checked_json(folder / "diagnostic-summary.json", hashes["diagnostic-summary.json"])
        proc = folder / "processed" / "Processed data" / row["fish"]
        hashes = summary["input_hashes"]
        paths = {name: proc / name for name in (FRAME, STATE)}
        epoch = summary["capture_epoch_ms"]
    else:
        doc = json.loads(data)
        case_receipt = receipt
        retained = {}
        if "evidence_rows" in doc:
            entries = [e for e in doc["evidence_rows"] if e.get("recording_id") == row["fish"]
                       and e.get("figure_inputs_manifest") == str(folder / "figure-inputs.json")]
            if len(entries) != 1:
                raise ValueError(f"{row['fish']}: ambiguous saved sample manifest")
            entry = entries[0]
            figure = checked_json(folder / "figure-inputs.json", entry["figure_inputs_manifest_sha256"])
            case_receipt = Path(entry["case_receipt"])
            doc = checked_json(case_receipt, entry["case_receipt_sha256"])
            retained = entry.get("retained_full_inputs", {})
        else:
            path = folder / "figure-inputs.json"
            if str(path.relative_to(receipt.parent)) in doc["files"]:
                figure = checked_json(path, doc["files"][str(path.relative_to(receipt.parent))])
            else:
                figure = None
        proc = case_receipt.parent / "processed" / "Processed data" / row["fish"]
        paths = {name: Path(retained[name]["path"]) if name in retained else proc / name
                 for name in (FRAME, STATE)}
        if figure is None:
            path = folder / "measurements.json"
            measured = checked_json(path, doc["files"][str(path.relative_to(receipt.parent))])
            clock = receipt.parent / "processed" / "Quality checks" / row["fish"] / "grid700_preprocessing_summary.json"
            epoch = checked_json(clock, measured["clock_sha256"])["capture_clock"]["epoch_ms"]
            hashes = {name: measured["generation_inputs"][str(path)] for name, path in paths.items()}
        else:
            epoch = figure["capture_epoch_ms"]
            inputs = figure["candidate_trial_input_hashes"]
            hashes = {FRAME: inputs["candidate_frames"], STATE: inputs["movement_state"]}
        if any(hashes[name] != retained[name]["sha256"] for name in paths if name in retained):
            raise ValueError(f"{row['fish']}: retained samples differ from compact evidence")

    def to_runs(ids):
        bounds = np.r_[True, np.diff(ids) != 1, True]
        if len(ids) == 0:
            return pd.DataFrame({"first_grid_id": ids, "last_grid_id": ids})
        return pd.DataFrame({"first_grid_id": ids[bounds[:-1]], "last_grid_id": ids[bounds[1:]]})

    compact_names = ("detector-valid-runs.parquet", "whole-recording-bouts.parquet",
                     "candidate-grid700_activity_summary.json", "figure-positive-bout-vigor.parquet")
    compact_available = (
        receipt.name != "manifest.sha256" and "files" in doc and
        all(canonical_pc_reference(folder / f).is_file() for f in compact_names)
    )
    if not compact_available or verify_full_grid:
        signal = checked_columns(paths[FRAME], hashes[FRAME], ["FrameID", VIGOR])
        motion = checked_columns(paths[STATE], hashes[STATE], ["FrameID", "valid", "moving"])
        ids = signal.FrameID.to_numpy()
        if not np.array_equal(ids, motion.FrameID) or np.any(np.diff(ids) <= 0):
            raise ValueError(f"{row['fish']}: movement and signal grids differ")
        moving = motion.valid & motion.moving
        finite = moving & np.isfinite(signal[VIGOR])
        samples = (ids[finite], signal[VIGOR].to_numpy(dtype=float)[finite])
        exposure = (to_runs(ids[motion.valid]), to_runs(ids[moving]))
        row["compact_only"] = False
        if receipt.name != "manifest.sha256":
            validate_finite_support(row["fish"], samples[0], exposure[1], require_full=True)
    else:
        def compact_digest(name):
            matches = [digest for path, digest in doc["files"].items() if Path(path).name == name]
            if len(set(matches)) != 1:
                raise ValueError(f"{row['fish']}: ambiguous compact hash for {name}")
            return matches[0]
        name = "figure-positive-bout-vigor.parquet"
        series = checked_columns(folder / name, figure["files"][name], ["FrameID", VIGOR])
        samples = (series.FrameID.to_numpy(), series[VIGOR].to_numpy(dtype=float))
        exposure = tuple(checked_columns(folder / name, compact_digest(name), ["first_grid_id", "last_grid_id"])
                         for name in ("detector-valid-runs.parquet", "whole-recording-bouts.parquet"))
        name = "candidate-grid700_activity_summary.json"
        summary = checked_json(folder / name, compact_digest(name))
        if (summary["tracking_support_version"] != DETECTOR_SETTINGS["id"] or
                summary["detector"]["sg_vigor_support_relative_to_node_inclusive"] !=
                DETECTOR_SETTINGS["sg_vigor_support_relative_to_node_inclusive"]):
            raise ValueError(f"{row['fish']}: unsupported finite support for compact export")
        validate_finite_support(row["fish"], samples[0], exposure[1], require_full=False)
        row["upstream_grids"] = {str(paths[name]): hashes[name] for name in paths}
        row["compact_only"] = True
        if row["fish"] == "20221115_01":
            full, full_exposure, full_epoch = physical_samples(row.copy(), bindings, verify_full_grid=True)
            positive = full[1] > 0
            if full_epoch != epoch or not np.array_equal(full[0][positive], samples[0]):
                raise ValueError(f"{row['fish']}: compact positive IDs diverge from full grid")
            np.testing.assert_array_equal(full[1][positive], samples[1])
            for full_runs, compact_runs in zip(full_exposure, exposure, strict=True):
                pd.testing.assert_frame_equal(full_runs, compact_runs, check_dtype=False)
    return samples, exposure, int(epoch)


def verify_nominal_inputs(row, trials, bins, samples, exposure, epoch):
    ids, vigor = samples
    positive = vigor > 0
    ids, log_vigor = ids[positive], np.log(vigor[positive])
    by_trial = bins.loc[bins.bin_start_s.between(-15, 8)].groupby("trial")
    for event in trials.itertuples(index=False):
        cue = event.cue_ms
        bounds = ((cue - 15000, cue), (cue, cue + 9000))
        edges = -np.floor_divide(-(np.array([cue - 15000, cue, cue + 9000]) - epoch) * 7, 10)
        a, b, c = np.searchsorted(ids, edges)
        med = [np.median(values) if len(values) else np.nan for values in (log_vigor[a:b], log_vigor[b:c])]
        table = by_trial.get_group(event.trial)
        counts = [counts_in_runs(runs, window, epoch) for runs in exposure for window in bounds]
        expected = [table.loc[table.bin_start_s.lt(0) == is_baseline, name].sum()
                    for name in ("detector_valid_nodes", "moving_nodes", "positive_vigor_nodes")
                    for is_baseline in (True, False)]
        if (counts + [b-a, c-b] != expected or
                not np.allclose(med, [event.baseline_log_median, event.response_log_median],
                                atol=1e-12, rtol=0, equal_nan=True)):
            raise ValueError(f"{row['fish']} CS {event.trial}: saved 9-second window replay differs")


def fish_scores(trials):
    rows = []
    for (condition, fish), data in trials.groupby(["condition", "fish"], sort=True):
        row = dict(condition=condition, fish=fish)
        for prefix, column in (("", "primary_outcome"), ("old_nominal_", "outcome"),
                               ("log_zero_margin_", "log_difference_screened_0ms"),
                               ("movement_", "movement"), ("movement_zero_margin_", "movement_difference_screened_0ms"),
                               ("ratio_", "arithmetic_ratio_screened_100ms"),
                               ("ratio_zero_margin_", "arithmetic_ratio_screened_0ms")):
            for name in ("pre", "late", "test"):
                samples = data.loc[data.epoch.eq(name.title()), column].dropna()
                row[prefix + "n_" + name] = len(samples)
                row[prefix + name] = samples.median() if len(samples) else np.nan
            row[prefix + "score"] = row[prefix + "pre"] - row[prefix + "late"]
        row["eligible"] = np.isfinite(row["score"])
        row["eligible_six"] = row["n_pre"] >= 6 and row["n_late"] >= 6
        rows.append(row)
    return pd.DataFrame(rows)


def read_pool_tables(row, original, expected):
    """Give the byte-pinned reader physical paths, retaining the saved identities."""
    def physical(record, fields):
        return {**record, **{key: str(canonical_pc_reference(record[key]))
                             for key in fields if record.get(key)}}

    bins, trials, inputs = pool.read_fish(
        physical(row, ("receipt", "cs_bins", "cs_results")),
        physical(original, ("cs_one_second_table", "cs_trial_table")),
    )
    bound = {str(canonical_pc_reference(key)): sha for key, sha in expected.items()}
    if len(bound) != len(expected) or inputs != bound:
        raise ValueError(f"{row['recording_id']}: source identities differ from the selected snapshot")
    return bins, trials


def load_inputs():
    """Return scores, trial outcomes, individual heatmap cells, inventory and bindings."""
    snapshot = pool.ROOT / "snapshots" / SNAPSHOT
    manifest = json.loads(pool.checked(snapshot / "manifest.json", MANIFEST_SHA))
    pool.checked(Path(pool.__file__), manifest["method_sha256"])
    inventory = pd.DataFrame(pool.csv_rows(pool.checked(
        snapshot / "delay-inventory.csv", manifest["numerical_files_sha256"]["delay-inventory.csv"])))
    inventory["fish"] = inventory.recording_id
    inventory["condition"] = inventory.assignments.str.split(" / ").str[1]
    if inventory.fish.duplicated().any() or inventory.condition.value_counts().to_dict() != {"Delay": 48, "Control": 46}:
        raise ValueError("Unexpected Delay inventory")
    originals = {r["recording_id"]: r for r in pool.csv_rows(pool.checked(pool.QUEUE / "fish-review-queue.csv", pool.QUEUE_SHA))}
    passed = inventory.loc[inventory.current_rule_eligible.eq("true")]
    if set(passed.fish) != set(manifest["inputs"]) or passed.condition.value_counts().to_dict() != manifest["passed"]:
        raise ValueError("Acquisitions differ from authenticated pool")
    trial_tables, bin_tables, sample_sources, upstream_grids = [], [], {}, {}
    for completed, row in enumerate(passed.to_dict("records"), start=1):
        rid = row["fish"]
        bins, trials = read_pool_tables(row, originals[rid], manifest["inputs"][rid])
        bins = bins.rename(columns={"acquisition_cs": "trial"})
        bins["bin_start_s"] = bins.bin_start_ms / 1000
        bins["condition"] = row["condition"]
        trials = trials.rename(columns={"acquisition_cs": "trial", "condition_id": "condition",
                                        "response_minus_baseline_log_median": "outcome"})
        trials = trials.loc[:, trials.columns.isin(["trial", "fish", "condition", "baseline_log_median",
                                                    "response_log_median", "outcome", "capture_epoch_ms"])]
        alignment, events, pulse_bounds = stimulus_windows(row)
        trials = trials.merge(alignment, on="trial", validate="one_to_one")
        extra = {}
        samples, exposure, epoch = physical_samples(row, extra)
        verify_nominal_inputs(row, trials, bins, samples, exposure, epoch)
        windows = replay_event_windows(row, trials, events, pulse_bounds, epoch, samples, exposure)
        sample_sources[rid] = extra
        upstream_grids[rid] = row.get("upstream_grids", {})
        trials = trials.merge(windows, on="trial", validate="one_to_one")
        trials["primary_outcome"] = trials.log_difference_screened_100ms
        trials["movement"] = trials.movement_difference_screened_100ms
        trials["sparse_positive_export"] = row["compact_only"]
        trials["epoch"] = pd.cut(trials.trial, [4, 14, 39, 64, 94], labels=["Pre", "Training", "Late", "Test"])
        bins = bins[["fish", "condition", "trial", "bin_start_s", "delta_log_vigor", "bin_log_vigor",
                     "detector_valid_nodes", "moving_nodes", "positive_vigor_nodes"]]
        bin_tables.append(bins)
        trial_tables.append(trials)
        if completed == 1 or completed % 10 == 0:
            print(f"Verified and recomputed {completed}/{len(passed)} Delay recordings", flush=True)
    all_trials = pd.concat(trial_tables, ignore_index=True)
    all_bins = pd.concat(bin_tables, ignore_index=True)
    metadata = dict(snapshot=SNAPSHOT, manifest_sha256=MANIFEST_SHA, manifest_path=str(snapshot / "manifest.json"),
                    inventory_sha256=manifest["numerical_files_sha256"]["delay-inventory.csv"],
                    queue_sha256=pool.QUEUE_SHA, policy_sha256=manifest["policy_sha256"],
                    trial_sources=manifest["inputs"], protocol_sources=dict(zip(passed.protocol_path, passed.protocol_sha256)),
                    sample_sources=sample_sources, upstream_grids=upstream_grids,
                    replayed_trial_windows_9s=len(all_trials),
                    legend_definition="On each trial we subtract the median natural log of positive in-bout legacy distal "
                    "angular speed (rad/ms) over the baseline from the response median. We use detector-valid moving "
                    "700 Hz samples in [−15, −0.10) s and [+0.10, E−0.10) s from logged CS onset. E is the logged paired "
                    "US onset or 9 s for unpaired and catch trials. An unrelated US that could intersect either window "
                    "leaves the displayed outcome undefined.")
    return fish_scores(all_trials), all_trials, all_bins, inventory, metadata


def source_snapshot():
    root = Path(__file__).resolve().parents[3]
    sources = [Path(__file__), Path(__file__).with_name("delay_event_windows.py"),
               root / "src/classical_conditioning/analysis/cs_us_windows.py",
               root / "src/classical_conditioning/config/reviewed_cs_us_pairs.json",
               root / "src/classical_conditioning/preprocessing/bout_detector.py",
               root / "src/classical_conditioning/config/protocols.py",
               Path(pool.__file__), WORKFLOWS / "replay_stimulus_gates.py", root / "uv.lock"]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}


def verify_shard(shard, report):
    """Recalculate all source observations and compare them to the published numerical shard."""
    manifest_path = shard / "input-provenance.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    before = source_snapshot()
    _, trials, bins, inventory, meta = load_inputs()
    manifest = json.loads(pool.checked(manifest_path, manifest_hash))
    for own_key in ("sample_sources", "trial_sources", "protocol_sources", "upstream_grids"):
        if manifest[own_key] != meta[own_key]:
            raise ValueError(f"Delay shard {own_key} differs from rechecked inputs")
    for name, replay in (("trials.parquet", trials), ("bins.parquet", bins)):
        saved = pd.read_parquet(shard / name)
        pool.checked(shard / name, manifest["shard_sha256"][name])
        for field in replay.filter(regex=r"_unrelated_us_ordinals_"):
            replay[field], saved[field] = replay[field].map(tuple), saved[field].map(tuple)
        if "paired_us_ordinal" in replay:
            saved["paired_us_ordinal"] = saved["paired_us_ordinal"].astype("Int64")
        pd.testing.assert_frame_equal(replay, saved, check_exact=True)
    saved_inventory = pool.checked(shard / "inventory.csv", manifest["shard_sha256"]["inventory.csv"])
    if saved_inventory.decode().splitlines() != inventory.to_csv(index=False).splitlines():
        raise ValueError("Delay shard inventory differs")
    if source_snapshot() != before:
        raise ValueError("Delay replay code changed during source verification")
    with report.open("x", encoding="utf-8") as stream:
        json.dump({"command": sys.orig_argv, "interpreter": sys.executable, "python": sys.version,
                   "sources_before_and_after": before, "verified_shard": str(manifest_path),
                   "verified_shard_sha256": manifest_hash, "trials_identical": len(trials),
                   "bins_identical": len(bins), "inventory_identical": len(inventory)}, stream, indent=2)
    print(f"Verified identical {len(trials)} trial rows and {len(bins)} bins from the saved Delay inputs", flush=True)


def write_shard(output):
    """Write reusable Delay trial outcomes for the union ledger and Figure 3."""
    from hashlib import file_digest
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    def digest(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    if output.exists():
        raise FileExistsError(output)
    before = source_snapshot()
    with TemporaryDirectory(prefix=".delay-shard-", dir=output.parent) as stage:
        work = Path(stage) / output.name
        work.mkdir()
        _, trials, bins, inventory, provenance = load_inputs()
        trials.to_parquet(work / "trials.parquet", index=False)
        bins.to_parquet(work / "bins.parquet", index=False)
        inventory.to_csv(work / "inventory.csv", index=False)
        root = Path(__file__).resolve().parents[3]
        if source_snapshot() != before:
            raise ValueError("Delay shard code changed during execution")
        provenance["execution"] = {
            "command": sys.orig_argv,
            "interpreter": sys.executable,
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "analysis_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "sources_before_and_after": before,
        }
        provenance["shard_sha256"] = {path.name: digest(path) for path in work.iterdir()}
        (work / "input-provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-shard", type=Path)
    args = parser.parse_args()
    if args.verify_shard:
        verify_shard(args.verify_shard.resolve(), args.output.resolve())
    else:
        write_shard(args.output.resolve())
