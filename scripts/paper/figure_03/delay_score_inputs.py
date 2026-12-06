"""Reproduce the individual expression scores from the 5 December Delay pool."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# These workflow entry points import sibling modules by executable-script name.
WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows" / "metrics"
sys.path.insert(0, str(WORKFLOWS))
import pool_delay_observations as pool
from replay_stimulus_gates import measurements


SNAPSHOT = "81029c7f57a870f747d4eefe45f6f9cf6969b49f1c630eb52f8cd1546095466e"
MANIFEST_SHA = "9d5f961462f6e60f6353688fe166da1ce1ee3f63783c2cff12e387ff8862ab4e"
VIGOR = "legacy_distal_angular_speed_rad_per_ms"


def stimulus_windows(row):
    """Audit logged US intervals against each CS window on the original clock."""
    events = measurements(pool.checked(Path(row["protocol_path"]), row["protocol_sha256"]))
    if len(events["CS"]) != 94 or len(events["US"]) != 79:
        raise ValueError(f"{row['recording_id']}: unexpected event count")
    pulses = list(events["US"].values())
    # Three rounded priming edges across two source logs have unknown milliseconds.
    # For such pulses, use the widest bounds consistent with pulse ordinal order.
    known_starts = [(i, s) for i, (s, _) in enumerate(pulses) if s is not None]
    known_ends = [(i, e) for i, (_, e) in enumerate(pulses) if e is not None]
    if sorted(x for _, x in known_starts) != [x for _, x in known_starts] or (
        sorted(x for _, x in known_ends) != [x for _, x in known_ends]
    ):
        raise ValueError("US ordinal order changed")
    bounds = []
    for i, (begin, end) in enumerate(pulses):
        earliest = begin if begin is not None else max((s for j, s in known_starts if j < i), default=-np.inf)
        latest = end if end is not None else min((e for j, e in known_ends if j > i), default=np.inf)
        if earliest >= latest:
            raise ValueError("Nonpositive logged pulse duration")
        bounds.append((earliest, latest))
    result = []
    for trial, (cue, _) in events["CS"].items():
        if cue is None:
            raise ValueError("No exact CS onset for overlap audit")
        base = any(b < cue and e > cue - 15000 for b, e in bounds)
        resp = any(b < cue + 9000 and e > cue for b, e in bounds)
        early = any(b < cue + 8000 and e > cue for b, e in bounds)
        result.append((trial, base, resp, base or resp, base or early, cue))
    return pd.DataFrame(result, columns=["trial", "baseline_us_overlap", "response_us_overlap", "shock_overlap",
                                         "shock_overlap_8s", "cue_ms"])


def physical_samples(row, trials, bindings):
    """Return the sorted positive moving grid samples, with the original capture epoch."""
    receipt = Path(row["receipt"])
    data = pool.checked(receipt, row["receipt_sha256"])
    folder = Path(row["cs_results"]).parent

    def checked_json(path, digest):
        bindings[str(path)] = digest
        return json.loads(pool.checked(path, digest))

    def checked_columns(path, digest, columns):
        bindings[str(path)] = digest
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"{path}: sample file digest differs")
            handle.seek(0)
            return pd.read_parquet(handle, columns=columns)

    if receipt.name == "manifest.sha256":
        hashes = {name: h for h, name in (line.split(None, 1) for line in data.decode().splitlines())}
        summary = checked_json(folder / "diagnostic-summary.json", hashes["diagnostic-summary.json"])
        proc = folder / "processed" / "Processed data" / row["fish"]
        frames, states = list(summary["input_hashes"])
        signal = checked_columns(proc / frames, summary["input_hashes"][frames], ["FrameID", VIGOR])
        motion = checked_columns(proc / states, summary["input_hashes"][states], ["FrameID", "valid", "moving"])
        if not np.array_equal(signal.FrameID, motion.FrameID):
            raise ValueError("Special-clock movement and signal grids differ")
        series = signal.loc[motion.valid & motion.moving & np.isfinite(signal[VIGOR]) & signal[VIGOR].gt(0)]
        epoch = summary["capture_epoch_ms"]
    else:
        doc = json.loads(data)
        if "evidence_rows" in doc:
            entries = [e for e in doc["evidence_rows"] if e.get("recording_id") == row["fish"]
                       and e.get("figure_inputs_manifest") == str(folder / "figure-inputs.json")]
            if len(entries) != 1:
                raise ValueError(f"{row['fish']}: ambiguous saved sample manifest")
            entry = entries[0]
            figure = checked_json(folder / "figure-inputs.json", entry["figure_inputs_manifest_sha256"])
            path = folder / "figure-positive-bout-vigor.parquet"
            sample_hash = figure["files"][path.name]
            epoch = figure["capture_epoch_ms"]
        elif "capture_epoch_ms" in trials:
            epochs = trials.capture_epoch_ms.unique()
            if len(epochs) != 1:
                raise ValueError("Multiple capture epochs in a single recording")
            epoch = int(epochs[0])
            path = folder / "figure-positive-bout-vigor.parquet"
            sample_hash = doc["files"][str(path.relative_to(receipt.parent))]
        else:
            path = folder / "positive-bout-vigor.parquet"
            sample_hash = doc["files"][str(path.relative_to(receipt.parent))]
            measurements_path = folder / "measurements.json"
            info = checked_json(measurements_path, doc["files"][str(measurements_path.relative_to(receipt.parent))])
            clock = receipt.parent / "processed" / "Quality checks" / row["fish"] / "grid700_preprocessing_summary.json"
            epoch = checked_json(clock, info["clock_sha256"])["capture_clock"]["epoch_ms"]
        series = checked_columns(path, sample_hash, ["FrameID", VIGOR])
    ids, values = series.FrameID.to_numpy(), series[VIGOR].to_numpy(dtype=float)
    if np.any(np.diff(ids) <= 0) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{row['fish']}: invalid positive sample grid")
    return ids, np.log(values), int(epoch)


def exact_windows(row, trials, bindings):
    ids, log_vigor, epoch = physical_samples(row, trials, bindings)
    values = []
    for event in trials.itertuples(index=False):
        start = event.cue_ms - epoch
        # ceil(700 * milliseconds / 1000) is exact even at an integer grid boundary.
        edges = -np.floor_divide(-(start + np.array([-15000, 0, 8000, 9000])) * 7, 10)
        a, b, c, d = np.searchsorted(ids, edges)
        samples = [log_vigor[a:b], log_vigor[b:c], log_vigor[b:d]]
        med = [np.median(part) if len(part) else np.nan for part in samples]
        if not np.allclose([med[0], med[2]], [event.baseline_log_median, event.response_log_median],
                           rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"{row['fish']} CS {event.trial}: saved 9-second window replay differs")
        values.append((event.trial, med[1], b-a, c-b, d-b))
    return pd.DataFrame(values, columns=["trial", "response_log_median_8s", "baseline_positive_samples",
                                         "response_positive_samples_8s", "response_positive_samples_9s"])


def movement_windows(bins):
    """Detector-defined moving time divided by valid exposure for each window."""
    pieces = []
    for name, lo, hi in (("baseline", -15, 0), ("response", 0, 8), ("response_9s", 0, 9)):
        selected = bins.loc[bins.bin_start_s.ge(lo) & bins.bin_start_s.lt(hi)]
        counts = selected.groupby("trial")[["detector_valid_nodes", "moving_nodes"]].sum()
        counts.columns = [f"{name}_valid_nodes", f"{name}_moving_nodes"]
        valid = counts.iloc[:, 0]
        counts[f"{name}_moving_pct"] = 100 * counts.iloc[:, 1] / valid.where(valid > 0)
        pieces.append(counts)
    return pd.concat(pieces, axis=1)


def fish_scores(trials):
    rows = []
    for (condition, fish), data in trials.groupby(["condition", "fish"], sort=True):
        row = dict(condition=condition, fish=fish)
        for prefix, column in (("", "primary_outcome"), ("historical_", "outcome"),
                               ("masked_9s_", "masked_9s_outcome"), ("movement_", "movement")):
            for name in ("pre", "late", "test"):
                samples = data.loc[data.epoch.eq(name.title()), column].dropna()
                row[prefix + "n_" + name] = len(samples)
                row[prefix + name] = samples.median() if len(samples) else np.nan
            row[prefix + "score"] = row[prefix + "pre"] - row[prefix + "late"]
        row["eligible"] = np.isfinite(row["score"])
        row["eligible_six"] = row["n_pre"] >= 6 and row["n_late"] >= 6
        rows.append(row)
    return pd.DataFrame(rows)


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
    trial_tables, bin_tables, sample_sources = [], [], {}
    for row in passed.to_dict("records"):
        rid = row["fish"]
        bins, trials, inputs = pool.read_fish(row, originals[rid])
        if inputs != manifest["inputs"][rid]:
            raise ValueError(f"{rid}: source identities differ from the selected snapshot")
        bins = bins.rename(columns={"acquisition_cs": "trial"})
        bins["bin_start_s"] = bins.bin_start_ms / 1000
        bins["condition"] = row["condition"]
        trials = trials.rename(columns={"acquisition_cs": "trial", "condition_id": "condition",
                                        "response_minus_baseline_log_median": "outcome"})
        trials = trials.loc[:, trials.columns.isin(["trial", "fish", "condition", "baseline_log_median",
                                                    "response_log_median", "outcome", "capture_epoch_ms"])]
        overlap = stimulus_windows(row)
        trials = trials.merge(overlap, on="trial", validate="one_to_one").join(movement_windows(bins), on="trial", validate="one_to_one")
        extra = {}
        windows = exact_windows(row, trials, extra)
        sample_sources[rid] = extra
        trials = trials.merge(windows, on="trial", validate="one_to_one")
        for name, lo, hi, count in (("baseline", -15, 0, "baseline_positive_samples"),
                                    ("response_8s", 0, 8, "response_positive_samples_8s"),
                                    ("response_9s", 0, 9, "response_positive_samples_9s")):
            totals = bins.loc[bins.bin_start_s.ge(lo) & bins.bin_start_s.lt(hi)].groupby("trial").positive_vigor_nodes.sum()
            if not np.array_equal(trials[count], trials.trial.map(totals)):
                raise ValueError(f"{rid}: {name} positive sample counts disagree with stored bins")
        trials["masked_9s_outcome"] = trials.outcome.mask(trials.shock_overlap)
        trials["outcome_8s"] = trials.response_log_median_8s - trials.baseline_log_median
        trials["primary_outcome"] = trials.outcome_8s.mask(trials.shock_overlap_8s)
        trials["movement_unmasked"] = trials.response_moving_pct - trials.baseline_moving_pct
        trials["movement"] = trials.movement_unmasked.mask(trials.shock_overlap_8s)
        trials["epoch"] = pd.cut(trials.trial, [4, 14, 39, 64, 94], labels=["Pre", "Training", "Late", "Test"])
        bins = bins[["fish", "condition", "trial", "bin_start_s", "delta_log_vigor", "bin_log_vigor",
                     "detector_valid_nodes", "moving_nodes", "positive_vigor_nodes"]]
        bin_tables.append(bins.merge(overlap, on="trial", validate="many_to_one"))
        trial_tables.append(trials)
    all_trials = pd.concat(trial_tables, ignore_index=True)
    all_bins = pd.concat(bin_tables, ignore_index=True)
    metadata = dict(snapshot=SNAPSHOT, manifest_sha256=MANIFEST_SHA, manifest_path=str(snapshot / "manifest.json"),
                    inventory_sha256=manifest["numerical_files_sha256"]["delay-inventory.csv"],
                    queue_sha256=pool.QUEUE_SHA, policy_sha256=manifest["policy_sha256"],
                    trial_sources=manifest["inputs"], protocol_sources=dict(zip(passed.protocol_path, passed.protocol_sha256)),
                    sample_sources=sample_sources, replayed_trial_windows_9s=len(all_trials),
                    legend_definition="On each trial we subtract the median natural log of positive in-bout legacy distal "
                    "angular speed (rad/ms) during the 15 s before cue onset from its median during the first 8 s of "
                    "the cue, using detector-valid moving 700 Hz samples. A window with no positive sample has undefined "
                    "vigor. We omit trials where a logged US could intersect either window. For movement, each window’s "
                    "percentage is 100 × moving samples / detector-valid samples; valid immobility contributes zero.")
    return fish_scores(all_trials), all_trials, all_bins, inventory, metadata


if __name__ == "__main__":
    scores, trials, bins, inventory, _ = load_inputs()
    print(scores.groupby("condition")[["eligible", "eligible_six", "score", "movement_score"]].agg(["count", "median"]))
    print(trials.groupby(["condition", "epoch"], observed=True).shock_overlap.agg(["sum", "count"]))
