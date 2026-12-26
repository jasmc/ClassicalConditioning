"""Verify the recording-level CS–US calculation on three saved production grids."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import POLICY
from classical_conditioning.analysis.movement_state import DETECTOR_COLUMNS, METRIC_IDS
from classical_conditioning.analysis.trial_outcomes import aggregate_trial_outcomes, parse_recording_identity
from classical_conditioning.preprocessing.bout_detector import SELECTED_SPEED_COLUMN
from classical_conditioning.preprocessing.frame_clock import (
    CAPTURE_EPOCH, CAPTURE_TIME, attach_grid_onset_status,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(case_dir, nominal):
    rid = case_dir.name
    data = case_dir / "processed" / "Processed data" / rid
    meta = case_dir / "processed" / "Metadata"
    runner_path = case_dir / "routine-runner.json"
    runner = json.loads(runner_path.read_bytes())
    bindings = {str(runner_path): digest(runner_path)}

    def checked(path, expected):
        if digest(path) != expected:
            raise ValueError(f"{path}: evidence differs from its producer")
        bindings[str(path)] = expected
        return path

    def marker(stage, suffix):
        return json.loads(checked(meta / f"{rid}_{suffix}_complete.json",
                                  runner["completion_marker_sha256"][f"{rid}:{stage}"]).read_bytes())

    pre = marker("corrected-preprocess", "grid700-preprocess")
    metrics = marker("activity-metrics", "candidate-grid700")
    motion = marker("movement-state", "movement-candidate-grid700")
    protocol = pd.read_parquet(checked(data / "stimulus_events.parquet", pre["source_protocol_sha256"]))
    protocol = attach_grid_onset_status(protocol, data / "grid700_stimulus_alignment.parquet", pre["alignment_sha256"])
    info_path = case_dir / "processed" / "Quality checks" / rid / "candidate-grid700_activity_summary.json"
    info = json.loads(checked(info_path, metrics["summary_sha256"]).read_bytes())
    epoch = int(info["capture_clock"]["epoch_ms"])
    cs = protocol.loc[protocol.Type.eq("Cycle")].reset_index(drop=True)
    us = protocol.loc[protocol.Type.eq("Reinforcer")].reset_index(drop=True)
    # One Pre-train CS, the first conditioned training pair and a scheduled
    # unreinforced CS. For shortened training, identify the unpaired cue from
    # the actual log. The comparator never imports the pipeline's pair map.
    ordinals = [10, 15, 25]
    keep = []
    for ordinal in ordinals:
        cue = cs.iloc[ordinal-1].Beg
        keep.append([("FrameID", ">=", int((cue-epoch-16000)*.7)-1),
                     ("FrameID", "<", int((cue-epoch+nominal+1000)*.7)+1)])
    ids = ["FrameID", CAPTURE_TIME, CAPTURE_EPOCH]
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from scripts.workflows.verify_historical_trials import ACTIVITY, activity_input
    with activity_input(case_dir / "processed", rid) as source:
        if digest(source) != metrics["metrics_sha256"]:
            raise ValueError(f"{rid}: activity differs from its producer")
        bindings[str(data / ACTIVITY)] = metrics["metrics_sha256"]
        reconstructed = source != data / ACTIVITY
        f = pd.read_parquet(source, columns=ids+["FrameStep", "DeltaTimeMs", *METRIC_IDS], filters=keep)
    m = pd.read_parquet(checked(data / "movement_state_candidates-grid700.parquet", motion["movement_sha256"]),
                        columns=ids+list(DETECTOR_COLUMNS), filters=keep)
    manifest_path = meta / f"{rid}_source_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["artifacts"]["protocol"]["sha256"] != pre["source_protocol_sha256"]:
        raise ValueError("Selected stimulus table differs from the intake manifest")
    cfg = json.loads((case_dir / "config.json").read_bytes())
    identity = parse_recording_identity(manifest["recording_name"], experiment_name=cfg["experiment"])
    table, _ = aggregate_trial_outcomes(f, m, protocol, experiment_name=cfg["experiment"],
        identity=identity, apply_cs_us_policy=True, protocol_sha256=manifest["sources"]["protocol"]["sha256"])
    selected = table.loc[table.cs_us_window_policy.eq(POLICY)].set_index("trial_number")
    comparisons = []
    for ordinal in ordinals:
        row = selected.loc[ordinal]
        cue = int(cs.iloc[ordinal-1].Beg)
        cue_end = int(cs.iloc[ordinal-1].End)
        hits = us.loc[(us.Beg-cue_end-(nominal-10000)).abs().le(200)]
        if len(hits) > 1:
            raise ValueError("Ambiguous independent stimulus association")
        end = int(hits.iloc[0].Beg) if len(hits) else cue+nominal
        if (len(hits) and row.paired_us_ordinal != hits.index[0]+1) or (
                hits.empty and pd.notna(row.paired_us_ordinal)):
            raise ValueError("Independent pairing reconstruction differs")
        for margin, suffix in ((100, ""), (0, "_zero_margin")):
            stats = []
            t = f[CAPTURE_TIME].to_numpy()
            valid = m.valid & m.moving & f.FrameStep.eq(1) & f.DeltaTimeMs.gt(0)
            for lo, hi in [(cue-15000, cue-margin), (cue+margin, end-margin)]:
                v = f.loc[valid & (t >= lo-epoch) & (t < hi-epoch), SELECTED_SPEED_COLUMN].dropna()
                stats.append((v.mean(), np.log(v[v.gt(0)]).median(), len(v)))
            ratio = stats[1][0]/stats[0][0] if stats[0][0] > 0 else np.nan
            expected = [ratio, stats[1][1]-stats[0][1], stats[0][2], stats[1][2]]
            fields = ["arithmetic_ratio", "log_median_difference", "baseline_finite_samples", "response_finite_samples"]
            np.testing.assert_allclose([row[k+suffix] for k in fields], expected, atol=1e-12, rtol=0, equal_nan=True)
            comparisons.append({"cs":ordinal, "margin_ms":margin, "latency_ms":end-cue,
                                **{k:float(v) if np.isfinite(v) else None for k,v in zip(fields, expected)}})
    print(f"Verified {rid} ({cfg['experiment']})", file=sys.stderr, flush=True)
    return {"recording":rid, "experiment":cfg["experiment"], "bindings":bindings,
            "activity_reconstructed": reconstructed, "comparisons":comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentinels", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    sources = [Path(__file__).resolve(), repo / "uv.lock", *(
        repo / "src/classical_conditioning" / name for name in (
            "analysis/cs_us_windows.py", "analysis/trial_outcomes.py", "preprocessing/frame_clock.py",
            "preprocessing/bout_detector.py", "config/reviewed_cs_us_pairs.json"))]
    sources.append(repo / "scripts/workflows/verify_historical_trials.py")
    before = {str(path.relative_to(repo)): digest(path) for path in sources}
    result = [verify(args.sentinels / rid, nominal) for rid, nominal in (
        ("20221115_07", 9000), ("20230419_10", 13000), ("20250715_08", 20000))]
    if before != {str(path.relative_to(repo)): digest(path) for path in sources}:
        raise ValueError("Verification sources changed during replay")
    print(json.dumps({"policy": POLICY, "python": sys.version, "command": sys.argv,
                      "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow")},
                      "source_sha256": before, "cases": result}, indent=2, allow_nan=False))
