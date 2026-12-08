"""Authenticate and harmonize recording-wide CS bins from the December QC catalog."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.workflows.metrics.cohort_observation_review import checked


def load_bins(row):
    """Return one fish's complete CS grid and the SHA-256 bindings actually read."""
    rid = row["recording_id"]
    if (row["status"] != "passed and analyzed"
            or str(row["current_rule_eligible"]).lower() != "true"):
        raise ValueError(f"{rid} has no passing observational release")
    receipt = Path(row["receipt"])
    table = Path(row["cs_bins"])
    bindings = {}

    def read(path, digest):
        data = checked(path, digest)
        bindings[str(path)] = digest
        return data

    raw = read(receipt, row["receipt_sha256"])
    if receipt.name == "manifest.sha256":
        files = dict(line.split(None, 1)[::-1] for line in raw.decode().splitlines())
        config = json.loads(read(receipt.with_name("config.json"), files["config.json"]))
        if config["recording_ids"] != [rid] or table.parent != receipt.parent:
            raise ValueError(f"{rid} incompatible clock-review binding")
        digest = files[table.name]
    elif receipt.name == "verified-saved-inputs.json":
        index = json.loads(raw)
        case, = (r for r in index["evidence_rows"] if r["recording_id"] == rid)
        manifest_path = Path(case["figure_inputs_manifest"])
        manifest = json.loads(read(manifest_path, case["figure_inputs_manifest_sha256"]))
        if manifest["recording_id"] != rid or table.parent != manifest_path.parent:
            raise ValueError(f"{rid} incompatible retained figure manifest")
        digest = manifest["files"][table.name]
    else:
        case = json.loads(raw)
        if case["recording_id"] != rid or case["status"] != "verified":
            raise ValueError(f"{rid} incompatible publication receipt")
        digest = case["files"][str(table.relative_to(receipt.parent))]

    bins = pd.read_parquet(io.BytesIO(read(table, digest))).rename(columns={
        "source_ordinal": "acquisition_cs", "median_log_vigor": "bin_log_vigor",
        "median": "bin_log_vigor", "positive_nodes": "positive_vigor_nodes",
        "eligible_frames": "positive_vigor_nodes", "valid_nodes": "detector_valid_nodes",
    })
    if "recording_id" in bins and not bins.recording_id.eq(rid).all():
        raise ValueError(f"{rid} has another recording's bin data")
    if "bin_start_s" in bins:
        if receipt.name != "manifest.sha256":
            raise ValueError(f"{rid} missing clock-review profile binding")
        profile_path = table.with_name("diagnostic-CS-one-second-profiles.parquet")
        profile = pd.read_parquet(io.BytesIO(read(profile_path, files[profile_path.name])))
        profile = profile.loc[profile["Metric ID"].eq("tail_length_weighted_angular_l1")].rename(
            columns={"Time bin start (s)": "bin_start_s", "Valid sample count": "detector_valid_nodes",
                     "source_ordinal": "acquisition_cs", "Movement probability": "moving_fraction"})
        bins = bins.merge(profile[["acquisition_cs", "bin_start_s", "detector_valid_nodes", "moving_fraction"]],
                          how="left", on=["acquisition_cs", "bin_start_s"], validate="one_to_one")
        bins["moving_nodes"] = np.rint(bins.moving_fraction * bins.detector_valid_nodes)
        bins["bin_start_ms"] = 1000 * bins.bin_start_s

    keys = ["acquisition_cs", "bin_start_ms"]
    counts = ["positive_vigor_nodes", "moving_nodes", "detector_valid_nodes"]
    bins = bins.sort_values(keys).reset_index(drop=True)
    if (not np.array_equal(bins.acquisition_cs, np.repeat(np.arange(1, 95), 40))
            or not np.array_equal(bins.bin_start_ms, np.tile(np.arange(-20000, 20000, 1000), 94))):
        raise ValueError(f"{rid} incomplete or duplicate CS/bin grid")
    nodes = bins[counts].to_numpy(dtype=float)
    if (not np.isfinite(nodes).all() or not np.equal(nodes, np.rint(nodes)).all()
            or (nodes < 0).any() or (nodes > 700).any() or (np.diff(nodes, axis=1) < 0).any()):
        raise ValueError(f"{rid} inconsistent exposure counts")
    if not np.array_equal(np.isfinite(bins.bin_log_vigor), bins.positive_vigor_nodes.gt(0)):
        raise ValueError(f"{rid} conditional vigor disagrees with positive sample count")
    return bins[keys + ["bin_log_vigor"] + counts], bindings
