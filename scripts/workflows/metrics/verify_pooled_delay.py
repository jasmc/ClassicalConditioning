"""Reproduce a published Delay snapshot from its bound per-fish numerical inputs."""
import argparse
import hashlib
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def authenticated(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path}")
    return data


def fish_values(row, bindings):
    data = {path: authenticated(Path(path), sha) for path, sha in bindings.items()}
    bins = pd.read_parquet(io.BytesIO(data[row.cs_bins]))
    reader = pd.read_csv if row.cs_results.endswith(".csv") else pd.read_parquet
    trials = reader(io.BytesIO(data[row.cs_results]))
    bins = bins.rename(columns={"acquisition_cs":"trial", "source_ordinal":"trial",
        "bin_log_vigor":"log", "median_log_vigor":"log", "median":"log",
        "positive_vigor_nodes":"positive", "eligible_frames":"positive", "positive_nodes":"positive",
        "valid_nodes":"valid", "detector_valid_nodes":"valid", "moving_nodes":"moving"})
    if "bin_start_s" in bins:
        profile_key, = [path for path in data if path.endswith("diagnostic-CS-one-second-profiles.parquet")]
        profile = pd.read_parquet(io.BytesIO(data[profile_key]))
        profile = profile.loc[profile["Metric ID"].eq("tail_length_weighted_angular_l1")].rename(
            columns={"source_ordinal":"trial", "Time bin start (s)":"bin_start_s", "Valid sample count":"valid"})
        profile["moving"] = np.rint(profile["Movement probability"] * profile.valid)
        bins = bins.merge(profile[["trial","bin_start_s","valid","moving"]], on=["trial","bin_start_s"], validate="1:1")
    else:
        bins["bin_start_s"] = bins.bin_start_ms / 1000
    grid = pd.MultiIndex.from_product([range(1,95), range(-20,20)], names=["trial","bin_start_s"])
    bins = bins.set_index(["trial","bin_start_s"]).sort_index()
    pd.testing.assert_index_equal(bins.index, grid, exact=False)
    cube = bins[["log","valid","moving","positive"]].to_numpy().reshape(94,40,4)[4:].copy()
    cube[:,:,0] -= np.nanmedian(cube[:,5:20,0], axis=1)[:,None]
    trials = trials.rename(columns={"source_ordinal":"trial", "acquisition_cs":"trial"}).sort_values("trial")
    np.testing.assert_array_equal(trials.trial, np.arange(1,95))
    return cube, (trials.response_log_median - trials.baseline_log_median).to_numpy()[4:]


def verify(root):
    pointer = json.loads((root / "current.json").read_bytes())
    snapshot = root / "snapshots" / pointer["snapshot"]
    manifest = json.loads(authenticated(snapshot / "manifest.json", pointer["manifest_sha256"]))
    if pointer["policy_sha256"] != manifest["policy_sha256"]:
        raise ValueError("Different policies in snapshot and pointer")
    files = {name: authenticated(snapshot / name, sha) for name, sha in manifest["numerical_files_sha256"].items()}
    inventory = pd.read_csv(io.BytesIO(files["delay-inventory.csv"])).set_index("recording_id", verify_integrity=True)
    if inventory.assignments.value_counts().to_dict() != {"Delay / Delay":48, "Delay / Control":46}:
        raise ValueError("Unexpected Delay cohort membership")
    eligible = inventory.current_rule_eligible
    np.testing.assert_array_equal(eligible, inventory.status.eq("passed and analyzed"))
    assert inventory.policy_sha256.eq(pointer["policy_sha256"]).all()
    assert set(inventory.index[eligible]) == set(manifest["inputs"])
    heatmap = pd.read_parquet(io.BytesIO(files["pooled-heatmap.parquet"]))
    trajectories = pd.read_csv(io.BytesIO(files["pooled-trial-trajectory.csv"]))
    assert len(heatmap) == 7200 and len(trajectories) == 180
    random = np.random.default_rng(10)

    def compare(values, saved):
        np.testing.assert_allclose(np.ravel(values), saved, rtol=1e-12, atol=1e-12, equal_nan=True)

    for group in ("Delay","Control"):
        members = inventory.loc[eligible & inventory.assignments.eq("Delay / " + group)].sort_index()
        n = len(members)
        assert pointer["passed"][group] == manifest["passed"][group] == n
        arrays, contrasts = zip(*(fish_values(row,manifest["inputs"][row.Index]) for row in members.itertuples()))
        stacked = np.stack(arrays)
        sample = np.stack(contrasts)
        h = heatmap.loc[heatmap.condition_id.eq(group)].sort_values(["acquisition_trial","bin_index"])
        np.testing.assert_array_equal(h.acquisition_trial,np.repeat(np.arange(5,95),40))
        np.testing.assert_array_equal(h.bin_index,np.tile(np.arange(40),90))
        mean = np.nanmean(stacked[:,:,:,0],axis=0)
        count = np.isfinite(stacked[:,:,:,0]).sum(axis=0)
        center = np.nanmedian(mean[:,5:20],axis=1)[:,None]
        scale = np.nanmedian(abs(mean[:,5:20] - center),axis=1)[:,None] / 0.6744897501960817
        compare(mean,h.mean_delta_log_vigor)
        compare(count,h.contributing_fish)
        compare(count/n,h.coverage_fraction)
        compare(np.full(len(h),n),h.cohort_fish)
        compare(np.repeat(center,40),h.baseline_median)
        compare(np.repeat(scale,40),h.baseline_scale)
        compare((mean-center)/np.where(scale>0,scale,np.nan),h.robust_z)
        for i,col in enumerate(("detector_valid_nodes","moving_nodes","positive_vigor_nodes"),1):
            compare(stacked[:,:,:,i].sum(axis=0),h[col])
        trajectory = trajectories.loc[trajectories.condition_id.eq(group)].sort_values("acquisition_trial")
        np.testing.assert_array_equal(trajectory.acquisition_trial,np.arange(5,95))
        compare(np.nanmedian(sample,axis=0),trajectory.median_log_difference)
        compare(np.isfinite(sample).sum(axis=0),trajectory.contributing_fish)
        compare(np.full(90,n),trajectory.cohort_fish)
        draws = random.integers(n,size=(5000,n))
        for column,row in enumerate(trajectory.itertuples()):
            resampled = np.nanmedian(sample[:,column][draws],axis=1)
            assert np.isfinite(resampled).sum() == row.defined_bootstrap_draws
            compare(np.nanpercentile(resampled,[2.5,97.5]),[row.pointwise_low,row.pointwise_high])
    return dict(snapshot=snapshot.name,manifest_sha256=pointer["manifest_sha256"],passed=pointer["passed"],
                heatmap_cells=7200,trajectory_rows=180,checks_complete=pointer["delay_checks_complete"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--watch",action="store_true",help="Verify each new snapshot until Delay checks finish.")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered",category=RuntimeWarning)
        warnings.filterwarnings("ignore",message="Mean of empty slice",category=RuntimeWarning)
        previous = None
        while True:
            pointer = json.loads((args.root / "current.json").read_bytes())
            if pointer["snapshot"] != previous:
                result = verify(args.root)
                print(json.dumps(result),flush=True)
                previous = result["snapshot"]
                if result["checks_complete"]:
                    break
            if not args.watch:
                break
            time.sleep(45)
