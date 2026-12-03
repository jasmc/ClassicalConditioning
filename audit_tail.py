"""Reproduce the Delay panel and compare metric recipes on frozen support."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from classical_conditioning.figures.pooled_log_heatmap import direct_log_bins

STUDIES = Path("J:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-01/panels-f-g-h/studies")
OUT = STUDIES / "2026-12-03-step2-tail-angle-vigor"
OLD = STUDIES / "2026-12-03-step2-resampling"
RUN = STUDIES / "2026-12-03-delay-capture-production" / "run"
FISH = "20221115_07"
METRIC = "legacy_distal_angular_speed_rad_per_ms"
COLS = [f"angle{i}" for i in range(16)]
SOURCES = {}


def verified(path, expected=None):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if expected is not None:
        assert expected == digest, path
    SOURCES[str(path)] = digest
    return path


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def render(matrices, filename, limit):
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.0 * len(matrices), 5), sharey=True)
    for ax, (label, matrix) in zip(axes, matrices.items()):
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#232224")
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap,
                          vmin=-limit, vmax=limit, extent=(-20,20,94.5,4.5))
        ax.axvline(0, color="0.5", lw=0.5)
        ax.axvline(9, color="#a95cac", lw=0.6)
        ax.set(title=label, xlabel="Seconds from CS onset")
    axes[0].set_ylabel("Acquisition CS number")
    fig.colorbar(image, ax=axes, shrink=.75, label="Baseline-centred log speed")
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def delay():
    proc = RUN / "Processed data" / FISH
    metadata = RUN / "Metadata"
    cap_marker = json.loads((metadata / f"{FISH}_candidate-capture_complete.json").read_bytes())
    mov_marker = json.loads((metadata / f"{FISH}_movement-candidate-capture_complete.json").read_bytes())
    source = json.loads((metadata / f"{FISH}_source_manifest.json").read_bytes())
    old_meta = json.loads((OLD / FISH / "provenance.json").read_bytes())
    dt = float(old_meta["clock"]["cadence"]["interval_ms"])
    compact = np.load(verified(OLD / FISH / "inputs.npz", old_meta["compact_input_sha256"]))
    ids, angles = compact["ids"], compact["angles"]
    cs = compact["cs_ms"]
    mfile = verified(proc / "frame_activity_candidates-capture.parquet", cap_marker["metrics_sha256"])
    vfile = verified(proc / "movement_state_candidates-capture.parquet", mov_marker["movement_sha256"])
    tfile = verified(proc / "tracking.parquet", source["artifacts"]["tracking"]["sha256"])
    metrics = pq.read_table(mfile, columns=["FrameID", "CaptureTimeMs", METRIC,
                                          "valid_derivative", "angular_valid_tail_fraction"]).to_pandas()
    movement = pq.read_table(vfile, columns=["FrameID", "CaptureTimeMs", "valid", "moving", "bout_id"]).to_pandas()
    np.testing.assert_array_equal(metrics.FrameID, movement.FrameID)
    np.testing.assert_array_equal(metrics.CaptureTimeMs, movement.CaptureTimeMs)
    np.testing.assert_array_equal(metrics.FrameID, ids)
    assert np.all(np.diff(ids) == 1)
    time = metrics.CaptureTimeMs.to_numpy()
    ref = old_meta["clock"]["cadence"]["reference_frame_id"]
    np.testing.assert_allclose(time, (ids-ref)*dt, rtol=0, atol=1e-8)
    mask = (movement.valid & movement.moving & movement.bout_id.gt(0)).to_numpy()
    valid = metrics.valid_derivative.to_numpy()
    coverage = metrics.angular_valid_tail_fraction.to_numpy()
    saved = metrics[METRIC].to_numpy()
    delta = np.diff(angles, prepend=np.nan)
    current = abs(wrap(delta))/dt
    current[~valid] = np.nan
    np.testing.assert_allclose(current, saved, atol=1e-12, rtol=0, equal_nan=True)
    # Legacy three-point spatial filter's last value after the sequential
    # endpoint update: (C13+C14+4*C15)/6, where Ck is cumulative.
    spatial = np.empty(len(ids))
    cursor = 0
    for batch in pq.ParquetFile(tfile).iter_batches(batch_size=200_000,
                                                  columns=["FrameID", *COLS]):
        data = batch.to_pandas()
        data = data.loc[data.FrameID.between(ids[0], ids[-1])]
        end = cursor + len(data)
        np.testing.assert_array_equal(data.FrameID, ids[cursor:end])
        a = data[COLS].to_numpy(dtype=float)
        total = a.sum(axis=1)
        np.testing.assert_allclose(total, angles[cursor:end], atol=1e-12, rtol=0)
        spatial[cursor:end] = total - (a[:, 14]+2*a[:, 15])/6
        cursor = end
    assert cursor == len(ids)
    filtered = pd.Series(np.rad2deg(spatial)).rolling(10, center=True).mean().to_numpy(dtype=np.float32)
    legacy_delta = np.diff(filtered, prepend=np.float32(np.nan))
    linear = abs(delta)/dt
    spatial_only = abs(np.diff(spatial, prepend=np.nan))/dt
    filtered_native = np.deg2rad(abs(legacy_delta).astype(float))/dt
    formulas = {"Current": current, "Unwrapped difference": linear, "Legacy spatial": spatial_only,
                "Legacy space + time": filtered_native}
    pairs = mask & np.logical_and.reduce([np.isfinite(v) & (v > 0) for v in formulas.values()])
    summary = {"cadence_ms": dt, "rows": len(ids), "derivative_valid": int(valid.sum()),
               "detector_valid": int(movement.valid.sum()), "moving": int(mask.sum()),
               "moving_positive_common": int(pairs.sum()),
               "moving_positive_current": int((mask & (current > 0)).sum()),
               "coverage_invalid_finite_speed": int((np.isfinite(current) & ~(coverage >= .8)).sum()),
               "unwrapped_gt_pi_all": int((valid & (abs(delta) > np.pi)).sum()),
               "unwrapped_gt_pi_moving": int((mask & (abs(delta) > np.pi)).sum()),
               "max_speed_reproduction_error_rad_ms": float(np.nanmax(abs(current-saved))),
               "fixed_frame_comparisons": {}}
    tables, matrices, robust_matrices = [], {}, {}
    golden = np.load(verified(OLD / "native.npz"))
    for name, value in formulas.items():
        diff = abs(value[pairs] - current[pairs])
        summary["fixed_frame_comparisons"][name] = {
            "median_speed_rad_ms": float(np.median(value[pairs])),
            "median_absolute_frame_delta_rad_ms": float(np.median(diff)),
            "p95_absolute_frame_delta_rad_ms": float(np.quantile(diff, .95)),
            "max_absolute_frame_delta_rad_ms": float(np.max(diff)),
        }
        centered_rows, robust_rows, counts_rows = [], [], []
        for trial, onset in enumerate(cs[4:], 5):
            left, right = np.searchsorted(time, (onset-20000, onset+20000))
            sl = slice(left, right)
            keep = mask[sl] if name == "Current" else pairs[sl]
            bins, baseline, centered, counts = direct_log_bins((time[sl][keep]-onset)/1000, value[sl][keep])
            if name == "Current":
                counts_rows.append(counts)
                common = pairs[sl]
                bins, baseline, centered, counts = direct_log_bins((time[sl][common]-onset)/1000, value[sl][common])
            mad = np.nanmedian(np.abs(centered[5:20])) if np.isfinite(baseline) else np.nan
            robust = centered / (mad / .6744897501960817) if mad > 0 else np.full(40, np.nan)
            centered_rows.append(centered)
            robust_rows.append(robust)
            tables.append(pd.DataFrame(dict(formula=name, trial=trial, start_s=np.arange(-20,20),
                                           frames=counts, log_bin=bins, log_baseline=baseline,
                                           centered_log=centered, robust_z=robust)))
        matrices[name] = np.asarray(centered_rows)
        robust_matrices[name] = np.asarray(robust_rows)
        if name == "Current":
            np.testing.assert_array_equal(counts_rows, golden["bin_counts"])
    # Replay current on its full eligible support, before imposing positive common support.
    full_matrix = []
    for onset in cs[4:]:
        left, right = np.searchsorted(time, (onset-20000, onset+20000))
        use = mask[left:right]
        full_matrix.append(direct_log_bins((time[left:right][use]-onset)/1000, current[left:right][use])[2])
    np.testing.assert_allclose(full_matrix, golden["matrix"], rtol=0, atol=1e-10, equal_nan=True)
    summary["full_support_panel_defined_cells"] = int(np.isfinite(full_matrix).sum())
    summary["full_support_panel_max_log_delta"] = float(np.nanmax(abs(full_matrix-golden["matrix"])))
    for name, matrix in matrices.items():
        stats = summary["fixed_frame_comparisons"][name]
        diff = abs(matrix-matrices["Current"])
        z_diff = abs(robust_matrices[name]-robust_matrices["Current"])
        stats.update(common_centered_log_cells=int(np.isfinite(diff).sum()),
                     median_absolute_centered_log_cell_delta=float(np.nanmedian(diff)),
                     p95_absolute_centered_log_cell_delta=float(np.nanquantile(diff, .95)),
                     common_robust_z_cells=int(np.isfinite(z_diff).sum()),
                     median_absolute_robust_z_cell_delta=float(np.nanmedian(z_diff)))
    legacy = STUDIES / "2026-12-03-delay-pipeline-comparison"
    pkl, = (legacy / "legacy").rglob("*.pkl")
    verified(pkl)
    prior = pd.read_csv(verified(legacy / "trial-comparison.csv"))
    summary["executed_numbered_legacy_own_grid"] = {
        "pkl": str(pkl),
        "all_94_cs_response_starts_from_saved_trial_table": int(prior.legacy_starts.sum()),
        "defined_log_changes_from_saved_trial_table": int(prior.legacy_log_change.notna().sum()),
        "median_response_minus_baseline_log": float(prior.legacy_log_change.median()),
    }
    pd.concat(tables, ignore_index=True).to_csv(OUT / "delay-bins.csv", index=False)
    render({key: matrices[key] for key in ["Current","Legacy space + time"]}, "delay-fixed-mask.png", .5)
    (OUT / "delay-results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    delay()
    (OUT / "delay-input-hashes.json").write_text(json.dumps(SOURCES, indent=2))
