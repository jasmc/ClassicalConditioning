"""Replay the panel's archived producer and the executed numbered legacy output."""
from audit_tail import OUT, STUDIES, FISH, verified, SOURCES
from classical_conditioning.figures.pooled_log_heatmap import direct_log_bins, reproduce_historical_recording
import json
import numpy as np
import pandas as pd
from pathlib import Path


def historical_panel():
    project = Path("J:/Analysis + Paper/Digested Data/allDelay-full-v1")
    base = STUDIES.parent / "versions/figure-01-fgh-historical-one-second-managua-freeze-2026-10-13"
    expected = pd.read_csv(verified(base / "dependency-figure-01-historical-fish-one-second-managua-2026-10-13.csv",
                                    "d7009b6c43a79041bda5f7e7fe033917fbf6ee2882b645db0c967dd42bed3f2f"))
    expected = expected.loc[expected.fish.eq(FISH)].sort_values(["acquisition_trial", "bin_index"])
    matrix, replay, info = reproduce_historical_recording(project, FISH, "-v1", "allDelay", "delay")
    np.testing.assert_array_equal(replay.eligible_frames, expected.eligible_frames)
    np.testing.assert_allclose(matrix.ravel(), expected.delta_log_vigor, atol=1e-10, rtol=0, equal_nan=True)
    active = STUDIES.parent.parent / "assembly/versions/figure-01-robust-baseline-20261031/normalized-bins.parquet"
    active = pd.read_parquet(verified(active, "5cecba83e52026bb623db1909b5770c791d5a9b97f85c74d4a48a11783749d9d"))
    spread = np.nanmedian(abs(matrix[:,5:20]), axis=1)/.6744897501960817
    z = matrix / np.where(spread > 0, spread, np.nan)[:,None]
    active = active.loc[active.fish.eq(FISH)].sort_values(["acquisition_trial", "bin_index"])
    np.testing.assert_allclose(z.ravel(), active.robust_z, atol=1e-10, rtol=0, equal_nan=True)
    replay["robust_z"] = z.ravel()
    replay.to_csv(OUT / "archived-panel-replay.csv", index=False)
    return {"frozen_centered_log_cells": int(np.isfinite(matrix).sum()),
            "active_robust_z_cells": int(np.isfinite(z).sum()),
            "frozen_max_delta": float(np.nanmax(abs(matrix.ravel()-expected.delta_log_vigor))),
            "active_max_delta": float(np.nanmax(abs(z.ravel()-active.robust_z))),
            "sources": info["sources"]}


def executed_legacy():
    root = STUDIES / "2026-12-03-delay-pipeline-comparison"
    path, = (root / "legacy").rglob("*.pkl")
    data = pd.read_pickle(verified(path), compression="gzip")
    time_col, = [column for column in data if column.startswith("Trial time (frame)")]
    cols = ["Trial number", time_col, "Bout", "Bout beg", "Vigor (deg/ms)", "CS beg"]
    cycles = data.loc[data["Trial type"].eq("CS"), cols]
    groups = cycles.groupby("Trial number", observed=True)
    bins, rows = [], []
    for trial, group in groups:
        time = group[time_col].to_numpy(dtype=float)/700
        assert np.any((time == 0) & group["CS beg"].astype(int).eq(trial))
        value = np.deg2rad(group["Vigor (deg/ms)"].to_numpy(dtype=float))
        moving = group.Bout.to_numpy(dtype=bool)
        starts = group["Bout beg"].to_numpy(dtype=bool)
        finite = np.isfinite(value)
        positive = finite & moving & (value > 0)
        b, q, d, n = direct_log_bins(time[positive], value[positive])
        pre = np.nanmedian(np.log(value[positive & (time >= -15) & (time < 0)]))
        r = (time >= 0) & (time < 9)
        response = np.nanmedian(np.log(value[positive & r]))
        rows.append(dict(trial=trial, response_starts=np.count_nonzero(starts & r),
                         response_minus_baseline_log=response-pre))
        mad = np.nanmedian(abs(d[5:20]))/.6744897501960817
        bins.append(pd.DataFrame(dict(trial=trial, start_s=np.arange(-20,20), frames=n, log_bin=b,
                                      centered_log=d, robust_z=d/mad if mad > 0 else np.nan)))
    rows = pd.DataFrame(rows)
    bins = pd.concat(bins, ignore_index=True)
    expected = pd.read_csv(verified(root / "trial-comparison.csv"))
    np.testing.assert_array_equal(rows.response_starts, expected.legacy_starts)
    np.testing.assert_allclose(rows.response_minus_baseline_log, expected.legacy_log_change,
                               atol=1e-12, rtol=0, equal_nan=True)
    expected = pd.read_csv(verified(root / "legacy-heatmap.csv"), index_col=0)
    z = bins.query("trial >= 5 and -15 <= start_s <= 15").pivot(index="trial", columns="start_s", values="robust_z")
    np.testing.assert_allclose(z, expected, atol=1e-10, rtol=0, equal_nan=True)
    bins.to_csv(OUT / "legacy-own-grid-bins.csv", index=False)
    return {"response_starts": int(rows.response_starts.sum()), "n_trials": len(rows),
            "robust_z_cells_on_saved_crop": int(z.notna().sum().sum()),
            "robust_z_cells_on_full_panel_window": int(bins.loc[bins.trial.ge(5), "robust_z"].notna().sum()),
            "median_response_minus_baseline_log": float(rows.response_minus_baseline_log.median())}


if __name__ == "__main__":
    import sys
    route = sys.argv[1]
    result = {"archived": historical_panel, "legacy": executed_legacy}[route]()
    result["verification_inputs"] = SOURCES
    (OUT / f"{route}-replay.json").write_text(json.dumps(result, indent=2))
