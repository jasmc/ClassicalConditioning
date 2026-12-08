"""Reproduce supported vigor estimates and evaluate predictions in artificial internal gaps."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_known(x, y, at):
    """Interpolate locally smoothed measurements only inside the range spanned by observations."""
    medians = y.copy()
    for i, t in enumerate(x):
        neighbors = y[np.abs(x - t) <= 2]
        if neighbors.size >= 3:
            medians[i] = np.median(neighbors)
    if len(x) == 1:
        return np.where(at == x[0], medians[0], np.nan)
    if len(x) == 2:
        return np.interp(at, x, medians, left=np.nan, right=np.nan)
    return PchipInterpolator(x, medians, extrapolate=False)(at)


def audit(run):
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    points = run / "points.csv"
    assert digest(points) == manifest["files"][points.name]
    df = pd.read_csv(points)
    assert not df.duplicated(["fish", "trial"]).any()
    errors = []
    reproduced = 0
    for (fish, segment), data in df.groupby(["fish", "segment"], sort=False):
        data = data.sort_values("trial")
        observed = data.raw.notna()
        if not observed.any():
            assert data.curve.isna().all()
            continue
        x = data.loc[observed, "trial"].to_numpy()
        y = data.loc[observed, "raw"].to_numpy()
        grid = data.trial.to_numpy()
        np.testing.assert_allclose(fit_known(x, y, grid), data.curve, atol=1e-10, equal_nan=True)
        reproduced += int(data.curve.notna().sum())
        # Withhold up to one disjoint set of neighboring observations at a time.
        # Include only fully measured gaps flanked by measured neighbors.
        for length in (1, 3, 7):
            for i in range(1, len(x) - length, length):
                last = i + length
                if x[last] - x[i-1] != length + 1:
                    continue
                keep = np.ones(len(x), bool)
                keep[i:last] = False
                estimates = fit_known(x[keep], y[keep], x[~keep])
                errors.append({"fish": fish, "segment": segment, "gap": length,
                               "first_trial": x[i], "mean_abs_error": np.mean(np.abs(estimates - y[~keep]))})
    heldout = pd.DataFrame(errors)
    summary = heldout.groupby("gap").agg(fish=("fish", "nunique"), gaps=("fish", "size"),
                                        median_gap_error=("mean_abs_error", "median")).reset_index()
    with TemporaryDirectory(dir=run) as tmp:
        output = Path(tmp) / "validation"
        output.mkdir()
        for name, table in [("held-out-windows", heldout), ("summary", summary)]:
            table.to_csv(output / (name + ".csv"), index=False)
        shutil.copyfile(__file__, output / "gap-check.py")
        record = {"inputs": {str(p): digest(p) for p in (manifest_path, points)},
                  "files": {p.name: digest(p) for p in output.iterdir()}, "reproduced_curve_values": reproduced,
                  "interpretation": "Reconstruct primary smooth at all trial positions, including unobserved segments and ends. Withhold consecutive measured windows, refit smoothing and interpolation using retained observations, compare to actual hidden raw contrasts. Errors use natural-log units, are conditional on previously observed gaps, and include within-trial measurement noise."}
        (output / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        output.rename(run / "validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
