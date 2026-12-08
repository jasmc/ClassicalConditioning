"""Prepare and fit Figure 2 Trace panels from one authenticated live catalog snapshot."""
import hashlib
import io
import json
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd

from classical_conditioning.figures.pooled_log_heatmap import pool_equal_fish
from scripts.paper.figure_02.trace10.trace10_panel_statistics import blocks, separate_tests
from scripts.paper.figure_02.trace3 import analyze_figure2_trace3_matched as model

CATALOG = Path(r"F:\Digested Data\paper-behavioral-reanalysis\cohort-observation-review-20261205-v1")
ASSAYS = {"3 s trace": (13000, "BEH"), "10 s trace": (20000, "CFI")}
GRID = pd.MultiIndex.from_product([range(1, 95), range(-20000, 20000, 1000)])
MAD = 0.6744897501960817


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected):
    raw = Path(path).read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Hash mismatch: {path}")
    return raw


def artifact(path):
    return {"path": str(path.resolve()), "sha256": digest(path.read_bytes())}


def save(path, doc):
    with path.open("x", encoding="utf-8") as file:
        json.dump(doc, file, indent=2)


def read_fish(row):
    refs = json.loads(row.current_rule_evidence)
    if refs.get(row.receipt) != row.receipt_sha256:
        raise ValueError(f"{row.recording_id}: mismatched processing receipt")
    paths = (row.receipt, row.cs_bins, row.cs_results)
    _, raw_bins, raw_trials = [read(p, refs[p]) for p in paths]
    fish = row.recording_id
    bins = pd.read_parquet(io.BytesIO(raw_bins)).rename(columns={
        "source_ordinal": "acquisition_trial", "acquisition_cs": "acquisition_trial",
        "median": "bin_log_vigor", "valid_nodes": "detector_valid_nodes", "positive_nodes": "positive_vigor_nodes",
    })
    trials = pd.read_parquet(io.BytesIO(raw_trials)).rename(columns={
        "source_ordinal": "trial_number", "acquisition_cs": "trial_number",
        "response_minus_baseline_log_median": "legacy_log_median_difference",
    })
    assert bins.recording_id.eq(fish).all() and trials.recording_id.eq(fish).all()
    pd.testing.assert_index_equal(bins.set_index(["acquisition_trial", "bin_start_ms"]).sort_index().index,
                                  GRID, exact=False, check_names=False)
    assert (bins.positive_vigor_nodes.le(bins.moving_nodes) & bins.moving_nodes.le(bins.detector_valid_nodes)
            & bins.detector_valid_nodes.le(700)).all()
    np.testing.assert_array_equal(bins.positive_vigor_nodes.gt(0), bins.bin_log_vigor.notna())
    base = bins.loc[bins.bin_start_ms.between(-15000, -1000)].groupby("acquisition_trial").bin_log_vigor.median()
    bins = bins[bins.acquisition_trial.between(5, 94)].copy()
    bins["delta_log_vigor"] = bins.bin_log_vigor - bins.acquisition_trial.map(base)
    bins["bin_index"] = (bins.bin_start_ms + 20000) // 1000
    bins["fish"] = fish
    assignments = [tuple(a.split(" / ")) for a in row.assignments.split(" | ")]
    assert len(trials) == 94 * len(assignments)
    parts = {}
    for assay, group in assignments:
        end = ASSAYS[assay][0]
        t = trials[trials.response_end_ms.eq(end)].sort_values("trial_number").copy()
        if "assay" in t:
            assert t.assay.eq(assay).all() and t.group.eq(group).all()
        np.testing.assert_array_equal(t.trial_number, range(1, 95))
        np.testing.assert_allclose(t.legacy_log_median_difference, t.response_log_median - t.baseline_log_median,
                                   equal_nan=True, atol=1e-12)
        t["condition_id"] = "control" if group == "Control" else "trace"
        t["fish_id"] = fish
        parts[assay] = t.loc[t.trial_number.between(5, 94)]
    return bins, parts, {p: refs[p] for p in paths}


def pooled(bins, groups):
    table = pool_equal_fish(bins, groups)
    keys = ["condition_id", "acquisition_trial", "bin_index"]
    fields = ["detector_valid_nodes", "moving_nodes", "positive_vigor_nodes"]
    grouped = bins.assign(condition_id=bins.fish.map(groups)).groupby(keys)
    table = table.join(grouped[fields].sum(), on=keys)
    # Check every cell against a direct group-by, then verify the row scale.
    np.testing.assert_allclose(table.set_index(keys).mean_delta_log_vigor,
                               grouped.delta_log_vigor.mean().reindex(table.set_index(keys).index), atol=1e-12)
    for group in ("control", "trace"):
        t = table.loc[table.condition_id.eq(group)].sort_values(keys)
        raw = t.mean_delta_log_vigor.to_numpy().reshape(90, 40)
        base = np.nanmedian(raw[:, 5:20], axis=1)
        scale = np.nanmedian(np.abs(raw[:, 5:20] - base[:, None]), axis=1) / MAD
        valid = np.isfinite(scale) & (scale > 0)
        z = np.full_like(raw, np.nan)
        z[valid] = (raw[valid] - base[valid, None]) / scale[valid, None]
        np.testing.assert_allclose(np.nanmedian(z[valid, 5:20], axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.nanmedian(np.abs(z[valid, 5:20]), axis=1) / MAD, 1, atol=1e-12)
        table.loc[t.index, ["baseline_median", "baseline_scale", "robust_z"]] = np.column_stack(
            (np.repeat(base, 40), np.repeat(scale, 40), z.ravel()))
    return table


def trajectory(windows):
    rng = np.random.default_rng(10)
    rows = []
    for group in ("trace", "control"):
        t = windows[windows.condition_id.eq(group)].pivot(index="fish_id", columns="trial_number",
                                                         values="legacy_log_median_difference").sort_index()
        draws = rng.integers(len(t), size=(5000, len(t)))
        for trial, values in t.items():
            v = values.to_numpy()
            sample = v[draws]
            supported = np.isfinite(sample).any(axis=1)
            if supported.any():
                lo, hi = np.percentile(np.nanmedian(sample[supported], axis=1), [2.5, 97.5])
                med = np.nanmedian(v)
            else:
                med = lo = hi = np.nan
            rows.append((group, trial, med, lo, hi, np.isfinite(v).sum(), len(v), supported.sum()))
    return pd.DataFrame(rows, columns=["condition_id", "acquisition_trial", "median_log_difference", "pointwise_low",
                                       "pointwise_high", "contributing_fish", "cohort_fish", "defined_bootstrap_draws"])


def prepare(work):
    page = (CATALOG / "index.html").read_bytes()
    key = re.search(rb'snapshots/([a-f0-9]{64})/acquisitions.csv', page)[1].decode()
    snapshot = CATALOG / "snapshots" / key
    raw = read(snapshot / "acquisitions.csv", key)
    summary = json.loads((snapshot / "summary.json").read_bytes())
    policy = read(snapshot / "current-policy.json", summary["policy_sha256"])
    assert summary["acquisitions_sha256"] == key
    assert (pd.read_csv(io.BytesIO(raw)).current_rule_eligible.sum()) == summary["current_rule_eligible"]
    inventory = pd.read_csv(io.BytesIO(raw))
    inv = inventory.loc[inventory.assignments.str.contains("trace")].copy()
    assert inv.recording_id.is_unique
    selected = inv.loc[inv.current_rule_eligible].sort_values("recording_id")
    assert selected.status.eq("passed and analyzed").all() and selected.policy_sha256.eq(digest(policy)).all()
    out = work / f"trace-inputs-{key[:12]}"
    out.mkdir(exist_ok=False)
    inv.to_csv(out / "trace-inventory.csv", index=False)
    bindings = {}
    b, t = [], {assay: [] for assay in ASSAYS}
    for row in selected.itertuples():
        bins, parts, refs = read_fish(row)
        b.append(bins)
        bindings[row.recording_id] = refs
        for assay, window in parts.items():
            t[assay].append(window)
    b = pd.concat(b, ignore_index=True)
    info = {}
    for assay, (_, scope) in ASSAYS.items():
        folder = out / scope
        folder.mkdir()
        windows = pd.concat(t[assay], ignore_index=True)
        groups = windows.drop_duplicates("fish_id").set_index("fish_id").condition_id.to_dict()
        table = pooled(b[b.fish.isin(groups)], groups)
        table.to_parquet(folder / "pooled.parquet", index=False)
        windows.to_parquet(folder / "windows.parquet", index=False)
        trajectory(windows).to_csv(folder / "trajectory.csv", index=False)
        fish_blocks = blocks(windows)
        stats, changes = separate_tests(scope[1], fish_blocks)
        fish_blocks.to_csv(folder / "blocks.csv", index=False)
        stats.to_csv(folder / "holm18.csv", index=False)
        changes.to_csv(folder / "paired-changes.csv", index=False)
        input_refs = [artifact(folder / "windows.parquet")]
        save(folder / "plan.json", {"inputs": input_refs, "catalog_snapshot": key, "assay": assay})
        info[scope] = {"assay": assay, "groups": groups,
                       "counts": pd.Series(groups).value_counts().to_dict(),
                       "files": {p.name: digest(p.read_bytes()) for p in folder.iterdir()}}
        print(scope, info[scope]["counts"], fish_blocks[fish_blocks.Eligible].groupby(
            ["condition_id","Selected block"]).size().to_dict(), flush=True)
    shared = set(info["BEH"]["groups"]) & set(info["CFI"]["groups"])
    assert shared and all(info[s]["groups"][fish] == "control" for s in info for fish in shared)
    save(out / "inputs.json", {"catalog": str(snapshot), "catalog_sha256": key, "policy_sha256": digest(policy),
                               "shared_controls": sorted(shared), "sources": bindings, "columns": info})
    print(out, flush=True)


def fit_models(folder):
    # The supported fitter is unchanged. Replace the historical run directory and
    # hard-coded completion roster with the actual authenticated assay inputs.
    model.OUT = folder
    save_model = model.save
    windows = pd.read_parquet(folder / "windows.parquet")
    counts = windows.drop_duplicates("fish_id").condition_id.value_counts().to_dict()

    def save_bound(path, doc):
        if path.name == "completion.json":
            doc.update(cohort_counts=counts, excluded_recordings=None, catalog_snapshot=model.load(folder / "plan.json")["catalog_snapshot"])
        save_model(path, doc)

    model.save = save_bound
    model.run_models()


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
    if sys.argv[1] == "prepare":
        prepare(Path(__file__).parent)
    else:
        fit_models(Path(sys.argv[2]).resolve())
