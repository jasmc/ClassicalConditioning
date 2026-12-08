"""Publish a descriptive Delay pool from the currently verified QC-passing acquisitions."""
import argparse
from collections import Counter
import hashlib
from html import escape
import io
import inspect
import json
from pathlib import Path
import re
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classical_conditioning.figures.pooled_log_heatmap import pool_equal_fish
from cohort_observation_review import DEFAULT_OUTPUT, GEN, QUEUE, QUEUE_SHA, checked, csv_rows, publish


ROOT = GEN / "delay-pooled-observations-20261205-v1"
METHOD = Path(__file__).read_bytes()
GROUPS = ("Delay", "Control")
SCALE_CONSTANT = 0.6744897501960817


class AwaitingCurrentPolicy(ValueError):
    """The catalog still points to a snapshot made before current-policy replay."""


def snapshot(assignments):
    page = (DEFAULT_OUTPUT / "index.html").read_text(encoding="utf-8")
    key = re.search(r'href="snapshots/([a-f0-9]{64})/acquisitions.csv"', page)[1]
    rows = csv_rows(checked(DEFAULT_OUTPUT / "snapshots" / key / "acquisitions.csv", key))
    selected = [r for r in rows if r["assignments"] in {"Delay / Delay", "Delay / Control"}]
    if Counter(r["assignments"] for r in selected) != {"Delay / Delay": 48, "Delay / Control": 46}:
        raise ValueError("Incomplete Delay inventory")
    policies = {r.get("policy_sha256", "") for r in selected}
    if policies == {""}:
        raise AwaitingCurrentPolicy("Waiting for the catalog with current stimulus gates")
    if len(policies) != 1 or not re.fullmatch(r"[a-f0-9]{64}", policies.pop()):
        raise ValueError("Delay catalog needs one authenticated current stimulus policy")
    for row in selected:
        eligible = row.get("current_rule_eligible", "").lower()
        if eligible not in {"true", "false"} or (eligible == "true") != (row["status"] == "passed and analyzed"):
            raise ValueError(f"{row['recording_id']} incompatible current eligibility and processing status")
        entry = assignments[row["recording_id"]]
        if (row["assignments"] != "Delay / " + entry["group"]
                or row["protocol_sha256"] != entry["protocol_observed_sha256"]):
            raise ValueError("Delay assay assignment differs from the selected log or group")
        for field in ("source_experiment","source_label","resolved_dose","workbook_row"):
            row[field] = entry[field]
    return selected, key


def read_table(path, digest):
    data = io.BytesIO(checked(path, digest))
    return pd.read_csv(data) if path.suffix == ".csv" else pd.read_parquet(data)


def read_fish(row, original):
    rid = row["recording_id"]
    group = row["assignments"].split(" / ")[1]
    receipt = Path(row["receipt"])
    raw = checked(receipt, row["receipt_sha256"])
    paths = [Path(row["cs_bins"]), Path(row["cs_results"])]
    if str(paths[0]) == original["cs_one_second_table"] and str(paths[1]) == original["cs_trial_table"]:
        hashes = [original["cs_one_second_table_sha256"], original["cs_trial_table_sha256"]]
    else:
        doc = json.loads(raw)
        if receipt.name == "verified.json" and receipt.parent.parent.parent == GEN / "stimulus-gate-cleared-20261205-v1":
            index = json.loads((receipt.parent.parent.parent / "verified-index.json").read_bytes())
            config = json.loads((receipt.parent / "config.json").read_bytes())
            observation_only = (index["recordings"].get(rid) == row["receipt_sha256"] and
                                config.get("observation_only") is True and config.get("cohort_id") is None)
        else:
            observation_only = doc.get("primary_outputs") is False
        if doc["recording_id"] != rid or not observation_only or doc["status"] != "verified":
            raise ValueError(f"{rid} invalid observation release")
        hashes = [doc["files"][str(p.relative_to(receipt.parent))] for p in paths]
    frames, trials = [read_table(p, h) for p, h in zip(paths, hashes)]
    if "recording_id" in frames and not frames.recording_id.eq(rid).all():
        raise ValueError(f"{rid} bin table has another acquisition")
    if "assay" in trials and (not trials.assay.eq("Delay").all() or not trials.group.eq(group).all()):
        raise ValueError(f"{rid} incompatible Delay trial assignments")
    if "response_end_ms" in trials and not trials.response_end_ms.eq(9000).all():
        raise ValueError(f"{rid} non-Delay response window")
    frames = frames.rename(columns={"source_ordinal":"acquisition_cs", "median_log_vigor":"bin_log_vigor",
                                    "median":"bin_log_vigor", "positive_nodes":"positive_vigor_nodes",
                                    "eligible_frames":"positive_vigor_nodes", "valid_nodes":"detector_valid_nodes"})
    extra = {}
    if "bin_start_s" in frames:
        frames["bin_start_ms"] = frames.bin_start_s * 1000
        path = paths[0].with_name("diagnostic-CS-one-second-profiles.parquet")
        manifest = {n: h for h, n in (line.split(None, 1) for line in raw.decode().splitlines())}
        extra[str(path)] = manifest[path.name]
        profile = read_table(path, extra[str(path)])
        profile = profile.loc[profile["Metric ID"].eq("tail_length_weighted_angular_l1")].rename(
            columns={"Time bin start (s)":"bin_start_s", "Valid sample count":"detector_valid_nodes",
                     "source_ordinal":"acquisition_cs", "Movement probability":"moving_fraction"})
        frames = frames.merge(profile[["acquisition_cs","bin_start_s","detector_valid_nodes","moving_fraction"]],
                              how="left", on=["acquisition_cs","bin_start_s"], validate="one_to_one")
        frames["moving_nodes"] = (frames.moving_fraction * frames.detector_valid_nodes).round()
    trials = trials.rename(columns={"source_ordinal":"acquisition_cs",
                                    "legacy_log_median_difference":"response_minus_baseline_log_median"})
    frames = frames.sort_values(["acquisition_cs","bin_start_ms"])
    if (not np.array_equal(frames.acquisition_cs, np.repeat(np.arange(1,95),40))
            or not np.array_equal(frames.bin_start_ms, np.tile(np.arange(-20000,20000,1000),94))
            or sorted(trials.acquisition_cs) != list(range(1,95))):
        raise ValueError(f"{rid} incomplete or duplicate CS/bin grid")
    if not np.allclose(trials.response_minus_baseline_log_median,
                       trials.response_log_median - trials.baseline_log_median, equal_nan=True):
        raise ValueError(f"{rid} trial contrast mismatch")
    bins = frames.loc[frames.acquisition_cs.between(5,94)].copy()
    bins["bin_index"] = ((bins.bin_start_ms + 20000) // 1000).astype(int)
    if not (bins.positive_vigor_nodes.le(bins.moving_nodes) & bins.moving_nodes.le(bins.detector_valid_nodes)
            & bins.detector_valid_nodes.le(700)).all():
        raise ValueError(f"{rid} invalid exposure counts")
    baseline = bins.loc[bins.bin_index.between(5,19)].groupby("acquisition_cs").bin_log_vigor.median()
    bins["delta_log_vigor"] = bins.bin_log_vigor - bins.acquisition_cs.map(baseline)
    bins["fish"] = rid
    bins["acquisition_trial"] = bins.acquisition_cs
    trials = trials.loc[trials.acquisition_cs.between(5,94)].copy()
    trials["fish"], trials["condition_id"] = rid, group
    bindings = {str(receipt): row["receipt_sha256"], **dict(zip(map(str, paths), hashes)), **extra}
    return bins, trials, bindings


def calculate(bins, trials, groups):
    pooled = pool_equal_fish(bins, groups)
    keys = ["condition_id","acquisition_trial","bin_index"]
    counts = bins.assign(condition_id=bins.fish.map(groups)).groupby(keys)[
        ["detector_valid_nodes","moving_nodes","positive_vigor_nodes"]].sum()
    pooled = pooled.join(counts, on=keys)
    for group in GROUPS:
        mask = pooled.condition_id.eq(group)
        table = pooled.loc[mask].sort_values(keys)
        raw = table.mean_delta_log_vigor.to_numpy().reshape(90,40)
        base = np.nanmedian(raw[:,5:20], axis=1)
        scale = np.nanmedian(np.abs(raw[:,5:20] - base[:,None]), axis=1) / SCALE_CONSTANT
        valid = np.isfinite(scale) & (scale > 0)
        z = np.full(raw.shape, np.nan)
        z[valid] = (raw[valid] - base[valid,None]) / scale[valid,None]
        np.testing.assert_allclose(np.nanmedian(z[valid,5:20],axis=1),0,atol=1e-11)
        np.testing.assert_allclose(np.nanmedian(np.abs(z[valid,5:20]),axis=1)/SCALE_CONSTANT,1,atol=1e-11)
        pooled.loc[table.index,["baseline_median","baseline_scale","robust_z"]] = np.column_stack(
            [np.repeat(base,40),np.repeat(scale,40),z.ravel()])
    rng = np.random.default_rng(10)
    trajectory = []
    for group in GROUPS:
        panel = trials.loc[trials.condition_id.eq(group)].pivot(index="fish",columns="acquisition_cs",
                         values="response_minus_baseline_log_median").sort_index()
        values = panel.to_numpy()
        draws = rng.integers(len(panel),size=(5000,len(panel)))
        for column, ordinal in enumerate(panel.columns):
            v = values[:,column]
            if np.isfinite(v).any():
                med = np.nanmedian(v)
                drawn = v[draws]
                nonempty = np.isfinite(drawn).any(axis=1)
                resampled = np.nanmedian(drawn[nonempty],axis=1)
                n_defined = len(resampled)
                lo, hi = np.percentile(resampled,[2.5,97.5])
            else:
                med = lo = hi = np.nan
                n_defined = 0
            trajectory.append((group,ordinal,med,lo,hi,np.isfinite(v).sum(),len(v),n_defined))
    return pooled, pd.DataFrame(trajectory,columns=["condition_id","acquisition_trial","median_log_difference",
                  "pointwise_low","pointwise_high","contributing_fish","cohort_fish","defined_bootstrap_draws"])


def preview(pooled, trajectory, path, final):
    fig, axes = plt.subplots(2,2,figsize=(10,8),gridspec_kw={"height_ratios":[2.3,1]},layout="constrained")
    axes[1,1].sharey(axes[1,0])
    for i, group in enumerate(GROUPS):
        data = pooled.loc[pooled.condition_id.eq(group)]
        matrix = data.pivot(index="acquisition_trial",columns="bin_index",values="robust_z").to_numpy()
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#272727")
        ax = axes[0,i]
        im = ax.imshow(matrix,aspect="auto",interpolation="nearest",extent=(-20,20,94.5,4.5),
                       cmap=cmap,vmin=-2,vmax=2)
        ax.axvline(0,color="black",lw=.6)
        ax.set(title=f"{group}  ·  {int(data.cohort_fish.iloc[0])} fish",xlabel="Time from CS onset (s)",
               ylabel="Acquisition CS")
        ax = axes[1,i]
        g = trajectory.loc[trajectory.condition_id.eq(group)]
        ax.axhline(0,color="grey",lw=.6)
        ax.fill_between(g.acquisition_trial,g.pointwise_low,g.pointwise_high,color="#c4d2dd")
        ax.plot(g.acquisition_trial,g.median_log_difference,color="#28465b",lw=1)
        ax.set(xlabel="Acquisition CS",ylabel="Response − baseline\nmedian log vigor",xlim=(5,94))
    fig.colorbar(im,ax=axes[0,:],label="Pooled baseline robust z-score")
    fig.suptitle("Delay observational reanalysis" + ("" if final else " · interim"))
    fig.savefig(path,dpi=150)
    plt.close(fig)


def review_page(rows):
    flagged = [r for r in rows if r["review_reason"] or r["execution_error"]]
    blocks = []
    for r in flagged:
        links = []
        for field, label in (("train_trace","Flagged training trace"),("pulse_table","All pulse measurements"),
                             ("terminal_trace","Terminal trace"),("protocol_path","Selected log")):
            if r[field]:
                links.append(f'<a href="{escape(Path(r[field]).as_uri(),quote=True)}">{label}</a>')
        reason = escape(r["review_reason"] or r["execution_error"])
        blocks.append(f'<details><summary><b>{escape(r["recording_id"])}</b> · {escape(r["assignments"])}</summary>'
                      f'<p>{reason}</p><p>{escape(r["training_check"])} · {escape(r["terminal_check"])}</p>'
                      + " · ".join(links) + "</details>")
    return f"""<!doctype html><meta charset="utf-8"><title>Delay fish for review</title>
<style>body{{max-width:62rem;margin:2rem auto;font:16px/1.5 system-ui;color:#172d32;padding:0 1rem}}
summary{{cursor:pointer}}details{{padding:.5rem 0;border-top:1px solid #ccd8d8}}a{{color:#065e64}}</style>
<h1>Delay fish for review</h1><p>{len(flagged)} of 94 acquisitions have a review reason.
Training shock durations of 75–125 ms pass the timing gate. An identified terminal shock must exceed
475 ms. Each entry gives the relevant timing or signal findings.</p>
<label for="q">Find a fish, condition or reason</label> <input type="search" id="q">
{''.join(blocks)}<script>document.getElementById('q').oninput=function(){{
for(const row of document.querySelectorAll('details'))row.hidden=!row.textContent.toLowerCase().includes(this.value.toLowerCase().trim());
}};</script>"""


def run(rows, key, originals):
    passed = [r for r in rows if r["status"] == "passed and analyzed"]
    groups = {r["recording_id"]: r["assignments"].split(" / ")[1] for r in passed}
    parts = [read_fish(r,originals[r["recording_id"]]) for r in passed]
    bins, trials, bindings = zip(*parts)
    pooled, trajectory = calculate(pd.concat(bins,ignore_index=True),pd.concat(trials,ignore_index=True),groups)
    complete = all(r["status"] in {"passed and analyzed","checks complete, flagged","clock or camera review"} for r in rows)
    undecided = [r for r in rows if r["status"] not in
                 {"passed and analyzed","checks complete, flagged","clock or camera review"}
                 and not r["review_reason"]]
    statuses = dict(Counter(r["status"] for r in rows))
    identity = hashlib.sha256(METHOD + json.dumps(rows,sort_keys=True).encode()).hexdigest()
    snapshots = ROOT / "snapshots"
    snapshots.mkdir(parents=True,exist_ok=True)
    out = snapshots / identity
    if not out.exists():
        tmp = snapshots / uuid.uuid4().hex
        tmp.mkdir()
        pooled.to_parquet(tmp/"pooled-heatmap.parquet",index=False)
        trajectory.to_csv(tmp/"pooled-trial-trajectory.csv",index=False)
        pd.DataFrame(rows).to_csv(tmp/"delay-inventory.csv",index=False)
        (tmp/"fish-for-review.html").write_text(review_page(rows),encoding="utf-8")
        preview(pooled,trajectory,tmp/"delay-pool.png",not undecided)
        outputs = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp.iterdir()}
        summary = dict(scope="descriptive observation only",science_roster="pending whole-fish author review",
                       delay_checks_complete=complete,potentially_passing_outstanding=len(undecided),
                       inventory=94,passed=dict(Counter(groups.values())),policy_sha256=rows[0]["policy_sha256"],
                       statuses=statuses,source_inventory_sha256=key,inputs=dict(zip(groups,bindings)),
                       numerical_files_sha256=outputs,method_sha256=hashlib.sha256(METHOD).hexdigest(),
                       equal_fish_implementation_sha256=hashlib.sha256(
                           Path(inspect.getsourcefile(pool_equal_fish)).read_bytes()).hexdigest(),
                       numpy_version=np.__version__,pandas_version=pd.__version__,bootstrap_draws=5000,bootstrap_seed=10,
                       heatmap_cells=len(pooled),trajectory_rows=len(trajectory),
                       undefined_heatmap_cells=int(pooled.robust_z.isna().sum()))
        (tmp/"manifest.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        tmp.rename(out)
    summary = json.loads((out/"manifest.json").read_bytes())
    for name,h in summary["numerical_files_sha256"].items():
        checked(out/name,h)
    base = "snapshots/"+identity+"/"
    status_text = ", ".join(f"{n} {s}" for s,n in sorted(statuses.items()))
    page = f"""<!doctype html><meta charset="utf-8"><title>Pooled Delay reanalysis</title>
<style>body{{max-width:62rem;margin:2rem auto;font:16px/1.5 system-ui;color:#172d32;padding:0 1rem}}
img{{width:100%;height:auto}}a{{color:#065e64}}</style><h1>Pooled Delay reanalysis</h1>
<p>{'Completed' if not undecided else 'Interim'} observational pool of {len(passed)} QC-passing acquisitions
out of 48 conditioned fish and 46 controls. {len(undecided)} outstanding recordings could still enter
under the current checks. Primary cohort adjudication remains pending.</p><p>{status_text}.</p>
<p>{sum(group == "Delay" for group in groups.values())} conditioned fish and
{sum(group == "Control" for group in groups.values())} matched controls contributed to this pool.
Training US duration must be 75–125 ms and the terminal US must exceed 475 ms. Both require
five seconds of supported tracking and detected movement. A priming-only timing advisory is retained
in the inventory.</p>
<img src="{base}delay-pool.png" alt="Delay and control heatmaps and trial trajectories">
<p>Each fish has equal weight in each defined heatmap cell. One-second median log vigor is centred on
each fish’s trial baseline [−15, 0) s, averaged within condition, then scaled by the pooled baseline MAD
divided by 0.67449. Black cells are undefined. The separate trajectories show the median across fish
of each trial’s response [0, 9) s minus baseline median log vigor. Pointwise 95% intervals use 5,000
whole-fish bootstrap draws within each condition. Draws with no defined contributor at a trial are omitted
from that trial’s interval. The trajectory table gives the number of defined draws. Colour limits are ±2;
the numerical z-scores retain their full range.</p>
<p><a href="{base}fish-for-review.html">Open the flagged fish and pulse traces</a> ·
<a href="{base}delay-inventory.csv">All 94 fish</a> ·
<a href="{base}pooled-heatmap.parquet">Heatmap values and coverage</a> ·
<a href="{base}pooled-trial-trajectory.csv">Trial trajectories</a> · <a href="{base}manifest.json">Source evidence</a></p>"""
    publish(ROOT/"index.html",page.encode())
    publish(ROOT/"current.json",json.dumps(dict(snapshot=identity,manifest_sha256=hashlib.sha256(
        (out/"manifest.json").read_bytes()).hexdigest(),passed=summary["passed"],statuses=statuses,
        delay_checks_complete=complete,potentially_passing_outstanding=len(undecided),
        policy_sha256=summary["policy_sha256"])).encode())
    print(len(passed),statuses,identity,flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    originals = {r["recording_id"]:r for r in csv_rows(checked(QUEUE/"fish-review-queue.csv",QUEUE_SHA))}
    catalog = csv_rows(checked(QUEUE.parent/"catalog-review.csv",
                              "ed8797ddd33539b4afafc5c97407a585d8644797d1bb1a4f1a49e55246caecc2"))
    members = [r for r in catalog if r["scope"] == "candidate for author review" and r["assay"] == "Delay"]
    assignments = {r["recording_id"]: r for r in members}
    if len(members) != len(assignments) or len(members) != 94:
        raise ValueError("Unexpected Delay assignment multiplicity")
    previous = None
    while True:
        try:
            rows, key = snapshot(assignments)
        except AwaitingCurrentPolicy:
            if not args.watch:
                raise
            time.sleep(45)
            continue
        if rows != previous:
            if run(rows,key,originals):
                break
            previous = rows
        if not args.watch:
            break
        time.sleep(45)
