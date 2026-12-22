"""Fit an individual-control lower prediction envelope over observed Delay training paths."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_training_comparison import load_trials

DATA = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
NAME = "delay-trajectory-band-20261207-v1"
PREVIOUS = "delay-expression-comparison-20261207-v1"
PREVIOUS_SHA = "60d8284ce2b94fd2bf61c7b698ebd4222ac4c2d4e13cd579a787424ea029ad54"
ALPHA = .10
TRIALS = np.arange(5, 95)
TRAIN = (TRIALS >= 16) & (TRIALS <= 64)
PRE = (TRIALS >= 10) & (TRIALS <= 14)
PLAN = {
    "unit": "one acquisition, screened 100-ms-margin cue-minus-baseline median ln positive speed, minus fish's own late Pre median (at least three of CS 10-14)",
    "smooth": "median within +/-2 scheduled cues and the same contiguous run of measurable trials, minimum three, separate Pre/Train/Test. An unmeasured cue breaks support. Train starts after first pairing or matched opportunity.",
    "stratum": "exact source experiment, resolved dose, schedule. All focal-day subjects excluded from center fitting and calibration.",
    "center": "select one eligible reference day by sorting sha256('delay-trajectory-band-v1|'+stratum+'|'+day), then day. Center is the pointwise median of locally supported control smooths from that day. Both roles require own Pre and at least one supported training center.",
    "calibration": "all remaining eligible matched controls, one maximum of center minus smooth over each donor's supported overlap (at least one center). Lower = center minus max(0, kth score), k=ceil(0.90*(n+1)). Unresolved if k>n. The sensitivity uses fixed zero and all remaining control days outside focal day. Observed lower-bound crossing plus focal smooth<0 gives a suppression center. Uncertainty refers to a new observed smoothed control trajectory; dependence by day, varying masks and retrospective design limit coverage guarantees.",
    "episodes": "maximal consecutive supported suppression centers. No endpoint interpolation. Require three consecutive supported smooths within own observed late-Pre min/max for descriptive return between episodes. This overlapping-window screen has no inferential recovery guarantee. A measured return and a gap may coexist.",
    "test": "All Test smooths are descriptive; use only the authenticated existing repeat Test 1-5 decision for joint flag. Both phases must be assessable.",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smooth_path(values):
    values = np.asarray(values, dtype=float)
    smooth = np.full(values.shape, np.nan)
    mask = np.isfinite(values)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    for start, end in zip(starts, ends, strict=True):
        if end - start < 2:
            continue
        for i in range(start, end + 1):
            smooth[i] = np.median(values[max(start, i-2):min(end, i+2)+1])
    return smooth


def max_deviation(center, path):
    delta = center - path
    return float(np.nanmax(delta)) if np.isfinite(delta).any() else np.nan


def simultaneous_band(center, calibration):
    scores = np.asarray([max_deviation(center, path) for path in calibration])
    scores = np.sort(scores[np.isfinite(scores)])
    rank = math.ceil((1 - ALPHA) * (len(scores) + 1))
    q = max(0., scores[rank-1]) if rank <= len(scores) else np.nan
    return center - q, q


def extract_episodes(trials, smooth, lower, pre_range):
    crosses = (smooth < lower) & (smooth < 0.)
    starts = np.flatnonzero(crosses & ~np.r_[False, crosses[:-1]])
    ends = np.flatnonzero(crosses & ~np.r_[crosses[1:], False])
    episodes = []
    previous_end = None
    for start, end in zip(starts, ends, strict=True):
        state = "first episode"
        gap = False
        if previous_end is not None:
            middle = smooth[previous_end+1:start]
            gap = not np.isfinite(middle).all()
            inside = np.isfinite(middle) & (middle >= pre_range[0]) & (middle <= pre_range[1])
            if len(inside) >= 3 and np.any(inside[:-2] & inside[1:-1] & inside[2:]):
                state = "measured return within own Pre range"
            elif not np.isfinite(middle).any():
                state = "unobserved gap"
            elif gap:
                state = "partially observed interval"
            else:
                state = "measured interval without three centers in Pre range"
        episodes.append(dict(start=int(trials[start]), end=int(trials[end]), n_centers=end-start+1,
                             min_shift=float(np.min(smooth[start:end+1])), preceding_gap_state=state,
                             missing_centers_in_interval=gap))
        previous_end = end
    return episodes


def checked_inputs(data):
    previous = data / PREVIOUS
    shard = data / "delay-cs-us-event-window-shard-20261207-v1"
    master_path = previous / "manifest.json"
    assert digest(master_path) == PREVIOUS_SHA
    master = json.loads(master_path.read_text())
    inventory, train, bindings = load_trials(data)
    expected = {master_path: PREVIOUS_SHA, previous/"fish.csv": master["files"]["fish.csv"]}
    for name in ("test-manifest.json", "training-v2/training-manifest.json"):
        expected[previous/name] = master["components"][name]
    for path, sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f"{path} differs from its manifest")
        bindings[str(path)] = sha
    test = pd.read_csv(previous/"fish.csv").set_index("fish", verify_integrity=True)
    assert set(test.index) == set(inventory.index)
    trials = pd.read_parquet(shard/"trials.parquet").sort_values(["fish","trial"]).copy()
    windows = [event_windows(r.cue_ms, r.cue_ms+r.endpoint_relative_ms, 100) for r in trials.itertuples()]
    for j, side in enumerate(("baseline", "response")):
        expected_nodes = [np.diff(grid_edges(epoch, w[j]))[0] if pd.notna(epoch)
                          else np.ceil((w[j][1]-w[j][0])*.7)
                          for epoch, w in zip(trials.capture_epoch_ms, windows, strict=True)]
        valid = trials[f"{side}_valid_nodes_100ms"]
        trials[side+"_tracked"] = valid / expected_nodes >= .90
        trials[side+"_movement"] = trials[f"{side}_moving_nodes_100ms"] / valid.replace(0, np.nan)
    valid = (trials.baseline_tracked & trials.response_tracked & ~trials.shock_overlap_100ms
             & trials.baseline_movement.ge(.10) & trials.response_movement.ge(.10))
    raw = trials.response_vigor_log_median_100ms - trials.baseline_vigor_log_median_100ms
    np.testing.assert_allclose(raw, trials.log_difference_100ms, equal_nan=True)
    trials = trials.assign(raw=raw.where(valid)).set_index(["fish", "trial"], verify_integrity=True)
    train = train.set_index(["fish","trial"])
    trials.loc[train.index, "raw"] = trials.loc[train.index, "raw"].where(train.usable)
    np.testing.assert_allclose(trials.loc[train.index,"raw"], train.value, equal_nan=True)
    trials["reason"] = np.select(
        [trials.shock_overlap_100ms, ~trials.baseline_tracked | ~trials.response_tracked,
         trials.response_movement.eq(0), trials.baseline_movement.eq(0),
         trials.baseline_movement.lt(.10) | trials.response_movement.lt(.10), trials.raw.isna()],
        ["overlapping shock","tracking","cue immobility","baseline immobility",
         "below moving floor","undefined or outside post-pairing scope"],default="measured")
    trials.loc[train.index[train.index.get_level_values("trial").to_numpy()>=15][
        ~train.loc[train.index.get_level_values("trial")>=15,"post_pairing"].to_numpy()], "reason"] = "before prior pairing/opportunity"
    grid = pd.MultiIndex.from_product([inventory.index,TRIALS],names=["fish","trial"])
    obs = trials[["raw","reason"]].reindex(grid)
    obs["reason"] = obs.reason.fillna("outside observational pool")
    return inventory, test, obs, bindings


def build(data, out):
    inventory, test, obs, bindings = checked_inputs(data)
    raw = obs.raw.unstack().reindex(inventory.index).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pre = np.nanmedian(raw[:,PRE], axis=1)
        pre[np.isfinite(raw[:,PRE]).sum(axis=1)<3] = np.nan
        centered = raw-pre[:,None]
        pre_lo = np.nanmin(centered[:,PRE], axis=1)
        pre_hi = np.nanmax(centered[:,PRE], axis=1)
    smooth = np.full_like(centered, np.nan)
    for phase in (TRIALS<15,TRAIN,TRIALS>=65):
        for i in range(len(smooth)):
            smooth[i,phase] = smooth_path(centered[i,phase])
    for t in range(5):
        np.testing.assert_allclose(-centered[:,TRIALS==65+t].ravel(),test.loc[inventory.index,f"test_{t+1}_drop"],
                                   equal_nan=True, atol=1e-12)
    curves = smooth[:,TRAIN]
    eligible = (inventory.condition.eq("Control").to_numpy() & np.isfinite(curves).any(axis=1))
    records, sensitivity, point_rows, all_episodes, calibration = [], [], [], [], []
    for i, (fish, row) in enumerate(inventory.iterrows()):
        donors = np.flatnonzero(eligible & inventory.stratum.eq(row.stratum)
                                & inventory.day.ne(row.day))
        days = inventory.day.iloc[donors].unique()
        def day_key(day):
            return (hashlib.sha256(f"delay-trajectory-band-v1|{row.stratum}|{day}".encode()).hexdigest(),day)
        fit_day = min(days, key=day_key) if len(days) else None
        for method in ("split", "zero"):
            fit = donors[inventory.day.iloc[donors].eq(fit_day)] if method=="split" else []
            if method == "zero":
                center = np.zeros(TRAIN.sum())
            elif len(fit):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    center = np.nanmedian(curves[fit],axis=0)
            else:
                center = np.full(TRAIN.sum(),np.nan)
            fit_ids = "|".join(inventory.index[fit]) if len(fit) else ""
            candidates = np.setdiff1d(donors,fit).astype(int)
            refs = []
            for k in candidates:
                overlap = np.isfinite(center) & np.isfinite(curves[k])
                if overlap.any():
                    refs.append(k)
                    calibration.append(dict(fish=fish,method=method,donor=inventory.index[k],
                       donor_day=inventory.iloc[k].day,n_overlap=int(overlap.sum()),center_ids=fit_ids,
                       max_deviation=max_deviation(center,curves[k])))
            lower,q = simultaneous_band(center,curves[refs])
            overlap = np.isfinite(center) & np.isfinite(curves[i])
            score = max_deviation(center,curves[i])
            suppression_score = max_deviation(center,np.where(curves[i]<0,curves[i],np.nan))
            assessable = bool(overlap.any() and np.isfinite(q))
            episodes = extract_episodes(TRIALS[TRAIN],curves[i],lower,(pre_lo[i],pre_hi[i]))
            e_states = [e["preceding_gap_state"] for e in episodes[1:]]
            if not np.isfinite(pre[i]):
                reason = "outside observational pool" if row.status!="passed and analyzed" else "fewer than three usable late Pre trials"
            elif not np.isfinite(curves[i]).any():
                reason = "no locally supported training center"
            elif not overlap.any():
                reason = "no overlap with center-fit controls"
            elif not assessable:
                reason = "insufficient calibration controls"
            else:
                reason = "assessed"
            early = test.loc[fish]
            joint = assessable and early.repeat_assessable==True
            rec = dict(fish=fish,condition=row.condition,series=row.series,day=row.day,stratum=row.stratum,
                n_pre=int(np.isfinite(raw[i,PRE]).sum()),pre_center=pre[i],pre_low=pre_lo[i],pre_high=pre_hi[i],
                n_supported_train=int(np.isfinite(curves[i]).sum()),n_searchable=int(overlap.sum()),
                center_day=fit_day if method=="split" else None, center_ids=fit_ids,
                reference_ids="|".join(inventory.index[refs]),reference_n=len(refs),q=q,
                focal_max_deviation=score,focal_max_suppression_deviation=suppression_score,
                training_assessable=assessable,training_flag=bool(episodes) if assessable else None,
                repeat_assessable=early.repeat_assessable==True,
                repeat_flag=early.repeat_flag if early.repeat_assessable==True else None,
                joint_assessable=joint,joint_flag=bool(episodes and early.repeat_flag==True) if joint else None,
                reason=reason,repeat_reason=early.repeat_reason,episode_count=len(episodes) if assessable else None,
                recovery=" | ".join(e_states) if e_states else ("no between-episode interval" if assessable else "open"))
            if method=="zero":
                sensitivity.append(rec)
                continue
            records.append(rec)
            all_episodes.extend(dict(fish=fish,**e) for e in episodes)
            pts = obs.loc[fish].reset_index().copy()
            pts = pts.assign(fish=fish,condition=row.condition,series=row.series,day=row.day,stratum=row.stratum,
                phase=np.select([TRIALS<15,TRIALS<65],["Pre","Train"],default="Test"),
                centered=centered[i],smooth=smooth[i],usable=np.isfinite(raw[i]),control_center=np.nan,lower=np.nan,
                crossing=pd.array([pd.NA]*len(pts),dtype="boolean"))
            pts.loc[TRAIN,"control_center"] = center
            pts.loc[TRAIN,"lower"] = lower
            if assessable:
                pts.loc[TRAIN & np.isin(TRIALS,TRIALS[TRAIN][overlap]),"crossing"] = (
                    (curves[i][overlap]<lower[overlap]) & (curves[i][overlap]<0))
            point_rows.append(pts)
    products = {"fish.csv":pd.DataFrame(records),"points.csv":pd.concat(point_rows),
        "zero-center-fish.csv":pd.DataFrame(sensitivity),"calibration.csv":pd.DataFrame(calibration),
        "episodes.csv":pd.DataFrame(all_episodes,columns=["fish","start","end","n_centers","min_shift",
                                            "preceding_gap_state","missing_centers_in_interval"])}
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        for name,frame in products.items():
            frame.to_csv(stage/name,index=False)
        shutil.copyfile(__file__,stage/"producer.py")
        report = {"plan":PLAN, "status":"executed exploratory comparison", "inputs":bindings,
                  "command":sys.argv,"python":sys.version,"files":{p.name:digest(p) for p in stage.iterdir()}}
        (stage/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        files = [*products,"producer.py","manifest.json"]
        for name in files:
            if (out/name).exists():
                raise FileExistsError(out/name)
        for name in files:
            os.rename(stage/name,out/name)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,default=DATA/NAME)
    args = parser.parse_args()
    build(args.data,args.output)
