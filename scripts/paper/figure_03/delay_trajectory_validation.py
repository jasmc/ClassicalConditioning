"""Independent replay and whole-cohort stress tests of the Delay trajectory band."""
import argparse
import hashlib
import json
import math
import platform
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd


SEED = 72712026
ALPHA = .10
TRIALS = np.arange(15, 65)
SCENARIOS = {
    "null_serial_day_drift": (0., None),
    "sustained": (.25, [(25, 64)]),
    "late": (.25, [(55, 64)]),
    "interrupted": (.25, [(25, 39), (50, 64)]),
    "interrupted_masked_middle": (.25, [(25, 39), (50, 64)]),
    "interrupted_larger": (.50, [(25, 39), (50, 64)]),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def median(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        return np.nanmedian(x, axis=axis)


def local_path(x):
    """Centered five-point window restricted to the same contiguous observed run."""
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(2, 2)], constant_values=np.nan)
    window = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=-1).copy()
    window[..., 0] = np.where(np.isfinite(window[..., 1]), window[..., 0], np.nan)
    window[..., 4] = np.where(np.isfinite(window[..., 3]), window[..., 4], np.nan)
    adequate = np.isfinite(x) & (np.isfinite(window).sum(axis=-1) >= 3)
    return np.where(adequate, median(window, -1), np.nan)


def threshold(center, paths):
    """Residual maxima for each entire observed calibration trajectory."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        maxima = np.nanmax(center[:, None, :] - paths, axis=-1)
    n = np.isfinite(maxima).sum(axis=1)
    rank = np.ceil((1 - ALPHA) * (n + 1)).astype(int)
    valid = (rank <= n) & (n >= 9)
    q = np.full(len(n), np.nan)
    if valid.any():
        ordered = np.sort(maxima[valid], axis=1)
        q[valid] = np.maximum(0., ordered[np.arange(len(ordered)), rank[valid] - 1])
    return q, n


def ids(value):
    if pd.isna(value) or not str(value):
        return []
    return str(value).split("|")


def runs_of_three(mask):
    return (mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]).any(axis=1)


def outcomes(curves, lower, pre_low, pre_high, scenario):
    searchable = np.isfinite(curves) & np.isfinite(lower)
    crossing = searchable & (curves < lower) & (curves < 0)
    flags = crossing.any(axis=1)
    first = np.where(flags, TRIALS[crossing.argmax(axis=1)], 0)
    windows = (TRIALS >= 40) & (TRIALS < 50)
    prelike = (curves >= pre_low[:, None]) & (curves <= pre_high[:, None]) & ~crossing
    early = crossing[:, (TRIALS >= 25) & (TRIALS < 40)].any(axis=1)
    late = crossing[:, TRIALS >= 50].any(axis=1)
    onset = 55 if scenario == "late" else 25
    return {
        "assessed": searchable.any(axis=1),
        "any_episode": flags,
        "at_least_two_episodes": ((crossing & ~np.pad(crossing[:, :-1], ((0, 0), (1, 0)))).sum(axis=1) >= 2),
        "first_within_two_cues_of_plant": flags & (abs(first - onset) <= 2),
        "first_before_planted_onset": flags & (first < onset),
        "both_planted_windows_crossed": early & late,
        "middle_has_no_smoothed_measurement": searchable.any(axis=1) & ~np.isfinite(curves[:, windows]).any(axis=1),
        "interrupted_pattern_located": early & runs_of_three(prelike[:, windows]) & late,
    }


def curve_simulations(rng, fish, real_mask, batch):
    """One draw of a whole panel per replicate, with noise shared across alternatives."""
    nf = len(fish)
    z = rng.normal(0, .13, (batch, nf, 55))
    for k in range(1, z.shape[-1]):
        z[..., k] = .5 * z[..., k - 1] + np.sqrt(.75) * z[..., k]
    unique, day = np.unique(fish.index.str[:8], return_inverse=True)
    drift = rng.normal(0, .05, (batch, len(unique)))[:, day] + rng.normal(-.015, .07, (batch, nf))
    z += rng.normal(0, .15, (batch, nf, 1)) + drift[..., None] * np.linspace(0, 1, 55)
    z = np.where(real_mask, z, np.nan)
    pre = z[..., :5]
    ref = np.where(np.isfinite(pre).sum(-1) >= 3, median(pre, -1), np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        pre_low = np.nanmin(pre, axis=-1) - ref
        pre_high = np.nanmax(pre, axis=-1) - ref
    return z[..., 5:] - ref[..., None], pre_low, pre_high


def simulate(fish, real_mask, folders, repetitions):
    rng = np.random.default_rng(SEED)
    paired = fish.condition.eq("Delay").to_numpy()
    strata = list(fish.groupby(["series", "condition"]).indices.items())
    frames = []
    for offset in range(0, repetitions, 32):
        batch = min(32, repetitions - offset)
        train, pre_low, pre_high = curve_simulations(rng, fish, real_mask, batch)
        for scenario, (strength, windows) in SCENARIOS.items():
            trial = train.copy()
            for left, right in windows or []:
                change = ((TRIALS >= left) & (TRIALS <= right))
                trial -= strength * (paired[:, None] & change)
            if scenario == "interrupted_masked_middle":
                trial[:, paired[:, None] & ((TRIALS >= 40) & (TRIALS < 50))] = np.nan
            smooth = local_path(trial)
            results = {}
            for center_ids, cal_ids, focal_ids in folders:
                center = median(smooth[:, center_ids], 1)
                q, _ = threshold(center, smooth[:, cal_ids])
                lower = center - q[:, None]
                for i in focal_ids:
                    flags = outcomes(smooth[:, i], lower, pre_low[:, i], pre_high[:, i], scenario)
                    for metric, value in flags.items():
                        if metric not in results:
                            results[metric] = np.zeros((batch, len(fish)), dtype=bool)
                        results[metric][:, i] = value
            for (series, arm), indices in strata:
                frame = pd.DataFrame({metric: values[:, indices].sum(axis=1) for metric, values in results.items()})
                frame["replicate"] = np.arange(offset, offset + batch)
                frame["series"], frame["condition"], frame["scenario"] = series, arm, scenario
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(rep):
    keys = ["series", "condition", "scenario"]
    out = []
    for key, frame in rep.groupby(keys):
        den = frame.assessed
        for metric in frame.columns.difference(keys + ["replicate", "assessed"]):
            if metric.startswith("first_") and (key[1] == "Control" or key[2].startswith("null")):
                continue
            num = frame[metric]
            fraction = num.sum() / den.sum() if den.sum() else np.nan
            mcse = ((num - fraction * den).std(ddof=1) / (np.sqrt(len(den)) * den.mean())
                    if den.sum() else np.nan)
            out.append(dict(zip(keys, key), metric=metric, replicates=len(den), fish_runs_assessed=den.sum(),
                            fish_runs_positive=num.sum(), fraction=fraction, mcse=mcse))
    return pd.DataFrame(out)


def fixtures():
    curve = np.zeros(50)
    curve[(TRIALS >= 25) & (TRIALS < 40)] = -.6
    curve[TRIALS >= 50] = -.6
    lower = np.full((1, 50), -.35)
    outputs = {}
    for name in ("measured_middle", "masked_middle", "one_isolated_value"):
        x = curve.copy()
        if name == "masked_middle":
            x[(TRIALS >= 40) & (TRIALS < 50)] = np.nan
        if name == "one_isolated_value":
            x[:] = 0.
            x[10] = -.8
        smooth = local_path(x[None])
        flags = outcomes(smooth, lower, np.array([-.05]), np.array([.05]), "interrupted")
        outputs[name] = {m: bool(a[0]) for m, a in flags.items()}
    assert outputs["measured_middle"]["interrupted_pattern_located"]
    assert outputs["masked_middle"]["both_planted_windows_crossed"]
    assert not outputs["masked_middle"]["interrupted_pattern_located"]
    assert outputs["masked_middle"]["middle_has_no_smoothed_measurement"]
    assert not outputs["one_isolated_value"]["any_episode"]
    return outputs


def exchangeability_check():
    """Unshared fish/days and complete support isolate the finite-rank calculation."""
    rng = np.random.default_rng(SEED + 99)
    n = 4096
    flagged = 0
    for _ in range(n // 64):
        x = rng.normal(0, .13, (64, 15, 55))
        for t in range(1, x.shape[-1]):
            x[..., t] = .5 * x[..., t-1] + np.sqrt(.75) * x[..., t]
        curves = local_path(x[..., 5:] - np.median(x[..., :5], axis=-1)[..., None])
        # Two center-building fish, twelve independent calibration fish, one target.
        center = np.median(curves[:, :2], axis=1)
        q, counts = threshold(center, curves[:, 2:-1])
        assert np.all(counts == 12)
        flagged += ((curves[:, -1] < center - q[:, None]) & (curves[:, -1] < 0)).any(1).sum()
    rate = flagged / n
    return dict(replicates=n, flagged=int(flagged), rate=rate, mcse=math.sqrt(rate*(1.-rate)/n),
                finite_rank_bound=1/13, nominal=.10)


def matrix(points, field, roster, trials):
    return points.pivot(index="fish", columns="trial", values=field).reindex(
        index=roster, columns=trials).to_numpy()


def observed_replay(fish, points):
    """Match published scores without calling the production smoother or classifier."""
    folders = {}
    checks = []
    train = matrix(points, "centered", fish.index, TRIALS)
    active = local_path(train)
    saved = matrix(points, "smooth", fish.index, TRIALS)
    np.testing.assert_allclose(active, saved, atol=1e-10, equal_nan=True)
    reference = matrix(points, "control_center", fish.index, TRIALS)
    bound = matrix(points, "lower", fish.index, TRIALS)
    eligible_donors = fish.condition.eq("Control").to_numpy() & np.isfinite(active).any(axis=1)
    for i, (name, row) in enumerate(fish.iterrows()):
        center = ids(row.center_ids)
        cal = ids(row.reference_ids)
        cpos = tuple(fish.index.get_loc(f) for f in center)
        rpos = tuple(fish.index.get_loc(f) for f in cal)
        candidates = np.flatnonzero(eligible_donors & fish.stratum.eq(row.stratum).to_numpy()
                                    & (fish.index.str[:8] != name[:8]))
        days = {fish.index[idx][:8] for idx in candidates}
        if days:
            split = min(days, key=lambda day: (hashlib.sha256(
                f"delay-trajectory-band-v1|{row.stratum}|{day}".encode()).hexdigest(), day))
            fit = [idx for idx in candidates if fish.index[idx][:8] == split]
            assert set(fit) == set(cpos), name
            ref_curve = median(active[fit], 0)
            compatible = [idx for idx in candidates if idx not in fit and np.isfinite(active[idx] + ref_curve).any()]
            assert set(compatible) == set(rpos), name
        else:
            assert not cpos and not rpos, name
        assert not set(center).intersection(cal), name
        for donor in center + cal:
            assert donor[:8] != name[:8] and fish.at[donor, "condition"] == "Control", name
            assert fish.at[donor, "stratum"] == row.stratum, name
        if not center or not cal:
            assert not row.training_assessable, name
            continue
        curve = median(active[list(cpos)], 0)[None, :]
        q, count = threshold(curve, active[None, list(rpos)])
        lower = curve - q[:, None]
        if row.training_assessable:
            np.testing.assert_allclose(bound[i], lower[0], equal_nan=True)
            np.testing.assert_allclose(reference[i], curve[0], equal_nan=True)
            np.testing.assert_allclose(row.q, q[0])
            assert row.reference_n == count[0], name
        crossing = (active[i] < lower[0]) & (active[i] < 0)
        assess = np.isfinite(active[i] + lower[0]).any()
        assert assess == row.training_assessable, name
        assert (not assess) or (bool(crossing.any()) == bool(row.training_flag)), name
        checks.append(dict(fish=name, assessable=assess, crossed=bool(crossing.any()), n=int(count[0])))
        if assess:
            folders.setdefault((cpos, rpos), []).append(i)
    return [(list(c), list(r), focal) for (c, r), focal in folders.items()], checks


def production_leakage_check(base):
    """Rerun the operational producer with changed later-Test measurements."""
    from scripts.paper.figure_03 import delay_trajectory_bands as core

    inv, test, obs, bindings = core.checked_inputs(base.parent)
    contaminated = obs.copy()
    mask = contaminated.index.get_level_values("trial") >= 70
    valid = mask & contaminated.raw.notna()
    contaminated.loc[valid, "raw"] += 12.
    assert valid.any()
    # All mutations are in memory. Publish only equality checks from this replay.
    with TemporaryDirectory() as tmp, patch.object(core, "checked_inputs", return_value=(inv, test, contaminated, bindings)):
        stage = Path(tmp)/"rerun"
        core.build(base.parent, stage)
        identical = {name:digest(base/name) == digest(stage/name)
                     for name in ["fish.csv", "calibration.csv", "episodes.csv", "zero-center-fish.csv"]}
        assert all(identical.values()), identical
        left, right = [pd.read_csv(folder/"points.csv") for folder in (base, stage)]
        pd.testing.assert_frame_equal(left[left.trial < 70].drop(columns="smooth"),
                                      right[right.trial < 70].drop(columns="smooth"))
        pd.testing.assert_frame_equal(left[left.trial < 65], right[right.trial < 65])
        assert not left.loc[left.trial >= 70, "smooth"].equals(right.loc[right.trial >= 70, "smooth"])
    return dict(later_values_shifted=int(valid.sum()), training_and_score_files_byte_equal=identical,
                descriptive_test_smooth_changes=True, scope="Raw later Test at CS70–94 shifted by +12 natural log units; independent early-Test flags stay frozen from the authenticated source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=512)
    args = parser.parse_args()
    base = args.run
    source = base.parent / "delay-expression-comparison-20261207-v1"
    maskdir = source / "training-v2"
    history = json.loads((maskdir/"training-manifest.json").read_text())
    for f in ["training-trials.parquet", "training-inventory.csv"]:
        assert digest(maskdir/f) == history["files"][f], f
    fish = pd.read_csv(base/"fish.csv").set_index("fish", verify_integrity=True).sort_index()
    points = pd.read_csv(base/"points.csv")
    inv = pd.read_csv(maskdir/"training-inventory.csv").set_index("fish", verify_integrity=True)
    assert set(fish.index) == set(inv.index)
    fish["stratum"] = inv.stratum
    old = pd.read_csv(source/"fish.csv").set_index("fish").loc[fish.index]
    primary = json.loads((base/"manifest.json").read_text())
    for member, identity in primary["files"].items():
        assert digest(base/member) == identity, member
    np.testing.assert_array_equal(fish.repeat_assessable, old.repeat_assessable)
    eligible = fish.repeat_assessable
    np.testing.assert_array_equal(fish.loc[eligible, "repeat_flag"], old.loc[eligible, "repeat_flag"])
    joint = fish.repeat_assessable & fish.training_assessable
    np.testing.assert_array_equal(fish.joint_assessable, joint)
    np.testing.assert_array_equal(fish.loc[joint, "joint_flag"], (fish.repeat_flag & fish.training_flag)[joint])
    folders, checks = observed_replay(fish, points)
    # Negative control: arbitrary Test changes must leave the entire training replay unchanged.
    poisoned = points.copy()
    later = poisoned.trial >= 70
    assert later.any()
    poisoned.loc[later, ["centered", "smooth", "lower", "control_center"]] = 5000.
    assert observed_replay(fish, poisoned) == (folders, checks)
    leakage = production_leakage_check(base)
    raw = pd.read_parquet(maskdir/"training-trials.parquet")
    mask = np.isfinite(matrix(raw, "value", fish.index, np.arange(10,65)))
    rep = simulate(fish, mask, folders, args.replicates)
    summary = summarize(rep)
    tests = fixtures()
    sanity = exchangeability_check()
    output = base/"validation"
    output.mkdir(exist_ok=True)
    if (output/"manifest.json").exists():
        raise FileExistsError(output/"manifest.json")
    rep.to_parquet(output/"replicates.parquet", index=False)
    summary.to_csv(output/"simulation.csv", index=False)
    pd.DataFrame(checks).to_csv(output/"replay.csv", index=False)
    inputs = [base/"fish.csv", base/"points.csv", base/"manifest.json", source/"fish.csv",
              maskdir/"training-manifest.json", maskdir/"training-trials.parquet", maskdir/"training-inventory.csv"]
    proof = dict(command=sys.orig_argv, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                 seed=SEED, replicates_per_scenario=args.replicates, script_sha256=digest(Path(__file__)),
                 inputs={str(p):digest(p) for p in inputs}, output={p.name:digest(p) for p in output.iterdir() if p.is_file()},
                 fixes=tests, idealized_exchangeability=sanity, matches_primary=True,
                 later_test_changed_in_independent_training_replay=True, production_later_test_perturbation=leakage,
                 early_test_source="Verified fixed repeated flags and assessments against every saved primary decision",
                 target="Occurrence of a strictly lower whole-trajectory crossing below own late Pre within supported training. Complete pattern requires crossings in both planted windows and three consecutive noncrossing focal smooths within own Pre range in CS40-49. Middle observations can support a descriptive return even without a control center.",
                 design="One panel per replicate. Late Pre 10–14, Train 15–64, same empirical masks and day-excluded reference sets as real data. Actual calibration paths are refitted in every replicate. Gaussian residual sigma=.13 with AR(1) rho=.5, independent fish intercept SD=.15 and slope N(-.015,.07), shared day slope SD=.05. Alternatives affect paired fish only. Gapped case withholds only the paired middle. The implicated masked middle is always CS40–49. Trials are numbered as in the measurement ledger.",
                 limits="Simulation conditional on fixed masks, donor split and estimable empirical fish; controls and pooled denominators share reference information. Entire panels are independent replicates. An episode means a smoothed crossing. Multiple episodes can arise from fragmented observation support. Three Pre-like points can share raw trials and describe apparent return, not statistical equivalence or a causal event. The measured location can differ from true onset. MCSE applies only to simulation sampling error.")
    (output/"manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(summary.query("scenario == 'interrupted' and metric == 'interrupted_pattern_located'").to_string(index=False))
    print("ideal", sanity)


if __name__ == "__main__":
    main()
