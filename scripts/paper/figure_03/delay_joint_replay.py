"""Replay the two Delay decisions together on the observed schedule and simulated fish."""
import argparse
import hashlib
import json
import shutil
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03 import classify_delay_vigor as pilot

SHARD = "delay-cs-us-event-window-shard-20261207-v1"
REPLAY = "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
SEED = 68142


def observed(data):
    replay = data / (SHARD + "-replay.json")
    if pilot.digest(replay) != REPLAY:
        raise ValueError("Unexpected Delay replay")
    roster, trials = pilot.read_inputs(data / SHARD)
    trials = trials.loc[trials.trial.between(5, 69)].sort_values(["fish", "trial"]).copy()
    usable = ~trials.shock_overlap_100ms
    bounds = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, 100)
              for r in trials.itertuples()]
    for i, side in enumerate(("baseline", "response")):
        nodes = [np.diff(grid_edges(t, b[i]))[0] if np.isfinite(t)
                 else np.ceil(.7 * (b[i][1] - b[i][0]))
                 for t, b in zip(trials.capture_epoch_ms, bounds, strict=True)]
        valid = trials[side + "_valid_nodes_100ms"]
        moving = trials[side + "_moving_nodes_100ms"]
        usable &= (valid >= .9 * np.array(nodes)) & (moving >= .1 * valid)
    prior = trials.paired_us_ordinal.notna().groupby(trials.fish).cumsum()
    prior -= trials.paired_us_ordinal.notna().astype(int)
    post = np.where(trials.condition.eq("Control"), trials.trial.gt(15), prior.gt(0))
    usable &= ~trials.trial.between(15, 64) | post
    trials["contrast"] = trials.log_difference_100ms.where(usable)
    wide = trials.pivot(index="fish", columns="trial", values="contrast").reindex(roster.fish)
    roster["day"] = roster.fish.str[:8]
    return roster.reset_index(drop=True), wide.to_numpy()


def median(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        return np.nanmedian(x, axis=axis)


def decisions(values, roster):
    """Axes are independent datasets, fish and consecutive scheduled cues 5 to 69."""
    pre = values[:, :, :10]
    late = pre[:, :, 5:]
    center = median(late, 2)
    center[np.isfinite(late).sum(axis=2) < 3] = np.nan
    mad = median(abs(pre - median(pre, 2)[:, :, None]), 2)
    mad[np.isfinite(pre).sum(axis=2) < 6] = np.nan
    shifts = center[:, :, None] - values[:, :, -5:]
    tests_ok = np.isfinite(shifts).sum(axis=2) >= 3
    ranked = np.sort(np.where(np.isfinite(shifts), shifts, -np.inf), axis=2)[:, :, ::-1]
    blocks = values[:, :, 10:60].reshape(*center.shape, 10, 5)
    local = center[:, :, None] - median(blocks, 3)
    local[np.isfinite(blocks).sum(axis=3) < 3] = np.nan
    training = np.max(np.where(np.isfinite(local), local, -np.inf), axis=2)
    result = {k: np.zeros(center.shape, dtype=bool) for k in
              ("test_assessable", "test_flag", "training_assessable", "training_flag")}
    for _, group in roster.groupby(["source_experiment", "resolved_dose", "schedule"], dropna=False):
        controls = group.condition.eq("Control")
        for day, focus in group.groupby("day"):
            other = group.day.ne(day)
            ref = group.index[other & controls].to_numpy()
            if len(ref) < 9:
                continue
            margin = median(mad[:, group.index[other]], 1)
            n_test = tests_ok[:, ref].sum(axis=1)
            n_train = np.isfinite(training[:, ref]).sum(axis=1)
            repeat = np.max(np.where(ranked[:, :, 1:] >= margin[:, None, None],
                                     ranked[:, :, 1:] * np.arange(2, 6), 0.), axis=2)
            for f in focus.index:
                ok = tests_ok[:, f] & np.isfinite(margin) & (n_test >= 9)
                tail = (1 + ((repeat[:, ref] >= repeat[:, f, None]) &
                             tests_ok[:, ref]).sum(axis=1)) / (1 + n_test)
                result["test_assessable"][:, f] = ok
                result["test_flag"][:, f] = ok & (repeat[:, f] > 0) & (tail <= .10)
                ok = np.isfinite(training[:, f]) & (n_train >= 9)
                tail = (1 + (training[:, ref] >= training[:, f, None]).sum(axis=1)) / (1 + n_train)
                result["training_assessable"][:, f] = ok
                result["training_flag"][:, f] = ok & (training[:, f] > 0) & (tail <= .10)
    return result


def synthetic(rng, n, observed_values, roster, scenario):
    rows, times = observed_values.shape
    day_ids = pd.factorize(roster.day)[0]
    paired = roster.condition.eq("Delay").to_numpy()
    z = rng.normal(size=(n, rows, times))
    if scenario != "independent null":
        # Stationary AR(1) noise, fish-specific trend and recording-day shared drift.
        for t in range(1, times):
            z[:, :, t] = .65 * z[:, :, t-1] + np.sqrt(1 - .65**2) * z[:, :, t]
        trend = rng.normal(0, .6, size=(n, rows)) + rng.normal(0, .5, size=(n, day_ids.max()+1))[:, day_ids]
        z += trend[:, :, None] * np.linspace(0, 1, times)
    if scenario == "interrupted Train and two Test responses":
        for first, last in ((20, 29), (55, 64), (66, 66), (68, 68)):
            z[:, paired, first-5:last-4] -= 2.
    if scenario == "drift and informative loss":
        z[(z < -1.) & (rng.random(z.shape) < .35)] = np.nan
    return np.where(np.isfinite(observed_values)[None, :, :], z, np.nan)


def simulate(roster, values, n):
    rng = np.random.default_rng(SEED)
    frames = []
    for scenario in ("independent null", "serial and day drift null", "drift and informative loss",
                     "interrupted Train and two Test responses"):
        blocks = []
        for start in range(0, n, 40):
            scores = decisions(synthetic(rng, min(40, n-start), values, roster, scenario), roster)
            a, b = scores["test_assessable"], scores["training_assessable"]
            f, g = scores["test_flag"], scores["training_flag"]
            for arm, group in roster.groupby("condition"):
                for endpoint, assessable, flag in (("Test", a, f), ("Test and training", a & b, f & g)):
                    indices = group.index.to_numpy()
                    blocks.append(pd.DataFrame(dict(scenario=scenario, arm=arm, endpoint=endpoint,
                        assessable=assessable[:, indices].sum(axis=1), flagged=flag[:, indices].sum(axis=1))))
        frame = pd.concat(blocks)
        for (arm, endpoint), part in frame.groupby(["arm", "endpoint"]):
            total = part.assessable.sum()
            rate = part.flagged.sum() / total if total else np.nan
            # Ratio-estimator Monte Carlo error, grouped by independent simulated dataset.
            mcse = ((part.flagged - rate * part.assessable).std() /
                    (np.sqrt(n) * part.assessable.mean())) if total else np.nan
            frames.append(dict(scenario=scenario, arm=arm, endpoint=endpoint, replicates=n,
                               mean_assessable=part.assessable.mean(), rate=rate, mcse=mcse))
    return pd.DataFrame(frames)


def run(data, output, n):
    roster, values = observed(data)
    result = decisions(values[None, :, :], roster)
    replay = pd.DataFrame({"fish": roster.fish, **{k: v[0] for k, v in result.items()}})
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        replay.to_csv(stage / "joint-independent-replay.csv", index=False)
        simulate(roster, values, n).to_csv(stage / "joint-simulation.csv", index=False)
        shutil.copyfile(__file__, stage / "joint-replay-source.py")
        manifest = dict(replicates_per_scenario=n, seed=SEED, command=sys.argv, python=sys.version,
                        input_provenance=pilot.PROVENANCE, replay=REPLAY, files={
                            p.name: pilot.digest(p) for p in stage.iterdir()})
        (stage / "joint-replay-manifest.json").write_text(json.dumps(manifest, indent=2))
        for p in sorted(stage.iterdir(), key=lambda p: p.suffix == ".json"):
            target = output / p.name
            if target.exists():
                if pilot.digest(target) != pilot.digest(p):
                    raise FileExistsError(target)
            else:
                p.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    run(args.data, args.output, args.replicates)
