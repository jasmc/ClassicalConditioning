"""Retrospective Delay training comparison. No Test trial enters any fit or rank."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.linalg import cho_factor, cho_solve

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_score_inputs import MANIFEST_SHA


IDS = np.arange(10, 65)
STARTS = np.arange(15, 65, 5)
METHODS = ("block", "epoch_lme", "spline_mixed")
ALPHA = .10
REPLAY_SHA = "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
SHARD_SHA = "5ea92eb65c440aae0397282bd526393d220af62441a8db5b681ba1d18b1de767"
SEED = 20261207


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_trials(data):
    shard = data / "delay-cs-us-event-window-shard-20261207-v1"
    replay = data / (shard.name + "-replay.json")
    manifest = shard / "input-provenance.json"
    if digest(replay) != REPLAY_SHA or digest(manifest) != SHARD_SHA:
        raise ValueError("Unexpected event-window generation or exact-replay record")
    source = json.loads(manifest.read_text())
    exact = json.loads(replay.read_text())
    if exact["verified_shard_sha256"] != SHARD_SHA or source["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Incorrect Delay pool or replay binding")
    names = ["inventory.csv", "trials.parquet"]
    for name in names:
        if digest(shard / name) != source["shard_sha256"][name]:
            raise ValueError(f"Digest mismatch: {name}")
    inv = pd.read_csv(shard / names[0]).set_index("fish", verify_integrity=True)
    inv["day"] = inv.index.str[:8]
    inv["series"] = inv.source_experiment.str[:4]
    inv["stratum"] = (inv.source_experiment + "|" + inv.resolved_dose.fillna("unspecified").astype(str)
                      + "|" + inv.schedule)
    trials = pd.read_parquet(shard / names[1])
    if len(inv) != exact["inventory_identical"] or len(trials) != exact["trials_identical"]:
        raise ValueError("Source inventory or ledger size differs from verified replay")
    observed = inv.index[inv.status.eq("passed and analyzed")]
    rows = trials.loc[trials.trial.between(10, 64)].sort_values(["fish", "trial"]).copy()
    expected = pd.MultiIndex.from_product([sorted(observed), IDS], names=["fish", "trial"])
    if not rows.set_index(["fish", "trial"]).index.equals(expected):
        raise ValueError("Unexpected fish or scheduled late Pre/training trials")
    rows["prior_pairings"] = (rows.paired_us_ordinal.notna().groupby(rows.fish).cumsum()
                              - rows.paired_us_ordinal.notna().astype(int))
    rows["post_pairing"] = rows.trial.gt(15) & (rows.condition.eq("Control") | rows.prior_pairings.gt(0))
    windows = [event_windows(r.cue_ms, r.cue_ms + r.endpoint_relative_ms, 100) for r in rows.itertuples()]
    for pos, side in enumerate(("baseline", "response")):
        expected_nodes = np.asarray([
            np.diff(grid_edges(epoch, w[pos]))[0] if pd.notna(epoch)
            else np.ceil((w[pos][1] - w[pos][0]) * .7)
            for epoch, w in zip(rows.capture_epoch_ms, windows, strict=True)])
        valid_nodes = rows[side + "_valid_nodes_100ms"]
        rows[side + "_tracking"] = valid_nodes / expected_nodes
        rows[side + "_moving_fraction"] = rows[side + "_moving_nodes_100ms"] / valid_nodes.replace(0, np.nan)
    rows["tracking_ok"] = rows.baseline_tracking.ge(.9) & rows.response_tracking.ge(.9)
    rows["moving_ok"] = rows.baseline_moving_fraction.ge(.1) & rows.response_moving_fraction.ge(.1)
    rows["usable"] = (rows.tracking_ok & rows.moving_ok & ~rows.shock_overlap_100ms
                      & rows.log_difference_screened_100ms.notna() & (rows.trial.lt(15) | rows.post_pairing))
    rows["value"] = rows.log_difference_screened_100ms.where(rows.usable)
    valid = rows.usable
    np.testing.assert_allclose(rows.loc[valid, "value"],
                               (rows.response_vigor_log_median_100ms - rows.baseline_vigor_log_median_100ms)[valid])
    return inv, rows, {str(shard / n): source["shard_sha256"][n] for n in names}


def designs(method):
    """Pre is a separate phase. The training basis has no extrapolation into Pre."""
    train = IDS >= 15
    if method == "epoch_lme":
        terms = np.eye(5)[(IDS[train] - 15) // 10]
    else:
        terms = np.asarray(dmatrix("bs(x, df=5, degree=3, include_intercept=True)-1",
                                   {"x": IDS[train]}))
    design = np.zeros((len(IDS), terms.shape[1] + 1))
    design[~train, 0] = 1
    design[train, 1:] = terms
    # Equal weight to scheduled post-pairing positions, displayed only with local support.
    average = np.stack([design[(IDS >= max(16, s)) & (IDS < s + 5)].mean(axis=0) for s in STARTS])
    contrast = design[0] - average
    return design, contrast


def median(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def mixed_components(values, design, contrast):
    """Fixed covariance-ratio LME, GLS and empirical BLUP with an AR(1) residual."""
    valid = np.isfinite(values[:, 0])
    basis = design[valid]
    # Prespecified common random intercept plus phase/basis-specific deviations.
    random_cov = np.full((design.shape[1], design.shape[1]), .8**2)
    random_cov += np.eye(design.shape[1]) * .7**2
    lag = np.abs(IDS[valid, None] - IDS[None, valid])
    covariance = basis @ random_cov @ basis.T + .35**lag
    factor = cho_factor(covariance)
    precision_design = cho_solve(factor, basis).T
    information = precision_design @ basis
    rhs = precision_design @ values[valid]
    prior_weight = contrast @ (np.eye(len(information)) - random_cov @ information)
    posterior_data = contrast @ random_cov @ rhs
    return information, rhs, prior_weight, posterior_data


def support(mask):
    return np.array([mask[(IDS >= s) & (IDS < s+5)].sum() for s in STARTS])


def raw_blocks(values):
    pre = median(values[IDS < 15])
    return np.stack([pre - median(values[(IDS >= s) & (IDS < s+5)]) for s in STARTS])


def score_summary(curve):
    """Max across supported blocks; waning uses a direct contrast of disjoint blocks."""
    maximum = np.max(np.where(np.isfinite(curve), curve, -np.inf), axis=0)
    differences = np.full(curve.shape, np.nan)
    for j in range(1, len(curve)):
        earlier = np.max(np.where(np.isfinite(curve[:j]), curve[:j], -np.inf), axis=0)
        differences[j] = earlier - curve[j]
    recovery = np.max(np.where(np.isfinite(differences), differences, -np.inf), axis=0)
    maximum[~np.isfinite(maximum)] = np.nan
    recovery[~np.isfinite(recovery)] = np.nan
    return maximum, recovery


def tail(score, refs):
    """Conservative upper rank. Missing focal/reference scores do not vote."""
    if not refs:
        return np.full_like(score, np.nan), np.zeros_like(score, dtype=int)
    refs = np.stack(refs)
    n = np.isfinite(refs).sum(axis=0)
    p = (1 + (refs >= score).sum(axis=0)) / (1 + n)
    return np.where(np.isfinite(score) & (n > 0), p, np.nan), n


class TrainingFits:
    def __init__(self, values, methods):
        self.values = values
        self.blocks = {k: raw_blocks(v) for k, v in values.items()}
        self.counts = {k: support(np.isfinite(v[:, 0])) for k, v in values.items()}
        self.n_pre = {k: int(np.isfinite(v[:5, 0]).sum()) for k, v in values.items()}
        self.parts = {}
        self.beta = {}
        for method in set(methods) - {"block"}:
            design, contrast = designs(method)
            self.parts[method] = {k: mixed_components(v, design, contrast)
                                  for k, v in values.items() if self.n_pre[k] >= 3}

    def curve(self, method, fish, fit_ids):
        curve = self.blocks[fish].copy()
        if self.n_pre[fish] < 3 or not (self.counts[fish] >= 3).any():
            return np.full_like(curve, np.nan)
        if method != "block":
            parts = self.parts[method]
            ids = tuple(i for i in fit_ids if i in parts)
            key = (method, ids)
            if key not in self.beta:
                self.beta[key] = None
                if len(ids) >= 3:
                    info = sum(parts[i][0] for i in ids)
                    if np.linalg.matrix_rank(info) == len(info):
                        self.beta[key] = np.linalg.solve(info, sum(parts[i][1] for i in ids))
            beta = self.beta[key]
            if beta is None:
                return np.full_like(curve, np.nan)
            weight, data = parts[fish][2:]
            curve = data + weight @ beta
        curve[self.counts[fish] < 3] = np.nan
        return curve


def ref_ids(inv, fish, ids, holdout):
    if holdout == "day":
        return tuple(i for i in ids if inv.at[i, "day"] != inv.at[fish, "day"])
    return tuple(i for i in ids if i != fish)


def evaluate(inv, fits, methods, holdouts, excluded_day=None, extra_endpoints=False):
    """Nested reference fitting drops the focal and each calibration unit."""
    for stratum, roster in inv.groupby("stratum", sort=False):
        members = [i for i in roster.index if i in fits.values and inv.at[i,"day"] != excluded_day]
        controls = [i for i in members if inv.at[i,"condition"] == "Control"]
        for method in methods:
            for holdout in holdouts:
                cached = {}

                def get_curve(fish, training):
                    key = (fish, training if method != "block" else ())
                    if key not in cached:
                        curve = fits.curve(method, fish, training)
                        cached[key] = curve, *score_summary(curve)
                    return cached[key]

                for fish in members:
                    ids = ref_ids(inv, fish, controls, holdout)
                    curve, maximum, recovery = get_curve(fish, ids)
                    comparison = [get_curve(i, ref_ids(inv, i, ids, holdout)) for i in ids]
                    maxima = [c[1] for c in comparison]
                    p, n = tail(maximum, maxima)
                    recovery_p, recovery_n = tail(recovery, [c[2] for c in comparison])
                    localized = np.stack([tail(block, maxima)[0] for block in curve])
                    supported = (localized <= ALPHA) & (curve > 0) & (n >= 9)
                    assess = np.isfinite(p) & (n >= 9)
                    flag = assess & (p <= ALPHA) & (maximum > 0)
                    extra = {}
                    if extra_endpoints:
                        late_tail, late_n = tail(curve[-1], [c[0][-1] for c in comparison])
                        # The strongest fall from a supported preceding block to an observed
                        # middle block; compare to the unrestricted whole-search null.
                        earlier = np.max(np.where(supported[:5], curve[:5], -np.inf), axis=0)
                        middle = np.min(np.where(np.isfinite(curve[5:7]), curve[5:7], np.inf), axis=0)
                        drop = earlier - middle
                        drop[~np.isfinite(drop)] = np.nan
                        middle_tail, middle_n = tail(drop, [c[2] for c in comparison])
                        extra = dict(late_tail=late_tail, late_n=late_n, mid_recovery_tail=middle_tail,
                                     mid_recovery_n=middle_n, middle_covered=np.isfinite(middle),
                                     rebound_evidence=supported[7:].any(axis=0))
                    yield dict(fish=fish, method=method, holdout=holdout, curve=curve, score=maximum,
                               tail=p, reference_n=n, training_assessable=assess, training_flag=flag,
                               localized=localized, supported=supported, recovery=recovery,
                               recovery_tail=recovery_p, recovery_n=recovery_n,
                               reference_ids="|".join(i for i, c in zip(ids, comparison) if np.isfinite(c[1][0])),
                               **extra)


def serial_simulations(raw, inv, replications, gap=False, seed=SEED):
    """Synthetic whole fish on their real window and trial masks, with shared day effects."""
    rng = np.random.default_rng(seed + int(gap))
    labels = ["null", "sustained", "transient", "interrupted", "late_only"]
    if gap:
        labels = ["null_gap", "sustained_gap", "interrupted_gap"]
    result = {}
    day_effect = {day: rng.normal(0, .05, replications) for day in sorted(inv.day.unique())}
    for fish, array in raw.items():
        # All scenarios share a matched noise realization, observed support and Pre reference.
        noise = rng.normal(0, .13, size=(len(IDS), replications))
        rho = .5
        for t in range(1, len(noise)):
            noise[t] = rho * noise[t-1] + np.sqrt(1-rho**2) * noise[t]
        offset = rng.normal(0, .15, replications)
        slope = rng.normal(-.015, .07, replications) + day_effect[inv.at[fish, "day"]]
        noise += offset + np.linspace(0, 1, len(IDS))[:, None] * slope
        noise[~np.isfinite(array[:, 0])] = np.nan
        if gap:
            noise[(IDS >= 40) & (IDS < 50)] = np.nan
        cases = []
        for name in labels:
            effect = np.zeros(len(IDS))
            if inv.at[fish, "condition"] == "Delay":
                if name.startswith(("sustained", "transient", "interrupted")):
                    effect[IDS >= 25] = .25
                if name == "transient":
                    effect[IDS >= 40] = 0
                if name.startswith("interrupted"):
                    effect[(IDS >= 40) & (IDS < 50)] = 0
                if name == "late_only":
                    effect[IDS >= 55] = .25
            cases.append(noise - effect[:, None])
        result[fish] = np.hstack(cases)
    return result, labels


def simulated_table(inv, raw, replications):
    rows = []
    for gap in (False, True):
        simulations, labels = serial_simulations(raw, inv, replications, gap)
        fits = TrainingFits(simulations, METHODS)
        for entry in evaluate(inv, fits, METHODS, ["day"]):
            fish = entry["fish"]
            for j, label in enumerate(labels):
                ix = slice(j*replications, (j+1)*replications)
                ok = entry["training_assessable"][ix]
                flags = entry["training_flag"][ix]
                supported = entry["supported"][:, ix]
                first = np.where(flags, STARTS[supported.argmax(axis=0)], -1)
                onset = 55 if label == "late_only" else 25
                waned = flags & (entry["recovery_tail"][ix] <= ALPHA) & (entry["recovery_n"][ix] >= 9)
                rows.append(dict(fish=fish, series=inv.at[fish,"series"], condition=inv.at[fish,"condition"],
                                 method=entry["method"], scenario=label, n=replications, assessable=ok.sum(),
                                 flagged=flags.sum(), early_localizations=((first > 0) & (first < onset)).sum(),
                                 localized_within_one_block=(flags & (abs(first-onset) <= 5)).sum(),
                                 supported_attenuation=waned.sum()))
    return pd.DataFrame(rows)


def observed_tables(inv, fits):
    fish_rows, estimates = [], []
    for entry in evaluate(inv, fits, METHODS, ["fish", "day"]):
        fish, method, holdout = (entry[key] for key in ("fish", "method", "holdout"))
        curve = entry["curve"][:, 0]
        supported = entry["supported"][:, 0]
        loc = np.flatnonzero(supported)
        flag = bool(entry["training_flag"][0])
        waned = bool(flag and entry["recovery_n"][0] >= 9 and entry["recovery_tail"][0] <= ALPHA)
        status = "below search threshold" if entry["training_assessable"][0] else "insufficient information"
        if flag:
            status = "training expression"
            if supported[-1]:
                status += " including late block"
            if waned:
                status += " with supported attenuation"
        fish_rows.append(dict(fish=fish, series=inv.at[fish,"series"], condition=inv.at[fish,"condition"],
                              day=inv.at[fish,"day"], method=method, holdout=holdout, n_pre=fits.n_pre[fish],
                              blocks_supported_by_data=int((fits.counts[fish] >= 3).sum()),
                              first_supported_cs=STARTS[loc[0]] if len(loc) else np.nan,
                              last_supported_cs=STARTS[loc[-1]] if len(loc) else np.nan,
                              late_score=curve[-1], signed_late_score_defined=np.isfinite(curve[-1]),
                              status=status, reference_ids=entry["reference_ids"], supported_attenuation=waned,
                              **{k:entry[k][0] for k in ("score","tail","reference_n","training_assessable",
                                                          "training_flag","recovery","recovery_n","recovery_tail")}))
        for i, start in enumerate(STARTS):
            estimates.append(dict(fish=fish, method=method, holdout=holdout, start_cs=start, end_cs=start+4,
                                  n=fits.counts[fish][i], effect=curve[i], simultaneous_tail=entry["localized"][i,0],
                                  supported=supported[i]))
    return pd.DataFrame(fish_rows), pd.DataFrame(estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replications", type=int, default=128)
    args = parser.parse_args()
    if args.replications < 1:
        parser.error("Provide a positive number of replications")
    inv, trials, inputs = load_trials(args.data)
    matrix = trials.pivot(index="fish", columns="trial", values="value")
    raw = {fish: row.to_numpy()[:,None] for fish,row in matrix.iterrows()}
    fits = TrainingFits(raw, METHODS)
    fish, estimates = observed_tables(inv, fits)
    deleted = []
    for day in sorted(inv.day.unique()):
        for row in evaluate(inv, fits, ["block"], ["day"], excluded_day=day):
            deleted.append(dict(excluded_day=day,fish=row["fish"], training_assessable=row["training_assessable"][0],
                                training_flag=row["training_flag"][0], reference_n=row["reference_n"][0]))
    simulated = simulated_table(inv, raw, args.replications)
    calibration = (fish.groupby(["method","holdout","series","condition"])
                   .agg(total_observed=("fish","size"), assessable=("training_assessable","sum"),
                        flags=("training_flag","sum"), minimum_reference_n=("reference_n","min"),
                        maximum_reference_n=("reference_n","max")).reset_index())
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        for name, table in [("fish",fish), ("estimates",estimates), ("calibration",calibration),
                            ("day-deletions",pd.DataFrame(deleted)), ("simulations",simulated),
                            ("inventory",inv.reset_index()[["fish","series","condition","status","stratum","day"]])]:
            table.to_csv(stage / f"training-{name}.csv",index=False)
        trials.to_parquet(stage / "training-trials.parquet", index=False)
        shutil.copyfile(__file__, stage / "training-producer.py")
        manifest = dict(status="retrospective exploratory training-only comparison",command=sys.argv,
                        interpreter=sys.executable, replay_sha256=REPLAY_SHA, shard_sha256=SHARD_SHA,
                        pool_sha256=MANIFEST_SHA, input_sha256=inputs, seed=SEED, replicates=args.replications,
                        lock_sha256=digest(Path(__file__).resolve().parents[3] / "uv.lock"),
                        positive_direction="Own Pre minus post-pairing cue-minus-baseline median ln positive speed",
                        primary="Day-held-out same-series, dose and schedule empirical rank of maximum block effect; alpha 0.10; min 9 references.",
                        models="Raw median blocks, five ten-trial training epoch mixed model, five-coefficient cubic training spline mixed model. Pre is a separate phase. Fixed residual rho=.35; intercept SD/residual SD=.8, phase/basis SD/residual SD=.7. Fixed effects fitted by GLS in matched training controls; target random effects by BLUP. Calibration controls and their day/fish held out again within each focal training set.",
                        support="At least 90% detector-valid exposure per trimmed scheduled window (exact 700 Hz grid) and 10% moving among valid nodes in both. At least 3/5 usable Pre trials and 3/5 within a training block. First trial before first pairing excluded. No Test used. First supported block is detection, not biological onset.",
                        inference="Finite reference sets, shared reference fits, different coverage/search opportunities and retrospective inspection limit interpretation. Empirical ranks for mixed models with nested fits are descriptive. No minimum biological effect is defined. Global attenuation compares the largest earlier-minus-later effect against the same whole search in controls; it cannot establish complete recovery or interruption.",
                        simulation="Synthetic response amplitude .25 ln units, AR(1) rho .5 and stationary residual SD .13, random fish slopes and common day drift, same focal Pre and empirical observation masks. Gap removes CS 40–49, including the full remission of the interrupted alternative. Conditioning on observed masks cannot reproduce outcome-dependent tracking/bout dropout.",
                        files={p.name:digest(p) for p in sorted(stage.iterdir())})
        marker = stage / "training-manifest.json"
        marker.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        # Each component has its own filenames; the immutable manifest is published last.
        for p in [f for f in stage.iterdir() if f != marker] + [marker]:
            destination = args.output / p.name
            if destination.exists() and digest(destination) != digest(p):
                raise FileExistsError(destination)
        for p in [f for f in stage.iterdir() if f != marker] + [marker]:
            if not (args.output / p.name).exists():
                os.rename(p, args.output / p.name)
    print(calibration.to_string(index=False))


if __name__ == "__main__":
    main()
