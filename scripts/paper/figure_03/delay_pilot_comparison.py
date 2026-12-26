"""Reconcile the archived December Delay pilot decisions and their trial support."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.external_artifacts import pc_read_path
from classical_conditioning.pc_working_storage import canonical_pc_reference, recorded_input_hash


SHARD = "delay-cs-us-event-window-shard-20261207-v1"
MOVEMENT = "figure3-delay-early-test-candidate-v2"
EARLIER_MOVEMENT = "figure3-delay-early-test-candidate-v1"
EARLIER_MANIFEST = "4ad7dfa284ec7e2fcd6efd6a7fd4386b2058031088299c083e2df4c48353befe"
REPEAT = "delay-test-vigor-classification-20261207-v1"
TYPICAL = "delay-typical-trial-comparison-20261207-v1"
JOINT = {q: f"delay-{q}-joint-20261207-v1" for q in ("median", "p90")}
REPLAY_HASH = "14d89c15e03b28e2010b8d290ca9f0933f439b1b00248c910ba071dc399c513a"
KEY = ["fish", "trial"]
PAST_QC = "passed and analyzed"
PHASES = {"late_pre": (10, 14), "late_train": (60, 64), "early_test": (65, 69)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticate(data):
    inputs = {}

    def bind(path, expected=None):
        path = pc_read_path(canonical_pc_reference(path))
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Digest mismatch: {path}")
        inputs[str(path.resolve())] = actual
        return path

    def record(path, expected=None):
        return json.loads(bind(path, expected).read_text(encoding="utf-8"))

    replay = record(data / (SHARD + "-replay.json"), REPLAY_HASH)
    shard = record(data / SHARD / "input-provenance.json", replay["verified_shard_sha256"])
    snapshot = Path(shard["manifest_path"])
    bind(data / snapshot.relative_to("F:/Digested Data/paper-behavioral-reanalysis"), shard["manifest_sha256"])
    for name, value in shard["shard_sha256"].items():
        bind(data / SHARD / name, value)
    movement_versions = []
    for version in (EARLIER_MOVEMENT, MOVEMENT):
        earlier = version == EARLIER_MOVEMENT
        manifest = record(data / version / "manifest.json", EARLIER_MANIFEST if earlier else None)
        if manifest["pool_sha256"] != shard["manifest_sha256"]:
            raise ValueError("Movement pool mismatch")
        for item in manifest["inputs"].values():
            bind(item["path"], item["sha256"])
        for name, value in manifest["files"].items():
            path = data / version / name
            # Batch 8 retired identical numerical copies. Keep both producer
            # identities and authenticate the retained bytes against both manifests.
            if earlier and name in {"counts.csv", "fish.csv", "inventory.csv", "trials.parquet"} and not path.exists():
                path = data / MOVEMENT / name
            bind(path, value)
        movement_versions.append({n: h for n, h in manifest["files"].items() if not n.endswith(".py")})
    if movement_versions[0] != movement_versions[1]:
        raise ValueError("Movement pilot versions differ in numerical products")
    repeated = record(data / REPEAT / "run.json")
    typical = record(data / TYPICAL / "run.json")
    for item, field in ((repeated, "provenance_sha256"), (typical, "shard_sha256")):
        if item[field] != replay["verified_shard_sha256"] or item["replay_sha256"] != REPLAY_HASH:
            raise ValueError("Pilot input generation mismatch")
    for name, value in repeated["files"].items():
        bind(data / REPEAT / name, value)
    bind(typical["producer"], typical["producer_sha256"])
    for name, value in typical["inputs"].items():
        bind(data / SHARD / name, value)
    for name, value in typical["products"].items():
        bind(name, value)
    for folder in JOINT.values():
        manifest = record(data / folder / "run.json")
        for name, value in manifest["sha256"].items():
            bind(name, value)
        if recorded_input_hash(manifest["sha256"], data / SHARD / "input-provenance.json") != replay["verified_shard_sha256"]:
            raise ValueError("Joint pilot input generation mismatch")
    return inputs, replay


def trial_audit(data, inventory, replay):
    full = pd.read_parquet(data / SHARD / "trials.parquet")
    if (full.duplicated(KEY).any() or len(full) != replay["trials_identical"]
            or set(full.fish) != set(inventory.index[inventory.status.eq(PAST_QC)])):
        raise ValueError("Shard membership or keys differ from replay")
    core = full.loc[full.trial.between(5, 14) | full.trial.between(40, 69)].copy()
    move = pd.read_parquet(data / MOVEMENT / "trials.parquet", columns=KEY + ["movement_eligible", "cue_drop_pp"])
    rep = pd.read_csv(data / REPEAT / "trials.csv", usecols=KEY + [
        "reason", "vigor", "baseline_tracked", "response_tracked"])
    core = core.merge(move, on=KEY, how="left", validate="one_to_one").merge(
        rep, on=KEY, how="left", validate="one_to_one")
    if core.reason.isna().any() or core.movement_eligible.isna().any():
        raise ValueError("Missing pilot trial key")
    core["phase"] = np.select([core.trial.between(*limits) for limits in PHASES.values()],
                              list(PHASES), default="additional original Pre or Train")
    for q, folder in JOINT.items():
        trial = pd.read_csv(data / folder / "trials.csv").query("margin == 100")
        trial = trial[KEY + ["baseline", "cue", "gap"]].rename(columns={
            name: f"{q}_{name}" for name in ("baseline", "cue", "gap")})
        core = core.merge(trial, on=KEY, how="left", validate="one_to_one")
    for side in ("baseline", "response"):
        valid = core[f"{side}_valid_nodes_100ms"]
        moving = core[f"{side}_moving_nodes_100ms"]
        core[f"{side}_moving_valid_percent"] = 100 * moving / valid.where(valid > 0)
        expected = 10430 if side == "baseline" else .7 * (core.endpoint_relative_ms - 200)
        core[f"{side}_moving_scheduled_percent"] = 100 * moving / expected
    floor = core[["baseline_moving_scheduled_percent", "response_moving_scheduled_percent"]].min(axis=1)
    core["min_moving_scheduled_percent"] = floor
    # Compare node counts directly to the producer's threshold to avoid rounding at equality.
    supported = ((core.baseline_moving_nodes_100ms >= .07 * 14900) &
                 (core.response_moving_nodes_100ms >= .07 * (core.endpoint_relative_ms - 200)))
    measured = supported & core.arithmetic_ratio_screened_100ms.notna() & core.log_difference_screened_100ms.notna()
    core["typical_trial_eligible"] = measured
    core_phase = core.phase.isin(PHASES)
    if not (core.loc[core_phase, "median_gap"].notna().eq(measured[core_phase]).all()
            and core.median_gap.notna().equals(core.p90_gap.notna())
            and np.allclose(core.loc[core.median_gap.notna(), "median_gap"],
                            core.loc[core.median_gap.notna(), "log_difference_screened_100ms"])):
        raise ValueError("Median/P90 and typical-trial support differ")
    core["common_trial"] = (core_phase & core.movement_eligible & core.vigor.notna() & measured
                            & core.median_gap.notna() & core.p90_gap.notna())
    core["source_experiment"] = core.fish.map(inventory.source_experiment)
    core["resolved_dose"] = core.fish.map(inventory.resolved_dose)
    kept = KEY + ["condition", "source_experiment", "resolved_dose", "phase", "movement_eligible",
                  "cue_drop_pp", "reason", "vigor", "baseline_tracked", "response_tracked",
                  "typical_trial_eligible", "common_trial", "min_moving_scheduled_percent",
                  "endpoint_relative_ms", "shock_overlap_100ms", "arithmetic_ratio_screened_100ms",
                  "log_difference_screened_100ms", "movement_difference_screened_100ms"]
    for side in ("baseline", "response"):
        kept += [f"{side}_{suffix}" for suffix in ("moving_valid_percent", "moving_scheduled_percent",
                 "valid_nodes_100ms", "moving_nodes_100ms", "positive_vigor_nodes_100ms",
                 "vigor_mean_100ms", "vigor_log_median_100ms")]
    return core[kept + [f"{q}_{name}" for q in JOINT for name in ("baseline", "cue", "gap")]]


def decisions(data, inv):
    identity = inv[["condition", "status", "source_experiment", "resolved_dose"]]
    parts = []

    def add(method, src, label, assessable, positive, **fields):
        if src.index.has_duplicates or not src.index.isin(inv.index).all():
            raise ValueError(f"Invalid fish keys in {method}")
        if "condition" in src and not src.condition.eq(identity.loc[src.index, "condition"]).all():
            raise ValueError(f"Changed condition in {method}")
        part = identity.copy()
        part["method"] = method
        part["decision"] = label
        part["assessable"] = assessable.reindex(inv.index, fill_value=False)
        part["positive"] = positive.reindex(inv.index, fill_value=False)
        part.loc[part.status.ne(PAST_QC), "decision"] = "outside observational pool"
        for name, value in fields.items():
            part[name] = value
        if part.decision.isna().any() or (part.positive & ~part.assessable).any():
            raise ValueError(f"Incomplete or inconsistent {method} decisions")
        parts.append(part.reset_index())

    move = pd.read_csv(data / MOVEMENT / "fish.csv").set_index("fish")
    add("movement_repeat", move, move.decision, move.decision.isin(["below rule", "flagged"]),
        move.decision.eq("flagged"), n_pre=move.n_pre, n_train=move.n_train, n_test=move.n_test,
        score=move.test_score_pp, control_tail=move.control_tail_fraction, n_controls=move.control_reference_n,
        train_effect=move.train_excess_pp)
    rep = pd.read_csv(data / REPEAT / "fish.csv").set_index("fish")
    add("vigor_repeat", rep, rep.classification + " / " + rep.reason, rep.score.notna() & rep.n_reference.ge(9),
        rep.classification.eq("vigor suppression expressed"), n_pre=rep.n_pre, n_train=rep.n_late,
        n_test=rep.n_test, score=rep.score, control_tail=rep.control_tail, n_controls=rep.n_reference,
        train_effect=rep.late_drop, train_status=rep.late_training)
    blocks = pd.read_csv(data / TYPICAL / "fish-blocks.csv").query("margin == 100")
    refs = pd.read_csv(data / TYPICAL / "early-test-reference.csv").query("margin == 100")
    for endpoint in ("ratio", "log_median"):
        table = blocks.loc[blocks.endpoint.eq(endpoint)].set_index("fish").join(
            refs.loc[refs.endpoint.eq(endpoint)].set_index("fish")[["tail", "rank_tail", "reference"]], validate="one_to_one")
        ok = table["tail"].notna()
        positive = ok & table["tail"].le(.05)
        label = pd.Series(np.select([positive, ok], ["early-Test tail <=0.05", "above tail cutoff"],
                                    default="insufficient coverage"), index=table.index)
        add(f"typical_{endpoint}", table, label, ok, positive, score=table.retention,
            n_pre=table.n_pre, n_train=table.n_train, n_test=table.n_test,
            train_effect=table.acquisition, control_tail=table["tail"], empirical_tail=table.rank_tail,
            control_ids=table.reference, n_controls=table.reference.str.count(r"\|") + 1)
    for q, folder in JOINT.items():
        table = pd.read_csv(data / folder / "fish.csv").query("margin == 100").set_index("fish")
        add(f"joint_{q}", table, table.result, table.test_tail.notna() & table.train_tail.notna(),
            table.result.eq("joint positive"), n_pre=table.n_pre, n_train=table.n_train, n_test=table.n_test,
            score=table.test_change, train_effect=table.train_change, train_tail=table.train_tail,
            control_tail=table.test_tail, control_ids=table.test_reference, train_control_ids=table.train_reference,
            n_controls=table.test_reference.str.count(r"\|") + 1)
    return pd.concat(parts, ignore_index=True)


def median_instability(values):
    """Range of leave-one-trial-out block medians, in the endpoint's original units."""
    data = values.dropna().to_numpy()
    if len(data) < 3:
        return np.nan
    return np.ptp([np.median(np.delete(data, i)) for i in range(len(data))])


def summarize(trials, original, inv):
    core = trials.loc[trials.phase.isin(PHASES)].copy()
    core["repeat_vigor_eligible"] = core.vigor.notna()
    blocks = []
    for (fish, phase), g in core.groupby(["fish", "phase"]):
        matched = g[g.common_trial]
        row = dict(fish=fish, phase=phase, scheduled=len(g), matched=len(matched),
                   movement=int(g.movement_eligible.sum()), repeated_vigor=int(g.repeat_vigor_eligible.sum()),
                   typical_vigor=int(g.typical_trial_eligible.sum()), joint_p90=int(g.p90_gap.count()))
        if len(g) != 5:
            raise ValueError("Incomplete scheduled block")
        for col in ["baseline_moving_valid_percent", "response_moving_valid_percent", "movement_difference_screened_100ms",
                    "arithmetic_ratio_screened_100ms", "median_gap", "p90_gap"]:
            row[col] = matched[col].median() if len(matched) >= 3 else np.nan
            row[col + "_loo_range"] = median_instability(matched[col])
        blocks.append(row)
    blocks = pd.DataFrame(blocks)
    common = blocks.groupby("fish").matched.min().ge(3).reindex(inv.index, fill_value=False)
    fish = original.copy()
    fish["common_three_blocks"] = fish.fish.map(common)
    all_rules = original.groupby("fish").assessable.all()
    fish["all_original_assessable"] = fish.fish.map(all_rules)
    fish["common_trials_and_rules"] = fish.common_three_blocks & fish.all_original_assessable
    fish["min_empirical_control_tail"] = 1 / (1 + fish.n_controls)
    # The empirical rank limit is separate from the fitted parametric predictive tails.
    groups = []
    for name, eligible in {"original inventory":pd.Series(True, index=fish.index),
                           "original rules all assessable":fish.all_original_assessable,
                           "three or more identical trials in each core block":fish.common_three_blocks,
                           "common three blocks and all original rules assessable":fish.common_trials_and_rules}.items():
        for split in (["condition", "method"], ["source_experiment", "condition", "method"]):
            g = fish.loc[eligible].groupby(split)
            table = g.agg(inventory_rows=("fish", "size"), assessable=("assessable", "sum"),
                          positive=("positive", "sum")).reset_index()
            table["population"] = name
            groups.append(table)
    disagreement = []
    wide = fish.pivot(index="fish", columns="method", values=["assessable", "positive"])
    for first, second in combinations(sorted(fish.method.unique()), 2):
        pair = wide.assessable[first] & wide.assessable[second]
        a, b = wide.positive[first], wide.positive[second]
        out = inv[["condition", "status", "source_experiment"]].copy()
        out["first"], out["second"] = first, second
        out["outcome"] = np.select(
            [~pair, a & b, a, b], ["one or both unassessable", "both", "first only", "second only"], default="neither")
        out["common_trials_and_rules"] = common & all_rules
        disagreement.append(out.reset_index())
    return fish, blocks, pd.concat(groups), pd.concat(disagreement)


def floor_audit(trials):
    """Vigor availability and block-median sensitivity under different moving-time floors."""
    rows = []
    for (fish, phase), g in trials[trials.phase.isin(PHASES)].groupby(["fish", "phase"]):
        for floor in (0, 5, 10, 20):
            baseline_ok = g.baseline_moving_nodes_100ms.ge(14900 * (.7 * floor / 100))
            cue_ok = g.response_moving_nodes_100ms.ge((g.endpoint_relative_ms - 200) * (.7 * floor / 100))
            clean = ~g.shock_overlap_100ms
            kept = g[clean & baseline_ok & cue_ok & g.log_difference_screened_100ms.notna()]
            tracked = g.baseline_tracked.ge(.9) & g.response_tracked.ge(.9)
            tracked_kept = kept[tracked.loc[kept.index]]
            if floor == 10 and len(kept) != g.median_gap.count():
                raise ValueError("Movement-floor replay differs from saved joint pilot")
            rows.append(dict(fish=fish, phase=phase, source_experiment=g.source_experiment.iloc[0],
                condition=g.condition.iloc[0], floor_percent=floor, scheduled=len(g), overlap=(~clean).sum(),
                baseline_only_below=(clean & ~baseline_ok & cue_ok).sum(),
                response_only_below=(clean & baseline_ok & ~cue_ok).sum(),
                both_below=(clean & ~baseline_ok & ~cue_ok).sum(),
                undefined_after_floor=(clean & baseline_ok & cue_ok & g.log_difference_screened_100ms.isna()).sum(),
                measurable=len(kept), log_median=kept.log_difference_screened_100ms.median() if len(kept)>=3 else np.nan,
                leave_one_trial_out_median_range=median_instability(kept.log_difference_screened_100ms),
                clean_well_tracked=(clean & tracked).sum(), well_tracked_measurable=len(tracked_kept),
                well_tracked_log_median=(tracked_kept.log_difference_screened_100ms.median()
                                         if len(tracked_kept) >= 3 else np.nan),
                well_tracked_leave_one_trial_out_range=median_instability(tracked_kept.log_difference_screened_100ms)))
    return pd.DataFrame(rows)


def run(data, output):
    inputs, replay = authenticate(data)
    inventory = pd.read_csv(data / SHARD / "inventory.csv").set_index("fish", verify_integrity=True)
    if len(inventory) != replay["inventory_identical"]:
        raise ValueError("Inventory size differs from replay")
    trials = trial_audit(data, inventory, replay)
    fish, blocks, summary, disagreements = summarize(trials, decisions(data, inventory), inventory)
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        tables = {"trials":trials, "fish":fish, "matched-blocks":blocks, "summary":summary,
                  "disagreements":disagreements, "movement-floor":floor_audit(trials)}
        for name, table in tables.items():
            table.to_csv(staging / f"pilot-{name}.csv", index=False)
        shutil.copyfile(__file__, staging / "pilot-producer.py")
        members = {p.name:digest(p) for p in staging.iterdir()}
        record = dict(command=sys.argv, python=platform.python_version(), interpreter=sys.executable,
            packages={n:importlib.metadata.version(n) for n in ("pandas", "numpy", "pyarrow")},
            lock_sha256=digest(Path(__file__).resolve().parents[3] / "uv.lock"),
            evidence="Saved rules at 100 ms. Restricted original decisions retain original fitted references. "
                     "Matched blocks use identical trial keys and 3/5 with no refit. Floor and leave-one-out "
                     "analyses describe observed coverage and block sensitivity; they do not establish precision calibration.",
            core=PHASES, original_move_versions="Identical bound result tables for v1 and v2",
            rows={n:len(t) for n,t in tables.items()}, inputs=inputs, members=members)
        manifest = staging / "pilot-manifest.json"
        manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
        # Windows rename refuses an existing destination. Publish the discoverable receipt last.
        names = [*members, manifest.name]
        if any((output / n).exists() for n in names):
            raise FileExistsError("Pilot outputs already exist")
        for name in names:
            (staging / name).rename(output / name)
    print(json.dumps(record["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(canonical_pc_reference(args.data.resolve()), canonical_pc_reference(args.output.resolve()))
