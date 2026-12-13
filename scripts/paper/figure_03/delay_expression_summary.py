"""Join authenticated Delay phase results and check the two nested flag numerators."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from classical_conditioning.protected_storage import require_writable_storage


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticate(path):
    raw = path.read_bytes()
    record = json.loads(raw)
    members = record.get("files", record.get("members"))
    if not members:
        raise ValueError(f"No members bound by {path}")
    for name, expected in members.items():
        if digest(path.parent / name) != expected:
            raise ValueError(f"Member mismatch in {path.name}: {name}")
    return hashlib.sha256(raw).hexdigest()


def publish_summary(stage, folder, bound):
    """Recheck component evidence before committing the manifest. Receipt only a new commit."""
    manifest = stage / "manifest.json"
    expected = authenticate(manifest)
    if any(authenticate(folder / name) != sha for name, sha in bound.items()):
        raise ValueError("Component changed before publication")
    targets = sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json")
    for path in targets:
        target = folder / path.name
        if target.exists() and digest(target) != digest(path):
            raise FileExistsError(target)
    for path in targets:
        target = folder / path.name
        if path == manifest:
            for name, sha in bound.items():
                if authenticate(folder / name) != sha:
                    raise ValueError(f"Component changed during analysis: {name}")
            for name, sha in json.loads(manifest.read_bytes())["files"].items():
                if digest(folder / name) != sha:
                    raise ValueError(f"Summary member changed: {name}")
            if digest(manifest) != expected:
                raise ValueError("Staged summary manifest changed")
        if target.exists():
            if digest(target) != digest(path):
                raise FileExistsError(target)
            continue
        # Exclusive publication on the same filesystem, including Windows exFAT.
        if os.name == "nt":
            path.rename(target)
        else:
            os.link(path, target)
        if path == manifest and os.environ.get("CODEX_THREAD_ID"):
            helper = Path(__file__).resolve().parents[3] / ".agents/skills/chat-artifact-review/scripts/receipts.py"
            try:
                subprocess.run([sys.executable, "-B", str(helper), "record", "--operation", "created",
                                "--group", "Delay expression summary", "--evidence",
                                f"delay_expression_summary.run committed {expected}", str(target)], check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise RuntimeError(f"Published {target} SHA-256 {expected}. Receipt pending.") from error


def join_flags(left, right, keys):
    merged = left.merge(right, on=keys, how="left", validate="one_to_one")
    for field in ("training_assessable", "training_flag"):
        merged[field] = merged[field].eq(True)
    merged["joint_assessable"] = merged.repeat_assessable & merged.training_assessable
    merged["joint_flag"] = merged.repeat_flag & merged.training_flag
    if (merged.joint_flag & ~merged.joint_assessable).any():
        raise ValueError("Flag lacks assessment")
    return merged


def tally(frame, methods):
    rows = []
    for (arm, series), part in frame.groupby(["condition", "series"], dropna=False):
        for label, (a, f) in methods.items():
            total, assessable, flag = len(part), int(part[a].sum()), int(part[f].sum())
            unknown = total - assessable
            rows.append(dict(condition=arm, series=series, rule=label, inventory=total,
                assessable=assessable, flagged=flag, unassessable=unknown,
                below_flag_given_assessed=assessable-flag, flag_per_inventory=flag/total,
                flag_per_assessable=flag/assessable if assessable else np.nan,
                open_per_inventory=unknown/total,
                possible_upper_if_all_unassessable_positive=(flag+unknown)/total))
    return pd.DataFrame(rows)


def proportions(frame, methods):
    return pd.concat([tally(frame, methods), tally(frame.assign(series="All"), methods)], ignore_index=True)


PRIMARY = {"Repeated Test": ("repeat_assessable", "repeat_flag"),
           "Repeated Test + training blocks": ("joint_assessable", "joint_flag")}


def support_details(fish, training):
    trials = pd.read_parquet(training / "training-trials.parquet")
    estimates = pd.read_csv(training / "training-estimates.csv")
    primary = estimates.query("method == 'block' and holdout == 'day'")
    annotations = []
    for row in fish.itertuples():
        blocks = primary.loc[primary.fish.eq(row.fish)].sort_values("start_cs")
        flags = blocks[blocks.supported.eq(True)]
        observed = trials.loc[trials.fish.eq(row.fish) & trials.usable]
        pre = observed.loc[observed.trial.between(10, 14), "value"]
        late = observed.loc[observed.trial.between(60, 64), "value"]
        # A conservative observed-range check on all five cues, separate from a population equivalence test.
        bounded = (len(pre) == len(late) == 5 and np.isfinite(row.margin_log)
                   and max(pre.max()-late.min(), late.max()-pre.min()) < row.margin_log)
        if not row.training_assessable:
            status = "training unresolved"
        elif not row.training_flag:
            status = "training assessed, below flag"
        elif (flags.start_cs == 60).any():
            status = ("earlier and late support" if (flags.start_cs < 60).any()
                      else "late support only")
        elif row.supported_attenuation == True and bounded:
            status = "earlier support, observed late return within margin"
        elif row.supported_attenuation == True:
            status = "earlier support, measured attenuation"
        elif len(late) < 3:
            status = "earlier support, late vigor unresolved"
        else:
            status = "earlier support, late recovery unresolved"
        refs = fish.loc[fish.condition.eq("Control") & fish.day.ne(row.day) &
            fish.source_experiment.eq(row.source_experiment) & fish.schedule.eq(row.schedule) &
            fish.resolved_dose.fillna("unspecified").eq(row.resolved_dose if pd.notna(row.resolved_dose)
                                                      else "unspecified"), "late_score"].dropna()
        tail = ((1 + refs.le(row.late_score).sum()) / (1 + len(refs))
                if pd.notna(row.late_score) and len(refs) >= 9 else np.nan)
        opposite = np.isfinite(tail) and tail <= .10 and row.late_score < -row.margin_log
        annotations.append(dict(training_support=status, n_late=len(late),
            observed_late_within_pre_margin=bounded, opposite_late_tail=tail,
            opposite_late=opposite, opposite_reference_n=len(refs)))
    return pd.concat([fish.reset_index(drop=True), pd.DataFrame(annotations)], axis=1)


def run(folder, training, extra_manifests):
    require_writable_storage(folder)
    components = [folder / p for p in ("pilot-manifest.json", "test-manifest.json", "joint-replay-manifest.json")]
    components += [training / "training-manifest.json", *extra_manifests]
    bound = {p.relative_to(folder).as_posix(): authenticate(p) for p in components}
    test = pd.read_csv(folder / "test-fish.csv", dtype={"day": str})
    train = pd.read_csv(training / "training-fish.csv", dtype={"day": str})
    raw = train.query("holdout == 'day' and method == 'block'").drop(
        columns=["method", "holdout", "condition", "series", "day"]).rename(columns={
            "n_pre": "train_n_pre", "tail": "training_tail", "status": "training_status",
            "score": "training_score", "reference_ids": "training_reference_ids",
            "reference_n": "training_reference_n"})
    fish = join_flags(test, raw, ["fish"])
    inv = pd.read_csv(training / "training-inventory.csv")
    fish = fish.merge(inv[["fish", "series"]], on="fish", validate="one_to_one")
    replay = pd.read_csv(folder / "joint-independent-replay.csv").set_index("fish").sort_index()
    check = fish.set_index("fish").sort_index()
    if set(check.index) != set(inv.fish) or set(check.index) != set(replay.index):
        raise ValueError("Inventory mismatch")
    for field in ("test_assessable", "test_flag", "training_assessable", "training_flag"):
        other = field.replace("test_", "repeat_")
        if not np.array_equal(replay[field].to_numpy(), check[other].to_numpy()):
            raise ValueError(f"Independent replay disagrees on {field}: " +
                             str(check.index[replay[field].ne(check[other])].tolist()))
    fish = support_details(fish, training)
    original = pd.read_csv(folder / "pilot-fish.csv")
    pilot_columns = original.pivot(index="fish", columns="method", values="decision").add_prefix("pilot_")
    fish = fish.merge(pilot_columns, on="fish", validate="one_to_one")
    summaries = [proportions(fish, PRIMARY)]
    late = pd.read_csv(training / "training-late-fish.csv")
    candidates = pd.concat([train.loc[train.holdout.eq("day")], late.loc[late.holdout.eq("day")]])
    for method, scored in candidates.groupby("method"):
        left = test.merge(inv[["fish", "series"]], on="fish", validate="one_to_one")
        both = join_flags(left, scored[["fish", "training_assessable", "training_flag"]], ["fish"])
        both["median_joint_flag"] = both.median_flag & both.training_flag
        both["median_joint_assessable"] = both.median_assessable & both.training_assessable
        rules = {f"Median Test + {method}": ("median_joint_assessable", "median_joint_flag")}
        if method != "block":
            rules[f"Repeated Test + {method}"] = ("joint_assessable", "joint_flag")
            secondary = both.set_index("fish")[["training_assessable", "training_flag", "joint_flag"]]
            fish = fish.merge(secondary.add_prefix(method + "_"), on="fish", validate="one_to_one")
        summaries.append(proportions(both, rules))
    summaries.append(proportions(fish, {"Median Test": ("median_assessable", "median_flag")}))
    count = pd.concat(summaries, ignore_index=True)
    deletions = pd.read_csv(folder / "test-day-deletions.csv", dtype={"excluded_day": str})
    td = pd.read_csv(training / "training-day-deletions.csv", dtype={"excluded_day": str})
    # Training inventories may omit days on which no fish entered the observational pool.
    # The affected reference and score are unchanged on such deletions.
    missing_days = set(deletions.excluded_day) - set(td.excluded_day)
    for day in missing_days:
        if train.day.eq(day).any():
            raise ValueError(f"Missing training deletion for observed day {day}")
        day_rows = fish.loc[fish.day.ne(day), ["fish", "training_assessable", "training_flag"]]
        td = pd.concat([td, day_rows.assign(excluded_day=day)], ignore_index=True)
    joined = join_flags(deletions, td[["fish", "excluded_day", "training_assessable", "training_flag"]],
                        ["excluded_day", "fish"]).merge(fish[["fish", "series", "condition", "day"]],
                        on="fish", validate="many_to_one")
    if (joined.day == joined.excluded_day).any():
        raise ValueError("Deleted day contributes observations")
    stability = pd.concat([proportions(part, PRIMARY).assign(excluded_day=day)
                           for day, part in joined.groupby("excluded_day")], ignore_index=True)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        fish.to_csv(stage / "fish.csv", index=False)
        count.to_csv(stage / "fractions.csv", index=False)
        stability.to_csv(stage / "day-deletion-fractions.csv", index=False)
        shutil.copyfile(__file__, stage / "summary-producer.py")
        manifest = dict(status="retrospective Delay study; biological margin and Gate L unselected",
            command=sys.argv, python=sys.version, git_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True).strip(), components=bound,
            training=training.relative_to(folder).as_posix(), independent_replay="exact across all inventory rows",
            uncertainty="Delete each recording day, re-estimate references, Pre margins and flags. "
                        "Ranges quantify finite-sample sensitivity, not population confidence bounds.",
            files={p.name: digest(p) for p in stage.iterdir()})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        publish_summary(stage, folder, bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--additional-manifest", type=Path, action="append", default=[])
    args = parser.parse_args()
    run(args.folder, args.training, args.additional_manifest)
