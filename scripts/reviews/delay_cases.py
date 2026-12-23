"""Read-only checks of selected retrospective Delay summaries. Never refit a curve."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.reviews.evidence_graph import Binding, check_graph, evidence_path, require_matches


DATA = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
PINS = {
    "stillness": ("delay-stillness-20261207-v1", "c18d507773692f0ecb3a4f2071f366ae36abcf9a9c36142b54ac029edf25b92a"),
    "vigor": ("delay-interpolated-vigor-20261207-v1", "bef646eded062d2d2f6b3ec55786e91af784c252e32dac97a9587b9d71fbf355"),
    "trajectory": ("delay-trajectory-band-20261207-v1", "f62c4f1335b5ad7c1bf5f719a8a6744ea28a7473e78f54f13745fa426b4095bf"),
}
VALIDATION = {
    "vigor": "49980c1f16757263cc00563b6aa8aaab37a25d05ccd3f6c74d8db4d0a1ad1b87",
    "trajectory": "010a2d3a59dac19256c536cb444d130650f78b064ef68a61252f4faab084795f",
}


def authenticate(folder, pin):
    path = folder / "manifest.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"Unrecognized producer record at {path}")
    run = json.loads(raw)
    outputs = run.get("files") or run["output"]
    gap_record = pin == VALIDATION["vigor"] and "gap-check.py" in outputs
    if not run["inputs"] or not outputs or not (run.get("command") or gap_record):
        raise ValueError("Incomplete execution record")
    nodes = {key: Binding(evidence_path(key), sha) for key, sha in run["inputs"].items()}
    for name, sha in outputs.items():
        nodes[name] = Binding(folder / name, sha, tuple(run["inputs"]))
    require_matches(check_graph(nodes))
    return dict(manifest=str(path), sha256=pin, command=run.get("command"),
                evidence="saved script and outputs only, invocation unverified" if gap_record else "recorded command")


def stillness(folder):
    points = pd.read_csv(folder / "points.csv")
    early = points.loc[points.trial.between(65, 69)]
    if early.duplicated(["fish", "trial"]).any():
        raise ValueError("Repeated fish-trial")
    saved = pd.read_csv(folder / "summary.csv").query("series == 'all' and phase == 'test'").set_index("condition")
    result = {}
    for arm, part in early.groupby("condition"):
        measured = part.dropna(subset=["cue_still_pct", "baseline_still_pct"])
        moving = measured.baseline_still_pct.lt(100)
        quiet = measured.cue_still_pct.eq(100)
        event = moving & quiet
        counts = dict(early_test_measured=len(measured), early_test_baseline_motion=int(moving.sum()),
                      early_test_baseline_motion_then_quiet=int(event.sum()),
                      early_test_fish_with_transition=measured.loc[event, "fish"].nunique(),
                      early_test_quiet_in_both=int((~moving & quiet).sum()))
        if any(saved.loc[arm, key] != value for key, value in counts.items()):
            raise ValueError(f"{arm} trial count mismatch")
        eligible = measured.loc[moving, "fish"].nunique()
        result[arm] = dict(**counts, fish_with_baseline_motion=eligible,
                          fish_fraction_at_least_once=counts["early_test_fish_with_transition"] / eligible if eligible else None,
                          conditional_trial_fraction=float(quiet[moving].mean()) if moving.any() else None)
    return result


def matched_effect(part, field):
    """Equal dates after within-date averaging of matched stratum differences."""
    cells = part.groupby(["day", "stratum", "condition"])[field].agg(["mean", "count"])
    means = cells["mean"].unstack("condition").reindex(columns=["Delay", "Control"]).dropna()
    sizes = cells["count"].unstack("condition").reindex(index=means.index, columns=means.columns)
    days = (means.Delay - means.Control).groupby("day").mean()
    omitted = (days.sum() - days) / (len(days) - 1) if len(days) > 1 else None
    return dict(days=len(days), paired_n=int(sizes.Delay.sum()), control_n=int(sizes.Control.sum()),
                mean_day_difference=days.mean() if len(days) else None,
                omit_one_day_low=omitted.min() if omitted is not None else None,
                omit_one_day_high=omitted.max() if omitted is not None else None)


def vigor(folder):
    points = pd.read_csv(folder / "points.csv")
    fish = pd.read_csv(folder / "fish.csv").set_index("fish", verify_integrity=True)
    for prefix in ("", "strict_"):
        def phase(first, last):
            part = points[points.trial.between(first, last)]
            return part.groupby("fish")[prefix + "curve"].median().reindex(fish.index)
        change = phase(65, 69) - phase(10, 14)
        np.testing.assert_allclose(change, fish[prefix + "test_change"], atol=1e-12, rtol=0)
    result = {}
    for arm, part in fish.groupby("condition"):
        values = part[["test_change", "strict_test_change"]]
        common = values.dropna()
        result[arm] = dict(inventory=len(part), available=values.count().to_dict(),
                           all_medians=values.median().to_dict(), common_n=len(common),
                           common_medians=common.median().to_dict(),
                           median_strict_minus_primary=float((common.strict_test_change - common.test_change).median()))
    saved = pd.read_csv(folder / "contrasts.csv").query("phase == 'test'").set_index(["series", "rule"])
    result["matched_by_series"] = {}
    for series, part in [*fish.groupby("series"), ("all", fish)]:
        common = part.dropna(subset=["test_change", "strict_test_change"])
        rows = {}
        for rule, field in (("primary", "test_change"), ("strict", "strict_test_change")):
            all_fish = matched_effect(part, field)
            for key, value in all_fish.items():
                np.testing.assert_allclose(value, saved.loc[(str(series), rule), key], atol=1e-12, rtol=0)
            rows[rule] = dict(all_available=all_fish, common=matched_effect(common, field))
        result["matched_by_series"][str(series)] = rows
    held = pd.read_csv(folder / "validation/held-out-windows.csv")
    check = held.groupby("gap").agg(fish=("fish", "nunique"), gaps=("fish", "size"),
                                     median_gap_error=("mean_abs_error", "median")).reset_index()
    pd.testing.assert_frame_equal(check, pd.read_csv(folder / "validation/summary.csv"), atol=1e-12, rtol=0)
    result["within_fish_gap_checks"] = check.to_dict("records")
    result["gap_windows_by_segment"] = {
        str(gap): part.segment.value_counts().to_dict() for gap, part in held.groupby("gap")
    }
    return result


def trajectory(folder):
    fish = pd.read_csv(folder / "fish.csv").set_index("fish", verify_integrity=True)
    zero = pd.read_csv(folder / "zero-center-fish.csv").set_index("fish", verify_integrity=True)
    pd.testing.assert_frame_equal(fish[["condition", "repeat_flag", "repeat_assessable"]].sort_index(),
                                  zero[["condition", "repeat_flag", "repeat_assessable"]].sort_index())
    episodes = pd.read_csv(folder / "episodes.csv")
    crossed = fish.index.isin(episodes.fish)
    joint = fish.training_assessable & fish.repeat_assessable
    for data in (fish, zero):
        eligible = data.training_assessable & data.repeat_assessable
        if (not eligible.equals(data.joint_assessable)
                or not data.joint_flag.eq(True).equals(eligible & data.training_flag.eq(True) & data.repeat_flag.eq(True))):
            raise ValueError("Inconsistent joint classification")
    if (not joint.equals(fish.joint_assessable)
            or not fish.training_flag.eq(True).equals(pd.Series(crossed, index=fish.index))
            or not fish.joint_flag.eq(True).equals(joint & crossed & fish.repeat_flag.eq(True))):
        raise ValueError("Trajectory flags disagree with episodes or eligibility")
    result = {}
    for arm, part in fish.groupby("condition"):
        alt = zero.loc[part.index]
        shared = part.joint_assessable & alt.joint_assessable
        result[arm] = dict(training_n=int(part.training_assessable.sum()),
                           zero_center_training_n=int(alt.training_assessable.sum()),
                           zero_center_training_flags=int(alt.training_flag.eq(True).sum()),
                           zero_center_joint_n=int(alt.joint_assessable.sum()),
                           zero_center_joint_flags=int(alt.joint_flag.eq(True).sum()),
                           common_joint_n=int(shared.sum()),
                           changed_joint_ids=part.index[shared & part.joint_flag.ne(alt.joint_flag)].tolist(),
                           training_flags=int(part.training_flag.eq(True).sum()),
                           joint_n=int(part.joint_assessable.sum()), joint_flags=int(part.joint_flag.eq(True).sum()),
                           joint_series=sorted(part.loc[part.joint_assessable, "series"].unique().tolist()),
                           training_flags_without_test=part.index[part.training_flag.eq(True) &
                                                                  ~part.repeat_assessable].tolist())
    return result


def review(scope):
    name, pin = PINS[scope]
    folder = DATA / name
    runs = [authenticate(folder, pin)]
    if scope in VALIDATION:
        runs.append(authenticate(folder / "validation", VALIDATION[scope]))
    check, limits = {
        "stillness": (stillness, "CS65–69 trials conditional on pre-cue motion. Repeated trials share fish."),
        "vigor": (vigor, "Test minus late Pre in log units. Common fish can use different anchors. "
                         "Artificial gaps in measured windows do not validate missing endpoints."),
        "trajectory": (trajectory, "Saved training episodes and joint early-Test calls only. "
                                    "No independent validation of learner labels."),
    }[scope]
    return dict(status="supported", execution=runs, integrity="pinned manifests and direct bindings matched",
                scientific_status="exploratory", computation=check(folder), limits=limits)
