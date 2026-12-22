"""Read-only replay of two exploratory Delay early-Test expression rules."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import pandas as pd
from scipy.stats import binomtest

from classical_conditioning.pc_working_storage import DIGESTED, data_root
from scripts.paper.figure_03 import delay_test_comparison as study


PACKAGE = "delay-expression-comparison-20261207-v1"
MANIFEST = "f2f0be02861fc5f7ebb16b830051cfcb9509e77e96d0374da3599f0a7db9b4b4"
DEFAULT_DATA = data_root(DIGESTED) / "paper-behavioral-reanalysis"
RULES = ("repeat", "median")


def verify(path, expected, *, source=False):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return
    if source and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == expected:
        return
    raise ValueError(f"Digest mismatch: {path}")


def inputs(data):
    package = data / PACKAGE
    manifest = package / "test-manifest.json"
    verify(manifest, MANIFEST)
    run = json.loads(manifest.read_bytes())
    for name, digest in run["files"].items():
        verify(package / name, digest)
    for module, name in [(study, "test-producer.py"), (study.pilot, "test-pilot-reader.py")]:
        if Path(module.__file__).read_text("utf-8") != (package / name).read_text("utf-8"):
            raise ValueError(f"Local producer differs from {name}")
    repo = Path(__file__).resolve().parents[3]
    for name, digest in run["inputs"].items():
        path = PureWindowsPath(name)
        if "paper-behavioral-reanalysis" in path.parts:
            project = "paper-behavioral-reanalysis"
            verify(data.joinpath(*path.parts[path.parts.index(project) + 1:]), digest)
        else:
            verify(repo / path.relative_to("F:/Analysis + Paper/ClassicalConditioning"),
                   digest, source=True)

    shard = data / study.SHARD
    provenance = json.loads((shard / "input-provenance.json").read_bytes())
    legacy = PureWindowsPath("F:/Digested Data")
    pool = data.parent / PureWindowsPath(provenance["manifest_path"]).relative_to(legacy)
    verify(pool, provenance["manifest_sha256"])
    sources = provenance["trial_sources"]
    if sources != json.loads(pool.read_bytes())["inputs"]:
        raise ValueError("Pool and trial evidence differ")
    members = {(path, sha) for files in sources.values() for path, sha in files.items()}
    for path, sha in members:
        verify(data.parent / PureWindowsPath(path).relative_to(legacy), sha)
    roster, trials = study.pilot.read_inputs(shard)
    if set(trials.fish) != set(sources):
        raise ValueError("Unmatched fish in shard")
    evidence = dict(manifest=str(manifest), sha256=MANIFEST, producer=run["command"],
                    pool=str(pool), pool_sha256=provenance["manifest_sha256"],
                    shard=str(shard), replay_sha256=study.REPLAY_SHA, members=len(members))
    return roster, trials, evidence


def summary(group):
    if group.fish.isna().any() or group.fish.duplicated().any():
        raise ValueError("Missing or repeated fish identity")
    if not group.repeat_assessable.equals(group.median_assessable):
        raise ValueError("Rules require a common denominator")
    eligible = group.loc[group.repeat_assessable]
    n = len(eligible)
    result = dict(inventory=len(group), assessable=n, assessable_ids=sorted(eligible.fish),
                  unavailable=group.loc[~group.repeat_assessable, "repeat_reason"].value_counts().to_dict())
    for rule in RULES:
        flagged = eligible.loc[eligible[rule + "_flag"], "fish"].tolist()
        interval = binomtest(len(flagged), n).proportion_ci() if n else None
        result[rule] = dict(count=len(flagged), ids=flagged, rate=len(flagged) / n if n else None,
                            nominal_95=[interval.low, interval.high] if interval else None)
    result["disagreements"] = eligible.loc[eligible.repeat_flag != eligible.median_flag, "fish"].tolist()
    return result


def replay(data):
    roster, raw, evidence = inputs(data)
    trials = study.trials_at_margin(raw, 100)
    scale = study.blinded_pre(trials).set_index("fish").pre_mad
    profiles = study.build_profiles(roster, trials, 10)
    saved = pd.read_csv(data / PACKAGE / "test-sensitivity.csv")
    fixed = saved.loc[(saved.margin_ms == 100) & (saved.first_pre == 10)
                      & (saved.holdout == "day") & ~saved.match_test_count]
    results = {}
    for threshold in ("pre_mad", "20pct"):
        calls = study.classify(profiles, scale, margin_kind=threshold)
        for row in calls.itertuples():
            references = (row.reference_ids + "|" + row.margin_source_ids).split("|")
            if any(fish and fish[:8] == row.day for fish in references):
                raise ValueError("Focal day leaked into reference or margin")
        expected = fixed.loc[fixed.threshold == threshold].drop(
            columns=["threshold", "first_pre", "holdout", "match_test_count", "margin_ms"])
        pd.testing.assert_frame_equal(
            calls[expected.columns].sort_values("fish").reset_index(drop=True),
            expected.sort_values("fish").reset_index(drop=True), rtol=1e-12, atol=1e-12)
        results[threshold] = {arm: summary(group) for arm, group in calls.groupby("condition")}
    changes = {}
    for arm in results["pre_mad"]:
        a, b = (row[arm] for row in results.values())
        if a["assessable_ids"] != b["assessable_ids"]:
            raise ValueError(f"{arm}: different eligibility across thresholds")
        changes[arm] = {rule: sorted(set(a[rule]["ids"]) ^ set(b[rule]["ids"])) for rule in RULES}
    return dict(status="Retrospective exploratory Delay only. Gate L open.", evidence=evidence,
                scope="Median late Pre minus Test 1-5 cue-baseline log vigor, >=3/5 each. "
                      "Matched controls outside focal day, tail <=0.10. Test 1 optional.",
                limits="No training corroboration or biological learner labels. Cohort and margins open. "
                       "Unassessable fish remain unknown. Nominal exact binomial intervals ignore "
                       "shared controls and day dependence. Control flags do not measure specificity.",
                thresholds=results, threshold_switches=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    print(json.dumps(replay(parser.parse_args().data), indent=2, allow_nan=False))
