"""Audit the December event-window presentation, without refitting or selecting it."""
import hashlib
import json
from pathlib import Path
import subprocess

from classical_conditioning.reviews.evidence_graph import Binding, check_graph, digest, evidence_path, package_nodes

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "docs/paper/figures/figure-02/current-state.json"
VERSION = "figure-02-event-windows-20261207-v1"
CANONICAL = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1")
VALUE = "Fish median response / baseline"  # compatibility field, never an estimator
ASSAYS = {"Delay": "delay", "3 s trace": "trace3", "10 s trace": "trace10"}


def authenticated(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return json.loads(data)


def compare_blocks(data, saved):
    import numpy as np
    if set(saved["Selected block"]) != {"PT", "ET", "LT"}:
        raise ValueError("Unexpected block labels")
    for label, start in zip(("PT", "ET", "LT"), (10, 65, 90)):
        part = data[data.acquisition_cs.between(start, start + 4)]
        expected = part.groupby("fish_id")["delta"].agg(["median", "count"]).sort_index()
        rows = saved[saved["Selected block"] == label].set_index("fish_id").sort_index()
        valid = expected["count"] >= 3
        if (not rows.index.equals(expected.index) or not valid.equals(rows.Eligible)
                or not expected["count"].equals(rows.eligible_log_trials)):
            raise ValueError(f"{label}: fish coverage or eligibility mismatch")
        np.testing.assert_allclose(rows.loc[valid, VALUE], expected.loc[valid, "median"], rtol=0, atol=1e-12)


def replay(folder, parent, windows):
    import pandas as pd
    import numpy as np
    blocks = pd.read_parquet(parent)
    trials = pd.read_parquet(windows).query("figure2 and margin_ms == 100 and 5 <= acquisition_cs <= 94").copy()
    roster = pd.read_csv(folder / "roster.csv")
    if roster.duplicated(["assay", "fish_id"]).any() or set(roster.assay) != set(ASSAYS):
        raise ValueError("Invalid roster membership")
    membership = ["assay", "fish_id", "group"]
    expected_members = set(roster[membership].itertuples(index=False, name=None))
    for data in (blocks, trials):
        keys = ["assay", "fish_id", "acquisition_cs"]
        if data.duplicated(keys).any() or data[keys + ["group"]].isna().any().any():
            raise ValueError("Ambiguous trial identities")
        if set(data[membership].itertuples(index=False, name=None)) != expected_members:
            raise ValueError("Trial identities or arms differ from roster")
        data["delta"] = data.response_log_median - data.baseline_log_median
        np.testing.assert_allclose(data.delta, data.response_minus_baseline_log_median, rtol=0, atol=1e-12)
    coverage = {}
    for assay, sub in ASSAYS.items():
        saved = pd.read_csv(folder / sub / "fish-blocks.csv")
        arms = roster.loc[roster.assay == assay].set_index("fish_id").group
        expected_arms = arms.map({"Control": "control", assay: "delay" if sub == "delay" else "trace"})
        if not saved.fish_id.map(expected_arms).equals(saved.condition_id):
            raise ValueError(f"{assay}: incorrect block comparator")
        compare_blocks(blocks[blocks.assay == assay], saved)
        single = trials[trials.assay == assay].copy()
        if set(single.group) != {"Control", assay}:
            raise ValueError(f"{assay}: unexpected group")
        single["arm"] = np.where(single.group == "Control", "control", "delay")
        expected = single.groupby(["arm", "acquisition_cs"]).delta.agg(["median", "count"]).sort_index()
        obs = pd.read_csv(folder / sub / "observed-trajectory.csv").set_index(["group", "acquisition_cs"]).sort_index()
        if not obs.index.equals(expected.index) or len(obs) != 180:
            raise ValueError(f"{assay}: incomplete or mismatched trial keys")
        sizes = {"control": int((arms == "Control").sum()), "delay": int((arms == assay).sum())}
        if not (obs.roster_fish == obs.index.get_level_values("group").map(sizes)).all():
            raise ValueError(f"{assay}: incorrect roster denominator")
        np.testing.assert_allclose(expected.values, obs[["median", "contributing_fish"]].values, rtol=0, atol=1e-12)
        fit = json.loads((folder / sub / "trial-fit.json").read_bytes())
        if int(expected["count"].sum()) != fit["fish_trials"]:
            raise ValueError(f"{assay}: defined trial count differs from model record")
        coverage[assay] = {"eligible_fish_blocks": int(saved.Eligible.sum()),
                           "total_fish_blocks": len(saved), "group_trial_rows": len(obs)}
    return coverage


def source_drift(nodes, revision, changed=()):
    """Report working-copy differences. Only exact Git objects can recover a pin."""
    import re
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Missing or invalid producer revision")
    drift = {}
    for key, node in list(nodes.items()):
        path = node.path.resolve()
        if key in changed or not path.is_relative_to(ROOT) or digest(path) == node.sha256:
            continue
        rel = path.relative_to(ROOT).as_posix()
        obj = f"{revision}:{rel}"
        raw = subprocess.run(["git", "cat-file", "blob", obj], cwd=ROOT, capture_output=True)
        if raw.returncode or hashlib.sha256(raw.stdout).hexdigest() != node.sha256:
            continue
        drift[rel] = {"exact_source": obj, "working_sha256": digest(path),
                      "only_crlf": path.read_bytes().replace(b"\r\n", b"\n") == raw.stdout}
        # This invocation checked the exact blob. Do not equate it with the checkout.
        del nodes[key]
        for name, binding in list(nodes.items()):
            if key in binding.needs:
                nodes[name] = Binding(binding.path, binding.sha256, tuple(x for x in binding.needs if x != key))
    return drift


def check_fit(fit):
    attempts = fit.get("phase_model")
    if (not attempts or attempts[-1].get("diagnostic_status") != "ok"
            or attempts[-1].get("converged") is not True or attempts[-1].get("singular") is not False
            or fit["model_refits_succeeded"] > fit["model_refits_attempted"]):
        raise ValueError("Failed or missing final fit")
    return [(row["optimizer"], row["diagnostic_status"]) for row in attempts]


def check_record(folder, manifest):
    if manifest["primary_outcome"] != "response minus baseline median(log positive within-bout angular speed)":
        raise ValueError("Unsupported primary outcome")
    for name in ["verification.json", "roster.csv", "Legend.md", "Figure-2.html", "build_event_window_candidate.py",
                 *(s + "/observed-trajectory.csv" for s in ASSAYS.values())]:
        if name not in manifest["files"]:
            raise ValueError(f"Missing evidence: {name}")
    records = authenticated(folder / "verification.json", manifest["files"]["verification.json"])["assays"]
    attempts = {}
    for assay, sub in ASSAYS.items():
        if records[assay]["observed_and_raw_gap_independently_recomputed"] is not True:
            raise ValueError(f"{assay}: missing verification record")
        key = sub + "/trial-fit.json"
        fit = authenticated(folder / key, manifest["files"][key])
        if (fit["model_refits_succeeded"] < 950
                or fit["model_refits_succeeded"] != records[assay]["successful_refits"]
                or fit["fish_trials"] != records[assay]["defined_model_rows"]):
            raise ValueError(f"{assay}: failed or inconsistent model diagnostics")
        attempts[assay] = check_fit(fit)
    return attempts


def ledger_sources(manifest, lock=None):
    from scripts.paper.figure_02.assembly.replay_event_windows import PARENT_LOCK_SHA256
    inputs = manifest["inputs_and_sources"]
    parent, = [Path(p) for p in inputs if Path(p).name == "version-lock.json"]
    windows, = [Path(p) for p in inputs if Path(p).name == "window-outcomes.parquet"]
    ledger, = [Path(p) for p in inputs if Path(p).name == "manifest.json"]
    if ledger != windows.with_name("manifest.json"):
        raise ValueError("Missing sibling numerical manifest")
    if lock is not None:
        binding = lock["numerical_source"]
        if Path(binding["path"]) != ledger or binding["sha256"] != inputs[str(ledger)]:
            raise ValueError("Presentation and numerical source disagree")
    run = authenticated(evidence_path(ledger) if lock is not None else ledger, inputs[str(ledger)])
    if (run["version"] != "cs-us-event-windows-20261207-v1" or not run["command"]
            or run["files"][windows.name] != inputs[str(windows)]
            or inputs[str(parent)] != PARENT_LOCK_SHA256
            or run["inputs"][str(parent)] != PARENT_LOCK_SHA256):
        raise ValueError("Ledger, execution or parent mismatch")
    return parent, windows


def verify_candidate(folder, manifest):
    check_record(folder, manifest)
    parent, windows = ledger_sources(manifest)
    if windows.parent != CANONICAL:
        raise ValueError("Unexpected publication ledger")
    inputs = manifest["inputs_and_sources"]
    old = authenticated(parent, inputs[str(parent)])["files_relative_to_package"]
    source = parent.parent / "fish-trials.parquet"
    if digest(source) != old[source.name]["sha256"]:
        raise ValueError("Parent trial data changed")
    for sub in ASSAYS.values():
        key = sub + "/fish-blocks.csv"
        if manifest["files"][key] != old[key]["sha256"]:
            raise ValueError(f"{key}: parent block table changed")
    return replay(folder, source, windows)


def assess(out, operation, changed, measure):
    pointer = json.loads(STATE.read_bytes())["presentation_lock"]
    lockfile = evidence_path(pointer["path"])
    folder = lockfile.parent
    lock = authenticated(lockfile, pointer["sha256"])
    members = lock["files_relative_to_package"]
    manifest = authenticated(folder / "manifest.json", members["manifest.json"]["sha256"])
    if lock["version"] != VERSION or manifest["version"] != VERSION:
        raise ValueError("Different scientific recipe selected. Review its own producer.")
    nodes = package_nodes(folder, manifest)
    for name in manifest["files"]:
        if members[name]["sha256"] != nodes[name].sha256:
            raise ValueError(f"Lock disagrees with producer: {name}")
    inputs = manifest["inputs_and_sources"]
    # Resolve only the review graph. Publication still checks literal candidate paths.
    for key in inputs:
        nodes[key] = Binding(evidence_path(key), inputs[key])
    parent, windows = ledger_sources(manifest, lock)
    windows = nodes[str(windows)].path
    parent_file = nodes[str(parent)].path
    old = authenticated(parent_file, inputs[str(parent)])["files_relative_to_package"]
    source = parent_file.parent / "fish-trials.parquet"
    nodes["parent-trials"] = Binding(source, old[source.name]["sha256"], (str(parent),))
    for sub in ASSAYS.values():
        key = sub + "/fish-blocks.csv"
        if nodes[key].sha256 != old[key]["sha256"]:
            raise ValueError(f"{key}: not the inherited block table")
        nodes[key] = Binding(nodes[key].path, nodes[key].sha256, ("parent-trials",))
    out.update(version=VERSION, selection=pointer["sha256"], producer=manifest["repository_head"],
               source=str(folder), scientific_status=manifest["status"], outcome=manifest["primary_outcome"],
               evidence="D–F eligible block medians and G–I observed points only",
               uncertainty="intervals, model estimates and tests not replayed")
    if operation == "inspect":
        out.update(status="inspected", inputs=inputs, environment=manifest["versions"], keys=list(nodes))
        return
    if operation != "changed" or changed:
        out["working_copy_drift"] = source_drift(nodes, manifest["repository_head"], changed or ())
    checks = check_graph(nodes, changed)
    failures = {k: v for k, v in checks.items() if v["status"] != "matched"}
    out["integrity"] = "incomplete" if failures else "matched checked dependencies"
    if operation in ("explain", "changed"):
        out["dependencies"] = checks
    if failures:
        out.update(status="insufficient evidence", problems=failures)
        return
    if operation == "changed":
        out.update(status="matched")
        return
    out["optimizer_attempts"] = check_record(folder, manifest)
    out["execution"] = "verification.json / assays and trial-fit.json / phase_model"
    out["coverage"] = replay(folder, source, windows)
    if json.loads(STATE.read_bytes())["presentation_lock"] != pointer:
        raise ValueError("Selected presentation changed during review")
    out.update(computation="reproduced log-difference", status="supported")
    if measure == "arithmetic-ratio":
        out.update(status="contradicted", reason="Ratio is a separate companion outcome")
