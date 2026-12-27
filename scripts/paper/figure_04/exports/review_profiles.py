"""Check the December Figure 4 profiles and render a full-alignment sensitivity.

Run from Analysis with -m scripts.paper.figure_04.exports.review_profiles.
Default is read-only. --save writes a new study and numerical package on F:.
No cohort, model, input or presentation state is changed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

from classical_conditioning.pc_working_storage import canonical_pc_reference
from scripts.paper.figure_04.exports import reprocessed_blocks as blocks
from scripts.paper.figure_04.exports import reprocessed_catches as probes
from scripts.paper.figure_04.exports.catch_lineage import load_lineage
from scripts.paper.figure_04.exports.catch_shock_overlap import logged_stimuli

HOME = Path("F:/Analysis + Paper")
DATA = HOME / "Processed Data/paper-behavioral-reanalysis"
FIG = HOME / "Paper Figures/Workspace/Figures"
VERSIONS = FIG / "figure-04/assembly/versions"
STUDY = VERSIONS.parent / "studies/main-pipeline-20261227-v01"
OUT = DATA / "figure4-main-pipeline-20261227-v01"
SNAPSHOT = "b5a572a8ae9d4ad8409477c248583268d422f9d95d78ef3f86b0deacb774f0ed"
CAT = DATA / "cohort-observation-review-20261205-v1/snapshots" / SNAPSHOT / "acquisitions.csv"
RUN = "-20261207-b5a572a8"
PARENTS = (
    ("condition-only-catches", "catch-profiles", "a659be2bd6ceae3051ab3d1edb01f92a0e696b8e24bdd6c9d5b0c50c1571ef89"),
    ("three-assay-catches", "three-assay-catches", blocks.PARENT_SHA),
    ("ten-trial-blocks", "ten-trial-blocks", "675cf3b2f20d23fcef295726f2c054a8d65eba7be52b45756eaca9f2c1c18426"),
)
KEYS = ["fish", "assay", "group"]
BINS = KEYS + ["bin_start_ms"]
INPUTS = {}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def bind(path, expected=None):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(expected is None or actual == expected, str(path))
    require(INPUTS.setdefault(str(path), actual) == actual, "Changed input " + str(path))
    return path


def read(path, expected=None):
    return json.loads(bind(path, expected).read_bytes())


def same(a, b, keys):
    for frame in (a, b):
        require(not frame.duplicated(keys).any(), f"Duplicate {keys}")
    pd.testing.assert_frame_equal(
        a.set_index(keys).sort_index().sort_index(axis=1),
        b.set_index(keys).sort_index().sort_index(axis=1),
        check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12,
    )


def parents():
    versions, sources, prior = [], [], {}
    for presentation, numerical, expected in PARENTS:
        package = VERSIONS / (presentation + RUN)
        folder = DATA / ("figure4-" + numerical + RUN)
        view = read(package / "manifest.json", expected)
        digest, = view["inputs"].values()
        run = read(folder / "manifest.json", digest)
        for root, manifest in ((package, view), (folder, run)):
            for name, sha in manifest["outputs"].items():
                bind(root / name, sha)
        for name, sha in run["inputs"].items():
            if name.endswith(".py"):
                bind(folder / Path(name).name, sha)
                continue
            require(prior.setdefault(name, sha) == sha, name)
        require(view["checkout"] == "04812cfd02651a8847da686c3f8bd1faa98765f9", presentation)
        sources.append(folder)
        versions.append(package)
    return versions, sources, prior


def clock_audit(evidence, roster):
    clocks = {}
    for path, digest in evidence.items():
        if Path(path).name == "grid700_preprocessing_summary.json":
            rid, = set(Path(path).parts).intersection(roster.fish)
            clocks[rid] = read(path, digest)["capture_clock"]["alignment"]["status"]
    rid = "20221122_03"
    base = DATA / "clock-partial-validation-20261205-20221122-03-v1"
    check = read(CAT.parents[2] / "20221122_03-routine-check.json")
    for path, digest in check["files"].items():
        bind(canonical_pc_reference(Path(path)), digest)
    meta = base / "processed/Metadata"
    runner = read(next(meta.glob("*_candidate-grid700-runner_manifest.json")))
    require(runner["status"] == "complete_observation_partial", "Clock case")
    require("cohort comparison" in runner["blocked_next_steps"], "Clock hold changed")
    clocks[rid] = read(base / "processed/Quality checks" / rid /
                       "grid700_preprocessing_summary.json")["capture_clock"]["alignment"]["status"]
    require(set(clocks) == set(roster.fish), "Missing alignment")
    require(set(clocks.values()) == {"partial", "available"}, "Unrecognized clock status")
    require({k for k, v in clocks.items() if v != "available"} ==
            {"20221122_03", "20221118_01"}, "Review clock statuses")
    return clocks


def check_roster(roster, rows):
    require(not roster.duplicated(["fish", "assay"]).any(), "Duplicate fish")
    expected = []
    for rid, row in rows.iterrows():
        if (row.status == "passed and analyzed" and row.current_rule_eligible == "true"
                and row.schedule != "partial-3s"):
            for assignment in row.assignments.split(" | "):
                assay, group = assignment.split(" / ")
                if assay in probes.ASSAYS:
                    expected.append((rid, assay, "Control" if group == "Control" else "Conditioned"))
    same(roster, pd.DataFrame(expected, columns=KEYS), KEYS)
    eligible = rows.loc[roster.fish]
    require(eligible.training_check.eq("46 Train windows checked; 0 with signal flags").all()
            and eligible.terminal_check.eq("terminal pass").all()
            and eligible.explicit_author_hold.eq("").all(), "Review eligibility")
    fish = DATA / "fish-experiment-memberships-20261224-v1"
    filename = "fish-catalogue.tsv"
    catalog = pd.read_csv(bind(fish / filename, read(fish / "manifest.json")["outputs"][filename]),
                          sep="\t", keep_default_na=False, dtype=str)
    included = catalog[catalog["Fish ID"].isin(roster.fish)]
    require(len(included) == included["Fish ID"].nunique() == roster.fish.nunique(), "Catalog identity")
    require(set(included["Discard reason / scope"]) <=
            {"", "Raw data/Excluded folder, recorded scope only"}, "Review discards")
    return included.set_index("Fish ID")["Discard reason / scope"]


def check_probes(rows, audit, trials, fish, prior):
    for experiment in blocks.EXPERIMENTS.values():
        spec = blocks.get_experiment_spec(experiment)
        require(tuple(t.trial_number for t in spec.analysis_trials if t.catch) == probes.PROBES,
                "Schedule differs from ExperimentSpec")
    retained = []
    for item in audit.itertuples():
        row = dict(rows.loc[item.fish], recording_id=item.fish)
        table, products = probes.load_bins(row)
        require(all(prior[k] == val for k, val in products.items()), item.fish)
        cues, shocks = logged_stimuli(row)
        ok = [n for n in probes.PROBES if not any(
            lo < cues[n-1][0]+20000 and (hi > cues[n-1][0]-20000 or lo >= cues[n-1][0]-20000)
            for lo, hi in shocks)]
        require(" ".join(map(str, ok)) == item.retained_probes, item.fish)
        selected = table[table.acquisition_cs.isin(ok)].copy()
        valid = selected.detector_valid_nodes >= 630
        selected["movement"] = selected.moving_nodes.div(selected.detector_valid_nodes).mul(100).where(valid)
        intensity = selected.bin_log_vigor.where(valid & (selected.positive_vigor_nodes > 0))
        baseline = intensity.where(selected.bin_start_ms.between(-15000, -1)).groupby(
            selected.acquisition_cs).transform("median")
        selected["intensity"] = intensity - baseline
        retained.append(selected.assign(fish=item.fish, assay=item.assay, group=item.group))
    computed = pd.concat(retained, ignore_index=True)
    same(computed, trials, BINS + ["acquisition_cs"])
    same(computed.groupby(BINS)[list(probes.METRICS)].median().reset_index(), fish, BINS)


def summaries(fish, roster, block=False):
    results = []
    for name, part in (fish.groupby("block") if block else [(None, fish)]):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            _, values = probes.summarize(part, roster)
        if block:
            values["block"] = name
            for metric in probes.METRICS:
                counts = part.groupby(["assay", "group", "bin_start_ms"])[metric+"_trials"].sum()
                use = values.metric.eq(metric)
                keys = [(x.assay, x.group, round(1000*(x.time-.5))) for x in values[use].itertuples()]
                values.loc[use, "contributing_trials"] = counts.reindex(keys).to_numpy()
        results.append(values)
    return pd.concat(results, ignore_index=True)

def verify():
    views, sources, prior = parents()
    roster = pd.read_csv(sources[2] / "roster.csv")
    rows = pd.read_csv(bind(CAT, SNAPSHOT), dtype=str, keep_default_na=False).set_index("recording_id")
    scope = check_roster(roster, rows)
    lineage, evidence = load_lineage(CAT, set(roster.fish))
    clocks = clock_audit(evidence, roster)
    print("Lineage", Counter(lineage.values()), Counter(clocks.values()), flush=True)
    broad, audits = [], []
    for source, prefix in zip(sources[:2], ("", "trace10-")):
        audit = pd.read_csv(source / (prefix+"roster.csv"), keep_default_na=False)
        audit = audit[audit.disposition.eq("in observational roster")]
        require(audit.processing_lineage.eq(audit.fish.map(lineage)).all(), "Lineage changed")
        trials = pd.read_parquet(source / (prefix+"probe-bins.parquet"))
        profiles = pd.read_parquet(source / (prefix+"fish-profiles.parquet"))
        check_probes(rows, audit, trials, profiles, prior)
        broad.append(summaries(profiles, audit))
        audits.append(audit)
    audit = pd.concat(audits, ignore_index=True)
    same(audit[KEYS], roster, KEYS)
    keys = ["assay", "group", "metric", "time"]
    same(broad[0], pd.read_csv(views[0] / "plotted-values.csv"), keys)
    broad = pd.concat(broad, ignore_index=True)
    same(broad, pd.read_csv(views[1] / "plotted-values.csv"), keys)
    print("Verified probes", len(broad), flush=True)
    profiles, screens = blocks.measure(roster, rows, prior, {})
    same(screens, pd.read_csv(sources[2] / "trial-windows.csv"), KEYS + ["acquisition_cs"])
    same(profiles, pd.read_parquet(sources[2] / "fish-block-profiles.parquet"), BINS + ["block"])
    values = summaries(profiles, roster, True)
    same(values, pd.read_csv(views[2] / "plotted-values.csv"), keys + ["block"])
    print("Verified blocks", len(values), flush=True)
    audit["alignment"] = audit.fish.map(clocks)
    audit["historical_scope"] = audit.fish.map(scope)
    selected = audit[audit.alignment.eq("available")]
    counts = selected.groupby(["assay", "group"]).size()
    require(counts.to_dict() == {
        ("Delay", "Control"): 37, ("Delay", "Conditioned"): 42,
        ("3 s trace", "Control"): 82, ("3 s trace", "Conditioned"): 86,
        ("10 s trace", "Control"): 26, ("10 s trace", "Conditioned"): 24,
    }, "Review group sizes in legend")
    controls = selected[selected.group.eq("Control")]
    shared = set(controls[controls.assay.eq("10 s trace")].fish)
    require(shared <= set(controls[controls.assay.eq("3 s trace")].fish)
            and len(selected) - selected.fish.nunique() == len(shared), "Shared control mismatch")
    audit["full_alignment_sensitivity"] = audit.alignment.eq("available")
    kept = set(selected.fish)
    # Keep the original RNG order, including the independent 10 s Trace addition.
    reduced = []
    for source, prefix in zip(sources[:2], ("", "trace10-")):
        fish = pd.read_parquet(source / (prefix+"fish-profiles.parquet"))
        subset = selected[selected.assay.isin(fish.assay)]
        reduced.append(summaries(fish[fish.fish.isin(kept)], subset))
    candidates = [pd.concat(reduced, ignore_index=True),
                  summaries(profiles[profiles.fish.isin(kept)], selected, True)]
    for new, old in zip(candidates, (broad, values)):
        same(new[new.assay.ne("Delay")], old[old.assay.ne("Delay")],
             keys + (["block"] if "block" in old else []))
    print("Full alignment", selected.groupby(["assay", "group"]).size(), flush=True)
    return audit, candidates

def save(audit, candidates, code):
    import matplotlib
    from PIL import Image

    # Check the closest approved comparison for lines, shading and condition colours.
    ref = FIG / "figure-02/frozen/figure-02-panels-g-h-i-event-windows-20261216-v01"
    exports = read(ref / "freeze.json")["exports"]
    for entry in exports:
        bind(ref / Path(entry["path"]).name, entry["sha256"])
    require(not OUT.exists() and not STUDY.exists(), "Use new destinations")
    OUT.mkdir(exist_ok=False)
    STUDY.mkdir(exist_ok=False)
    audit.to_csv(OUT / "membership-audit.csv", index=False)
    for name, values in zip(("probes", "blocks"), candidates):
        path = OUT / (name + ".csv")
        values.to_csv(path, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"),
                                      values, check_dtype=False)
    probes.render(candidates[0], STUDY, "Full alignment only")
    blocks.plot(candidates[1], audit[audit.full_alignment_sensitivity], STUDY)
    with Image.open(STUDY / "response-dynamics.png") as im:
        im.verify()
    with Image.open(STUDY / "block-dynamics.png") as im:
        im.verify()
    (STUDY / "legend.md").write_text(
        """# Figure 4 · Response profiles with fully available stimulus alignment

Both graphics show **a** Delay, **b** fixed 3 s Trace and **c** fixed 10 s Trace.
Cyan denotes unpaired controls. Magenta, orange and brown denote conditioning in
a, b and c. Green marks CS onset and nominal offset. Violet marks expected
training US onset at 9, 13 or 20 s. Time is relative to logged CS onset.
The last observed bin is [19, 20) s.

## [Five probes](response-dynamics.png)

Columns show time moving, change in within-bout intensity and the percentage
of fish with defined intensity. The probes are four unreinforced training
trials (acquisition CS 25, 39, 53 and 59) and the first Test cue (65).
Controls use the same ordinals. Any logged US overlapping [−20, 20) s removes
that probe. The right edge marks the expected US in c.

## [Nine scheduled blocks](block-dynamics.png)

Within each assay the same three measures run from top to bottom. Columns
are ten consecutive cues per block from CS 5 to 94, including scheduled catches.
Pre and Test use the probe overlap screen. In training, a baseline US overlapping
[−20, 0) s removes the trial. Both groups stop at nominal US time or an earlier
actual shock, even on catches. Only complete one-second bins enter. Grey marks
the region after the nominal cutoff. Consequently support can drop before a
guide, and probe and block windows need not coincide.

## Measurement and uncertainty

Each second requires ≥630 of 700 detector-valid samples on the reconstructed
capture clock. Time moving is the percentage of valid samples in detected bouts.
Intensity is the median natural log of positive, supported within-bout angular
speeds (rad/ms) minus the trial median of defined one-second log medians over
[−15, 0) s. A covered quiet bin gives zero movement and undefined intensity.
A missing baseline leaves intensity undefined. This temporal profile uses
whole bins, without the separate scalar response margin.

Lines join bin centres. Take each fish’s median across contributing trials
within probe set or block, then the equal-weight mean across defined fish.
Shading gives pointwise 95% percentile intervals from 2,000 whole-fish draws
within each group, conditional on a defined mean. Coverage uses the roster
as denominator. The 26 fixed 10 s Trace controls also enter b. The two Trace
rows are dependent. These descriptive intervals cannot establish onset,
peak timing or differences across bins or assays.

## Scope of this sensitivity check

The December observational roster excludes partial reinforcement. This check
further requires a fully available alignment across the recording. It sets
aside Delay 20221118_01 and 20221122_03, both with partial alignment, even
though the earlier observational review accepted their training and terminal
checks. There are 37 controls and 42 conditioned fish in a, 82 and 86 in b,
and 26 and 24 in c. Neither a whole-fish exclusion nor a learner classification
is implied. Paper membership remains pending. The earlier drafts are retained.
""", encoding="utf-8")
    for path in code:
        bind(path)
    context = {
        "command": [sys.executable, "-B", "-X", "utf8", "-m",
                    "scripts.paper.figure_04.exports.review_profiles", "--save"],
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__, "seed": probes.SEED,
        "scope": "Full-alignment sensitivity only. No scientific adoption.",
        "status": "verified observational tables and recalculated sensitivity",
        "verified_rows": {"two_assay": 320, "three_assay": 480, "blocks": 4320},
        "alignment": dict(Counter(audit.drop_duplicates("fish").alignment)),
        "input_policy": "QC and original products bound through pinned manifests and load_lineage",
    }
    for folder in (OUT, STUDY):
        manifest = folder / "manifest.json"
        outputs = {p.name: blocks.digest(p) for p in sorted(folder.iterdir())}
        payload = dict(context, inputs=dict(INPUTS) if folder == OUT else {
            str(OUT / "manifest.json"): blocks.digest(OUT / "manifest.json")}, outputs=outputs)
        with manifest.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        require(json.loads(manifest.read_bytes()) == payload, "Manifest readback")
        print(manifest, blocks.digest(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    require(Path.cwd() == HOME / "Analysis", "Start in Analysis")
    code = [Path(__file__).with_name(name) for name in (
        "review_profiles.py", "catch_inputs.py", "catch_lineage.py", "catch_shock_overlap.py",
        "reprocessed_blocks.py", "reprocessed_catches.py")]
    code += [Path("uv.lock"), Path("src/classical_conditioning/config/experiments.py"),
             Path("src/classical_conditioning/config/protocols.py"),
             Path("src/classical_conditioning/figures/theme.py"),
             Path("scripts/workflows/metrics/cohort_observation_review.py")]
    for path in code:
        bind(path)
    audit, candidates = verify()
    if args.save:
        save(audit, candidates, code)


if __name__ == "__main__":
    main()


