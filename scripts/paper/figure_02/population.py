"""Analysis entry point for Figure 2, including alternatives and supplements.

The signed schedule and the author's roster are separate vetoes. Historical
display selections and the shared event ledger do not confer eligibility.
"""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

HOME = Path(__file__).absolute().parents[4]
VERSION = "figure-02-full-reinforcement-20261228-v01"
RUN = HOME / "Processed Data/paper-behavioral-reanalysis" / VERSION
SCHEDULES = HOME / "Analysis/src/classical_conditioning/config/reviewed_cs_us_pairs.json"
MANIFEST_SHA = "1ee77d2e4e5373234d78a9be4391889ade59b3003135aa6380f08a6001f53b09"
MEMBERSHIP = ["fish_id", "assay", "group"]
IDENTITY = MEMBERSHIP + ["Fish key", "protocol_sha256", "schedule", "Source condition", "panel_ids",
            "Source experiment", "Matched pairs by block", "response_end_ms"]


def _payload(path, digest):
    if HOME not in path.parents or ".." in path.parts:
        raise ValueError("Expected a project file")
    if HOME.is_junction() or HOME.is_symlink():
        raise ValueError("Unexpected project redirect")
    current = HOME
    for part in path.relative_to(HOME).parts:
        current = current / part
        if current.is_junction() or current.is_symlink():
            raise ValueError(f"Redirected Figure 2 input: {current}")
    with path.open("rb") as stream:
        data = stream.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Figure 2 input changed: {path.name}")
    return data


def _manifest():
    return json.loads(_payload(RUN / "manifest.json", MANIFEST_SHA))


def _check_selection(rows, families, audit):
    excluded = {fish for fish, rec in families.items() if rec["family"] == "partial-3s"}
    if excluded != set(audit.fish_id) or any(
        families[row.fish_id]["protocol_sha256"] != row.protocol_sha256
        for row in audit.itertuples()
    ):
        raise ValueError("Figure 2 exclusion records and reviewed schedules disagree")
    if (rows["Fish key"].isin(audit.key).any() or rows.fish_id.isin(excluded).any()
            or rows.schedule.eq("partial-3s").any()
            or rows["Source condition"].eq("tracepartiallyreinforced").any()):
        raise ValueError("Partially reinforced acquisitions are ineligible for Figure 2")


def _exclusion_audit(manifest):
    digest = manifest["files"]["schedule-audit.csv"]
    return pd.read_csv(BytesIO(_payload(RUN / "schedule-audit.csv", digest)))


def roster():
    """Return only approved assay memberships, retaining shared controls by assay."""
    manifest = _manifest()
    families = json.loads(_payload(SCHEDULES, manifest["inputs"][str(SCHEDULES)]))
    rows = pd.read_csv(BytesIO(_payload(RUN / "roster.csv", manifest["files"]["roster.csv"])))
    audit = _exclusion_audit(manifest)
    _check_selection(rows, families["recordings"], audit)
    conditioned = rows.loc[rows.group.eq("3 s trace")]
    if conditioned.empty or not conditioned["Matched pairs by block"].eq(46).all():
        raise ValueError("Fixed 3 s Trace conditioning requires the complete schedule")
    return rows


def require_roster(rows):
    """Reject pooled, incomplete or relabelled rosters before panel subsetting."""
    expected = roster()
    if not rows.columns.is_unique or not set(IDENTITY).issubset(rows.columns):
        raise ValueError("Figure 2 requires full identity, assay, group and schedule evidence")

    def ordered(frame):
        return frame[IDENTITY].sort_values(MEMBERSHIP).reset_index(drop=True)

    if not ordered(rows).equals(ordered(expected)):
        raise ValueError("Figure 2 membership differs from the corrected roster")
    return expected


def require_memberships(frame, assay=None):
    """Check contributor labels before grouping trials, including legacy imports."""
    approved = roster()
    if assay is not None:
        approved = approved.loc[approved.assay.eq(assay)]
    fields = [name for name in IDENTITY if name in frame.columns]
    if not set(MEMBERSHIP).issubset(fields) or approved.empty:
        raise ValueError("Missing acquisition, assay or group for Figure 2")
    observed = frame[fields].drop_duplicates()
    expected = approved[fields]
    actual_keys = set(observed.itertuples(index=False, name=None))
    expected_keys = set(expected.itertuples(index=False, name=None))
    if actual_keys != expected_keys:
        raise ValueError("Unexpected Figure 2 contributors or assay assignment")


ART = HOME / "Paper Figures/Workspace/Figures/figure-02/assembly/studies" / VERSION
ART_SHA = "c814a3614414c9be0ded8c4eda3e0607f9b25da4b3106551956a3210a432edc8"
TRACE = "3 s trace"


def _product_digest(name):
    files = _manifest()["files"]
    if (name not in files or name in {"schedule-audit.csv", "E-comparison.csv", "trajectory-comparison.csv"}
            or Path(name).suffix not in {".csv", ".parquet", ".npz", ".json"}):
        raise ValueError("Expected a corrected Figure 2 analysis product")
    return files[name]


def product(name):
    """Authenticate an exact product path for consumers that need filenames."""
    _payload(RUN / name, _product_digest(name))
    return RUN / name


def table(name):
    """Parse the very bytes checked against the corrected run, including model inputs."""
    stream = BytesIO(_payload(RUN / name, _product_digest(name)))
    if name.endswith(".csv"):
        return pd.read_csv(stream)
    if name.endswith(".parquet"):
        return pd.read_parquet(stream)
    raise ValueError("Expected a Figure 2 measurement table")


def require_trials(trials, assay=None, margin=100):
    """Require the exact approved assay and margin before fitting from saved data."""
    require_memberships(trials, assay)
    expected = table("window-outcomes.parquet")
    primary = expected.loc[expected.margin_ms.eq(margin)]
    if assay is not None:
        primary = primary.loc[primary.assay.eq(assay)]
    keys = MEMBERSHIP + ["acquisition_cs"]
    if not trials.columns.is_unique or set(trials.columns) != set(primary.columns):
        raise ValueError("Unverified Figure 2 columns")
    if primary.empty:
        raise ValueError("Unknown Figure 2 assay or timing margin")
    actual = trials[primary.columns].sort_values(keys).reset_index(drop=True)
    if not actual.equals(primary.sort_values(keys).reset_index(drop=True)):
        raise ValueError("Unverified Figure 2 trial values or duplicate rows")


def flag_figure2(ledger):
    """Scope only the Figure 2 flag in the shared event producer, retaining every raw row."""
    selected = roster()
    eligible = pd.MultiIndex.from_frame(selected[MEMBERSHIP])
    observed = pd.MultiIndex.from_frame(ledger[MEMBERSHIP])
    admitted = ledger.figure2 & observed.isin(eligible)
    require_memberships(ledger.loc[admitted])
    refused = set(ledger.loc[ledger.figure2 & ~admitted, "fish_id"])
    if refused and not refused.issubset(set(_exclusion_audit(_manifest()).fish_id)):
        raise ValueError("Unreviewed Figure 2 assignment in the shared event table")
    return admitted


def alternative():
    """Validate all scopes in the companion, including the other Holm family contributors."""
    fish = table("alternative/fish.csv")
    audit = _exclusion_audit(_manifest())
    if fish.fish_id.isin(audit.fish_id).any():
        raise ValueError("Ineligible acquisition in the alternative adjustment family")
    phases = {"PT", "ET", "LT"}
    if (fish.duplicated(["scope", "fish_id", "phase"]).any()
            or set(fish.phase) != phases
            or not fish.groupby(["scope", "fish_id"]).size().eq(len(phases)).all()):
        raise ValueError("Alternative Figure 2 phase assignments changed")
    expected = roster()
    for scope, assay in (("D", TRACE), ("E", "10 s trace"), ("H", "Delay")):
        subset = fish.loc[fish.scope.eq(scope)]
        conditioned = "delay" if assay == "Delay" else "trace"
        if set(subset.condition_id) != {"control", conditioned}:
            raise ValueError(f"Unexpected alternative Figure 2 arm in {scope}")
        for label, group in (("control", "Control"), (conditioned, assay)):
            ids = expected.loc[expected.assay.eq(assay) & expected.group.eq(group), "fish_id"]
            found = subset.loc[subset.condition_id.eq(label), "fish_id"]
            if set(found) != set(ids) or not found.value_counts().eq(3).all():
                raise ValueError(f"Alternative Figure 2 scope {scope} contributor mismatch")
    tests = table("alternative/tests.csv")
    families = {"between": 3, "change": 3, "within": 6, "zero": 6}
    scopes = {"D", "E", "H", "J0", "J10", "J100"}
    expected_counts = {(scope, family): n for scope in scopes for family, n in families.items()}
    if (set(fish.scope) != scopes or len(tests) != sum(expected_counts.values())
            or tests.groupby(["scope", "family"]).size().to_dict() != expected_counts):
        raise ValueError("Alternative Figure 2 lost an adjustment family or scope")
    return fish, tests


def _source_artwork(layout="main", extension="svg"):
    """Read authenticated Figure 2 bytes without accepting a legacy directory or fallback."""
    suffix = {"main": "", "alternative": "-alternative", "contrasts": "-contrasts"}
    if layout not in suffix or extension not in {"svg", "png", "legend.md"}:
        raise ValueError("Unknown Figure 2 layout or format")
    manifest = json.loads(_payload(ART / "manifest.json", ART_SHA))
    if manifest["version"] != VERSION or manifest["inputs"][str(RUN / "manifest.json")] != MANIFEST_SHA:
        raise ValueError("Figure 2 graphics and analysis have different provenance")
    require_memberships(table("contributors.csv"))
    if layout == "alternative":
        alternative()
    sep = "-" if extension == "legend.md" else "."
    name = VERSION + suffix[layout] + sep + extension
    if name not in manifest["files"]:
        raise ValueError("This layout has no approved file in that format")
    return _payload(ART / name, manifest["files"][name])


DISPLAY = HOME / "Paper Figures/Workspace/Shared Studies/cross-figure-reviews/delay-trace-20261229-v13"
DISPLAY_SHA = "0062f789887af59c34ed9436e5f0a2b4d2c5ec816490f4cfe41f462db9b32d59"


def artwork(layout="main", extension="svg"):
    """Read the current presentation after checking its source and numerical bindings."""
    template = _source_artwork(layout, extension)
    if layout == "contrasts":
        return template
    display = json.loads(_payload(DISPLAY / "manifest.json", DISPLAY_SHA))
    if (display["version"] != DISPLAY.name or display["analysis"] != VERSION
            or display["limits"] != [-0.30, 0.30]
            or display["inputs"][str(ART / "manifest.json")] != ART_SHA
            or display["inputs"][str(RUN / "manifest.json")] != MANIFEST_SHA):
        raise ValueError("Figure 2 display has different input bindings or axis limits")
    stem = {"main": "Figure-2", "alternative": "Figure-2-alternative"}[layout]
    name = stem + ("-" if extension == "legend.md" else ".") + extension
    return _payload(DISPLAY / name, display["files"][name])


def require_artwork(data, layout="main", extension="svg"):
    """Reject unregistered pooled artwork, including renamed or edited copies."""
    if type(data) is not bytes or data != artwork(layout, extension):
        raise ValueError("Unapproved Figure 2 artwork. Use the full-reinforcement package.")


def inputs():
    """Read the isolated trial ledger and heatmap bins for both layouts."""
    rows = roster()
    trials = table("window-outcomes.parquet")
    bins = table("fish-bins.parquet")
    require_memberships(trials)
    observed = trials.groupby(MEMBERSHIP + ["margin_ms"]).size().unstack()
    if (trials.duplicated(MEMBERSHIP + ["margin_ms", "acquisition_cs"]).any()
            or set(trials.acquisition_cs) != set(range(5, 95))
            or not trials.figure2.all() or set(observed.columns) != {0, 100}
            or not observed.eq(90).all().all()
            or bins.duplicated(["fish_id", "acquisition_cs", "bin_start_ms"]).any()
            or set(bins.fish_id) != set(rows.fish_id)):
        raise ValueError("Figure 2 measurements disagree with the approved population")
    return rows, trials, bins


if __name__ == "__main__":
    selected, windows, heatmap = inputs()
    for layout in ("main", "alternative", "contrasts"):
        artwork(layout)
    print(selected.groupby(["assay", "group"]).size())
    print(selected["Fish key"].nunique(), "acquisitions,", len(selected), "memberships,",
          len(windows), "trial rows,", len(heatmap), "heatmap rows")
