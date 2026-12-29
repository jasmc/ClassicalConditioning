"""Recheck the three Figure 1 examples against the corrected schedule and replay S4."""

import argparse
import xml.etree.ElementTree as ET
import re
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).absolute().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.paper.figure_01.panels_f_g_h import build_us_companion as original
from scripts.paper.figure_02 import population
from scripts.paper.shared.frozen_style import inspect_style

HOME = ROOT.parent
DATA = HOME / "Processed Data/paper-behavioral-reanalysis"
FIGURE = HOME / "Paper Figures/Workspace/Figures/figure-01"
SUPPLEMENTS = FIGURE / "assembly/studies/supplements"
ORIGINAL_CATALOG = DATA / "fish-experiment-memberships-20261229-v05"
CATALOGUES = {
    "fish-experiment-memberships-20261229-v06": "c0df8537d8a7f51b447d74e37207ce29c98aeb9745d994974fc27cb82888df64",
    "fish-experiment-memberships-20261229-v07": "487fc1642a09c7a2d7f5c15dbd3f0665cadf2e838ac672e424d5252f670062d7",
}
ORIGINAL_SHA = "77019bde3a903b5fc5804868638feb40ef7b86d512c244f4a839bcbcd966b8ee"
# Include the example list and adjudication holds as well as the four selection inputs.
FISH_TABLES = ("panel-fish.tsv", "membership-evidence.tsv", "processing.tsv",
               "fish-catalogue.tsv", "examples.tsv", "fish-review.tsv")
EXAMPLES = FIGURE / "assembly/studies/main-pipeline-20261227-v01"
REPLAY = SUPPLEMENTS / "schedule-and-swimming-20261227-v01"
PREVIOUS = SUPPLEMENTS / "schedule-and-trials-20261227-v05"
DRAFT = HOME / "Processed Data/behavioral-reanalysis-review-20261204/figure-01-example-20261204"
CONDITIONS = {
    "F": ("Delay", "Control", "Control"),
    "G": ("Delay", "Delay", "Delay"),
    "H": ("3 s trace", "3 s trace", "Fixed 3 s Trace"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def current_catalogue(guide):
    """Read the active panel index, ignoring links to previous releases elsewhere."""
    entries = [line for line in guide.splitlines() if line.startswith("**Fish catalogue,")]
    names = re.findall(r"/([^/<>]+)/panel-fish[.]tsv>", entries[0]) if len(entries) == 1 else []
    require(len(names) == 1 and names[0] in CATALOGUES,
            "Review the current fish inventory before rebuilding")
    return DATA / names[0]


def checked_catalogue(sources):
    """Verify the original and current manifests and compare the actual fish tables."""
    catalogue = current_catalogue((ROOT / "README.md").read_text(encoding="utf-8-sig"))
    previous = json.loads(original.check(
        ORIGINAL_CATALOG / "manifest.json", ORIGINAL_SHA, sources).read_bytes())
    current = json.loads(original.check(
        catalogue / "manifest.json", CATALOGUES[catalogue.name], sources).read_bytes())
    paths = {}
    for name in FISH_TABLES:
        expected = previous["outputs"][name]
        require(current["outputs"][name] == expected, f"Changed fish evidence: {name}")
        original.check(ORIGINAL_CATALOG / name, expected, sources)
        paths[name] = original.check(catalogue / name, expected, sources)
    return paths


def select_fish(sources):
    """Use the Figure 1 selection and require exact keys on the schedule-corrected roster."""
    paths = checked_catalogue(sources)

    def read(name):
        return pd.read_csv(paths[name], sep="\t", dtype=str, keep_default_na=False)

    panels = read("panel-fish.tsv")
    primary = panels.loc[panels.Figure.eq("1") & panels.Layout.eq("Main")].set_index(
        "Panel", verify_integrity=True
    )
    supplement = panels.loc[panels.Figure.eq("1") & panels.Panel.eq("US aligned")]
    evidence = read("membership-evidence.tsv")
    processing = read("processing.tsv")
    inventory = read("fish-catalogue.tsv").set_index("Fish key", verify_integrity=True)
    roster = population.roster()
    original.check(population.RUN / "manifest.json", population.MANIFEST_SHA, sources)
    manifest = json.loads((population.RUN / "manifest.json").read_bytes())
    original.check(population.RUN / "roster.csv", manifest["files"]["roster.csv"], sources)
    original.check(population.SCHEDULES, manifest["inputs"][str(population.SCHEDULES)], sources)
    original.check(population.RUN / "schedule-audit.csv", manifest["files"]["schedule-audit.csv"], sources)
    require(set(supplement["Fish key"]) == set(primary.loc[list("FGH"), "Fish key"])
            and len(supplement) == 3, "Figure 1 examples and US supplement differ")
    require(primary.loc["D", "Fish key"] == primary.loc["E", "Fish key"] == primary.loc["H", "Fish key"],
            "Trace example lost its D/E rows")
    examples = []
    for panel, _, _, fish, baseline in original.EXAMPLES:
        assay, group, title = CONDITIONS[panel]
        key = primary.loc[panel, "Fish key"]
        match = roster.loc[roster["Fish key"].eq(key) & roster.assay.eq(assay)]
        require(len(match) == 1, f"Ambiguous roster identity for {fish}")
        member = match.iloc[0]
        identity = evidence.loc[evidence["Fish key"].eq(key) & evidence["Group"].eq(group)]
        require(len(identity) == 1, f"Missing assay identity for {fish}")
        info = processing.loc[processing["Fish key"].eq(key)]
        require(len(info) == 1, f"Ambiguous processing for {fish}")
        qc = info.iloc[0]
        expected = 0 if group == "Control" else 46
        require(member.fish_id == primary.loc[panel, "Fish ID"] == fish
                and member.group == primary.loc[panel, "Group"] == group
                and member["Source condition"] == identity.iloc[0]["Source condition"]
                and member["Source condition"].casefold() == primary.loc[panel, "Source condition"].casefold()
                and member["Source experiment"] == primary.loc[panel, "Source experiment"]
                and member["Matched pairs by block"] == expected
                and member["Figure 2 assay"] == identity.iloc[0]["Figure 2 assay"]
                and (panel != "H" or primary.loc[panel, "Dose"] == "0")
                and member.protocol_sha256 == identity.iloc[0]["Roster protocol SHA-256"] == qc["Protocol SHA-256"]
                and identity.iloc[0]["Figure 1 example"].startswith(panel if panel != "H" else "D/E/H")
                and not inventory.loc[key, "Discarded"].strip(), f"Identity or schedule conflict: {fish}")
        examples.append(dict(panel=panel, fish=fish, key=key, assay=assay, group=group, title=title,
                             schedule=member.schedule, matched=int(expected), baseline=list(baseline),
                             condition=member["Source condition"], protocol=member.protocol_sha256,
                             camera=qc["Camera SHA-256"], tracking=qc["Tracking SHA-256"],
                             whole_fish=qc["Whole fish review"], release=qc["Final release"]))
    return examples


def history(sources):
    """Use the retained numerical predecessor as a comparator only."""
    saved = json.loads(original.check(
        REPLAY / "manifest.json", "f1395d6acf8856524fdf7f63daef87ce6a04c4fc178d1a76b9b840c6c318decf",
        sources).read_bytes())
    replay = json.loads(original.check(REPLAY / "replay.json", saved["files"]["replay.json"], sources).read_bytes())
    archive = Path(next(key for key in replay["inputs"] if key.endswith("verification.json"))).parent
    original.check(archive / "verification.json", replay["inputs"][str(archive / "verification.json")], sources)
    tables = [pd.read_csv(original.check(archive / file, replay["inputs"][str(archive / file)], sources))
              for file in ("us-events.csv", "us-bins.csv")]
    prior = json.loads(original.check(
        PREVIOUS / "manifest.json", "af0bf45dc75db8a81376d3c452cd9054c6eaf9ba64f13e4f42d4ea45deb7ef75",
        sources).read_bytes())
    original.check(PREVIOUS / "US-aligned.svg", prior["files"]["US-aligned.svg"], sources)
    return tables


def recording(example, audit, sources, old_events, old_bins, cs_table):
    fish, panel = example["fish"], example["panel"]
    case = DATA / "terminal-qc-20261205-v1/cases" / fish
    receipt = case / "qc-receipt.json"
    rec = json.loads(original.check(receipt, audit["inputs"][str(receipt)], sources).read_bytes())
    require(rec["status"] == "verified" and rec["recording_id"] == fish, "Unverified recording")
    for role in ("camera", "tracking", "protocol"):
        require(rec["source_recovery"][role]["sha256"] == example[role], f"Source mismatch: {role}")

    def product(suffix):
        key, = [name for name in rec["files"] if name.endswith(suffix)]
        path = case / key
        require(path.resolve() == path and case in path.parents, "Unverified compact route")
        return original.check(path, rec["files"][key], sources)

    run_path = product("_pipeline_run.json")
    run = json.loads(run_path.read_bytes())
    require(run["active_recording_ids"] == [fish] and run["status"] == "complete"
            and not run["stage_errors"] and run["behavior_grid"] == "common-700hz-v1"
            and audit["heatmaps"][panel]["fish"] == fish
            and audit["inputs"][str(run_path)] == sources[str(run_path)], "Recording run disagrees")
    inputs = json.loads(product("figure-inputs.json").read_bytes())
    require(inputs["recording_id"] == fish and inputs["tracking_support_version"] == original.GENERATION,
            "Unexpected tracking recipe")
    align = product("logged-event-alignment.parquet")
    protocol_path = product("stimulus-events.parquet")
    lineage = inputs["candidate_trial_input_hashes"]
    # The compact event ledger adds native support brackets to the original grid ledger.
    stamp = json.loads(product("_grid700-preprocess_complete.json").read_bytes())
    proof = json.loads(product(r"compact\evidence.json").read_bytes())
    require(stamp["status"] == "complete" and stamp["alignment_sha256"] == lineage["capture_alignment"]
            and stamp["source_protocol_sha256"] == lineage["protocol"] == sources[str(protocol_path)]
            and proof["derived_files"][align.name] == sources[str(align)]
            and proof["capture_epoch_ms"] == inputs["capture_epoch_ms"], "Unmatched event ledger")
    protocol = original.attach_grid_onset_status(pd.read_parquet(protocol_path), align, sources[str(align)])
    cs, us = original.event_tables(protocol)
    samples = pd.read_parquet(product("figure-positive-bout-vigor.parquet"))
    require(len(samples) == inputs["positive_bout_samples"] and samples.FrameID.is_monotonic_increasing
            and samples.FrameID.is_unique and np.isfinite(samples[original.SIGNAL]).all()
            and samples[original.SIGNAL].gt(0).all(), "Positive bout samples are inconsistent")
    times = samples.FrameID.to_numpy(dtype=np.int64) * 10 / 7
    logs = np.log(samples[original.SIGNAL].to_numpy(dtype=float))
    epoch = int(inputs["capture_epoch_ms"])
    compact = pd.read_parquet(product("figure-cs-one-second-bins.parquet"))
    raw = compact.loc[compact.acquisition_cs.ge(5)].sort_values(["acquisition_cs", "bin_start_ms"])
    selected = cs_table.loc[cs_table.panel.eq(panel)].sort_values(["acquisition_trial", "bin_index"])
    np.testing.assert_array_equal(raw.acquisition_cs, selected.acquisition_trial)
    np.testing.assert_array_equal(raw.bin_start_ms, 1000 * selected.start_s)
    np.testing.assert_array_equal(raw.positive_vigor_nodes, selected.eligible_frames)
    np.testing.assert_allclose(raw.bin_log_vigor, selected.bin_log_vigor, atol=1e-12, rtol=0)
    cues = cs.loc[cs.ordinal.ge(5)]
    np.testing.assert_array_equal(cues.Beg, raw.logged_onset_ms.to_numpy()[::40])
    reference = old_events.loc[old_events.fish.eq(fish)].reset_index(drop=True)
    np.testing.assert_array_equal(us.ordinal, reference.us_ordinal)
    np.testing.assert_array_equal(us.phase, reference.phase)
    np.testing.assert_array_equal(us.Beg, reference.logged_us_onset_ms)
    np.testing.assert_array_equal(us.End, reference.logged_us_end_ms)
    np.testing.assert_array_equal(us.GridOnsetStatus, reference.onset_status)
    pairs = {}
    if example["matched"]:
        report = original.evaluate_protocol(protocol, fish)
        pairs = {entry["us_ids"][0]: entry["cs"] for entry in report["training_pairs"]
                 if not entry["catch"] and len(entry["us_ids"]) == 1}
        require(set(pairs) == set(us.loc[us.phase.eq("Train"), "ordinal"]), "Ambiguous CS–US pairing")
    baseline = tuple(example["baseline"])
    rebuilt = []
    for event, previous in zip(us.itertuples(index=False), reference.itertuples(index=False)):
        require(event.GridOnsetStatus == "supported", "Changed support requires review before reuse")
        require((pairs.get(event.ordinal) == previous.paired_cs_ordinal) if event.ordinal in pairs
                else pd.isna(previous.paired_cs_ordinal), "CS pairing changed")
        require((previous.baseline_start_s, previous.baseline_end_s) == baseline, "Baseline changed")
        lo, hi = [event.Beg + t * 1000 for t in baseline]
        overlap = cs.loc[cs.Beg.lt(hi) & cs.End.gt(lo)]
        duration = int((overlap.End.clip(upper=hi) - overlap.Beg.clip(lower=lo)).sum())
        require(duration == previous.baseline_cs_overlap_ms, "Baseline overlap changed")
        row, n, center, scale = original.quantify_row(
            times, logs, int(event.Beg) - epoch, baseline, True, False
        )
        require(n == previous.baseline_finite_bins, "Baseline support changed")
        np.testing.assert_allclose([center, scale], [previous.baseline_center, previous.baseline_scale],
                                   rtol=0, atol=1e-10)
        rebuilt.append(row.assign(fish=fish, us_ordinal=event.ordinal))
    table = pd.concat(rebuilt, ignore_index=True)
    prior = old_bins.loc[old_bins.fish.eq(fish)].reset_index(drop=True)
    for field in ("bin_start_s", "bin_end_s", "eligible_frames", "is_baseline", "is_displayed"):
        np.testing.assert_array_equal(table[field], prior[field])
    np.testing.assert_allclose(table[["log_vigor_median", "robust_z"]], prior[["log_vigor_median", "robust_z"]],
                               rtol=0, atol=1e-10, equal_nan=True)
    example.update(run_utc=run["generated_at_utc"], run_status=run["status"],
                   stage_commit=audit["heatmaps"][panel]["stage_commit"], source_scope=rec["source_scope"],
                   cs_cells=len(raw), us_rows=len(reference), us_bins=len(table),
                   us_defined=int(table.loc[table.is_displayed, "robust_z"].count()),
                   baseline_cs_overlaps=int(reference.baseline_cs_overlap_ms.gt(0).sum()))
    reference["display_cs_edges_s"] = reference.display_cs_edges_s.map(json.loads)
    return reference, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"figure-01-us-companion-[0-9]{8}-v[0-9]{2}", args.version),
            "Expected a new Figure 1 companion revision")
    out, study = DATA / args.version, SUPPLEMENTS / args.version
    require(not out.exists() and not study.exists(), "Use a new revision")
    clock = datetime.now(timezone.utc).isoformat()
    sources = {}
    original.check(Path(__file__), original.sha(Path(__file__)), sources)
    examples = select_fish(sources)
    audit = json.loads(original.check(
        EXAMPLES / "manifest.json", "09913f02593ca12de6e495de0ed63ae38204802e23f113965061f22d752c75fe",
        sources).read_bytes())
    events, bins = history(sources)
    cs, palette, inputs = original.authenticate_cs(DRAFT, sources)
    cs_table = pd.read_parquet(inputs["heatmaps.parquet"])
    matrices, rows, tables = {}, {}, []
    for example in examples:
        panel = example["panel"]
        rows[panel], result = recording(example, audit, sources, events, bins, cs_table)
        tables.append(result)
        display = result.loc[result.is_displayed].pivot(index="us_ordinal", columns="bin_start_s", values="robust_z")
        np.testing.assert_array_equal(display.index, np.arange(16, 79))
        np.testing.assert_array_equal(display.columns, np.arange(-20, 20))
        z = display.to_numpy()
        valid = np.isfinite(z)
        rgb = np.zeros((*z.shape, 3), dtype=np.uint8)
        rgb[valid] = palette[original.colour_index(z[valid])]
        matrices[panel, "CS"] = cs[panel]
        matrices[panel, "US"] = rgb
    profile = original.load_presentation_profile("nature-main")
    drawings, styles = {}, {}
    for paired, role in [(False, "us"), (True, "cs-us")]:
        svg = original.render(matrices, rows, palette, profile, comparison=paired)
        # Recompute the physical height before the final-size review. Four decimals
        # on the old companion exceed the project's viewBox tolerance.
        xml = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        _, _, width, height = map(float, xml.get("viewBox").split())
        xml.set("height", f'{float(xml.get("width")[:-2]) * height / width:.10f}mm')
        for example in examples:
            anchors = ["us", "cs"] if paired else ["us"]
            for anchor in anchors:
                group = xml.find(f".//*[@id='{anchor}-{example['panel']}']")
                group.find(ns + "text").text = f'{example["title"]}  ·  {example["fish"]}'
                if anchor == "cs" and example["panel"] == "H":
                    # Leave room between the five E trial arrowheads and the row numerals.
                    for tick in group.findall(ns + "text"):
                        if tick.get("text-anchor") == "end":
                            tick.set("x", str(float(tick.get("x")) - 3))
        ET.register_namespace("", ns[1:-1])
        svg = ET.tostring(xml, encoding="unicode")
        name = f"{args.version}-{role}.svg"
        drawings[name] = svg
        styles[name] = inspect_style(svg.encode("utf-8"), "1:FGH")
    for file in (Path(original.__file__), Path(population.__file__), ROOT / "uv.lock",
                 ROOT / "scripts/paper/shared/frozen_style.py", ROOT / "configs/paper-figures/figure-elements.json",
                 ROOT / "src/classical_conditioning/preprocessing/frame_clock.py"):
        sources[str(file.absolute())] = original.sha(file)
    for path, digest in list(sources.items()):
        original.check(Path(path), digest, sources)
    out.mkdir(exist_ok=False)
    pd.DataFrame(examples).to_csv(out / "examples.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "us-bins.csv", index=False)
    events.to_csv(out / "us-events.csv", index=False)
    manifest = dict(version=args.version, started_utc=clock, finished_utc=datetime.now(timezone.utc).isoformat(),
                    command=sys.orig_argv, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    sources=sources, examples=examples, files={p.name: original.sha(p) for p in out.iterdir()},
                    scope="Saved positive-bout sample replay of Figure 1 examples. Whole-fish review pending.",
                    comparison="December 5 terminal QC versus archived US bins and CS-aligned draft. "
                               "Direct one-second counts, log medians, robust z-scores and support checked. "
                               "Frame-activity file hashes differed. See the input replay for both identities.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    study.mkdir(exist_ok=False)
    for name, svg in drawings.items():
        (study / name).write_bytes(svg.encode("utf-8"))
    (study / "style.json").write_text(json.dumps(styles, indent=2), encoding="utf-8")
    print(json.dumps(examples, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
