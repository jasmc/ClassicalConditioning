"""Install immutable numerical or figure bundles and select a verified figure draft."""
# Retired before project imports: this recipe fixes the superseded Figure 2 pool.
if __name__ == "__main__":
    raise SystemExit("Retired Figure 2 producer. Use scripts.paper.figure_02.population for both layouts.")

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from classical_conditioning.artifacts import artifact_staging, write_json_atomic
from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.figure_workspace import Snapshot, publish_state
from scripts.paper.figure_02.assembly.build_event_window_candidate import (
    CANONICAL, STATE, VERSION, digest,
)

VERSIONS = Path("F:/Analysis + Paper/ClassicalConditioning Outputs/figures/figure-02/assembly/versions")


def read(path):
    return json.loads(path.read_bytes())


def binding(path):
    return {"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size}


def guarded_copy(source, target, files, guard=lambda: None):
    with artifact_staging(target.parent, prefix=f".{target.name}-") as staging:
        package = staging / target.name
        package.mkdir()
        for name, sha in files.items():
            src = source / name
            dst = package / name
            if not src.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"{name}: package path is outside staging")
            if digest(src) != sha:
                raise ValueError(f"{name}: source package digest differs")
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            if digest(dst) != sha:
                raise ValueError(f"{name}: staged copy differs")
        guard()
        if target.exists():
            if any(not (target / name).is_file() or digest(target / name) != sha for name, sha in files.items()):
                raise FileExistsError(f"An incompatible package exists at {target}")
        else:
            package.rename(target)
    for name, sha in files.items():
        if digest(target / name) != sha:
            raise ValueError(f"{name}: installed package digest differs")


def receipt(manifest_path, group, evidence):
    subprocess.run([
        sys.executable, ".agents/skills/chat-artifact-review/scripts/receipts.py", "record",
        "--operation", "created", "--group", group, "--evidence", evidence, str(manifest_path),
    ], check=True)


def publish_numerical(source):
    manifest_path = source / "manifest.json"
    manifest = read(manifest_path)
    if manifest["version"] != CANONICAL.name:
        raise ValueError("Unexpected ledger identity")
    files = {**manifest["files"], "manifest.json": digest(manifest_path)}
    guarded_copy(source, CANONICAL, files)
    receipt(CANONICAL / "manifest.json", "Shared CS–US trial windows",
            "December event-window ledger. Authenticated saved frame and movement grids and Delay shard; "
            "both margins, finite moving-vigor arithmetic means, positive log-vigor medians and overlap.")
    print(CANONICAL, flush=True)


def publish_figure(source):
    import pandas as pd
    from scripts.paper.figure_02.population import require_artwork, require_roster, require_trials

    require_roster(pd.read_csv(source / "roster.csv"))
    require_trials(pd.read_parquet(source / "primary-fish-trials.parquet"))
    require_artwork((source / "Figure-2.svg").read_bytes())
    require_artwork((source / "Legend.md").read_bytes(), extension="legend.md")
    from classical_conditioning.reviews.evidence_graph import check_graph, package_nodes, require_matches
    from scripts.reviews.figure2_evidence import verify_candidate

    manifest_path = source / "manifest.json"
    manifest_sha = digest(manifest_path)
    manifest = read(manifest_path)
    if manifest["version"] != VERSION:
        raise ValueError("Unexpected Figure 2 package identity")
    require_matches(check_graph(package_nodes(source, manifest)))
    verify_candidate(source, manifest)
    if digest(manifest_path) != manifest_sha:
        raise ValueError("Manifest changed during evidence review")
    measurements_path = source / "presentation-measurements.json"
    visual_path = source / "visual-review.json"
    view = read(measurements_path)
    visual = read(visual_path)
    svg_hash = manifest["files"]["Figure-2.svg"]
    if (view["svg_sha256"] != svg_hash or visual["png_sha256"] != manifest["files"]["Figure-2.png"]
            or visual["pdf_sha256"] != manifest["files"]["Figure-2.pdf"]
            or visual["pdf_proof_sha256"] != manifest["files"]["pdf-proof.png"]):
        raise ValueError("Presentation evidence does not bind the exact candidate")
    if visual["status"] != "inspected":
        raise ValueError("Missing visual inspection")
    ET.parse(source / "Figure-2.svg")
    ticket = read(source / "starting-state.json")
    target = relocated_external_directory(VERSIONS, for_write=True) / VERSION
    files = {**manifest["files"], "manifest.json": manifest_sha,
             measurements_path.name: digest(measurements_path), visual_path.name: digest(visual_path)}
    lock_path = source / "version-lock.json"
    lock = {
        "kind": "versioned Figure 2 presentation checkpoint",
        "status": "locked", "version": VERSION,
        "scope": "A–I provisional assembly with event-window correction to G–I log vigor.",
        "scientific_status": "Provisional observational cohort",
        "publication_freeze_completed": False,
        "previous": ticket["previous_presentation"],
        "numerical_source": binding(CANONICAL / "manifest.json"),
        "files_relative_to_package": {
            name: {"bytes": (source / name).stat().st_size, "sha256": sha}
            for name, sha in files.items()
        },
    }
    write_json_atomic(lock_path, lock)
    files["version-lock.json"] = digest(lock_path)
    physical_state = STATE.resolve(strict=True)
    snapshot = Snapshot([])
    snapshot.bind_hashes({str(physical_state): ticket["sha256"], **{
        str(Path(path).resolve()): sha for path, sha in manifest["inputs_and_sources"].items()
    }})
    guarded_copy(source, target, files, snapshot.check)
    receipt(target / "version-lock.json", "Figure 2 event-window draft",
            "Versioned A–I artwork and legend. G–I model and bootstrap replay from the canonical "
            "event-window ledger; locked A–F tables and assembly geometry checked.")
    snapshot.bind_hashes({str((target / name).resolve()): sha for name, sha in files.items()})
    snapshot.check()
    state = read(physical_state)
    state["presentation_lock"] = {
        **binding(target / "version-lock.json"), "status": "locked",
        "kind": "provisional-presentation-lock", "date": "2026-12-07",
        "scope": lock["scope"], "retain_other_versions": True, "future_edits_require_new_version": True,
        "publication_freeze_completed": False, "review": binding(target / "Figure-2.html"),
        "previous_lock": ticket["previous_presentation"],
    }
    publish_state(physical_state, state, snapshot)
    installed = read(physical_state)["presentation_lock"]
    if installed["sha256"] != digest(Path(installed["path"])):
        raise ValueError("The installed pointer does not resolve")
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("numerical", "figure"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    (publish_numerical if args.scope == "numerical" else publish_figure)(args.source)
