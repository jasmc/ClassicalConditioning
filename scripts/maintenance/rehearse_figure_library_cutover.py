"""Rehearse the staged figure-library activation without opening the old tree."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from classical_conditioning import pc_working_storage as pc
from classical_conditioning.external_artifacts import relocated_external_directory
from scripts.maintenance.stage_figure_library_cutover import save, sha, tree
from scripts.paper.figure_02.assembly.publish_event_window_candidate import VERSIONS
from scripts.paper.shared import build_frozen_explorer
from scripts.reviews import library, pc_landing
from scripts.reviews.check_figure2_cohort_claim import PACKAGE, REVIEW, check


def rehearse(stage, source):
    home = pc.PC_HOME
    old, technical = home / pc.OUTPUTS, home / pc.TECHNICAL
    candidate = stage / "activation-candidate.json"
    original = home / pc.ACTIVATION
    if original.read_bytes() != (stage / "activation-before.json").read_bytes():
        raise ValueError("The live activation no longer matches the staged baseline")
    candidate_info = json.loads(candidate.read_bytes())
    report = json.loads((stage / "copy-verification.json").read_bytes())
    for location, key in ((old, "source_stats"), (technical, "destination_stats")):
        if tree(location)[1] != {name: tuple(stat) for name, stat in report[key].items()}:
            raise ValueError(f"{location} changed after byte verification")

    activation = pc.activation

    def candidate_activation(read_pointer=None, bind_manifest=None):
        def read(path):
            if path == original:
                return candidate_info
            return read_pointer(path) if read_pointer is not None else json.loads(path.read_bytes())

        return activation(read, bind_manifest)

    catalogue = json.loads(library.CATALOGUE.read_bytes())
    baseline = library.check(catalogue, external=True, check_browser_sources=False)
    attempt = Path(tempfile.mkdtemp(prefix="rehearsal-", dir=stage))
    deny_old = False

    def forbid_old_reads(event, args):
        if not deny_old or event not in {"open", "os.listdir", "os.scandir"}:
            return
        path = args[0]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        name = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        legacy = os.path.normcase(str(old))
        if name == legacy or name.startswith(legacy + os.sep):
            raise FileNotFoundError(f"Old technical path disabled in cutover rehearsal: {path}")

    sys.addaudithook(forbid_old_reads)
    results = {}
    with patch.object(pc, "activation", candidate_activation), patch.object(
        pc_landing, "activation", candidate_activation,
    ):
        deny_old = True
        try:
            target = relocated_external_directory(VERSIONS, for_write=True)
            if not target.is_relative_to(technical) or not target.is_dir():
                raise ValueError(f"Figure 2 publisher has an invalid destination: {target}")
            results["publisher_destination"] = str(target)
            cohort = check(REVIEW, relocated_external_directory(home / PACKAGE))
            if cohort["status"] != "supported":
                raise ValueError("Figure 2 evidence reader did not verify the saved result")
            results["figure_02_evidence_reader"] = cohort["status"]

            rehearsal = library.check(catalogue, external=True, check_browser_sources=False)
            prior = set(baseline["issues"])
            introduced = [issue for issue in rehearsal["issues"] if
                          issue.replace(str(technical), str(old)) not in prior]
            save(attempt / "library-rehearsal.json", {
                "baseline_issues": baseline["issues"], "rehearsal": rehearsal,
                "introduced_issues": introduced,
            })
            if introduced:
                raise ValueError(f"New catalogue issues; see {attempt / 'library-rehearsal.json'}")
            results["library"] = {"new_issues": 0, "preexisting_issues": len(prior)}

            page, routes, source_catalogue, _ = pc_landing.build(
                home, source, activation_pointer=candidate,
            )
            pc_landing.pc_catalogue(source_catalogue, routes)
            results["project_landing"] = {"rendered_bytes": len(page)}
            (attempt / "project-start-here.html").write_bytes(page)
            build_frozen_explorer.build(attempt / "staged-explorer", technical / "START-HERE.html")
            results["explorer"] = "verified frozen packet and Windows shortcut targets"
        finally:
            deny_old = False
    results["old_tree_access_denied"] = True
    results["storage_pointer_changed"] = False
    results["candidate_sha256"] = sha(candidate)
    results["original_project_landing_sha256"] = sha(home / "START-HERE.html")
    results["project_landing_sha256"] = sha(attempt / "project-start-here.html")
    save(attempt / "rehearsal.json", results)
    print(attempt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("J:/Analysis + Paper"))
    args = parser.parse_args()
    rehearse(args.stage.resolve(), args.source)


if __name__ == "__main__":
    main()
