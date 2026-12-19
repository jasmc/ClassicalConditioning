"""Publish a verified Explorer-root cutover, retaining complete originals for rollback."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from classical_conditioning import pc_working_storage as pc
from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.figure_workspace import state_lock
from scripts.maintenance.stage_figure_library_cutover import save, sha, tree
from scripts.paper.figure_02.assembly.publish_event_window_candidate import VERSIONS
from scripts.paper.shared import build_frozen_explorer
from scripts.reviews import library, pc_landing
from scripts.reviews.check_figure2_cohort_claim import PACKAGE, REVIEW, check


def publish(stage, attempt, source=Path("J:/Analysis + Paper")):
    home = pc.canonical_pc_reference(pc.PC_HOME)
    if not stage.is_relative_to(home / "Maintenance") or not attempt.is_relative_to(stage):
        raise ValueError("Cutover controls must be inside the verified Maintenance stage")
    old, technical = home / pc.OUTPUTS, home / pc.TECHNICAL
    pointer = home / pc.ACTIVATION
    landing = home / "START-HERE.html"
    candidate = stage / "activation-candidate.json"
    staged_landing = attempt / "project-start-here.html"
    rehearsal = json.loads((attempt / "rehearsal.json").read_bytes())
    verification = json.loads((stage / "copy-verification.json").read_bytes())
    if (
        rehearsal.get("old_tree_access_denied") is not True
        or rehearsal["library"]["new_issues"] != 0
        or sha(candidate) != rehearsal["candidate_sha256"]
        or sha(staged_landing) != rehearsal["project_landing_sha256"]
    ):
        raise ValueError("Missing or changed successful rehearsal evidence")
    new_pointer = json.loads(candidate.read_bytes())
    if sha(home / pc._relative(new_pointer["manifest"])) != new_pointer["sha256"]:
        raise ValueError("Staged activation manifest changed")

    transaction = stage / "publication"
    transaction.mkdir()
    replacement = transaction / "explorer-replacement"
    explorer = attempt / "staged-explorer"
    shutil.copytree(explorer / "explorer", replacement)
    payload = json.loads((explorer / "manifest.json").read_bytes())["outputs"]
    expected = {Path(path).relative_to("explorer").as_posix(): digest for path, digest in payload.items()}
    if {p.relative_to(replacement).as_posix(): sha(p) for p in replacement.rglob("*")
            if p.is_file()} != expected:
        raise ValueError("Replacement Explorer tree differs from the verified pilot")

    # All directory moves below stay on F: within the project and verified stage.
    original_tree = transaction / "original-outputs"
    for path in (old, original_tree, replacement):
        if pc.canonical_pc_reference(path) != path or not path.is_relative_to(home):
            raise ValueError(f"Unexpected cutover directory: {path}")
    next_pointer = transaction / "next-activation.json"
    next_landing = transaction / "next-project-landing.html"
    next_pointer.write_bytes(candidate.read_bytes())
    next_landing.write_bytes(staged_landing.read_bytes())
    prior_pointer = transaction / "original-activation.json"
    prior_landing = transaction / "original-project-landing.html"
    activation = pc.activation

    def candidate_activation(read_pointer=None, bind_manifest=None):
        return activation(lambda _: new_pointer, bind_manifest)

    with ExitStack() as locks:
        locks.enter_context(state_lock(pointer))
        locks.enter_context(state_lock(home / "pc-reader-publication"))
        for state in sorted((build_frozen_explorer.ROOT / "docs/paper/figures").glob("figure-*/current-state.json")):
            locks.enter_context(state_lock(state))
        if pointer.read_bytes() != (stage / "activation-before.json").read_bytes():
            raise ValueError("Live enrollment changed after rehearsal")
        if sha(landing) != rehearsal["original_project_landing_sha256"]:
            raise ValueError("Project landing page changed after rehearsal")
        inventories = {old: tree(old), technical: tree(technical)}
        for location, key in ((old, "source_stats"), (technical, "destination_stats")):
            if inventories[location][1] != {name: tuple(stat) for name, stat in verification[key].items()}:
                raise ValueError(f"Cutover tree changed after hash verification: {location}")
        if inventories[old][0] != inventories[technical][0]:
            raise ValueError("Cutover directories differ after hash verification")

        prior_pointer.write_bytes(pointer.read_bytes())
        prior_landing.write_bytes(landing.read_bytes())
        moved_old = installed_view = installed_landing = installed_pointer = False
        try:
            old.rename(original_tree)
            moved_old = True
            if old.exists():
                raise ValueError("Original Outputs path is still present during cutover test")
            if tree(original_tree) != inventories[old]:
                raise ValueError("Original Outputs changed while being preserved")
            with patch.object(pc, "activation", candidate_activation), patch.object(
                pc_landing, "activation", candidate_activation,
            ):
                snapshot = build_frozen_explorer.collection.Snapshot([])
                for number in build_frozen_explorer.FIGURE_NUMBERS:
                    build_frozen_explorer.load_figure(number, snapshot)
                snapshot.check()
                if check(REVIEW, relocated_external_directory(home / PACKAGE))["status"] != "supported":
                    raise ValueError("Figure 2 saved evidence failed with the old tree absent")
                if not relocated_external_directory(VERSIONS, for_write=True).is_relative_to(technical):
                    raise ValueError("Figure 2 publisher has the wrong technical destination")
                catalogue = json.loads(library.CATALOGUE.read_bytes())
                library_check = library.check(catalogue, external=True, check_browser_sources=False)
                previous = json.loads((attempt / "library-rehearsal.json").read_bytes())["rehearsal"]
                if set(library_check["issues"]) != set(previous["issues"]):
                    raise ValueError("Review-library result changed with the old tree absent")
                page, routes, source_catalogue, _ = pc_landing.build(
                    home, source, activation_pointer=candidate,
                )
                pc_landing.pc_catalogue(source_catalogue, routes)
                if b"ClassicalConditioning%20Technical/figures/" not in page:
                    raise ValueError("Project landing did not link the technical folder")
            if tree(technical) != inventories[technical]:
                raise ValueError("Technical tree changed during the old-path-absent check")
            replacement.rename(old)
            installed_view = True
            next_landing.replace(landing)
            installed_landing = True
            next_pointer.replace(pointer)
            installed_pointer = True
            if pc.activation() is None or sha(pointer) != rehearsal["candidate_sha256"]:
                raise ValueError("Published activation did not verify")
            if not relocated_external_directory(VERSIONS, for_write=True).is_relative_to(technical):
                raise ValueError("Live publisher destination differs from the verified technical route")
            actual = {p.relative_to(old).as_posix(): sha(p) for p in old.rglob("*") if p.is_file()}
            if actual != expected:
                raise ValueError("Published Explorer payload differs")
            if sha(landing) != rehearsal["project_landing_sha256"]:
                raise ValueError("Published project landing page differs")
            save(transaction / "completed.json", {
                "status": "published",
                "outputs": str(old), "technical": str(technical),
                "original_tree": str(original_tree), "working_storage_activation": sha(pointer),
                "project_landing": sha(landing), "explorer_outputs": expected,
                "old_path_absent_checks": ["frozen assembly and panel references", "Figure 2 evidence reader",
                                          "Figure 2 publisher destination", "review-library reader",
                                          "project landing and linked catalogue"],
            })
        except BaseException:
            if installed_pointer:
                shutil.copyfile(prior_pointer, next_pointer)
                next_pointer.replace(pointer)
            if installed_landing:
                shutil.copyfile(prior_landing, next_landing)
                next_landing.replace(landing)
            if installed_view:
                old.rename(replacement)
            if moved_old:
                original_tree.rename(old)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--rehearsal", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("J:/Analysis + Paper"))
    args = parser.parse_args()
    publish(args.stage.resolve(), args.rehearsal.resolve(), args.source)


if __name__ == "__main__":
    main()
