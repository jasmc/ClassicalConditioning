import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.maintenance import publish_figure_library_cutover as cutover
from scripts.maintenance.stage_figure_library_cutover import save, sha, tree


class FigureLibraryCutoverTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.old = self.home / cutover.pc.OUTPUTS
        self.tech = self.home / cutover.pc.TECHNICAL
        for root in (self.old, self.tech):
            root.mkdir()
            (root / "technical-source.txt").write_bytes(b"unchanged")
        self.pointer = self.home / cutover.pc.ACTIVATION
        self.pointer.write_bytes(b"original pointer")
        self.landing = self.home / "START-HERE.html"
        self.landing.write_bytes(b"original landing")
        self.stage = self.home / "Maintenance" / "cutover"
        self.attempt = self.stage / "rehearsal"
        explorer = self.attempt / "staged-explorer" / "explorer"
        explorer.mkdir(parents=True)
        packet = explorer / "all-paper-figures.html"
        packet.write_bytes(b"packet")
        save(explorer.parent / "manifest.json", {"outputs": {"explorer/all-paper-figures.html": sha(packet)}})
        manifest = self.stage / "activation-manifest.json"
        save(manifest, {"schema": 1})
        candidate = self.stage / "activation-candidate.json"
        save(candidate, {"manifest": manifest.relative_to(self.home).as_posix(), "sha256": sha(manifest)})
        (self.stage / "activation-before.json").write_bytes(self.pointer.read_bytes())
        save(self.stage / "copy-verification.json", {
            "source_stats": tree(self.old)[1], "destination_stats": tree(self.tech)[1],
        })
        landing = self.attempt / "project-start-here.html"
        landing.write_bytes(b"new landing")
        save(self.attempt / "rehearsal.json", {
            "old_tree_access_denied": True, "library": {"new_issues": 0},
            "candidate_sha256": sha(candidate),
            "original_project_landing_sha256": sha(self.landing),
            "project_landing_sha256": sha(landing),
        })
        save(self.attempt / "library-rehearsal.json", {"rehearsal": {"issues": []}})
        for context in (
            patch.object(cutover.pc, "PC_HOME", self.home),
            patch.object(cutover.pc, "activation", return_value={"verified": True}),
            patch.object(cutover.build_frozen_explorer, "ROOT", self.home),
            patch.object(cutover.build_frozen_explorer, "load_figure", side_effect=self.assert_old_absent),
            patch.object(cutover, "check", return_value={"status": "supported"}),
            patch.object(cutover, "relocated_external_directory", return_value=self.tech),
            patch.object(cutover.library, "check", return_value={"issues": []}),
            patch.object(cutover.pc_landing, "build", return_value=(
                b"ClassicalConditioning%20Technical/figures/", {}, None, None,
            )),
            patch.object(cutover.pc_landing, "pc_catalogue"),
        ):
            context.start()
            self.addCleanup(context.stop)

    def assert_old_absent(self, number, snapshot):
        self.assertFalse(self.old.exists())

    def test_promotes_compact_root_and_preserves_original(self):
        cutover.publish(self.stage, self.attempt)
        self.assertEqual((self.old / "all-paper-figures.html").read_bytes(), b"packet")
        self.assertFalse((self.old / "technical-source.txt").exists())
        original = self.stage / "publication/original-outputs/technical-source.txt"
        self.assertEqual(original.read_bytes(), b"unchanged")
        self.assertEqual(self.landing.read_bytes(), b"new landing")
        self.assertTrue((self.stage / "publication/completed.json").exists())

    def test_rolls_back_if_actual_absent_path_check_fails(self):
        with patch.object(cutover, "check", return_value={"status": "unverified"}):
            with self.assertRaisesRegex(ValueError, "old tree absent"):
                cutover.publish(self.stage, self.attempt)
        self.assertEqual((self.old / "technical-source.txt").read_bytes(), b"unchanged")
        self.assertEqual(self.pointer.read_bytes(), b"original pointer")
        self.assertEqual(self.landing.read_bytes(), b"original landing")
        self.assertFalse((self.stage / "publication/completed.json").exists())

    def test_rolls_back_if_live_route_check_fails_after_publication(self):
        routes = [self.tech / "figure-02-package", self.tech, self.old]
        with patch.object(cutover, "relocated_external_directory", side_effect=routes):
            with self.assertRaisesRegex(ValueError, "Live publisher destination"):
                cutover.publish(self.stage, self.attempt)
        self.assertEqual((self.old / "technical-source.txt").read_bytes(), b"unchanged")
        self.assertEqual(self.pointer.read_bytes(), b"original pointer")
        self.assertEqual(self.landing.read_bytes(), b"original landing")
        retained = self.stage / "publication/explorer-replacement/all-paper-figures.html"
        self.assertEqual(retained.read_bytes(), b"packet")
