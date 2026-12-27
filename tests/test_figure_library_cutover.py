import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.maintenance import publish_figure_library_cutover as cutover
from scripts.maintenance.stage_figure_library_cutover import save, sha, tree


class LandingPageTest(unittest.TestCase):
    def test_refresh_cannot_overwrite_integrated_homepage(self):
        landing = cutover.pc_landing
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            page = home / 'START-HERE.html'
            original = b'<!-- workspace-guide-start -->'
            page.write_bytes(original)
            args = ['landing', '--refresh', '--home', str(home), '--source', str(home)]
            with patch('sys.argv', args), patch.object(landing, 'build') as build:
                with self.assertRaises(SystemExit) as error:
                    landing.main()
                self.assertEqual(error.exception.code, 2)
                build.assert_not_called()
            self.assertEqual(page.read_bytes(), original)

    def test_studies_keep_catalogue_routes_without_a_homepage_section(self):
        landing = cutover.pc_landing
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary).resolve()
            source = home / "source"
            figures = home / "ClassicalConditioning Outputs/figures"
            review = figures / "figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/Figure-1.html"
            catalogue = home / "Maintenance/repository-history/2026-12-06-cross-drive-catalogue/index.html"
            study = Path("figures/figure-03/assembly/studies/example.md")
            original = source / "ClassicalConditioning Outputs" / study
            copy = home / "ClassicalConditioning Outputs" / study
            for path in (review, catalogue, original, copy):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            (home / "Digested Data").mkdir()
            docs = home / "docs/paper/figures"
            (docs / "figure-02").mkdir(parents=True)
            entry = dict(storage="outputs", path=study.as_posix(), sha256=sha(original),
                         title="Earlier comparison", status="Discussion")
            save(docs / "review-library.json", {"groups": [{"entries": [entry]}]})
            selected = dict(path=str(review), sha256=sha(review))
            save(docs / "figure-02/current-state.json",
                 {"frozen_display": {"working_svg": selected, "legend": selected}})
            with (patch.object(landing, "activation", return_value=None),
                  patch.object(landing, "PANELS", ()),
                  patch.object(landing, "relocated_external_directory", side_effect=lambda p, **kw: p),
                  patch.object(landing, "resolve_artifact", side_effect=lambda p, **kw: Path(p))):
                page, routes, _, _ = landing.build(home, source, repo=home)
            self.assertEqual(routes[original.as_posix()], copy.as_posix())
            self.assertIn(b'href="#panels"', page)
            self.assertNotIn(b'href="#studies"', page)
            self.assertNotIn(b'id="studies"', page)
            self.assertNotIn(b"Earlier comparison", page)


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
