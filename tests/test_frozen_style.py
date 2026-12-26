"""Saved-size style checks use synthetic frozen records, never live figure state."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from classical_conditioning.figure_workspace import Snapshot, sha
from scripts.paper.shared import build_legend_review, frozen_style as style
from tests import test_figure_presentation_edit as presentation


class FrozenStyleTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.svg = presentation.artwork()
        self.art = self.root / "example.svg"
        self.art.write_bytes(self.svg)
        self.legend = self.root / "legend.md"
        self.legend.write_text("Matching reference")
        self.paths = dict(scope="2:G", panels=["G", "H", "I"])
        for name, path in [("svg", self.art), ("legend", self.legend)]:
            self.paths[name] = dict(path=str(path), sha256=sha(path.read_bytes()))

    def test_native_size_and_drift(self):
        with patch.object(style, "reference", return_value=self.paths):
            clean = style.inspect_style(self.svg, "2:G")
            self.assertEqual(clean["status"], "measured styles consistent")
            self.assertTrue(clean["visual_review_required"])
            for before, after in [(b"4.233333333333", b"6.2"), (b".352777777778", b".6"),
                                  (b"black", b"#45000f")]:
                candidate = self.svg.replace(before, after)
                with self.subTest(before=before):
                    with self.assertRaisesRegex(ValueError, "Frozen style"):
                        style.publication_check(candidate, "2:G", Snapshot([]))
                    result = style.publication_check(candidate, "2:G", Snapshot([]), "Reviewed")
                    self.assertTrue(result["differences"])
                    self.assertEqual(result["review_exception"], "Reviewed")
            sibling = self.svg.replace(b'id="panel"', b'id="panel-H"')
            self.assertIn("scope", style.inspect_style(sibling, "2:G")["differences"])
            wrong = self.svg.replace(b'id="panel"', b'id="panel-D"')
            with self.assertRaisesRegex(ValueError, "scope"):
                style.publication_check(wrong, "2:G", Snapshot([]), "Reviewed")
        self.assertEqual(self.art.read_bytes(), self.svg)

    def test_no_counterpart_and_no_physical_size(self):
        self.assertEqual(style.inferred_scope("fig2", ["g", "h", "i"]), "2:GHI")
        self.assertEqual(style.inspect_style(self.svg)["status"], "unverified")
        with self.assertRaises(ValueError):
            style.publication_check(self.svg, None, Snapshot([]))
        invalid = self.svg.replace(b"136mm", b"136px")
        self.assertIn("reason", style.inspect_style(invalid))
        self.assertEqual(style.inspect_style(self.svg, "2:invalid!")["status"], "unverified")

    def test_matching_record_and_stale_legend(self):
        folder = self.root / "docs/paper/figures/figure-02"
        folder.mkdir(parents=True)
        record = folder / "freeze.json"
        record.write_text(json.dumps(dict(figure_id="fig2", panel_ids=["G", "H", "I"],
                                          exports=[self.paths["svg"], self.paths["legend"]])))
        group = dict(panel_ids=["G", "H", "I"], artwork=self.paths["svg"],
                     legend=self.paths["legend"],
                     freeze_manifest=dict(path=str(record), sha256=sha(record.read_bytes())))
        state = dict(figure_id="fig2", december_as_assembled_panel_freezes=dict(panel_groups=[group]))
        (folder / "current-state.json").write_text(json.dumps(state))
        with patch.object(style, "ROOT", self.root), patch.object(
                style, "resolve_artifact", side_effect=lambda path, **kwargs: Path(path)):
            self.assertEqual(style.reference("2:G", Snapshot([]))["svg"], self.paths["svg"])
            with self.assertRaisesRegex(ValueError, "unique"):
                style.reference("2:D", Snapshot([]))
            self.legend.write_text("Unrelated legend")
            group["legend"]["sha256"] = sha(self.legend.read_bytes())
            (folder / "current-state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "same frozen export"):
                style.reference("2:G", Snapshot([]))
            self.legend.write_text("Stale")
            with self.assertRaisesRegex(ValueError, "Stale legend"):
                style.reference("2:G", Snapshot([]))

    def test_preview_includes_saved_pair_and_manifest(self):
        dest = self.root / "proof"
        with patch.object(style, "reference", return_value=self.paths):
            path = style.write_preview(self.svg, "Legend", dest, inputs=[], command="test",
                                       style_reference="2:G")
        data = json.loads(path.read_bytes())
        self.assertEqual(data["style_review"]["svg_sha256"], sha((dest / "preview.svg").read_bytes()))
        for item in data["artifacts"]:
            self.assertEqual(item["sha256"], sha((dest / item["path"]).read_bytes()))
        self.assertIn(b"Compare at final size", (dest / "preview.html").read_bytes())
        with self.assertRaises(FileExistsError):
            style.write_preview(self.svg, "Legend", dest, inputs=[], command="test")

    def test_publication_keeps_original_ticket_and_records_review(self):
        helper = presentation.PresentationEditTests()
        state, ticket, _ = helper.selected(self.root)
        original = ticket.read_bytes()
        candidate, evidence = helper.candidate(self.root)
        options = dict(candidate_svg=candidate, layout_evidence=evidence,
                       changes=[dict(element_id="label", text=True)], visual_review="Fixture")
        with self.assertRaisesRegex(ValueError, "Frozen style"):
            build_legend_review.publish_presentation(state, ticket, **options)
        with patch.object(style, "reference", return_value=self.paths):
            build_legend_review.publish_presentation(state, ticket, style_reference="2:G", **options)
        self.assertEqual(original, ticket.read_bytes())
        edited = json.loads(state.read_bytes())["draft"]["verification"]["presentation_edit"]
        self.assertEqual(edited["visual_review"]["style_review"]["svg_sha256"], sha(candidate.read_bytes()))
