from __future__ import annotations

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt

from classical_conditioning.figures.presentation_profiles import ROOT, load_presentation_profile, main
from classical_conditioning.figures.theme import (
    DEFAULT_THEME, add_stimulus_window, apply_theme, get_theme, style_axes,
)


class PresentationProfileTests(unittest.TestCase):
    def test_one_loaded_snapshot_is_reused_without_another_file_read(self) -> None:
        profile = load_presentation_profile()
        with mpl.rc_context(), patch(
            "classical_conditioning.figures.presentation_profiles.load_presentation_profile",
            side_effect=AssertionError("Profile was loaded twice"),
        ), patch("classical_conditioning.figures.theme.fontManager.ttflist", [SimpleNamespace(name="Arial")]):
            expected = get_theme(profile=profile)
            self.assertEqual(apply_theme(profile=profile), expected)
            self.assertEqual(mpl.rcParams["axes.titlelocation"], "center")

    def test_conflicting_theme_and_profile_fail_without_mutating_rcparams(self) -> None:
        with mpl.rc_context():
            before = dict(mpl.rcParams)
            with self.assertRaisesRegex(ValueError, "either theme or profile"):
                apply_theme(DEFAULT_THEME, profile="nature-main")
            self.assertEqual(dict(mpl.rcParams), before)

    def test_profile_restores_existing_axes_style_without_changing_science(self) -> None:
        theme = get_theme(profile=load_presentation_profile())
        with mpl.rc_context():
            apply_theme()
            figure, axis = plt.subplots()
            try:
                line, = axis.plot([0, 1], [2, 3])
                axis.set(xlim=(-.2, 1.2), ylim=(1.5, 3.5))
                axis.set_xticks([0, .5, 1]); axis.set_yticks([2, 3])
                before = (axis.get_xlim(), axis.get_ylim(), tuple(axis.get_xticks()), tuple(axis.get_yticks()))
                axis.tick_params(colors="red", labelsize=12)
                for text in [axis.xaxis.label, axis.yaxis.label, *axis.get_xticklabels(), *axis.get_yticklabels()]:
                    text.set(fontfamily="monospace", fontstyle="italic", fontweight="bold", color="red")
                for spine in axis.spines.values():
                    spine.set(linewidth=2, color="red")
                with patch("classical_conditioning.figures.theme.fontManager.ttflist", [SimpleNamespace(name="Arial")]):
                    style_axes(axis, theme=theme, xlabel="Time (s)", ylabel="Activity")
                after = (axis.get_xlim(), axis.get_ylim(), tuple(axis.get_xticks()), tuple(axis.get_yticks()))
                self.assertEqual(after, before)
                self.assertEqual(tuple(line.get_ydata()), (2, 3))
                for spine in (axis.spines["left"], axis.spines["bottom"]):
                    self.assertEqual(spine.get_linewidth(), .5)
                    self.assertEqual(spine.get_edgecolor(), (0., 0., 0., 1.))
                for text in [axis.xaxis.label, axis.yaxis.label, *axis.get_xticklabels(), *axis.get_yticklabels()]:
                    self.assertEqual(tuple(text.get_fontfamily()), ("Arial",))
                    self.assertEqual(text.get_fontstyle(), "normal")
                    self.assertEqual(text.get_fontweight(), "normal")
                    self.assertEqual(text.get_color(), "#000000")
                for tick in (*axis.xaxis.get_major_ticks(), *axis.yaxis.get_major_ticks()):
                    self.assertEqual(tick.label1.get_fontsize(), 6)
                    self.assertEqual(tick.tick1line.get_solid_capstyle(), "butt")
                self.assertEqual(axis.xaxis.label.get_fontsize(), 7)
            finally:
                plt.close(figure)

    def test_stimulus_role_style_preserves_interval_and_legacy_defaults(self) -> None:
        profile = load_presentation_profile()
        with mpl.rc_context():
            apply_theme()
            figure, axis = plt.subplots()
            try:
                for alignment, role in (("CS", "stimulus_cs_onset"), ("US", "stimulus_us_actual")):
                    span, line = add_stimulus_window(
                        axis, alignment, onset_s=.25, duration_s=.4,
                        theme=get_theme(profile=profile), gid="registered-window",
                    )
                    self.assertEqual(line.get_linewidth(), profile.contract["styles"][role]["linewidth_pt"])
                    self.assertEqual(tuple(line.get_xdata()), (.25, .25))
                    points = span.get_path().transformed(span.get_patch_transform()).vertices
                    self.assertAlmostEqual(min(points[:, 0]), .25)
                    self.assertAlmostEqual(max(points[:, 0]), .65)
                    self.assertEqual(span.get_zorder(), 0)
                    self.assertEqual(span.get_gid(), "registered-window")
                span, line = add_stimulus_window(axis, "CS")
                self.assertEqual(line.get_linewidth(), DEFAULT_THEME.lines_linewidth)
                self.assertEqual(span.get_zorder(), 3)
            finally:
                plt.close(figure)

    def test_single_role_lookup_includes_style_geometry_and_input_hashes(self) -> None:
        output = io.StringIO()
        with patch("sys.argv", ["presentation_profiles", "--role", "axis.tick"]), redirect_stdout(output):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["section"], "role")
        self.assertEqual(result["value"]["definition"]["style"], "tick")
        self.assertEqual(result["value"]["style"]["length_pt"], 2)
        self.assertEqual(result["value"]["author_geometry"]["tick_end_to_label_edge_pt"], 3)
        self.assertTrue(result["render_verification_required"])
        self.assertEqual(len(result["inputs"]), 1)

    def test_overlay_preserves_semantics_colors_and_original_bytes(self) -> None:
        path = ROOT / "configs/paper-figures/figure-elements.json"
        raw = path.read_bytes()
        original = json.loads(raw)
        resolved = load_presentation_profile()
        for key in ("roles", "plot_families", "colors"):
            self.assertEqual(resolved.contract[key], original[key])
        self.assertEqual(resolved.contract["styles"]["summary_curve"]["linewidth_pt"], 1)
        self.assertEqual(original["styles"]["summary_curve"]["linewidth_pt"], 1)
        self.assertEqual(resolved.contract["styles"]["uncertainty_band"]["alpha"], .2)
        self.assertNotIn("color_source", resolved.contract["styles"]["condition_title"])
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(resolved.inputs["configs/paper-figures/figure-elements.json"], hashlib.sha256(raw).hexdigest())
        self.assertTrue(resolved.contract["presentation_profile"]["view_only"])
        self.assertTrue(resolved.contract["presentation_profile"]["freeze_gate_integration"])

    def test_resolutions_do_not_share_mutable_data(self) -> None:
        first = load_presentation_profile()
        first.contract["styles"]["trace"]["linewidth_pt"] = 99
        self.assertEqual(load_presentation_profile().contract["styles"]["trace"]["linewidth_pt"], .6)

    def test_theme_is_explicit_and_legacy_default_is_unchanged(self) -> None:
        self.assertIs(get_theme(), DEFAULT_THEME)
        theme = get_theme(profile="nature-main")
        self.assertEqual((theme.axes_labelsize, theme.tick_labelsize), (7, 6))
        self.assertEqual(theme.font_sans_serif, ("Arial",))
        with mpl.rc_context():
            apply_theme()
            self.assertEqual(mpl.rcParams["font.sans-serif"], ["DejaVu Sans"])
            self.assertEqual(mpl.rcParams["axes.labelsize"], 8)
            mpl.rcParams["font.style"] = "italic"
            mpl.rcParams["font.weight"] = "bold"
            mpl.rcParams["text.color"] = "red"
            mpl.rcParams["xtick.color"] = "red"
            mpl.rcParams["ytick.labelcolor"] = "red"
            with patch("classical_conditioning.figures.theme.fontManager.ttflist", [SimpleNamespace(name="Arial")]):
                apply_theme(theme)
            self.assertEqual(mpl.rcParams["font.sans-serif"], ["Arial"])
            self.assertEqual(mpl.rcParams["axes.labelsize"], 7)
            self.assertEqual(mpl.rcParams["xtick.labelsize"], 6)
            self.assertEqual(mpl.rcParams["font.style"], "normal")
            self.assertEqual(mpl.rcParams["font.weight"], "normal")
            self.assertEqual(mpl.rcParams["text.color"], "#000000")
            self.assertEqual(mpl.rcParams["xtick.color"], "#000000")
            self.assertEqual(mpl.rcParams["ytick.labelcolor"], "#000000")
            self.assertEqual(mpl.rcParams["pdf.fonttype"], 42)

    def test_missing_declared_font_fails_before_rcparams_mutation(self) -> None:
        with mpl.rc_context():
            before = dict(mpl.rcParams)
            with patch("classical_conditioning.figures.theme.fontManager.ttflist", [SimpleNamespace(name="DejaVu Sans")]):
                with self.assertRaisesRegex(RuntimeError, "Declared figure font"):
                    apply_theme(get_theme(profile="nature-main"))
            self.assertEqual(dict(mpl.rcParams), before)

    def test_invalid_profile_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_presentation_profile("../../figure-elements")

    def test_invalid_contract_values_and_origins_fail_preflight(self):
        contract = json.loads((ROOT / "configs/paper-figures/figure-elements.json").read_text())
        changes = [
            ("stroke", lambda c: c["styles"]["trace"].update(linewidth_pt=2)),
            ("text", lambda c: c["styles"]["label"].update(font_size_pt=8)),
            ("style role", lambda c: c["roles"]["axis.label"].update(style="unknown")),
            ("style property", lambda c: c["styles"]["label"].update(font_sze_pt=7)),
            ("rule origin", lambda c: c["presentation"]["rules"]["journal.text"].update(origin="invented")),
            ("approval reference", lambda c: c["presentation"]["rules"]["journal.text"].update(origin="scoped-exception")),
            ("Panel letter", lambda c: c["styles"]["panel_letter"].update(font_weight="normal")),
            ("fallback", lambda c: c["typography"].update(allowed_families=["Arial", "Helvetica"])),
            ("opacity", lambda c: c["styles"]["trace"].update(alpha=2)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "configs/paper-figures"
            folder.mkdir(parents=True)
            for expected, change in changes:
                with self.subTest(expected=expected):
                    edited = copy.deepcopy(contract)
                    change(edited)
                    (folder / "figure-elements.json").write_text(json.dumps(edited))
                    with self.assertRaisesRegex(ValueError, expected):
                        load_presentation_profile(root=root)

    def test_bound_policy_changes_are_visible_in_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "configs/paper-figures"
            folder.mkdir(parents=True)
            path = folder / "figure-elements.json"
            path.write_bytes((ROOT / "configs/paper-figures/figure-elements.json").read_bytes())
            first = load_presentation_profile(root=root)
            contract = json.loads(path.read_text())
            contract["layout_frames"]["policy"]["selected_inset_mm"] = 1.5
            path.write_text(json.dumps(contract))
            second = load_presentation_profile(root=root)
            self.assertNotEqual(first.inputs, second.inputs)
            self.assertEqual(second.layout["selected_inset_mm"], 1.5)

    def test_explicit_legacy_root_preserves_original_resolved_values(self):
        legacy = ROOT / "records/figure-history/shared/contracts/2026-10-31"
        old = load_presentation_profile(root=legacy)
        current = load_presentation_profile()
        expected_roles = copy.deepcopy(old.contract["roles"])
        expected_roles["stimulus.symbol"]["artist_types"].insert(2, "SVG.line")
        expected_roles["schematic.preparation"]["artist_types"][2:2] = ["SVG.line", "SVG.polygon"]
        expected_roles["phase.label"].update(
            style="phase_label", meaning=current.contract["roles"]["phase.label"]["meaning"])
        expected_roles["schematic.translucent_layer"] = current.contract["roles"]["schematic.translucent_layer"]
        expected_roles["colorbar.ramp"] = current.contract["roles"]["colorbar.ramp"]
        expected_roles["legend.glyph"] = current.contract["roles"]["legend.glyph"]
        for role in ("annotation.display_clip", "annotation.inference_mark",
                     "annotation.within_condition_comparison", "annotation.within_condition_statistical_label"):
            expected_roles[role] = current.contract["roles"][role]
        for role in ("reference.score.zero", "phase.window.scoring"):
            expected_roles[role] = current.contract["roles"][role]
        expected_roles["summary.median"]["artist_types"].append("LineCollection")
        self.assertEqual(current.contract["roles"], expected_roles)
        expected_styles = copy.deepcopy(old.contract["styles"])
        expected_styles["phase_label"] = {key: value for key, value in expected_styles["label"].items()
                                          if key != "pad_pt"}
        expected_styles["schematic_translucent_layer"] = {"preserve_source_opacity": True}
        expected_styles["colorbar_ramp"] = {"alpha": 1.0, "edge_visible": False}
        expected_styles["legend_glyph"] = {"alpha": 1.0, "color_source": "referenced_mark"}
        expected_styles["display_clip_marker"] = {"color_source": "condition", "linewidth_pt": 0.5, "alpha": 1.0}
        expected_styles["inference_mark"] = {"color": "#000000", "linewidth_pt": 0.7, "alpha": 1.0}
        expected_styles["condition_statistical_line"] = dict(expected_styles["statistical_line"])
        del expected_styles["condition_statistical_line"]["color"]
        expected_styles["condition_statistical_line"]["color_source"] = "condition"
        expected_styles["condition_statistical_label"] = dict(expected_styles["annotation"])
        del expected_styles["condition_statistical_label"]["color"]
        expected_styles["condition_statistical_label"]["color_source"] = "condition"
        expected_styles["scoring_epoch_window"] = {
            "color": "#e5e9ec", "alpha": 1.0, "edge_visible": False, "behind_all_data": True}
        for guide in ("phase_boundary", "heatmap_phase_separator"):
            expected_styles[guide]["behind_all_data"] = True
        self.assertEqual(current.contract["styles"], expected_styles)
        for key in ("typography", "colors", "plot_families"):
            self.assertEqual(old.contract[key], current.contract[key])
        self.assertEqual(old.layout, current.layout)
        self.assertEqual(old.theme_parameters(), current.theme_parameters())
        for key, rule in old.policy['rules'].items():
            if key.startswith('journal.'):
                self.assertEqual(current.policy['rules'][key], rule)
        self.assertEqual(len(old.inputs), 3)
        self.assertEqual(len(current.inputs), 1)


if __name__ == "__main__":
    unittest.main()
