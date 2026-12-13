"""Behavior checks for Plan 19. Real-package tests skip only when the store is absent."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.reviews import evidence as ev
from scripts.reviews import figure2_evidence as fig
from scripts.reviews.publication_hook import handle
from scripts.paper.figure_03.delay_expression_summary import publish_summary


class GraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.nodes = {}
        for key, parents in (("data", ()), ("analysis", ("data",)), ("plot", ("analysis",)),
                             ("claim", ("analysis",)), ("other", ())):
            path = self.root / key
            path.write_text(key)
            self.nodes[key] = ev.Binding(path, ev.digest(path), parents)

    def test_change_propagates_only_to_consumers(self):
        ev.require_matches(ev.check_graph(self.nodes))
        self.nodes["data"].path.write_text("changed")
        results = ev.check_graph(self.nodes, ["data"])
        self.assertEqual(results["data"]["status"], "stale")
        self.assertEqual(results["claim"]["status"], "blocked")
        self.assertEqual(results["plot"]["causes"], ["analysis"])
        self.assertNotIn("other", results)
        ev.require_matches(ev.check_graph(self.nodes, ["other"]))
        with self.assertRaises(ValueError):
            ev.require_matches(results)

    def test_missing_storage_and_invalid_graph(self):
        self.nodes["data"].path.unlink()
        checks = ev.check_graph(self.nodes)
        self.assertEqual(checks["data"]["status"], "unavailable")
        self.assertEqual(checks["other"]["status"], "matched")
        for bad in ["missing", "plot"]:
            self.nodes["analysis"] = ev.Binding(self.root / "analysis", "", (bad,))
            with self.assertRaises(ValueError):
                ev.check_graph(self.nodes)

    def test_legend_does_not_invalidate_science(self):
        manifest = {"inputs_and_sources": {"data": "unused"},
                    "files": {"Legend.md": "", "Figure-2.svg": "", "Figure-2.html": "", "trial.csv": ""}}
        nodes = ev.package_nodes(self.root, manifest)
        result = ev.check_graph(nodes, ["Legend.md"])
        self.assertIn("Figure-2.html", result)
        self.assertNotIn("Legend.md", nodes["trial.csv"].needs)
        self.assertNotIn("Legend.md", nodes["Figure-2.svg"].needs)
        self.assertIn("trial.csv", nodes["Figure-2.svg"].needs)
        with self.assertRaises(ValueError):
            ev.package_nodes(self.root, dict(manifest, files={"../outside": ""}))

    def test_missing_execution_and_wrong_measure(self):
        files = {k: "" for k in ("verification.json", "roster.csv", "Legend.md", "Figure-2.html",
                                "build_event_window_candidate.py",
                                *(s + "/observed-trajectory.csv" for s in fig.ASSAYS.values()))}
        with self.assertRaisesRegex(ValueError, "primary outcome"):
            fig.check_record(self.root, {"primary_outcome": "ratio", "files": files})
        with self.assertRaises(FileNotFoundError):
            fig.check_record(self.root, {"primary_outcome":
                "response minus baseline median(log positive within-bout angular speed)", "files": files})
        report = self.root / "verification.json"
        report.write_text(json.dumps({"assays": {"Delay": {
            "observed_and_raw_gap_independently_recomputed": True, "successful_refits": 949}}}))
        files[report.name] = ev.digest(report)
        fit = self.root / "delay/trial-fit.json"
        fit.parent.mkdir()
        fit.write_text(json.dumps({"model_refits_succeeded": 949}))
        files["delay/trial-fit.json"] = ev.digest(fit)
        with self.assertRaisesRegex(ValueError, "model diagnostics"):
            fig.check_record(self.root, {"primary_outcome":
                "response minus baseline median(log positive within-bout angular speed)", "files": files})

    def test_self_consistent_candidate_cannot_substitute_a_different_ledger(self):
        from scripts.paper.figure_02.assembly.replay_event_windows import PARENT_LOCK_SHA256
        parent = self.root / "version-lock.json"
        windows = self.root / "window-outcomes.parquet"
        ledger = self.root / "manifest.json"
        windows.write_bytes(b"first")
        ledger.write_text(json.dumps(dict(version="cs-us-event-windows-20261207-v1",
                              command=["finalize"], files={windows.name: ev.digest(windows)},
                              inputs={str(parent): PARENT_LOCK_SHA256})))
        inputs = {str(parent): PARENT_LOCK_SHA256, str(windows): ev.digest(windows), str(ledger): ev.digest(ledger)}
        manifest = {"inputs_and_sources": inputs}
        self.assertEqual(fig.ledger_sources(manifest), (parent, windows))
        windows.write_bytes(b"replacement")
        inputs[str(windows)] = ev.digest(windows)
        with self.assertRaisesRegex(ValueError, "Ledger"):
            fig.ledger_sources(manifest)
        del inputs[str(ledger)]
        with self.assertRaises(ValueError):
            fig.ledger_sources(manifest)

    def test_summary_receipt_only_after_component_check(self):
        stage = self.root / "stage"
        stage.mkdir()
        csv = stage / "fish.csv"
        csv.write_text("synthetic")
        (stage / "manifest.json").write_text(json.dumps({"files": {csv.name: ev.digest(csv)}}))
        component = self.root / "component.json"
        component.write_text(json.dumps({"files": {"data": ev.digest(self.root / "data")}}))
        with patch("os.environ.get", return_value="synthetic"), patch("subprocess.run") as receipt:
            with self.assertRaisesRegex(ValueError, "Component changed"):
                publish_summary(stage, self.root, {component.name: "wrong"})
            self.assertFalse((self.root / "manifest.json").exists())
            receipt.assert_not_called()
            publish_summary(stage, self.root, {component.name: ev.digest(component)})
            self.assertTrue((self.root / "manifest.json").exists())
            receipt.assert_called_once()

    def test_nonpublication_hooks_are_advisory(self):
        self.assertEqual(handle({"hook_event_name": "Stop"}), {})
        self.assertEqual(handle({"session_id": "test", "hook_event_name": "PostToolUse",
                                 "tool_response": "just a display"}), {})


class ComputationTests(unittest.TestCase):
    def test_failed_attempt_does_not_hide_final_fit_status(self):
        failed = dict(optimizer="first", diagnostic_status="failed", converged=False, singular=False)
        passed = dict(optimizer="retry", diagnostic_status="ok", converged=True, singular=False)
        fit = dict(phase_model=[failed, passed], model_refits_succeeded=999, model_refits_attempted=999)
        self.assertEqual(len(fig.check_fit(fit)), 2)
        for attempts in ([failed], [passed, failed], [dict(passed, singular=True)], []):
            with self.assertRaises(ValueError):
                fig.check_fit(dict(fit, phase_model=attempts))

    def test_undefined_trials_and_misleading_name(self):
        data = pd.DataFrame({"fish_id": ["a"] * 15,
                             "acquisition_cs": [x + i for x in (10, 65, 90) for i in range(5)],
                             "delta": [-2., 0., -1., None, None] * 2 + [1., 1., None, None, None]})
        saved = pd.DataFrame({"fish_id": ["a"] * 3, "Selected block": ["PT", "ET", "LT"],
                              "eligible_log_trials": [3, 3, 2], "Eligible": [True, True, False],
                              fig.VALUE: [-1., -1., None]})
        fig.compare_blocks(data, saved)
        saved.loc[0, fig.VALUE] = 0.5
        with self.assertRaises(AssertionError):
            fig.compare_blocks(data, saved)
        saved.loc[0, "eligible_log_trials"] = 5
        with self.assertRaisesRegex(ValueError, "coverage"):
            fig.compare_blocks(data, saved)

    def test_failure_does_not_promote(self):
        with patch.object(fig, "assess", side_effect=ValueError("no run")), \
                patch("sys.argv", ["evidence", "verify", "figure2"]), patch("builtins.print") as output:
            self.assertEqual(ev.main(), 1)
        result = json.loads(output.call_args.args[0])
        self.assertFalse(result["release_ready"])
        self.assertEqual(result["status"], "insufficient evidence")

    @unittest.skipUnless(Path("F:/Analysis + Paper/ClassicalConditioning Outputs").is_dir(), "PC only")
    def test_real_recipe_and_wrong_claim(self):
        for measure, status in (("log-difference", "supported"), ("arithmetic-ratio", "contradicted")):
            out = {}
            fig.assess(out, "verify", None, measure)
            self.assertEqual(out["status"], status)
            self.assertEqual(set(out["coverage"]), set(fig.ASSAYS))
            self.assertTrue(all(x["group_trial_rows"] == 180 for x in out["coverage"].values()))
