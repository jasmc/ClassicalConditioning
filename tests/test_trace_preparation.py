from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.workflows.trace import prepare_runs as trace


def write_triplet(root: Path, stem: str) -> None:
    (root / f"{stem}_cam.txt").write_text("camera\n")
    (root / f"{stem}_mp tail tracking.txt").write_text("tracking\n")
    events = []
    for index in range(94):
        start = 1_000_000 + index * 100_000
        events.append((start, f"Cycle {start} {start + 10_000}"))
        if (index < 79 and index not in {24, 38, 52, 58}) or index in {79, 80, 81, 82}:
            us = start + 13_000
            events.append((us, f"Reinforcer {us} {us + 50}"))
    lines = ["Type Beg End"] + [event for _, event in sorted(events)]
    (root / f"{stem}_stim control.txt").write_text("\n".join(lines) + "\n")


class TracePreparationTests(unittest.TestCase):
    def test_rejects_unverified_raw_and_wrong_project_before_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary).resolve()
            project = raw / "configs"
            with self.assertRaises(ValueError):
                trace.prepare(raw, project)
            with patch.object(trace.work, "check_acquisition", return_value=raw), \
                    patch.object(trace.work, "inspect_pc", side_effect=ValueError("wrong destination")):
                with self.assertRaisesRegex(ValueError, "wrong destination"):
                    trace.prepare(raw, project)
            self.assertFalse(project.exists())

    def test_includes_all_complete_fish_then_blocks_incomplete_addition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, digested, configs = (root / name for name in ("raw", "digested", "configs"))
            raw.mkdir()
            digested.mkdir()
            write_triplet(raw, "20230301_01_trace_blue")
            write_triplet(raw, "20230301_02_control_black")

            tracked = configs / "all3sTrace-full-windows.json"
            configs.mkdir()
            tracked.write_bytes(b"manual")
            project = digested / "all3sTrace-full-v2"
            ready = trace._prepare_triplets(raw, project)
            self.assertEqual(ready["status"], "ready")
            config_path = Path(ready["config_path"])
            self.assertEqual(config_path.parent.parent, project / "Metadata/preflight")
            config = json.loads(config_path.read_text())
            self.assertEqual(config["recording_ids"], ["20230301_01", "20230301_02"])
            self.assertFalse(config["continue_on_error"])
            self.assertEqual(config["analysis_id"], "all3sTrace-full")
            self.assertEqual(config["assessment_metric"], "legacy_distal_angular_speed")
            self.assertNotIn("run_inventory", config)

            (raw / "20230301_03_trace_green_cam.txt").write_text("camera\n")
            with self.assertRaisesRegex(RuntimeError, "20230301_03"):
                trace._prepare_triplets(raw, project)
            self.assertEqual(tracked.read_bytes(), b"manual")
            self.assertEqual(json.loads(config_path.read_text()), config)
            blocked, = [p for p in config_path.parent.parent.iterdir() if p != config_path.parent]
            self.assertFalse((blocked / config_path.name).exists())
            report = json.loads((blocked / "trace-preflight.json").read_text())
            self.assertEqual(report["status"], "blocked")

            partial = trace._prepare_triplets(raw, project, allow_incomplete=True)
            self.assertNotEqual(partial["config_path"], str(config_path))
            self.assertEqual(partial["status"], "ready_partial")
            self.assertEqual(partial["selected_recording_ids"], ["20230301_01", "20230301_02"])
            self.assertEqual(partial["incomplete"][0]["recording_id"], "20230301_03")
            self.assertEqual(json.loads(Path(partial["config_path"]).read_text())["recording_ids"],
                             ["20230301_01", "20230301_02"])


if __name__ == "__main__":
    unittest.main()
