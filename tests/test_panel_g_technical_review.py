from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from classical_conditioning.analysis.inference.panel_g_followup_report import (
    followup_sections, technical_section,
)
from classical_conditioning.analysis.inference.panel_g_technical import protocol_review_flag


class TechnicalReviewTests(unittest.TestCase):
    def test_boundary_review_alone_does_not_exclude_a_fish(self):
        a={'alignment':{'protocol_events_outside_acquisition':False},
           'protocol':{'statistics':{'invalid_duration_count':0}},
           'status':'REVIEW','warnings':['camera/tracking frame ranges differ at their boundaries']}
        self.assertFalse(protocol_review_flag(a))
        a['protocol']['statistics']['invalid_duration_count']=1
        self.assertTrue(protocol_review_flag(a))
        a['protocol']['statistics']['invalid_duration_count']=0
        a['alignment']['protocol_events_outside_acquisition']=True
        self.assertTrue(protocol_review_flag(a))


class ReportDependencyTests(unittest.TestCase):
    def test_no_followup_without_optional_inputs(self):
        with patch.object(Path, "exists", return_value=False):
            self.assertEqual(followup_sections(Path("run/stages/report")), "")

    def test_changed_supplements_stop_before_rendering(self):
        root = Path("run")
        out = root / "stages/report"
        manifest = b'{"artifacts": []}'
        binding = json.dumps({
            "technical": {"directory": "technical", "manifest_sha256": sha256(manifest).hexdigest()},
            "raw_trace": {"path": "trace.json", "sha256": sha256(b"original").hexdigest()},
        })
        for changed, message in (
            ("artifact-manifest.json", "Stage manifest changed"),
            ("trace.json", "Raw protocol trace changed"),
        ):
            files = {
                "review-supplements.json": binding.encode(),
                "artifact-manifest.json": manifest,
                "trace.json": b"original",
                changed: b"changed",
            }
            with (
                self.subTest(changed=changed),
                patch.object(Path, "exists", return_value=True),
                patch.object(Path, "open", lambda path, mode: BytesIO(files[path.name])),
                patch.object(Path, "read_text", lambda path: files[path.name].decode()),
                patch.object(Path, "rglob", return_value=[]),
                patch("shutil.copyfile") as copy,
                patch("pandas.read_csv") as read,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    technical_section(out)
                read.assert_not_called()
                if changed == "artifact-manifest.json":
                    copy.assert_not_called()


if __name__=='__main__':unittest.main()
