"""Exercise catalogue rollover and receipt failures without the project data drive."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.paper.figure_01.panels_f_g_h import refresh_us_companion as build
from scripts.paper.figure_01.panels_f_g_h import verify_us_companion as verify


def guide(version):
    return f"**Fish catalogue, today** [Panel index](<../{version}/panel-fish.tsv>)"


class CompanionReceipts(unittest.TestCase):
    def test_only_reviewed_panel_indexes_are_accepted(self):
        for name in build.CATALOGUES:
            self.assertEqual(build.current_catalogue(guide(name)), build.DATA / name)
        valid = guide(next(iter(build.CATALOGUES)))
        for text in ("", guide("unreviewed") + "\nHistorical " + valid, valid + "\n" + valid):
            with self.assertRaisesRegex(ValueError, "inventory"):
                build.current_catalogue(text)

    def test_changed_review_table_blocks_reuse(self):
        current = build.DATA / next(iter(build.CATALOGUES))
        outputs = dict.fromkeys(build.FISH_TABLES, "original")
        changed = dict(outputs, **{"fish-review.tsv": "changed"})
        with patch.object(build, "current_catalogue", return_value=current), \
                patch.object(build.original, "check", side_effect=lambda path, *_: path), \
                patch.object(Path, "read_bytes", side_effect=[
                    json.dumps({"outputs": table}).encode() for table in (outputs, changed)
                ]):
            with self.assertRaisesRegex(ValueError, "fish-review.tsv"):
                build.checked_catalogue({})

    def test_historical_and_active_builders_are_both_authenticated(self):
        data = build.DATA / verify.V02
        builder = Path(build.__file__).absolute()
        saved = b"original"
        receipt = {"sources": {str(builder): hashlib.sha256(saved).hexdigest()}, "files": {}}
        raw = json.dumps(receipt).encode()
        with patch.object(Path, "open", side_effect=lambda *a, **kw: io.BytesIO(raw)), \
                patch.object(verify, "V02_MANIFEST", hashlib.sha256(raw).hexdigest()), \
                patch.object(verify.subprocess, "check_output", return_value=b"changed") as read:
            with self.assertRaisesRegex(ValueError, "historical"):
                verify.check_sources(verify.V02, data, {})
            read.return_value = saved
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify.check_sources(verify.V02, data, {})
