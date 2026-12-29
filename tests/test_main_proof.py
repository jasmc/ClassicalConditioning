"""Synthetic display checks independent of the external paper library."""
import re
import unittest
from xml.etree import ElementTree as ET

import pandas as pd

from scripts.paper.shared import main_proof


class ProofMapping(unittest.TestCase):
    def setUp(self):
        rows, panels = [], []
        for i, cs in enumerate((10, 17, 63, 66, 93)):
            name = f"edit-E-trial-{cs}"
            y0 = 90 + 85 * i
            samples = [(-20, -0.5), (-19, 0), (0, 5.5)]
            rows.extend((cs, x, value) for x, value in samples)
            panels.append(
                f'<clipPath id="{name}-clip"><rect y="{y0-60}" height="60"/></clipPath>'
                f'<text id="{name}__ytick_0-label">0</text>'
                f'<text id="{name}__ytick_1-label">2.5</text>'
                f'<text id="{name}__ytick_2-label">5</text>'
                f'<path id="{name}-trace" data-fish="20230419_10" transform="scale(1)" '
                f'd="M260,{y0+6} L271.25,{y0} M485,{y0-66}"/>')
        self.svg = ('<svg xmlns="http://www.w3.org/2000/svg"><g id="panel-E">'
                    + "".join(panels) + '</g><g id="strip"/></svg>').encode()
        self.frame = pd.DataFrame(rows, columns=["acquisition_trial", "cs_relative_s", "scaled_vigor"])

    def test_signed_remap_preserves_gaps_and_unrelated_art(self):
        root = ET.fromstring(main_proof.signed(self.svg, self.frame))
        self.assertEqual(len(root.findall(".//{*}line")), 5)
        self.assertIsNotNone(root.find(".//*[@id='strip']"))
        self.assertEqual([el.text for el in root.findall(".//{*}text")], ["−1", "2.5", "6"] * 5)
        for i, path in enumerate(root.findall(".//{*}path")):
            parts = re.findall(r"([ML][.0-9]+),([.0-9]+)", path.get("d"))
            self.assertEqual([p[0] for p in parts], ["M260", "L271.25", "M485"])
            for (_, y), expected in zip(parts, (-0.5, 0, 5.5), strict=True):
                self.assertAlmostEqual((90 + i*85 - float(y)) * 7 / 60 - 1, expected)

    def test_mismatch_stops_before_render(self):
        with self.assertRaisesRegex(ValueError, "Changed example"):
            main_proof.signed(self.svg.replace(b"20230419_10", b"other"), self.frame)
        with self.assertRaisesRegex(ValueError, "Changed path topology"):
            main_proof.signed(self.svg, self.frame.iloc[1:])
        with self.assertRaises(AssertionError):
            main_proof.signed(self.svg, self.frame.assign(scaled_vigor=2))

    def test_trial_key_is_additive(self):
        svg = main_proof.key(self.svg)
        self.assertTrue(svg.startswith(self.svg[:-6]))
        note = ET.fromstring(svg).find(".//*[@id='trial-gap-key']/{*}text")
        self.assertIn("group gap excludes zero", note.text)
