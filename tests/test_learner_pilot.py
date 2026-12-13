import hashlib

import unittest
from unittest.mock import Mock

import pandas as pd

from scripts.paper.figure_03 import learner_pilot as pilot


def calls():
    return pd.DataFrame({
        "fish": ["a", "b", "c"],
        "repeat_assessable": [True, True, False],
        "median_assessable": [True, True, False],
        "repeat_reason": ["flagged", "inconclusive", "outside processed pool"],
        "repeat_flag": [True, False, False],
        "median_flag": [False, True, False],
    })


class TestLearnerPilot(unittest.TestCase):
    def test_common_denominator_and_disagreements(self):
        result = pilot.summary(calls())
        assert result["inventory"] == 3 and result["assessable"] == 2
        assert result["unavailable"] == {"outside processed pool": 1}
        assert result["repeat"]["rate"] == 0.5
        assert result["median"]["ids"] == ["b"]
        assert result["disagreements"] == ["a", "b"]


    def test_no_assessable_fish(self):
        result = pilot.summary(calls().tail(1))
        assert result["repeat"]["rate"] is None
        assert result["median"]["nominal_95"] is None

    def test_pseudoreplication(self):
        duplicated = pd.concat([calls(), calls().head(1)])
        with self.assertRaisesRegex(ValueError, "repeated fish"):
            pilot.summary(duplicated)

    def test_two_large_drops_and_missing_observations(self):
        cases = pilot.study.edge_checks()
        self.assertFalse(cases["two_observed"]["eligible"])
        self.assertEqual(cases["two_strong"]["median"], 0)
        self.assertGreater(cases["two_strong"]["repeat_score"], 0)


    def test_different_coverage_rejected(self):
        data = calls()
        data.loc[0, "median_assessable"] = False
        with self.assertRaisesRegex(ValueError, "common denominator"):
            pilot.summary(data)


    def test_digest_check_allows_line_endings_only_for_source(self):
        source = Mock()
        expected = hashlib.sha256(b"example\n").hexdigest()
        source.read_bytes.return_value = (b"example\r\n")
        pilot.verify(source, expected, source=True)
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            pilot.verify(source, expected)
        source.read_bytes.return_value = (b"changed\n")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            pilot.verify(source, expected, source=True)


    @unittest.skipUnless((pilot.DEFAULT_DATA / pilot.PACKAGE).is_dir(), reason="Delay evidence offline")
    def test_pinned_replay(self):
        result = pilot.replay(pilot.DEFAULT_DATA)
        primary = result["thresholds"]["pre_mad"]
        assert primary["Delay"]["assessable"] == 10
        assert primary["Control"]["assessable"] == 8
        assert primary["Delay"]["disagreements"] == ["20221118_04"]
        assert primary["Control"]["repeat"]["ids"] == ["20221122_05"]
        assert result["thresholds"]["20pct"]["Control"]["median"]["count"] == 0
        assert result["threshold_switches"]["Delay"]["repeat"] == ["20221115_04"]
