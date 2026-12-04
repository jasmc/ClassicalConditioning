import unittest

import numpy as np
import pandas as pd
from classical_conditioning.analysis.movement_state import (
    DETECTOR_COVERAGE_COLUMN,
    DETECTOR_SOURCE_COLUMN,
    confirmation_audit_table,
    confirmation_speed,
)
from classical_conditioning.analysis.raw_bout_boundaries import resolve_raw_bouts
from classical_conditioning.preprocessing.frame_clock import RAW_TAIL_ANGLE


class RawBoutBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.zeros(2500, dtype=np.int32)
        self.time = np.arange(len(self.ids), dtype=float)
        self.angle = 0.001 * np.sin(self.time)
        self.good = np.ones(len(self.ids), bool)
        self.envelope = np.zeros(len(self.ids))

    def resolve(self):
        return resolve_raw_bouts(self.angle, self.time, 1.0, self.good, self.good,
                                 self.envelope, self.ids)

    def test_confirmations_of_one_raw_swim_count_once(self):
        self.angle[1000:1040] = 0.4
        self.angle[1050:1120] = -0.5
        self.ids[1008:1032] = 1
        self.ids[1070:1100] = 2
        valid, moving, bouts, issues = self.resolve()
        np.testing.assert_array_equal(np.flatnonzero(moving), np.arange(1000,1120))
        self.assertTrue(valid.all())
        self.assertEqual(bouts.max(), 1)
        self.assertEqual(issues, {})

    def test_twenty_ms_of_quiet_separates_raw_intervals(self):
        self.ids[1005:1120] = 1
        self.angle[1000:1040] = self.angle[1060:1130] = 0.3
        _, moving, bouts, _ = self.resolve()
        self.assertFalse(moving[1040:1060].any())
        self.assertEqual(bouts.max(), 2)

    def test_confirmation_without_reference_is_unknown(self):
        self.envelope[:] = np.deg2rad(3)
        self.ids[600:700] = 1
        valid, moving, _, issues = self.resolve()
        self.assertFalse(valid[600:700].any())
        self.assertFalse(moving.any())
        self.assertEqual(issues, {"insufficient_quiet": 1})

    def test_unconfirmed_raw_bend_stays_quiet(self):
        self.angle[1000:1100] = 0.4
        valid, moving, bouts, _ = self.resolve()
        self.assertTrue(valid.all())
        self.assertFalse(moving.any())
        self.assertEqual(bouts.max(), 0)

    def test_unsupported_boundary_is_unknown(self):
        self.angle[1000:1100] = 0.4
        self.ids[1020:1080] = 1
        self.good[997] = False
        valid, moving, _, issues = self.resolve()
        self.assertFalse(valid[1000:1100].any())
        self.assertFalse(moving.any())
        self.assertEqual(issues, {"censored_interval": 1})

    def test_complete_raw_interval_survives_censored_sibling(self):
        self.angle[1000:1040] = 0.4
        self.angle[1070:1120] = -0.5
        self.ids[1010:1100] = 1
        self.good[1121] = False
        valid, moving, bouts, issues = self.resolve()
        np.testing.assert_array_equal(np.flatnonzero(moving), np.arange(1000, 1040))
        self.assertTrue(valid[1000:1040].all())
        self.assertFalse(valid[1070:1120].any())
        self.assertEqual(bouts.max(), 1)
        self.assertEqual(issues, {"censored_interval": 1})

    def test_audit_links_each_confirmation_to_the_shared_bout(self):
        self.angle[1000:1040] = 0.4
        self.angle[1050:1120] = -0.5
        self.ids[1008:1032] = 1
        self.ids[1070:1100] = 2
        self.ids[1500:1520] = 3
        audit = []
        _, _, bouts, _ = resolve_raw_bouts(
            self.angle, self.time, 1.0, self.good, self.good,
            self.envelope, self.ids, audit=audit,
        )
        table = confirmation_audit_table(np.arange(len(bouts)) + 100, self.time, bouts, audit)
        first, second, missing = table.to_pylist()
        self.assertEqual(first["confirmation_first_frame"], 1108)
        self.assertEqual(first["confirmation_last_capture_ms"], 1031)
        self.assertEqual(first["raw_first_frame"], 1100)
        self.assertEqual(second["raw_last_frame"], 1219)
        self.assertEqual(first["final_bout_id"], second["final_bout_id"])
        self.assertEqual(missing["status"], "no_raw_match")
        self.assertIsNone(missing["final_bout_id"])

    def test_even_confirmation_mean_uses_only_contiguous_native_frames(self):
        ids = np.r_[np.arange(20), np.arange(22, 42)]
        steps = np.diff(ids, prepend=ids[0])
        angles = np.arange(len(ids)) ** 2 / 1000
        coverage = np.ones(len(ids))
        coverage[30] = 0
        frames = pd.DataFrame({
            "FrameStep": steps,
            "DeltaTimeMs": steps.astype(float),
            "valid_derivative": steps == 1,
            RAW_TAIL_ANGLE: angles,
            DETECTOR_SOURCE_COLUMN: np.ones(len(ids)),
            DETECTOR_COVERAGE_COLUMN: coverage,
        })
        speed = confirmation_speed(frames, 0.5)
        self.assertEqual(np.flatnonzero(np.isfinite(speed))[0], 6)
        self.assertAlmostEqual(speed[6], angles[1:11].mean() - angles[0:10].mean())
        self.assertTrue(np.isnan(speed[16:26]).all())
        self.assertTrue(np.isnan(speed[30]))
