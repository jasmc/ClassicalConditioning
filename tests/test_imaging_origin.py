"""Synthetic tests of provisional page numbering, without anatomical data."""

import unittest
import numpy as np

from scripts.reviews.imaging_origin import propose_from_returns, propose_page


class PageCandidateTests(unittest.TestCase):
    def setUp(self):
        self.ms = np.arange(60, dtype=float)
        self.y = np.zeros(60)
        self.y[[4, 24, 34, 44]] = 1.
        self.train = [24., 34., 44.]

    def test_startup_marker_and_missing_normal_peaks(self):
        result = propose_page(self.ms, self.y, 24, self.train)
        self.assertEqual((result.peak_sample, result.first_return_page), (4, 3))
        self.assertEqual(result.peak_minus_projection_ms, 0.)

    def test_first_sweep_starts_high(self):
        self.y[:14] = 1.
        self.y[14:16] = 1.06
        p = propose_page(self.ms, self.y, 24, self.train)
        self.assertEqual((p.peak_sample, p.first_return_page), (14, 2))
        # A stricter detector can miss this real leading sweep.
        self.assertEqual(propose_page(self.ms, self.y, 24, self.train,
                                      prominence=.1).first_return_page, 1)

    def test_separate_recording_attempts(self):
        for offset in (-100, 100):
            t = self.ms.copy()
            t[:12] += offset
            p = propose_page(t, self.y, 24, self.train)
            self.assertEqual((p.segment_start_sample, p.first_return_page), (12, 1))

    def test_ambiguous_peak_or_inadequate_support(self):
        self.y[4] = 0.
        self.y[9] = 1.
        with self.assertRaisesRegex(ValueError, "unique"):
            propose_page(self.ms, self.y, 24, self.train)
        with self.assertRaisesRegex(ValueError, "continuous"):
            propose_page(self.ms[:30], self.y[:30], 24, self.train)
        with self.assertRaisesRegex(ValueError, "peak"):
            propose_page(self.ms, np.zeros(60), 24, self.train)
        with self.assertRaisesRegex(ValueError, "Irregular"):
            propose_page(self.ms, self.y, 24, [24., 34., 54.])
        with self.assertRaisesRegex(ValueError, "aligned"):
            propose_page(self.ms, self.y, 23, self.train)

    def test_multiple_attempts_in_one_segment(self):
        ms = np.arange(110.)
        signal = np.zeros(110)
        signal[[4, 14, 24, 64, 74, 84, 94, 104]] = 1.
        samples = np.array([4, 14, 24, 74, 84, 94, 104])
        with self.assertRaisesRegex(ValueError, "earlier scan"):
            propose_from_returns(ms, signal, samples, ms[samples])
        ms[55:] += 100
        result = propose_from_returns(ms, signal, samples, ms[samples])
        self.assertEqual((result.peak_sample, result.first_return_page), (64, 2))

    def test_return_train_integrity(self):
        samples = np.array([4, 24, 34, 44])
        result = propose_from_returns(self.ms, self.y, samples, self.ms[samples])
        self.assertEqual(result.first_return_page, 3)
        for times in ([4, 24, 24, 44], [4, 24, 35, 44], [3, 24, 34, 44]):
            with self.assertRaises(ValueError):
                propose_from_returns(self.ms, self.y, samples, times)
        with self.assertRaisesRegex(ValueError, "dominant"):
            propose_from_returns(self.ms, self.y, [1, 11, 21, 39, 49, 59],
                                 [1, 11, 21, 39, 49, 59])
