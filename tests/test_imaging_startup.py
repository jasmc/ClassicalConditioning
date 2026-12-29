"""Boundaries and regression checks for the top recording startup comparison."""
from io import StringIO
import unittest

import numpy as np

from classical_conditioning.reviews.imaging_startup import (
    gate_check, page_candidates, read_trace, replay, returns, supported_id,
)


class StartupTest(unittest.TestCase):
    def test_irregular_clock_rejected(self):
        def sample(fraction):
            return f"10/09/2024  14:28:05,{fraction}169\t0,5\t-0,1\n"
        for end in ("", sample(288), sample(290)):
            with self.assertRaises(ValueError):
                read_trace(StringIO(sample(288)+end), 2)
        _, a, b = read_trace(StringIO(sample(288)+"\n"+sample(289)), 2)
        np.testing.assert_array_equal(a,[.5,.5])
        np.testing.assert_array_equal(b,[-.1,-.1])

    def test_strong_returns_require_both_flanks(self):
        np.testing.assert_array_equal(returns(np.array([-1]*3+[0]+[1]*3)), [3])
        self.assertEqual(len(returns(np.array([-.3]*3+[0]+[1]*3))), 0)

    def test_legacy_float_selects_different_anchor(self):
        start = int(np.datetime64("2024-09-10T14:28:05.288169","ns").astype("int64"))
        strict = np.array([2402,2901,3402,3898,4398,4896,5395,5893,6394,6891,7390,7888])
        # Pad with the same median as the measured train.
        strict = np.r_[strict, strict[-1]+499*np.arange(1,151)]
        old, n = replay(strict,407,start)
        new, m = replay(strict,407)
        self.assertEqual((n,old[0],old[n]),(9,405,4896))
        self.assertEqual((m,new[0],new[m]),(4,406,2402))
        self.assertEqual(len(old),len(new))
        with self.assertRaises(ValueError):
            replay(np.array([1000,1498,1997]),0)

    def test_no_interpolated_pages_or_final_overflow(self):
        ret = np.array([1903,2401,2900])
        np.testing.assert_equal(page_candidates(6,ret,4,407), [407,np.nan,np.nan,*ret])
        np.testing.assert_equal(page_candidates(6,ret,5), [np.nan]*4+[1903,2401])
        np.testing.assert_equal(page_candidates(7,ret,4,407)[-1],np.nan)
        with self.assertRaises(ValueError):
            page_candidates(6,ret[::-1],4,407)

    def test_no_extrapolation(self):
        fit = dict(first_native=11, last_native=13, interval_ms=2.)
        np.testing.assert_equal(supported_id([np.nan,-.01,0,1,2,4,4.1],fit),
                                [np.nan,np.nan,11,12,12,13,np.nan])

    def test_exact_capture_and_next_float(self):
        fit = dict(first_native=11, last_native=23, interval_ms=1.4233802868073804)
        boundary = 7*fit["interval_ms"]
        times = [np.nextafter(boundary,0), boundary, np.nextafter(boundary,np.inf)]
        np.testing.assert_equal(supported_id(times,fit),[18,18,19])

    def test_drift_alone_cannot_choose_origin(self):
        ret = np.arange(30)*500
        pulses = np.arange(5)[:,None]*2000+np.array([2000,2050])
        estimated = pulses+np.array([-750,750])-np.arange(5)[:,None]
        edges = 4+estimated/500
        for first in (4,5):
            _, stats = gate_check(edges,pulses,ret,first)
            self.assertEqual(stats["bracketed"],5)
            self.assertAlmostEqual(stats["slope_ms_h"],-1800)
            self.assertLess(stats["prediction_mae_ms"],1e-8)
        for wrong in (edges[:-1], edges[::-1], edges+30):
            with self.assertRaises(ValueError):
                gate_check(wrong,pulses,ret,4)
