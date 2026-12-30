"""Synthetic checks for the one-cue comparison."""
import unittest
import numpy as np

from classical_conditioning.reviews.imaging_cue_trace import (
    archived_pages, decode, legacy_filter, page_time, selected_pairs, span,
)
from scripts.reviews.imaging_cue_coverage import cue_support, gate_mask, page_intervals


class CueTraceTest(unittest.TestCase):
    def test_select_by_time_and_archived_key(self):
        full, stored = selected_pairs([(1,5),(10,15),(21,26)],[(0,1),(3,4),(12,14),(26,27)],[3,2])
        self.assertEqual(full, [(1,2),(2,3)])
        self.assertEqual(stored, [(2,3)])

    def test_refuse_ambiguous_pairs(self):
        for pulses,ids in [([(2,4),(5,7)],[1]), ([(3,4)],[1,1]), ([(6,10)],[1,2])]:
            with self.assertRaises(ValueError):
                selected_pairs([(1,8),(9,14)],pulses,ids)

    def test_historical_clock_needs_contiguous_subsequence(self):
        np.testing.assert_equal(archived_pages([400,900],[0,400,900,1400]),[2,3])
        for x in ([400,1400],[400,400],[900,1401]):
            with self.assertRaises(ValueError):
                archived_pages(x,[0,400,900,1400])

    def test_decoding_preserves_header_and_stride(self):
        block = b"".join(bytes(148)+np.asarray([60,61,62,a,a+1,a+2,a+3],dtype=">u2").tobytes()
                         for a in (1,5))
        np.testing.assert_equal(decode(block,2,2),np.arange(1,9).reshape(2,2,2))
        np.testing.assert_equal(decode(block,2,2,156)[:,1,1],[1,5])
        with self.assertRaises(ValueError):
            decode(block[:-1],2,2)

    def test_no_temporal_smoothing(self):
        raw = np.zeros((3,7,7))
        raw[1,:,3:] = 10
        raw[1,3,4] = 100
        x = legacy_filter(raw)
        self.assertEqual(x[1,3,4],10)
        self.assertEqual(x[[0,2]].max(),0)

    def test_same_pages_different_times(self):
        clocks = [page_intervals(np.arange(9)*500.,i,10,0.,0.) for i in (2,3)]
        mask = gate_mask(10,[(6.25,7.,True)])
        s = cue_support(clocks,(0.,2500.),(0.,3000.),mask)
        self.assertEqual(s["common"],[3,4,5,6])
        self.assertEqual(s["clear"],[3,4,5])
        self.assertEqual([span(s["clear"],*c) for c in clocks],[[500.,2000.],[0.,1500.]])
        self.assertEqual(page_time(6.25,*clocks[0]),2125)
        with self.assertRaises(ValueError):
            span([3,5],*clocks[0])
        with self.assertRaises(ValueError):
            page_time(1.5,*clocks[0])
