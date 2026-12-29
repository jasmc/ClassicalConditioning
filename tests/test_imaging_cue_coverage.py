"""Synthetic checks of exploratory cue support, independent of raw recordings."""

from hashlib import sha256
from io import BytesIO
from struct import pack_into
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.reviews.imaging_cue_coverage import (
    cue_support, gate_mask, page_intervals, read_row_maxima,
)


class CueCoverageTests(unittest.TestCase):
    def test_invert_rate_and_keep_unpaired_ends(self):
        starts, stops = page_intervals([100., 1099., 2098.], 2, 4, 100., -3600.)
        np.testing.assert_allclose(starts, [np.nan, 100., 1100., 2100.])
        np.testing.assert_allclose(stops, [100., 1100., 2100., np.nan])
        with self.assertRaises(ValueError):
            page_intervals([1., 1.], 1, 2, 1., 0.)

    def test_time_support_and_fractional_blanking(self):
        clocks = [page_intervals(np.arange(8), i, 8, 0., 0.) for i in (1, 2)]
        mask = gate_mask(8, [(2.9, 4., True), (7.5, 9., False)])
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2, 6, 7])
        result = cue_support(clocks, (0., 7.), (1., 5.), mask)
        self.assertEqual(result["common"], [3, 4, 5])
        self.assertEqual(result["clear"], [4, 5])
        self.assertEqual(result["dark"], [3])
        self.assertEqual(result["boundary"], [2, 6])
        self.assertEqual(result["support_ms"], 4.)
        none = cue_support(clocks, (8., 10.), (1., 5.), mask)
        self.assertEqual(none["common"], [])
        self.assertEqual(none["support_ms"], 0.)

    def test_stream_and_fail_on_malformed_page(self):
        header = bytearray(162)
        header[:10] = b"MM\x00*\x00\x00\x00\x08\x00\x0b"
        for slot, tag, fmt, value in [(0, 256, 4, 2), (1, 257, 4, 1),
                                     (2, 258, 3, 16 << 16), (3, 259, 3, 1 << 16),
                                     (5, 273, 4, 162), (7, 279, 4, 4)]:
            pack_into(">HHII", header, 10 + slot*12, tag, fmt, 1, value)
        data = bytearray(header[:8])
        for page in range(65):
            part = bytearray(header[8:])
            for pos, offset in [(70, 162), (106, 0), (118, 0), (134, 0)]:
                pack_into(">I", part, pos, offset + 158*page)
            data.extend(part + bytes([0, 1, 1, page]))
        window = dict(start=64, last=65, sha256=sha256(data[-316:]).hexdigest())
        path = Mock()
        path.stat.return_value.st_size = len(data)
        path.open.side_effect = lambda _: BytesIO(data)
        mx, digest = read_row_maxima(path, header, 2, 1, 65, [window])
        np.testing.assert_array_equal(mx[:, 0], np.arange(256, 321))
        self.assertEqual(digest, sha256(data).hexdigest())
        data[-158] ^= 1
        with self.assertRaisesRegex(ValueError, "page 65"):
            read_row_maxima(path, header, 2, 1, 65, [window])
