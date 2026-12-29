"""Synthetic checks of exploratory imaging readers, with no raw files required."""

from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import unittest

from scripts.reviews.imaging_blanking import check_rate, dark_intervals, edge_offsets
from scripts.reviews.imaging_feedback import read_returns, regular_blocks
from scripts.reviews.imaging_visits import match_depth


def feedback(values):
    start = datetime(2024, 4, 1, 23, 59, 59, 995000)
    return b"\t\t\r\n" + b"".join(
        f"{start + timedelta(milliseconds=i):%d/%m/%Y  %H:%M:%S,%f}\t{v}\t0\r\n\t\t\r\n".encode()
        for i, v in enumerate(values)
    )


class AcquisitionReviewTests(unittest.TestCase):
    def test_galvo_crossing_at_chunk_boundaries(self):
        for chunk in [1, 73, 147, 256, 4096]:
            with self.subTest(chunk=chunk):
                self.check_chunk(chunk)

    def check_chunk(self, chunk):
        buf = feedback((["-1,2"] * 5 + ["1,1"] * 5) * 3)
        path = Mock()
        path.open.return_value = BytesIO(buf)
        out = read_returns(path, chunk_bytes=chunk)
        path.open.assert_called_once_with("rb")
        assert out["sha256"] == sha256(buf).hexdigest()
        assert out["count"] == 30
        np.testing.assert_array_equal(out["sample"], [5, 15, 25])
        np.testing.assert_array_equal(out["ms"], [5, 15, 25])

    def test_invalid_feedback(self):
        path = Mock()
        path.open.return_value = BytesIO(feedback([" -1,2", "1,1"]))
        with self.assertRaisesRegex(ValueError, "unpadded"):
            read_returns(path)
        for kwargs in ({"flank": 0.1}, {"chunk_bytes": 0}, {"amplitude": np.nan}):
            with self.assertRaises(ValueError):
                read_returns(path, **kwargs)

    def test_separate_short_runs(self):
        blocks = regular_blocks([100, 800, 1300, 1801, 3300], 500)
        assert [b.tolist() for b in blocks] == [[0], [1, 2, 3], [4]]
        assert regular_blocks([], 500) == []
        for times in ([1, 1], [3, 2], [np.nan], [[1]]):
            with self.assertRaises(ValueError):
                regular_blocks(times, 500)
        with self.assertRaises(ValueError):
            regular_blocks([], np.inf)

    def test_gates_in_time_units(self):
        for height in [100, 400]:
            with self.subTest(height=height):
                self.check_gate(height)

    def check_gate(self, height):
        x = np.full((6, height), 220)
        x[1:4] = 100
        x[2, :height // 10] = 300
        assert dark_intervals(x, 8, 500) == [(9, 12, True)]
        assert dark_intervals(x[1:], 9, 500) == [(9, 12, False)]
        assert dark_intervals(x, 8, 200) == []
        assert dark_intervals(x, 8, 500, threshold=100) == []

    def test_phase_shift_changes_offset_without_changing_rate(self):
        t = np.arange(20) * 500
        edges = np.array([[4.5, 7.5], [12, 15]])
        pulse = np.array([[1700, 1750], [5400, 5450]])
        a = edge_offsets(edges, t, 2, pulse)
        b = edge_offsets(edges, t, 3, pulse)
        np.testing.assert_allclose(a - b, 500)
        assert np.isnan(edge_offsets(edges, t, 5, pulse)[0, 0])
        x = np.arange(9) / 3
        y = np.array([-450, 1000]) - x[:, None] * 45
        fit = check_rate(x, y, reference_ms_h=-49)
        self.assertAlmostEqual(fit["rate_ms_h"], -45)
        np.testing.assert_allclose(fit["linear_errors_ms"], 0, atol=1e-10)
        assert min(fit["constant_errors_ms"]) < -50
        y[-1] += 150
        self.assertAlmostEqual(check_rate(x, y, reference_ms_h=-49)["early_rate_ms_h"], -45)

    def test_image_matching_uses_no_protocol_or_event_labels(self):
        stack = np.random.default_rng(59).normal(size=(8, 48, 65))
        images = np.roll(stack[[6, 0, 3]], (2, -3), (1, 2))
        scores, shifts = match_depth(images, stack, radius=5, chunk=2)
        np.testing.assert_array_equal(scores.argmax(axis=1), [6, 0, 3])
        np.testing.assert_array_equal(shifts[np.arange(3), [6, 0, 3]], [[2, -3]] * 3)
        with self.assertRaisesRegex(ValueError, "contrast"):
            match_depth(images * 0, stack)
