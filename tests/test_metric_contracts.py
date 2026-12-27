"""Synthetic contracts for shared tracking helpers and route-specific validation."""
import unittest

import numpy as np
import pandas as pd

from classical_conditioning.preprocessing import (
    candidate_metric_kernel as kernel,
    candidate_metrics_from_corrected_frames as adapter,
    corrected_frame_preprocessing as corrected,
)


class TrackingContracts(unittest.TestCase):
    routes = (kernel, corrected, adapter)

    def test_routes_share_the_fingerprinted_kernel_helpers(self):
        for route in (corrected, adapter):
            with self.subTest(route=route.__name__):
                self.assertIs(route._tracking_columns, kernel._tracking_columns)
                self.assertIs(route._extract_arrays, kernel._extract_arrays)

    def check_arrays(self, frame, count, expected):
        original = frame.copy(deep=True)
        for route in self.routes:
            with self.subTest(route=route.__name__, points=count):
                result = route._extract_arrays(frame, count)
                self.assertIsInstance(result, tuple)
                self.assertEqual(len(result), 3)
                for actual, values in zip(result, expected, strict=True):
                    self.assertIsInstance(actual, np.ndarray)
                    self.assertEqual(actual.dtype, np.dtype('float64'))
                    np.testing.assert_array_equal(actual, values)
                pd.testing.assert_frame_equal(frame, original)

    def test_schema_groups_axes_and_orders_two_digit_landmarks_numerically(self):
        indices = '0 1 2 3 4 5 6 7 8 9 10'.split()
        names = [axis + i for axis in ('x', 'y', 'angle') for i in indices]
        frame = pd.DataFrame([{name: i for i, name in enumerate(names)}], columns=sorted(names))
        for route in self.routes:
            with self.subTest(route=route.__name__):
                self.assertEqual(route._tracking_columns(11), ['FrameID', *names])
        self.check_arrays(frame, 11, np.arange(33).reshape(3, 1, 11))

    def test_row_order_mixed_types_and_missing_values_survive_without_frame_id(self):
        frame = pd.DataFrame({
            'angle1': [np.nan, -0.5], 'y0': np.array([4, 5], dtype=np.int16),
            'x1': ['3.5', '-2'], 'angle0': [0.25, np.inf], 'x0': [1, np.nan],
            'y1': np.array([6.5, 7], dtype=np.float32), 'x2': ['unused', 'unused'],
            'frame_valid': [False, True],
        }, index=[20, 10])
        self.check_arrays(frame, 2, (
            [[1, 3.5], [np.nan, -2]], [[4, 6.5], [5, 7]], [[0.25, np.nan], [np.inf, -0.5]],
        ))

    def test_empty_frames_and_nonpositive_counts_preserve_dimensions(self):
        empty = pd.DataFrame(columns=['x0', 'y0', 'angle0'])
        self.check_arrays(empty, 1, (np.empty((0, 1)),) * 3)
        for count in (0, -1):
            for route in self.routes:
                with self.subTest(route=route.__name__, points=count):
                    self.assertEqual(route._tracking_columns(count), ['FrameID'])
            self.check_arrays(pd.DataFrame(index=[8, 9]), count, (np.empty((2, 0)),) * 3)

    def test_duplicate_column_labels_expand_only_the_affected_axis(self):
        # Current pandas selection behavior, not an endorsement of this schema.
        frame = pd.DataFrame([[2, 3, 4, 5]], columns=['x0', 'y0', 'x0', 'angle0'])
        self.check_arrays(frame, 1, ([[2, 4]], [[3]], [[5]]))

    def test_missing_and_nonnumeric_landmarks_raise_distinct_errors(self):
        frame = pd.DataFrame({'x0': [1], 'y0': [2], 'angle0': [3]})
        for route in self.routes:
            for column in frame.columns:
                with self.subTest(route=route.__name__, column=column):
                    with self.assertRaisesRegex(KeyError, column):
                        route._extract_arrays(frame.drop(columns=column), 1)
                    with self.assertRaises(ValueError):
                        route._extract_arrays(frame.assign(**{column: ['invalid']}), 1)

    def test_batch_order_accepts_gaps_and_returns_last_id_after_integer_conversion(self):
        ids = np.array([7.0, 10.0, 15.0])
        for route in (kernel, adapter):
            self.assertEqual(route._validate_frame_order(ids, 6), 15)
        self.assertEqual(corrected._validate_strictly_increasing_ids(
            ids, previous_frame_id=6, label='Camera'), 15)

    def test_order_rejections_preserve_route_specific_diagnostics(self):
        for ids, previous, problem in (
            ([], None, 'frame batch is empty.'),
            ([4, 4], None, 'FrameID values must be strictly increasing'),
            ([5, 4], None, 'FrameID values must be strictly increasing'),
            ([4, 7], 4, 'FrameID order is invalid across chunk boundaries.'),
            ([4, 7], 5, 'FrameID order is invalid across chunk boundaries.'),
        ):
            with self.subTest(ids=ids, previous=previous):
                within = problem.endswith('increasing')
                for route in (kernel, adapter):
                    with self.assertRaises(ValueError) as error:
                        route._validate_frame_order(np.array(ids), previous)
                    self.assertEqual(str(error.exception), 'Tracking ' + problem + ('.' if within else ''))
                with self.assertRaises(ValueError) as error:
                    corrected._validate_strictly_increasing_ids(
                        np.array(ids), previous_frame_id=previous, label='Camera')
                suffix = ' (duplicate_frame_policy=reject).' if within else ''
                self.assertEqual(str(error.exception), 'Camera ' + problem + suffix)


if __name__ == '__main__':
    unittest.main()
