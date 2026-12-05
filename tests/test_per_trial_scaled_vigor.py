from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from classical_conditioning.figures.per_trial_scaled_vigor import (
    scale_per_trial_conditional_vigor,
    summarize_equal_fish_scaled_vigor,
    summarize_legacy_pooled_scaled_vigor,
)


class PerTrialScaledVigorTests(unittest.TestCase):
    def test_explicit_pre20_window_excludes_older_profile_bins(self) -> None:
        rows = [{
            "Recording ID": "fish", "Trial type": "CS", "Trial number": 5,
            "Time bin center (s)": time, "Metric ID": "metric",
            "Conditional intensity mean": value, "Valid expected fraction": 1.0,
        } for time, value in ((-30, 100), (-19, 1), (-18, 2), (-17, 3), (1, 4))]
        scaled = scale_per_trial_conditional_vigor(
            pd.DataFrame(rows), baseline_start_s=-20, baseline_end_s=0,
            clip=False,
        )
        row = scaled.loc[scaled["Time bin center (s)"].eq(1)].iloc[0]
        self.assertAlmostEqual(float(row["Baseline P10"]), 1.2)
        self.assertAlmostEqual(float(row["Baseline P90"]), 2.8)
        self.assertAlmostEqual(float(row["Per-trial scaled vigor"]), 1.75)
        self.assertEqual(int(row["Baseline bins"]), 3)

    def test_each_trial_uses_its_own_baseline_and_missing_bins_stay_missing(self) -> None:
        rows = []
        for trial, factor in ((5, 1.0), (6, 10.0)):
            for time, value in ((-30, 1), (-29, 2), (-28, 3), (-27, 4), (1, 4), (2, 1)):
                rows.append({
                    "Recording ID": "fish", "Trial type": "CS", "Trial number": trial,
                    "Time bin center (s)": time, "Metric ID": "metric",
                    "Conditional intensity mean": value * factor,
                    "Valid expected fraction": 0.0 if time == 2 else 1.0,
                })
        scaled = scale_per_trial_conditional_vigor(pd.DataFrame(rows))
        for trial in (5, 6):
            subset = scaled.loc[scaled["Trial number"].eq(trial)]
            self.assertEqual(float(subset.loc[subset["Time bin center (s)"].eq(1), "Per-trial scaled vigor"].iloc[0]), 1.0)
            self.assertTrue(np.isnan(subset.loc[subset["Time bin center (s)"].eq(2), "Per-trial scaled vigor"].iloc[0]))
        unbounded = scale_per_trial_conditional_vigor(pd.DataFrame(rows), clip=False)
        self.assertGreater(float(unbounded.loc[
            unbounded["Trial number"].eq(5) & unbounded["Time bin center (s)"].eq(1),
            "Per-trial scaled vigor",
        ].iloc[0]), 1.0)

    def test_population_mean_weights_fish_equally_and_records_coverage(self) -> None:
        data = pd.DataFrame({
            "Recording ID": ["a", "b", "c"], "Metric ID": ["m"] * 3,
            "Trial number": [5] * 3, "Time bin center (s)": [0.25] * 3,
            "Per-trial scaled vigor": [0.0, 1.0, np.nan],
        })
        pooled = summarize_equal_fish_scaled_vigor(
            data, metric_id="m", condition_by_recording={"a": "delay", "b": "delay", "c": "delay"},
        )
        self.assertEqual(float(pooled["Mean per-trial scaled vigor"].iloc[0]), 0.5)
        self.assertEqual(int(pooled["Contributing fish"].iloc[0]), 2)
        self.assertEqual(int(pooled["Total cohort fish"].iloc[0]), 3)

    def test_unequal_sample_counts_preserve_equal_fish_weight_and_missing_bins(self) -> None:
        # December audit fixture. Fish A contributes 2, 4 and 6 to the first
        # response bin; fish B contributes 10 at the same time as A's 2.
        rows = []
        for fish, response_mean, final_bin in (("A", 4, np.nan), ("B", 10, 0)):
            for time, value in ((-18.5, 1), (-17.5, 2), (-16.5, 3),
                                (0.5, response_mean), (1.5, np.nan), (2.5, final_bin)):
                rows.append((fish, time, value))
        profiles = pd.DataFrame(rows, columns=["Recording ID", "Time bin center (s)",
                                               "Conditional intensity mean"])
        profiles = profiles.assign(**{"Trial type": "CS", "Trial number": 5,
                                      "Metric ID": "m", "Valid expected fraction": 1.0})
        scaled = scale_per_trial_conditional_vigor(profiles, clip=False)
        options = dict(metric_id="m", condition_by_recording={"A": "delay", "B": "delay"})
        equal = summarize_equal_fish_scaled_vigor(scaled, **options)
        pooled = summarize_legacy_pooled_scaled_vigor(scaled, **options)
        for result, column in ((equal, "Mean per-trial scaled vigor"),
                               (pooled, "Pooled pre-rescale vigor")):
            response = result.set_index("Time bin center (s)").loc[[0.5, 1.5, 2.5]]
            np.testing.assert_allclose(response[column], [3.625, np.nan, -0.75])
            self.assertEqual(response["Contributing fish"].tolist(), [2, 0, 1])
            self.assertEqual(response["Fish coverage fraction"].tolist(), [1, 0, 0.5])
        rescaled = pooled.set_index("Time bin center (s)")["Mean per-trial scaled vigor"]
        np.testing.assert_allclose(rescaled.loc[[0.5, 1.5, 2.5]], [1, np.nan, 0])

    def test_absent_or_flat_baseline_preserves_rows_and_undefined_scales(self) -> None:
        for baseline in ([], [2, 2, 2]):
            with self.subTest(baseline=baseline):
                profiles = pd.DataFrame({
                    "Recording ID": "A", "Trial type": "CS", "Trial number": 5,
                    "Metric ID": "m", "Valid expected fraction": 1.0,
                    "Time bin center (s)": [-19, -18, -17][:len(baseline)] + [0.5],
                    "Conditional intensity mean": baseline + [4],
                })
                scaled = scale_per_trial_conditional_vigor(profiles, clip=False)
                self.assertFalse(scaled["Scale valid"].any())
                self.assertTrue(scaled["Per-trial scaled vigor"].isna().all())
                pooled = summarize_legacy_pooled_scaled_vigor(
                    scaled, metric_id="m", condition_by_recording={"A": "delay"},
                )
                self.assertEqual(pooled["Time bin center (s)"].tolist(), profiles["Time bin center (s)"].tolist())
                self.assertTrue(pooled["Mean per-trial scaled vigor"].isna().all())
                self.assertTrue(pooled["Contributing fish"].eq(0).all())

    def test_legacy_pool_applies_second_scale_after_fish_mean(self) -> None:
        rows = []
        for fish, offset in (("a", 0), ("b", 2)):
            for time, value in ((-3.5, 0), (-2.5, 1), (-1.5, 2), (-0.5, 3), (0.5, 5)):
                rows.append({
                    "Recording ID": fish, "Metric ID": "m", "Trial number": 5,
                    "Time bin center (s)": time, "Per-trial scaled vigor": value + offset,
                })
        pooled = summarize_legacy_pooled_scaled_vigor(
            pd.DataFrame(rows), metric_id="m",
            condition_by_recording={"a": "delay", "b": "delay"},
        )
        before = pooled.loc[pooled["Time bin center (s)"].eq(-2.5)].iloc[0]
        cs = pooled.loc[pooled["Time bin center (s)"].eq(0.5)].iloc[0]
        self.assertAlmostEqual(float(before["Pooled pre-rescale vigor"]), 2.0)
        self.assertAlmostEqual(float(before["Pooled baseline P10"]), 1.3)
        self.assertAlmostEqual(float(before["Pooled baseline P90"]), 3.7)
        self.assertAlmostEqual(float(before["Mean per-trial scaled vigor"]), (2 - 1.3) / 2.4)
        self.assertEqual(float(cs["Mean per-trial scaled vigor"]), 1.0)


if __name__ == "__main__":
    unittest.main()
