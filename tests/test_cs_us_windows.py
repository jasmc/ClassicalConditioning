import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import (
    counts_in_runs, evaluate_margin, event_windows, finite_support, grid_slice,
    overlap_ids, pulse_bounds, ratio_comparison, resolve_endpoint, resolve_pairs,
    reviewed_pair_map, summarize_vigor, validate_finite_support,
)
from classical_conditioning.analysis.movement_state import METRIC_IDS
from classical_conditioning.analysis.trial_outcomes import aggregate_trial_outcomes
from classical_conditioning.preprocessing.frame_clock import CAPTURE_EPOCH, CAPTURE_TIME


class EventWindowTests(unittest.TestCase):
    def test_exact_half_open_boundaries_and_estimands(self):
        epoch = 1710000000000
        ids = np.array([0, 1, 70, 71, 72, 140])
        self.assertEqual(ids[grid_slice(ids, epoch, (epoch+1, epoch+101))].tolist(), [1, 70])
        self.assertEqual(event_windows(epoch, epoch+9021, 100),
                         ((epoch-15000, epoch-100), (epoch+100, epoch+8921)))
        results = summarize_vigor([0, 2, np.nan], [1, 9])
        self.assertEqual(results["arithmetic_ratio"], 5.)
        self.assertAlmostEqual(results["log_median_difference"], np.log(3/2))
        self.assertEqual(summarize_vigor([1], [0])["arithmetic_ratio"], 0)
        self.assertTrue(np.isnan(summarize_vigor([0], [1])["arithmetic_ratio"]))

    def test_pair_maps_and_unknown_edges(self):
        for nominal in (9000, 13000, 20000):
            self.assertEqual(resolve_endpoint(1000, 11025, nominal, 1000+nominal+33), 1000+nominal+33)
            self.assertEqual(resolve_endpoint(1000, 11025, nominal), 1000+nominal)
        pairs = resolve_pairs("new", True, None, 94, 79)
        self.assertEqual(pairs[15], 19)
        self.assertNotIn(25, pairs)
        self.assertIsNone(resolve_pairs("new", True, None, 93, 79))
        record = reviewed_pair_map("20230810_03")
        mapped = resolve_pairs("20230810_03", True, record["protocol_sha256"], record["cs"], record["us"])
        self.assertEqual(len(mapped), 35)
        with self.assertRaises(ValueError):
            resolve_pairs("20230810_03", True, "wrong", record["cs"], record["us"])
        pulses = [SimpleNamespace(Beg=10, End=20), SimpleNamespace(Beg=0, End=75, GridStartStatus="coarse_timestamp")]
        self.assertEqual(overlap_ids(pulse_bounds(pulses), (20, 40)), [2])
        legacy = [SimpleNamespace(Beg=1000, End=1100, GridOnsetStatus="coarse_timestamp")]
        self.assertEqual(overlap_ids(pulse_bounds(legacy), (500, 600)), [1])
        self.assertEqual(overlap_ids([(0, 20), (40, 50)], (20, 40)), [])

    def test_sparse_bout_archive_reconstructs_finite_zero_speed(self):
        bouts = pd.DataFrame({"first_grid_id": [0, 1400], "last_grid_id": [200, 1600]})
        support = finite_support(bouts)
        ids = np.concatenate([np.arange(lo, hi+1) for lo, hi in support.itertuples(index=False, name=None)])
        speeds = (ids % 5).astype(float)
        positive = speeds > 0
        validate_finite_support("test", ids, bouts, require_full=True)
        validate_finite_support("test", ids[positive], bouts, require_full=False)
        with self.assertRaises(ValueError):
            validate_finite_support("test", ids[positive], bouts, require_full=True)
        with self.assertRaises(ValueError):
            validate_finite_support("test", np.array([1399]), bouts, require_full=False)
        for margin in (0, 100):
            args = (0, 1000, 9000, margin, [])
            dense = evaluate_margin(ids, speeds, *args)[-1]
            sparse = evaluate_margin(ids[positive], speeds[positive], *args,
                                     finite_count=lambda bounds: counts_in_runs(support, bounds, 0))[-1]
            self.assertEqual(dense, sparse)

    def test_recording_aggregator_uses_identical_fish_and_sample_grid(self):
        epoch = 1700000000000
        cue = epoch+30000
        ids = np.array([10500, 20860, 20930, 21000, 21070, 27160, 27230, 27300])
        values = [0., 2., 12., 20., 4., 8., 10., 64.]
        frames = pd.DataFrame({"FrameID": ids, CAPTURE_TIME: ids/0.7, CAPTURE_EPOCH: epoch,
                               "FrameStep": 1, "DeltaTimeMs": 10/7, **{c: values for c in METRIC_IDS}})
        movement = frames[["FrameID", CAPTURE_TIME, CAPTURE_EPOCH]].assign(valid=True, moving=True, bout_id=1)
        protocol = pd.DataFrame([("Cycle", cue, cue+10000), ("Reinforcer", cue+8950, cue+9050)],
                                columns=["Type", "Beg", "End"]).assign(GridOnsetStatus="supported")
        outcomes, _ = aggregate_trial_outcomes(frames, movement, protocol,
            identity={"recording_id": "test", "condition_id": "control"}, experiment_name="allDelay",
            apply_cs_us_policy=True)
        cs = outcomes.loc[outcomes.cs_us_window_policy.notna()]
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs.iloc[0].arithmetic_ratio, 6.)
        self.assertAlmostEqual(cs.iloc[0].arithmetic_ratio_zero_margin, (42/4)/(14/3))
        self.assertEqual(cs.iloc[0].baseline_finite_samples, 2)
        summary = ratio_comparison(cs)
        self.assertEqual((summary["common_defined"], summary["overlap_trials_100ms"],
                          summary["overlap_trials_0ms"]), (1, 0, 1))
