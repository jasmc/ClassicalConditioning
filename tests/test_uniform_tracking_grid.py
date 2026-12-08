import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from classical_conditioning.analysis.trial_outcomes import aggregate_trial_outcomes, METRIC_IDS
from classical_conditioning.exceptions import ArtifactIntegrityError
from classical_conditioning.preprocessing.frame_clock import attach_grid_onset_status
from classical_conditioning.preprocessing.uniform_tracking_grid import UniformTrackingGrid, INTERVAL_MS


class GridResamplingTest(unittest.TestCase):
    def make_grid(self, interval):
        clock = SimpleNamespace(offsets=lambda ids: (ids - 500) * interval,
                                cadence=SimpleNamespace(interval_ms=interval))
        return UniformTrackingGrid(clock, .8)

    @staticmethod
    def geometry(ids):
        x = ids[:, None] * .01 + np.arange(4)[None, :]
        return x, np.zeros_like(x), np.zeros_like(x)

    def test_phase_missing_frames_and_wrap_survive_single_row_batches(self):
        ids = np.array([500, 501, 502, 504, 505, 506, 507])
        x, y, angles = self.geometry(ids)
        angles[:, 0] = np.deg2rad([170, 179, -175, 11, 12, 14, 17])
        grid = self.make_grid(2)
        direct = grid.append(ids, x, y, angles)
        self.assertEqual(direct.indices.tolist(), [0, 1, 2, 6, 7, 8, 9])
        self.assertEqual(direct.left_id.tolist()[:3], [500, 500, 501])
        self.assertEqual(direct.right_id.tolist()[:3], [500, 501, 502])
        self.assertGreater(np.rad2deg(direct.angles[2, 0]), 179)
        grid = self.make_grid(2)
        rows = [grid.append(ids[i:i+1], x[i:i+1], y[i:i+1], angles[i:i+1])
                for i in range(len(ids))]
        for field in ("indices", "left_id", "right_id", "weight", "x", "angles", "segment"):
            np.testing.assert_array_equal(getattr(direct, field),
                                          np.concatenate([getattr(row, field) for row in rows]))

    def test_downsampling_preserves_unobserved_source_between_contiguous_grid_ticks(self):
        ids = np.arange(500, 511)
        x, y, angles = self.geometry(ids)
        # 2800 Hz source gives exactly four native periods per grid period.
        angles[2, 0] = np.nan
        chunk = self.make_grid(INTERVAL_MS / 4).append(ids, x, y, angles)
        self.assertEqual(chunk.indices.tolist(), [0, 1, 2])
        self.assertGreater(chunk.segment[1], chunk.segment[0])
        self.assertEqual(chunk.segment[1], chunk.segment[2])
        angles[2, 0] = 0
        x[2] = 0  # coincident native geometry has no supported heading
        chunk = self.make_grid(INTERVAL_MS / 4).append(ids, x, y, angles)
        self.assertGreater(chunk.segment[1], chunk.segment[0])

    def test_ledger_rejects_subgrid_gap_even_on_consecutive_grid_indices(self):
        protocol = pd.DataFrame(dict(Type=["Cycle"], Beg=[1], End=[3]))
        ledger = pd.DataFrame(dict(type=["Cycle"], event=[1], edge=["onset"],
                                   status=["tracking_gap"], logged_event_absolute_ms=[1]))
        with TemporaryDirectory() as d:
            path = Path(d) / "edges.parquet"
            ledger.to_parquet(path, index=False)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            marked = attach_grid_onset_status(protocol, path, digest)
            with self.assertRaises(ArtifactIntegrityError):
                attach_grid_onset_status(protocol.assign(Beg=2), path, digest)
            with self.assertRaises(ArtifactIntegrityError):
                attach_grid_onset_status(protocol, path, "mismatched hash")
        clock = pd.DataFrame(dict(FrameID=[0, 1, 2], CaptureTimeMs=[0., INTERVAL_MS, 2*INTERVAL_MS],
                                  CaptureEpochMs=[0]*3, AbsoluteTime=[0, 1, 3]))
        frames = clock.assign(FrameStep=[0,1,1], DeltaTimeMs=INTERVAL_MS,
                              **{col:1. for col in METRIC_IDS})
        state = clock.assign(valid=True, moving=True, bout_id=1)
        _, coverage = aggregate_trial_outcomes(frames, state, marked,
                        identity={"recording_id":"example"}, experiment_name="allDelay")
        self.assertTrue(coverage.missing_reason.eq("stimulus_onset_tracking_gap").all())


if __name__ == "__main__":
    unittest.main()
