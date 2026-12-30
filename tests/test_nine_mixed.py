"""Synthetic checks of the control-based fits. No project data or class labels."""
import unittest

import numpy as np

from scripts.paper.figure_03 import nine_mixed as models


def inputs():
    rng = np.random.default_rng(42)
    peers = rng.normal(0, .08, (7, 90))
    peer_se = rng.uniform(.03, .15, peers.shape)
    peers[0, ::3] = np.nan
    y = rng.normal(0, .12, 90)
    se = rng.uniform(.04, .16, 90)
    return y, se, peers, peer_se


class TestControlModels(unittest.TestCase):
    def test_mask_and_singleton_phase(self):
        y, se, peers, peer_se = inputs()
        y[::8] = np.nan
        se[11] = np.nan
        se[60:64] = np.nan
        expected = np.isfinite(y) & np.isfinite(se)
        expected[60:65] = False
        saved = [a.copy() for a in (y, se, peers, peer_se)]
        out = models.fit(y, se, peers, peer_se)
        self.assertEqual(set(out), {"legacy", "epoch", "spline", "gamm", "state"})
        for name, (m, sd) in out.items():
            with self.subTest(method=name):
                np.testing.assert_array_equal(np.isfinite(m), expected)
                np.testing.assert_array_equal(np.isfinite(sd), expected)
                self.assertTrue(np.all(sd[expected] > 0))
        for before, after in zip(saved, (y, se, peers, peer_se)):
            np.testing.assert_array_equal(before, after)

    def test_early_test_isolation_in_target_and_references(self):
        y, se, peers, peer_se = inputs()
        ref = models.fit(y, se, peers, peer_se)
        y[10:60] += 12
        peers[:, 10:60] *= -14
        se[65:] = np.nan
        peer_se[:, 65:] = 7
        altered = models.fit(y, se, peers, peer_se)
        for k in ref:
            np.testing.assert_array_equal(np.array(ref[k])[:, 60:65],
                                          np.array(altered[k])[:, 60:65])
            np.testing.assert_array_equal(np.array(ref[k])[:, :10],
                                          np.array(altered[k])[:, :10])
        # Training cannot be retroactively corroborated by changing early Test.
        y[60:65] -= 50
        peers[:, 60:65] = np.nan
        after = models.fit(y, se, peers, peer_se)
        for k in ref:
            np.testing.assert_array_equal(np.array(altered[k])[:, 10:60],
                                          np.array(after[k])[:, 10:60])

    def test_no_unanchored_fallback(self):
        y, se, peers, peer_se = inputs()
        for n in (0, 2):
            out = models.fit(y, se, peers[:n], peer_se[:n])
            for result in out.values():
                self.assertTrue(np.isnan(result).all())
        peers[2:, 60:65] = np.nan
        out = models.fit(y, se, peers, peer_se)
        for m, sd in out.values():
            self.assertTrue(np.isnan(m[60:65]).all())
            self.assertTrue(np.isnan(sd[60:65]).all())
        # Enough controls but no support for a quadratic control trend.
        peers[:, 60:65] = np.nan
        peers[:, 60:62] = .02
        out = models.fit(y, se, peers, peer_se)
        for k in ("spline", "gamm", "state"):
            self.assertTrue(np.isnan(out[k][0][60:65]).all())

    def test_smaller_shrink_weakens_pull(self):
        y = np.zeros(90)
        y[60:65] = -.28
        se = np.full(90, .25)
        peers = np.zeros((8, 90))
        peer_se = np.full_like(peers, .09)
        main = models.fit(y, se, peers, peer_se)
        weak = models.fit(y, se, peers, peer_se, shrink=.5)
        for k in main:
            with self.subTest(method=k):
                first = main[k][0][60:65].mean()
                second = weak[k][0][60:65].mean()
                self.assertTrue(-.28 < second < first < 0)
                self.assertTrue(np.all(main[k][0][:60] == 0))

    def test_control_shift_and_order(self):
        y, se, peers, peer_se = inputs()
        a = models.fit(y, se, peers, peer_se)
        b = models.fit(y + .23, se, peers[::-1] + .23, peer_se[::-1])
        for k, (m, sd) in a.items():
            np.testing.assert_allclose(b[k][0], m + .23, atol=1e-12)
            np.testing.assert_allclose(b[k][1], sd, atol=1e-12)

    def test_legacy_is_independent_between_blocks_and_epoch_is_correlated(self):
        y, se, peers, peer_se = inputs()
        a = models.fit(y, se, peers, peer_se)
        y[10:15] += .4
        b = models.fit(y, se, peers, peer_se)
        np.testing.assert_array_equal(a["legacy"][0][15:], b["legacy"][0][15:])
        self.assertNotAlmostEqual(a["epoch"][0][20], b["epoch"][0][20])
        self.assertAlmostEqual(a["epoch"][0][10], a["epoch"][0][19])
        self.assertAlmostEqual(a["legacy"][0][10], a["legacy"][0][14])
        self.assertNotAlmostEqual(a["legacy"][0][10], a["legacy"][0][15])

    def test_legacy_changes_account_for_pre_precision_and_missing_anchor(self):
        y = np.zeros(90)
        y[60:65] = -.28
        se = np.full(90, .04)
        peers = np.zeros((8, 90))
        peer_se = np.full_like(peers, .09)
        precise = models.fit(y, se, peers, peer_se)["legacy"]
        se[5:10] = .45
        noisy = models.fit(y, se, peers, peer_se)["legacy"]
        self.assertGreater(noisy[0][60], precise[0][60])
        self.assertGreater(noisy[1][60], precise[1][60])
        se[5:9] = np.nan
        sparse = models.fit(y, se, peers, peer_se)["legacy"]
        self.assertTrue(np.all(np.isnan(sparse[0][10:])))

    def test_state_gap_is_not_an_adjacent_trial(self):
        y = np.zeros(90)
        se = np.full(90, .1)
        peers = np.zeros((10, 90))
        peer_se = np.full_like(peers, .08)
        complete = models.fit(y, se, peers, peer_se)["state"]
        se[31:40] = np.nan
        sparse = models.fit(y, se, peers, peer_se)["state"]
        self.assertGreater(sparse[1][30], complete[1][30])
        self.assertTrue(np.all(np.isnan(sparse[1][31:40])))
        ar = models._designs(50)[-1]
        np.testing.assert_allclose(ar[:, 20, 30] / ar[:, 20, 20],
                                   np.asarray(models.PERSISTENCE)**10)

    def test_invalid_inputs(self):
        y, se, peers, peer_se = inputs()
        for args in ((y[:-1], se, peers, peer_se), (y, se, peers, peer_se[:3]),
                     (y, se, peers, peer_se, 0), (y, -se, peers, peer_se)):
            with self.assertRaises(ValueError):
                models.fit(*args)


class TestNumerics(unittest.TestCase):
    def test_control_error_includes_same_fish_covariance(self):
        # Means across n complete controls retain each whole covariance / n.
        y = np.array([[.1, -.3], [.2, -.4], [.3, -.5]])
        r = np.full_like(y, .02)
        k = np.array([[.05, .01], [.01, .07]])
        mean, var = models._reference(y, r, np.eye(2), k)
        np.testing.assert_allclose(mean, [.2, -.4])
        np.testing.assert_allclose(var, (k + .02 * np.eye(2)) / 3)

    def test_posterior_matches_precision_form(self):
        y = np.array([-.31, -.19, .06])
        mu = np.array([.02, .08, .03])
        r = np.array([.01, .04, .03])
        k = np.array([[.05, .01, .02], [.01, .02, .01], [.02, .01, .03]])
        m, s = models._posterior(y, r, mu, k)
        precision = np.linalg.inv(k)
        conditional = np.linalg.inv(precision + np.diag(1 / r))
        np.testing.assert_allclose(m, conditional @ (precision @ mu + y / r))
        np.testing.assert_allclose(s**2, conditional.diagonal())
        # Identical candidate kernels must not inflate or narrow uncertainty.
        mm, ss = models._posterior(y, r, mu, np.stack([k, k]))
        np.testing.assert_allclose(mm, m)
        np.testing.assert_allclose(ss, s)
