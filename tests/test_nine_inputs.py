"""Synthetic gate tests. No experimental recordings or learner outcomes."""
import json
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import nine_inputs as n


def inventory():
    a = pd.DataFrame({
        'fish': ['a', 'b', 'c', 'd', 'e'], 'label': ['F001', 'U001', 'U002', 'P001', 'U003'],
        'arm': ['Full', 'Control', 'Control', 'Partial', 'Control'],
        'condition': ['Trace', 'Control', 'Control', 'Trace', 'Control'],
        'scope': ['Screen', 'Technical hold', 'Unmatched shocks', 'Screen', 'Screen'],
        'reason': ['pass', 'hold', 'unmatched', 'pass', 'pass'],
        'Matched pairs by block': ['46', '0', '0', '10', '0'],
        'US count by block': ['79', '79', '72', '79', '79'],
        'day': '20230101', 'series': 2023, 'schedule': 'example', 'stratum': 'example',
        'whole_fish_decision': 'pending', 'shared': [False, True, False, False, True],
        'figure2': False, 'Fish key': list('ABCDE')
    }).set_index('fish')
    for k in n.FINGERPRINTS:
        a[k] = a.index + k
    return a


def slots(a):
    x = a.loc[a.eligible, n.IDENTITY].merge(pd.DataFrame({'trial': range(5, 95)}), how='cross')
    x['phase'] = np.select([x.trial <= 14, x.trial <= 64, x.trial <= 69],
                           ['Pre', 'Training', 'Early'], default='Later')
    x['raw'], x['se'], x['lag_s'] = -.1, .05, 31.
    x.loc[x.trial.isin([14, 15, 65]), 'lag_s'] = 29.
    x.loc[x.trial.eq(16), 'lag_s'] = 30.
    x.loc[x.trial.eq(20), 'raw'] = np.nan
    x.loc[x.trial.eq(21), 'se'] = np.nan
    x['use'], x['error'] = n.b.saved.r.mask(x)
    x['reason'] = np.where(x.use.isna(), 'gap', 'used')
    return x


class TestNineInputs(unittest.TestCase):
    def test_inventory(self):
        a, outside = n._trace_scope(inventory())
        self.assertEqual(list(a.label), ['F001', 'U001', 'U002', 'U003'])
        self.assertEqual(list(a[a.eligible].fish), ['a', 'e'])
        self.assertEqual(list(a[~a.eligible].reason), ['hold', 'unmatched'])
        self.assertEqual(list(outside.label), ['P001'])
        self.assertEqual(outside.exclusion.item(), 'Partial reinforcement')

    def test_schedule_mismatch(self):
        for field, value in [('US count by block', '72'), ('Matched pairs by block', '45'),
                             ('scope', ''), ('arm', 'Unexpected')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                a = inventory()
                a.loc['a', field] = value
                n._trace_scope(a)

    def test_training_only_screen_and_gaps(self):
        a, _ = n._trace_scope(inventory())
        x = slots(a)
        n._check_slots(a, x)
        self.assertEqual(x.loc[x.use.isna(), 'trial'].tolist(), [15, 20, 21]*2)
        self.assertTrue(x.loc[x.trial.isin([14, 16, 65]), 'use'].notna().all())

    def test_reject_gap_fill_hold_duplicate_and_metadata_change(self):
        a, _ = n._trace_scope(inventory())
        x = slots(a)
        for i, key, value in [(0, 'fish', 'b'), (1, 'trial', 5), (10, 'use', -.2),
                              (0, 'series', 2025), (0, 'phase', 'Training'),
                              (0, 'label', 'U003'), (0, 'error', .3)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                y = x.copy()
                y.loc[i, key] = value
                n._check_slots(a, y)
        with self.assertRaises(ValueError):
            n._check_slots(a, x.iloc[:-1])
        a.loc[1, 'Fish key'] = 'A'
        with self.assertRaises(ValueError):
            n._check_slots(a, x)

    def test_cross_assay_alias_and_hold_are_visible(self):
        a, _ = n._trace_scope(inventory())
        other = a.loc[a.fish.isin(['b', 'e'])].copy()
        other['fish'] = ['b', 'different']
        audit = n._overlap(other, a)
        self.assertEqual(len(audit['fish']), 1)
        self.assertFalse(audit['fish'][0]['both_eligible'])
        self.assertEqual(sum(r['both_eligible'] for r in audit['tracking_sha256']), 1)
        self.assertEqual(len(audit['also_assigned_10s']), 2)
        json.dumps(audit, allow_nan=False)

    def test_only_requested_reader_is_called(self):
        a, _ = n._trace_scope(inventory())
        initial = n.g.CATALOG, n.g.CATALOG_SHA
        with patch.object(n, '_trace') as trace, patch.object(n, '_delay', return_value=(a, slots(a), {})):
            with patch.object(n, '_catalogue', nullcontext):
                _, x, prov = n.load('delay')
            self.assertEqual(len(x), 180)
            self.assertEqual(len(prov['exclusions']), 2)
            json.dumps(prov, allow_nan=False)
            with self.assertRaises(ValueError):
                n.load('pooled')
            trace.assert_not_called()
        self.assertEqual(initial, (n.g.CATALOG, n.g.CATALOG_SHA))
