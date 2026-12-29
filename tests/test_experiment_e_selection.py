"""The historical B intake includes fish outside the authorized E comparison."""
import unittest

from scripts.workflows.delay.experiment_e import select


class ExperimentESelectionTests(unittest.TestCase):
    def test_require_linked_recordings_and_approved_exposure(self):
        base = dict(state='queued for authentication', holds=[], blocks={'1': {}, '2': {}},
                    dose_mg_l=0, exposure='none')
        treated = dict(base, dose_mg_l=5, exposure='training only')
        rows = {
            '20231116_02': base, '20231122_02': treated,
            '20231116_01': dict(treated, exposure='both blocks'),
            '20231116_03': dict(treated, exposure='none'),
            '20231117_01': dict(base, blocks={'1': {}}),
            '20231117_02': dict(base, blocks={'2': {}}),
            '20231117_03': dict(treated, holds=['technical hold']),
            '20231117_04': dict(base, state='held'),
            '20240111_01': base,
        }
        self.assertEqual(select(rows), {'20231116_02':base, '20231122_02':treated})
