import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from classical_conditioning.figures import saved_trace_bundle as bundle


class SavedTraceBundleTests(unittest.TestCase):
    def test_follow_fish_references_across_roots_and_reject_a_changed_cache(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            pc = root / 'pc'
            history = root / 'history'
            pc.mkdir()
            history.mkdir()
            plan = pc / 'plan.json'
            calculation = pc / 'calculation.json'
            record = history / 'fish.json'
            output = pc / 'fish.parquet'
            plan.write_text('{}', encoding='utf-8')
            output.write_bytes(b'original')
            record.write_text(json.dumps({'outputs': [{
                'path': 'logical/fish.parquet', 'sha256': bundle.sha256(output),
            }]}), encoding='utf-8')
            calculation.write_text(json.dumps({
                'plan': {'path': 'logical/plan.json', 'sha256': bundle.sha256(plan)},
                'outputs': [],
                'fish_records': [{'path': 'logical/fish.json', 'sha256': bundle.sha256(record)}],
            }), encoding='utf-8')
            physical = {'logical/plan.json': plan, 'logical/fish.json': record,
                        'logical/fish.parquet': output, 'logical/calculation.json': calculation}
            activation = ({'fish.parquet': (output.stat().st_size, bundle.sha256(output))},
                          set(), set(), {})
            with patch.object(bundle, 'relocated_external_path', side_effect=lambda p, **_: physical[p]), \
                    patch.object(bundle, 'PC_HOME', pc), \
                    patch('classical_conditioning.pc_working_storage.PC_HOME', pc), \
                    patch('classical_conditioning.pc_working_storage._activation_info', return_value={}), \
                    patch.object(bundle, 'on_working_pc', return_value=True), \
                    patch.object(bundle, 'activation', return_value=activation):
                _, members = bundle.verify_calculation('logical/calculation.json')
                self.assertEqual(members, [plan, record, output])
                output.write_bytes(b'modified')
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    bundle.verify_calculation('logical/calculation.json')
