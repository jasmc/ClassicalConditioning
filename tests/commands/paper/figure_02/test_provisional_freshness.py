import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


REPO = next(parent for parent in Path(__file__).resolve().parents
            if (parent / 'pyproject.toml').is_file() and (parent / 'src/classical_conditioning').is_dir())
SPEC = importlib.util.spec_from_file_location(
    'figure2_freshness', REPO / 'scripts/paper/figure_02/check_provisional_freshness.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FreshnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.package = self.root / 'package'
        self.cohort = self.root / 'cohort'
        self.package.mkdir()
        self.cohort.mkdir()
        self.fields = ('recording_id', 'assignments', 'memberships', 'protocol_sha256',
                       'camera_sha256', 'tracking_sha256', 'receipt_sha256',
                       'current_rule_eligible', 'policy_sha256',
                       'current_rule_signal_checks_complete', 'current_rule_shared_evidence_sha256',
                       'cs_results', 'cs_bins', 'whole_fish_decision')
        self.row = {field: 'same' for field in self.fields}
        self.row['recording_id'] = 'fish'
        self.old = self.snapshot(self.row)
        self.new = self.old
        self.verified = self.write_json(self.root / 'verified.json', {'status': 'verified'})
        self.gate = self.write_json(self.root / 'gate.json', {'recordings': {'fish': sha(self.verified)}})
        self.misc = self.write_json(self.root / 'misc.json', {})
        self.bindings = {'catalog_snapshot': self.ref(self.old), 'gate_verified_index': self.ref(self.gate),
                         'gate_runtime_source_manifest': self.ref(self.misc), 'latest_raw_lineage_audit': self.ref(self.misc),
                         'core_runtime': {}, 'fish': {'fish': {'files': {'verified': self.ref(self.verified)}}}}
        self.save()

    def write_json(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def ref(self, path):
        return {'path': str(path), 'sha256': sha(path)}

    def snapshot(self, row):
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=self.fields, lineterminator='\n')
        writer.writeheader()
        writer.writerow(row)
        data = buf.getvalue().encode()
        identity = hashlib.sha256(data).hexdigest()
        directory = self.cohort / 'snapshots' / identity
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'acquisitions.csv'
        path.write_bytes(data)
        self.write_json(directory / 'summary.json', {'acquisitions_sha256': identity, 'policy_sha256': 'policy'})
        return path

    def save(self):
        (self.cohort / 'index.html').write_text('snapshots/' + self.new.parent.name + '/acquisitions.csv')
        self.write_json(self.package / 'input-bindings.json', self.bindings)
        self.write_json(self.package / 'manifest.json', {'artifacts': {}, 'snapshot': {'sha256': sha(self.old)}})

    def run_check(self):
        with patch.object(sys, 'argv', ['check', '--package', str(self.package), '--cohort-root', str(self.cohort), '--repo', str(self.root)]), contextlib.redirect_stdout(io.StringIO()) as out:
            code = CHECK.main()
        return code, json.loads(out.getvalue())

    def test_selected_receipt_drift_fails(self):
        row = dict(self.row, receipt_sha256='different')
        self.new = self.snapshot(row)
        self.save()
        code, result = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(result['selected_fish_changed_fields'], {'fish': ['receipt_sha256']})

    def test_gate_membership_failure_fails(self):
        self.write_json(self.gate, {'recordings': {}})
        self.bindings['gate_verified_index'] = self.ref(self.gate)
        self.save()
        code, result = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('Gate index does not bind fish: fish', result['integrity_issues'])

    def test_final_pointer_change_fails(self):
        original = Path.read_bytes
        index = self.cohort / 'index.html'
        reads = 0
        def changing(path):
            nonlocal reads
            data = original(path)
            if path == index:
                reads += 1
                if reads == 2:
                    return data + b'changed'
            return data
        with patch.object(Path, 'read_bytes', changing):
            code, result = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('Producer pointer changed during check; retry', result['integrity_issues'])

    def test_unchanged_passes(self):
        code, result = self.run_check()
        self.assertEqual(code, 0)
        self.assertEqual(result['status'], 'same_snapshot_provisional')


if __name__ == '__main__':
    unittest.main()
