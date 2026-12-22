"""Read-only evidence check for the saved provisional Figure 2 assembly.

This compares a saved generation with the producer's published cohort pointer;
it does not reprocess data, select a model, or approve a cohort.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.pc_working_storage import DIGESTED, PC_HOME, data_root, on_working_pc


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--cohort-root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    issues = []
    manifest = json.loads((args.package / 'manifest.json').read_text(encoding='utf-8'))
    bindings = json.loads((args.package / 'input-bindings.json').read_text(encoding='utf-8'))
    for relative, expected in manifest['artifacts'].items():
        path = args.package / relative
        if not path.is_file() or digest(path) != expected:
            issues.append('Missing or changed package artifact: ' + relative)
    refs = [bindings[x] for x in ('catalog_snapshot', 'gate_verified_index',
                                   'gate_runtime_source_manifest', 'latest_raw_lineage_audit')]
    refs += list(bindings['core_runtime'].values())
    for fish in bindings['fish'].values():
        refs.extend(fish['files'].values())
    resolved = {}
    for ref in refs:
        path = Path(ref['path'])
        former_data = PC_HOME.parent / DIGESTED
        if on_working_pc() and path.is_relative_to(former_data) and not path.exists():
            path = data_root(DIGESTED) / path.relative_to(former_data)
        resolved[ref['path']] = resolve_artifact(path, repo=args.repo, expected_sha256=ref['sha256'])
    gate = json.loads(resolved[bindings['gate_verified_index']['path']].read_text(encoding='utf-8'))
    for fish_id, fish in bindings['fish'].items():
        verified = [r for r in fish['files'].values() if Path(r['path']).name == 'verified.json']
        if len(verified) != 1 or gate['recordings'].get(fish_id) != verified[0]['sha256']:
            issues.append('Gate index does not bind fish: ' + fish_id)
        elif json.loads(resolved[verified[0]['path']].read_text(encoding='utf-8')).get('status') != 'verified':
            issues.append('Fish gate status is not verified: ' + fish_id)
    for relative, ref in bindings['core_runtime'].items():
        current = args.repo / 'src/classical_conditioning' / relative
        if not current.is_file() or digest(current) != ref['sha256']:
            issues.append('Runtime differs from checkout: ' + relative)
    index = args.cohort_root / 'index.html'
    before = index.read_bytes()
    pointers = set(re.findall(rb'snapshots/([0-9a-f]{64})/', before))
    if len(pointers) != 1:
        raise ValueError('Expected exactly one snapshot in cohort index')
    current = next(iter(pointers)).decode()
    current_csv = args.cohort_root / 'snapshots' / current / 'acquisitions.csv'
    if not current_csv.is_file() or digest(current_csv) != current:
        issues.append('Current acquisition snapshot missing or digest mismatch')
    summary = json.loads((current_csv.parent / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('acquisitions_sha256') != current:
        issues.append('Current summary does not bind the acquisition snapshot')
    saved = bindings['catalog_snapshot']['sha256']
    saved_catalog = resolved[bindings['catalog_snapshot']['path']]
    saved_summary = json.loads((saved_catalog.parent / 'summary.json').read_text(encoding='utf-8'))
    if manifest['snapshot']['sha256'] != saved:
        issues.append('Manifest and input snapshot disagree')
    if saved_summary.get('acquisitions_sha256') != saved:
        issues.append('Saved summary does not bind the acquisition snapshot')
    if saved_summary.get('policy_sha256') != summary.get('policy_sha256'):
        issues.append('Saved and current cohort policy identities differ')
    def rows(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return {row['recording_id']: row for row in csv.DictReader(stream)}
    prior, now = rows(saved_catalog), rows(current_csv)
    fields = ('assignments', 'memberships', 'protocol_sha256', 'camera_sha256',
              'tracking_sha256', 'receipt_sha256', 'current_rule_eligible',
              'policy_sha256', 'current_rule_signal_checks_complete',
              'current_rule_shared_evidence_sha256', 'cs_results', 'cs_bins',
              'whole_fish_decision')
    changed = {fish: [field for field in fields if prior[fish][field] != now[fish][field]]
               for fish in bindings['fish'] if fish in prior and fish in now}
    missing_fish = sorted(set(bindings['fish']) - (set(prior) & set(now)))
    eligibility_changes = sorted(fish for fish in set(prior) & set(now)
                                 if prior[fish]['current_rule_eligible'] != now[fish]['current_rule_eligible'])
    if set(prior) != set(now) or missing_fish:
        issues.append('Cohort membership identities changed or saved fish missing')
    selected_changes = {fish: values for fish, values in changed.items() if values}
    # Check last, after all snapshot reads and comparisons, not midway through.
    if index.read_bytes() != before:
        issues.append('Producer pointer changed during check; retry')
    status = ('unverified' if issues else 'selected_inputs_changed' if selected_changes
              else 'same_snapshot_provisional' if saved == current
              else 'snapshot_changed_selected_fields_unchanged')
    result = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': status,
        'saved_snapshot_sha256': saved,
        'current_snapshot_sha256': current,
        'producer_index_sha256': hashlib.sha256(before).hexdigest(),
        'saved_scope': manifest.get('scope'),
        'saved_fish': manifest.get('cohort_fish'),
        'saved_memberships': manifest.get('assay_memberships'),
        'policy_sha256': summary.get('policy_sha256'),
        'selected_fish_changed_fields': selected_changes,
        'all_cohort_eligibility_changed_ids': eligibility_changes,
        'current_summary': summary,
        'integrity_issues': issues,
        'limitations': ['Snapshot equality is not full lineage or scientific approval.',
                        'Policy identity and verified gates do not independently prove every timing or eligibility rule.',
                        'Whole-fish author adjudication remains pending.',
                        'The assembly is provisional; consult its legend for missing panels and historical presentation.'],
    }
    print(json.dumps(result, indent=2))
    return 1 if issues or selected_changes else 0


if __name__ == '__main__':
    raise SystemExit(main())
