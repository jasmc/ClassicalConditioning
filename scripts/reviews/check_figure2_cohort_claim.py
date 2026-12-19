"""Recheck the December Figure 2 cohort statement against its pinned presentation."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from classical_conditioning.external_artifacts import relocated_external_directory


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / 'records/figure-reviews/figure-02/2026-12-06-afternoon-cohort-check.md'
VERSION = 'figure-02-presentation-289-20261206-v2'
PACKAGE = Path('ClassicalConditioning Outputs/figures/figure-02/assembly/versions') / VERSION


def match_one(pattern, text):
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise ValueError('Expected one matching statement in the dated review')
    return matches[0]


def locked_rows(package, lock, name):
    binding = lock['files_relative_to_package'][name]
    raw = (package / name).read_bytes()
    if len(raw) != binding['bytes'] or hashlib.sha256(raw).hexdigest() != binding['sha256']:
        raise ValueError(f'{name} differs from the pinned figure lock')
    return csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))


def check(review, package):
    text = review.read_text(encoding='utf-8-sig')
    fish, memberships = match_one(r'The selected figure uses (\d+) unique fish and (\d+) assay memberships\.', text)
    expected = {'unique_fish': int(fish), 'assay_memberships': int(memberships)}
    digest = match_one(r'Selected figure lock SHA-256 `([a-f0-9]{64})`', text)
    lock_bytes = (package / 'version-lock.json').read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != digest:
        raise ValueError('Figure lock differs from the dated review')
    lock = json.loads(lock_bytes)
    if lock['version'] != VERSION:
        raise ValueError('Wrong presentation version')
    pairs = set()
    for row in locked_rows(package, lock, 'roster.csv'):
        pair = (row['fish_id'].strip(), row['assay'].strip())
        if not all(pair) or pair in pairs:
            raise ValueError('Missing identity or repeated fish/assay pair in roster')
        pairs.add(pair)
    included = {fish_id for fish_id, _ in pairs}
    dispositions = locked_rows(package, lock, 'provenance/fish-dispositions.csv')
    accepted = {row['recording_id'] for row in dispositions if row['accepted'].lower() == 'true'}
    if included != accepted:
        raise ValueError('Roster identities disagree with figure inclusion dispositions')
    observed = {'unique_fish': len(included), 'assay_memberships': len(pairs)}
    return dict(status='supported' if observed == expected else 'contradicted', claimed=expected,
                observed=observed, review=str(review), roster=str(package / 'roster.csv'),
                roster_sha256=lock['files_relative_to_package']['roster.csv']['sha256'],
                lock_sha256=digest, version=VERSION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-home', type=Path, default=ROOT.parent)
    args = parser.parse_args()
    try:
        package = relocated_external_directory(args.project_home / PACKAGE)
        result = check(REVIEW, package)
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as error:
        result = dict(status='insufficient evidence', reason=str(error), review=str(REVIEW))
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'supported' else 1


if __name__ == '__main__':
    raise SystemExit(main())
