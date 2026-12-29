"""Replay the selected detector or a saved exploratory command from frozen inputs."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

from scripts.workflows.metrics.verify_butterworth_bout_freeze import main as verify_selected


FROZEN = 'frozen-bout-detector-40hz-20261204'
AUDIT = Path('butterworth-event-rule-audit')
MERGE = Path('bw60-max-only-merge-10-vs-20')
ASSETS = MERGE / 'butterworth-40-60-merge20'
COMMANDS = {
    'audit-check': AUDIT / 'verify_bundle.py',
    'audit-plots': AUDIT / 'make_plots.py',
    'audit-scores': AUDIT / 'score_events.py',
    'compare-thresholds': Path('bw60-threshold-2-vs-4/build.py'),
    'compare-merges': MERGE / 'build.py',
    'plot-thresholds': MERGE / 'threshold-review/build.py',
    'plot-selected': ASSETS / 'build.py',
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _stage_arrays(staged, frozen, inventory, sources):
    """Supply missing array inputs only in the private replay directory."""
    for name, expected in sources.items():
        if not name.endswith('.npz'):
            continue
        member = Path(name)
        if (member.parent not in (Path('.'), Path('filtered-review'))
                or member.as_posix() != name or '\\' in name or ':' in name
                or inventory.get(name) != expected):
            raise ValueError(f'Unexpected detector array binding: {name}')
        target = staged / member
        if not target.is_file():
            source = frozen / member
            if sha256(source) != expected:
                raise ValueError(f'Frozen detector array changed: {name}')
            target.parent.mkdir(exist_ok=True)
            with source.open('rb') as raw, target.open('xb') as copy:
                shutil.copyfileobj(raw, copy)
        if sha256(target) != expected:
            raise ValueError(f'Staged detector array changed: {name}')


def replay_exploratory(study, frozen, command):
    """Keep the saved builders and their relative inputs intact in a private copy."""
    record = (Path(__file__).resolve().parents[3] / 'records/frozen-analyses/shared'
              / 'bout-detector-20261204/manifest.json')
    expected = json.loads(record.read_bytes())['evidence']['inventory_sha256']
    raw = (frozen / 'inventory.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Detector replay inventory differs from the frozen record')
    inventory = json.loads(raw)
    recipe = AUDIT / 'replay-manifest.json'
    raw = (study / recipe).read_bytes()
    if hashlib.sha256(raw).hexdigest() != inventory[recipe.as_posix()]:
        raise ValueError('Detector replay manifest differs from the frozen inventory')
    manifest = json.loads(raw)
    sources = {}
    for former, expected in manifest['source_files_absolute'].items():
        helper = frozen / 'legacy-helpers' / PureWindowsPath(former).name
        if sha256(helper) != expected or inventory[helper.relative_to(frozen).as_posix()] != expected:
            raise ValueError(f'Legacy helper identity changed: {helper}')
        sources[PureWindowsPath(former)] = helper

    frozen_groups = (AUDIT / 'blocks', ASSETS)
    with TemporaryDirectory(prefix='guided-detector-replay-') as scratch:
        staged = Path(scratch) / 'study'

        def ignore(folder, names):
            relative = Path(folder).relative_to(study)
            return {name for name in names if name in {FROZEN, '__pycache__'}
                    or relative / name in frozen_groups}

        shutil.copytree(study, staged, ignore=ignore)
        _stage_arrays(staged, frozen, inventory, manifest['sources_relative_to_parent'])
        for relative in frozen_groups:
            source = frozen / relative
            target = staged / relative
            target.mkdir()
            for path in source.iterdir():
                member = path.relative_to(frozen).as_posix()
                if sha256(path) != inventory[member]:
                    raise ValueError(f'Frozen replay input changed: {path}')
                shutil.copyfile(path, target / path.name)

        # The historical builders compare against the original published page bytes.
        page = MERGE / 'index.html'
        if sha256(frozen / page) != inventory[page.as_posix()]:
            raise ValueError('Frozen review page identity changed')
        shutil.copyfile(frozen / page, staged / page)

        # Resolve the two recorded legacy reads within this invocation only. The
        # original builder and its provenance retain their recorded byte identities.
        original_open = Path.open

        def open_relocated(path, mode='r', *args, **kwargs):
            source = sources.get(PureWindowsPath(path))
            if source is not None:
                if mode not in {'r', 'rb'}:
                    raise ValueError(f'Historical helper is read-only: {path}')
                path = source
            return original_open(path, mode, *args, **kwargs)

        previous_path = sys.path[:]
        sys.path.insert(0, str(frozen / 'legacy-helpers'))
        Path.open = open_relocated
        try:
            # The saved audit verifier accepts no launcher arguments.
            previous_args = sys.argv
            sys.argv = [str(staged / command)]
            try:
                runpy.run_path(sys.argv[0], run_name='__main__')
            finally:
                sys.argv = previous_args
        finally:
            Path.open = original_open
            sys.path[:] = previous_path

        if command == COMMANDS['audit-scores']:
            expected = json.loads((study / AUDIT / 'provenance.json').read_bytes())['outputs']
            names = ['summary.json', *(f'tables/{path.name}' for path in (staged / AUDIT / 'tables').glob('*.csv'))]
            for name in names:
                if sha256(staged / AUDIT / name) != expected[name]:
                    raise ValueError(f'Replayed audit result differs: {name}')
            print(f'Compared {len(names)} regenerated audit results against the saved manifest.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='Guided detector study directory')
    parser.add_argument('--exploratory', choices=COMMANDS, help='Run a saved builder in temporary storage')
    args = parser.parse_args()
    study = args.study.resolve(strict=True)
    frozen = study / FROZEN
    if args.exploratory:
        replay_exploratory(study, frozen, COMMANDS[args.exploratory])
    else:
        print(json.dumps(verify_selected(frozen), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
