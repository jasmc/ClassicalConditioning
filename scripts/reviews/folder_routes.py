"""Publish the two reviewed historical Delay previews and link their existing readers."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from classical_conditioning.external_artifacts import relocated_external_directory
from classical_conditioning.pc_working_storage import PC_HOME, canonical_pc_reference, pc_destination
from scripts.maintenance.storage_migration import publish_controls

ROOT = Path(__file__).resolve().parents[2]
PREVIEW = ROOT / 'tmp-delay-preview-c68ec860'
HISTORY = Path('Maintenance/repository-history')
FIGURES = Path('ClassicalConditioning Outputs/figures')
COMPARISON = HISTORY / '2026-12-06-delay-preview-comparison/file-review-with-processing.tsv'
INVENTORY_HASH = 'dfecf0d243790c6c6cb255ead01d57341ae37397249aaa7941d187ec9dd4e3d0'
D54 = FIGURES / 'figure-02/panel-d/versions/delay-54-c68ec860'
ADG56 = FIGURES / 'figure-02/assembly/versions/figure-02-delay-reanalysis-9edb7b2b8bc9'
D_FILES = ('block-values.csv', 'figure2-delay-D-preview.svg', 'figure2-delay-D-preview.png', 'legend.txt', 'source.py')
ROUTES = (
    ('Folder tree and catalogue coverage', HISTORY / '2026-12-06-folder-review.html'),
    ('Figure 1 F–H · historical one-second freeze', FIGURES / 'figure-01/panels-f-g-h/versions/figure-01-fgh-historical-one-second-managua-freeze-2026-10-13/selected-original.svg'),
    ('Figure 2 D · historical 54-fish preview', D54 / 'figure2-delay-D-preview.svg'),
    ('Figure 2 A/D/G · historical 56-fish preview', ADG56 / 'figure.html'),
    ('Delay inventory study and editable source', Path('ClassicalConditioning Outputs/shared/studies/delay-inventory-publication-20261206-v1/study.html')),
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected=None):
    raw = canonical_pc_reference(path).read_bytes()
    if expected and digest(raw) != expected:
        raise ValueError(f'Changed file: {path}')
    return raw


def annotate(raw, home):
    """Add the same links to the live reader and subsequent full reader builds."""
    links = []
    for title, relative in ROUTES:
        target = relocated_external_directory(home / relative)
        if not target.is_file():
            raise FileNotFoundError(target)
        links.append(f'<li><a href="{quote(target.relative_to(home).as_posix())}">{title}</a></li>')
    section = ('<section id="folder-review"><h2>Folder tree and historical reviews</h2><ul>'
               + ''.join(links) + '</ul></section>').encode()
    if raw.count(section) == 1:
        return raw
    if b'id="folder-review"' in raw or raw.count(b'</nav>') != 1:
        raise ValueError('Unrecognized landing navigation; preserve the current reader')
    return raw.replace(b'</nav>', b'</nav>' + section)


def publish_package(destination, source, names, inventory):
    target = pc_destination(PC_HOME / destination, write=True)
    payload = {}
    members = []
    for name in sorted(names):
        path = source / name
        key = path.relative_to(PREVIEW).as_posix()
        row = inventory[key]
        raw = checked(path, row['sha256'])
        if len(raw) != int(row['bytes']):
            raise ValueError(key)
        payload[name] = raw
        original = path
        if ROOT.parent == PC_HOME and ROOT.name in ('ClassicalConditioning', 'Analysis') and path.is_relative_to(ROOT):
            original = Path('C:/Users/joaquim/Documents/ClassicalConditioning') / path.relative_to(ROOT)
            if canonical_pc_reference(original) != path:
                raise ValueError('Historical preview reference no longer resolves to its exact source')
        members.append({'name': name, 'original': str(original), 'bytes': len(raw), 'sha256': row['sha256']})
    payload['storage-manifest.json'] = (json.dumps({
        'scope': 'Exact historical preview bytes. Original renderer and path dependencies retained.',
        'comparison': str(PC_HOME / COMPARISON), 'comparison_sha256': INVENTORY_HASH,
        'members': members}, indent=2) + '\n').encode()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / 'package'
            stage.mkdir()
            for name, raw in payload.items():
                (stage / name).write_bytes(raw)
                checked(stage / name, digest(raw))
            for member in members:
                checked(Path(member['original']), member['sha256'])
            stage.rename(target)  # Windows refuses replacement of an existing directory.
    if {p.name for p in target.iterdir()} != set(payload):
        raise ValueError(f'Package membership changed: {target}')
    for name, raw in payload.items():
        checked(target / name, digest(raw))
    return {target / name: digest(raw) for name, raw in payload.items()}


def publish():
    if os.name != 'nt':
        raise RuntimeError('This cutover is for the verified Windows PC')
    home = PC_HOME
    landing = home / 'START-HERE.html'
    baseline = checked(landing)
    inventory = {r['relative_path']: r for r in csv.DictReader(
        io.StringIO(checked(home / COMPARISON, INVENTORY_HASH).decode('utf-8-sig')), delimiter='\t')}
    original = PREVIEW / ADG56.name
    names = {p.name for p in original.iterdir() if p.is_file()}
    expected_names = {k.split('/')[1] for k in inventory if k.startswith(original.name + '/')}
    if names != expected_names or any(not p.is_file() for p in original.iterdir()):
        raise ValueError('56-fish source membership changed')
    files = publish_package(D54, PREVIEW, D_FILES, inventory)
    files.update(publish_package(ADG56, original, names, inventory))
    new = annotate(baseline, home)
    if new == baseline:
        print('Both packages and existing landing routes verified')
        return
    backup = pc_destination(home / HISTORY / '2026-12-06-pc-working-storage' /
                            ('landing-before-folder-routes-' + digest(baseline) + '.html'), write=True)
    from scripts.reviews.pc_landing import create_atomic
    if not backup.exists():
        create_atomic(backup, baseline)
    checked(backup, digest(baseline))
    guard_paths = set(list(files) + [backup, home / COMPARISON, Path(__file__), home / '.pc-working-storage.json']
                      + [relocated_external_directory(home / rel) for _, rel in ROUTES])
    guards = []
    for path in guard_paths:
        raw = checked(path, files.get(path))
        guards.append({'path': str(path), 'sha256': digest(raw), 'bytes': len(raw)})
    with tempfile.TemporaryDirectory() as temp:
        candidate = Path(temp) / 'landing.html'
        candidate.write_bytes(new)
        publish_controls({'lock': str(home / 'pc-reader-publication'), 'guards': guards,
                          'controls': [{'path': str(landing), 'source': str(candidate),
                                        'role': 'state', 'expected_sha256': digest(baseline),
                                        'sha256': digest(new), 'bytes': len(new)}]})
    print('Verified both packages and published landing navigation. Recovery:', backup)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
