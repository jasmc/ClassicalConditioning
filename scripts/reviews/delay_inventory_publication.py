"""Publish the bounded Plan 18.1 Windows pilot and reconcile a committed receipt."""
import argparse
from contextlib import closing
from collections import Counter
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from classical_conditioning.pc_working_storage import activation, canonical_pc_reference, pc_destination, PC_HOME
from classical_conditioning.protected_storage import require_writable_storage

RUN = Path('F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis')
SNAPSHOT = '9bd2bd91bd605df605ba155242fcad19cd9a55bdc2771a0d2d8667cb946bea2b'
SOURCE = RUN / 'delay-pooled-observations-20261205-v1' / 'snapshots' / SNAPSHOT
SNAPSHOT_HASH = '851682022c8e45dfa7230a814f00416ef7912d0aff9e10acd92a67df2a9a1bb4'
EXPORT = RUN / 'delay-inventory-export-20261206-v1'
STUDY = PC_HOME / 'ClassicalConditioning Outputs/shared/studies/delay-inventory-publication-20261206-v1'
RECEIPTS = ROOT / '.agents/skills/chat-artifact-review/scripts/receipts.py'
RENDERER = ROOT / 'scripts/paper/figure_03/build_blup_study.py'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(path, raw):
    return {'path': str(path), 'bytes': len(raw), 'sha256': digest(raw)}


def read(path, expected=None):
    raw = canonical_pc_reference(path).read_bytes()
    if expected and digest(raw) != expected:
        raise ValueError(f'Changed input: {path}')
    return raw


def export_counts():
    manifest = SOURCE / 'manifest.json'
    source = SOURCE / 'delay-inventory.csv'
    metadata = read(manifest, SNAPSHOT_HASH)
    declared = json.loads(metadata)
    inventory = read(source, declared['numerical_files_sha256'][source.name])
    rows = list(csv.DictReader(io.StringIO(inventory.decode('utf-8-sig'))))
    counts = Counter(row['status'] for row in rows)
    if (len({row['recording_id'] for row in rows}) != len(rows)
            or len(rows) != declared['inventory'] or counts != declared['statuses']):
        raise ValueError('Inventory IDs or status totals disagree with the snapshot')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['processing_status', 'recordings'])
    writer.writerows(sorted(counts.items()))
    return [identity(manifest, metadata), identity(source, inventory)], {'status-counts.csv': stream.getvalue().encode()}


def build_study():
    from scripts.paper.figure_03.build_blup_study import render_markdown, table

    manifest = EXPORT / 'manifest.json'
    raw = read(manifest)
    data = json.loads(raw)
    source = EXPORT / 'status-counts.csv'
    counts = read(source, data['members']['status-counts.csv']['sha256'])
    rows = list(csv.reader(io.StringIO(counts.decode())))
    inputs, expected = export_counts()
    if inputs != data['inputs'] or counts != expected[source.name]:
        raise ValueError('Export differs from pinned inventory')
    title = 'Reading the Delay inventory export'
    body = ('Each row of the saved inventory represents one recording. The table counts each recording once '
            'under its recorded processing status. These counts describe the saved QC inventory. '
            'Whole-fish selection for the manuscript requires author review.\n\n'
            + table(['Recorded processing status', 'Recordings'], rows[1:])
            + '\n\nThe export groups the status labels in delay-inventory.csv. The publisher checks recording IDs '
              'for uniqueness and checks every count against the snapshot manifest. It performs no model fit.')
    md = f'# {title}\n\n{body}\n'
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{title}</title><main><h1>{html.escape(title)}</h1>'
            + render_markdown(md.partition('\n\n')[2])
            + '<p><a href="study.md">Editable source</a> · <a href="manifest.json">Publication evidence</a></p></main></html>')
    return [identity(manifest, raw), identity(source, counts), *inputs,
            identity(RENDERER, read(RENDERER))], {'study.md': md.encode(), 'study.html': page.encode()}


def verify_inputs(inputs):
    for item in inputs:
        path = Path(item['path'])
        if not any(canonical_pc_reference(path).is_relative_to(canonical_pc_reference(base))
                   for base in (ROOT, EXPORT, SOURCE)):
            raise ValueError(f'Unexpected input location: {path}')
        if identity(path, read(path, item['sha256'])) != item:
            raise ValueError(f'Input identity mismatch: {path}')


def _receipt_location(path):
    # The study moved with the figure workspace. Export aliases are handled by
    # canonical_pc_reference, but the original study needs the enrolled map.
    path = Path(path)
    if path == STUDY / 'manifest.json':
        path = pc_destination(path) or path
    return canonical_pc_reference(path)


def has_publication_receipt(ledger, path, chat, sha):
    if not ledger.is_file():
        return False
    physical = _receipt_location(path)
    with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=1)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipts'").fetchone():
            return False
        # Compare both sides after relocation. Never accept the digest alone.
        rows = db.execute(
            'SELECT path FROM receipts WHERE chat=? AND digest=? AND operation=?',
            (chat, sha, 'created'),
        )
        return any(_receipt_location(recorded) == physical for (recorded,) in rows)


def reconcile(folder, expected):
    path = folder / 'manifest.json'
    raw = read(path, expected)
    data = json.loads(raw)
    expected_members = {'study.md', 'study.html'} if folder == pc_destination(STUDY) else {'status-counts.csv'}
    if set(data['members']) != expected_members:
        raise ValueError('Unexpected publication members')
    for name, binding in data['members'].items():
        installed = folder / name
        recorded = Path(binding['path'])
        if (pc_destination(recorded) or recorded) != installed:
            raise ValueError(f'Member path mismatch: {name}')
        if identity(recorded, read(installed, binding['sha256'])) != binding:
            raise ValueError(f'Member identity mismatch: {name}')
    verify_inputs(data['inputs'])
    ledger = pc_destination(PC_HOME / 'Maintenance/chat-artifact-review/receipts.sqlite')
    if has_publication_receipt(ledger, path, data['initiating_chat'], expected):
        return
    subprocess.run([sys.executable, str(RECEIPTS), 'record', '--chat', data['initiating_chat'],
                    '--operation', 'created', '--evidence', f'Plan 18.1 publisher committed {expected}',
                    '--group', 'Delay inventory publication pilot', str(path)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['export', 'study'])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--interrupt-before-receipt', action='store_true')
    mode.add_argument('--recover', metavar='COMMITTED_MANIFEST_SHA256')
    args = p.parse_args()
    if os.name != 'nt' or not activation():
        raise RuntimeError('Verified PC activation required')
    folder = EXPORT if args.kind == 'export' else pc_destination(STUDY, write=True)
    if folder is None:
        raise RuntimeError('Study destination unavailable')
    if not canonical_pc_reference(RUN).is_dir() or not canonical_pc_reference(folder).is_absolute():
        raise ValueError('Missing project or redirected publication path')
    require_writable_storage(folder)
    if args.recover:
        if len(args.recover) != 64:
            raise ValueError('Supply the exact committed manifest digest')
        reconcile(folder, args.recover)
        return
    chat = os.environ['CODEX_THREAD_ID']
    if folder.exists():
        raise FileExistsError(folder)
    producer = Path(__file__).resolve()
    code = read(producer)
    inputs, members = export_counts() if folder == EXPORT else build_study()
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.delay-inventory-pilot-', dir=folder.parent))
    for name, raw in members.items():
        (stage / name).write_bytes(raw)
    manifest = dict(initiating_chat=chat, snapshot=SNAPSHOT, inputs=inputs,
                    producer=identity(producer, code), producer_source=code.decode(),
                    analysis_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    python=platform.python_version(), command=f'{producer.relative_to(ROOT)} {args.kind}',
                    members={name: identity(folder / name, read(stage / name, digest(raw))) for name, raw in members.items()})
    raw = (json.dumps(manifest, indent=2) + '\n').encode()
    (stage / 'manifest.json').write_bytes(raw)
    verify_inputs(inputs)
    read(producer, digest(code))
    read(stage / 'manifest.json', digest(raw))
    stage.rename(folder)  # On Windows, rename fails if another writer claimed this name.
    print(f'Committed {folder} manifest SHA-256 {digest(raw)}', flush=True)
    if args.interrupt_before_receipt:
        raise SystemExit('Pilot interruption after publication and before receipt')
    reconcile(folder, digest(raw))


if __name__ == '__main__':
    main()
