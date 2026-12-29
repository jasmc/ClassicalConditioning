"""Verify relative historical links against the live PC/JOAQUIM read-only reader."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import posixpath
import re
from threading import Thread
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

from classical_conditioning.external_artifacts import sha256 as file_digest
from classical_conditioning.pc_working_storage import (
    ACTIVATION, PC_HOME, SOURCE_VOLUME_GUID, _volume_guid, activation, read_storage_manifest,
)
from classical_conditioning.protected_storage import require_writable_storage
from scripts.reviews import pc_union_reader


OLD = Path('J:/Analysis + Paper')
READABLE = {'.html', '.htm', '.svg'}
LINK = re.compile(r"""(?:(?:href|src)\s*=|\bfetch\()\s*["']([^"']+)""", re.I)


def historical_scopes(paths, prefixes):
    scopes = defaultdict(list)
    for path in sorted(paths):
        if path.parts[0] != 'ClassicalConditioning Outputs' or any(
            path.is_relative_to(prefix) for prefix in prefixes
        ):
            continue
        end = len(path.parts) - 1
        for marker in ('versions', 'studies', 'cross-figure-reviews', 'current'):
            if marker in path.parts[:-1]:
                end = min(path.parts.index(marker) + 2, end)
                break
        scopes[Path(*path.parts[:end])].append(path)
    return scopes


def projected_crossings(scope, members, rows):
    root = OLD / scope
    files = root.rglob('*') if len(scope.parts) > 2 else root.glob('*')
    pages = {p.relative_to(OLD): p for p in files if p.suffix.lower() in READABLE and p.is_file()}
    pages.update({p: PC_HOME / p for p in members if p.suffix.lower() in READABLE})
    hits = []
    for relative, page in sorted(pages.items()):
        from_pc = relative in rows
        for link in LINK.findall(page.read_text(encoding='utf-8', errors='replace')):
            try:
                parsed = urlsplit(link)
            except ValueError:
                continue
            if (parsed.scheme or parsed.netloc or not parsed.path
                    or parsed.path.startswith(('/', '\\'))):
                continue
            target = Path(posixpath.normpath(posixpath.join(
                relative.parent.as_posix(), unquote(parsed.path.replace('\\', '/')),
            )))
            if not target.parts or target.parts[0] == '..':
                continue
            if (not from_pc and target in rows) or (
                from_pc and target not in rows and (OLD / target).is_file()
                and not (PC_HOME / target).is_file()
            ):
                hits.append((relative, target, link))
    return len(pages), hits


def read_identity(port, path):
    digest = sha256()
    size = 0
    with urlopen(f'http://127.0.0.1:{port}/' + quote(path.as_posix(), safe='/'), timeout=45) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def audit():
    if activation() is None or _volume_guid(OLD.anchor) != SOURCE_VOLUME_GUID:
        raise ValueError('Historical dual-storage audit unavailable. It requires the verified PC cutover and original archive.')
    pointer_path = PC_HOME / ACTIVATION
    initial = pointer_path.read_bytes()
    pointer = json.loads(initial)
    manifest_path = PC_HOME / pointer['manifest']
    raw = manifest_path.read_bytes()
    manifest_digest = sha256(raw).hexdigest()
    if manifest_digest != pointer['sha256']:
        raise ValueError('Cutover manifest changed')
    dependencies = {}
    manifest = read_storage_manifest(manifest_path, pointer, dependencies.setdefault)
    reader = Path(pc_union_reader.__file__).resolve()
    reader_digest = file_digest(reader)
    auditor = Path(__file__).resolve()
    auditor_digest = file_digest(auditor)
    rows = {Path(row['relative_path']): row for row in manifest['files']}
    scopes = historical_scopes(rows, [Path(p) for p in manifest['prefixes']])
    issues, authored, scope_counts = [], [], []
    checked = {}
    with ThreadingHTTPServer(('127.0.0.1', 0), pc_union_reader.make_handler(
        PC_HOME, OLD, manifest['files'],
    )) as server:
        runner = Thread(target=server.serve_forever, daemon=True)
        runner.start()
        try:
            for scope, members in scopes.items():
                pages, hits = projected_crossings(scope, members, rows)
                verified = 0
                for source, target, link in hits:
                    for rel in (source, target):
                        if rel in checked:
                            continue
                        row = rows.get(rel)
                        physical = (PC_HOME if row else OLD) / rel
                        try:
                            expected = (row['bytes'], row['sha256']) if row else (
                                physical.stat().st_size, file_digest(physical),
                            )
                            actual = read_identity(server.server_port, rel)
                            if actual != expected:
                                raise ValueError('HTTP bytes differ from the expected source identity')
                            checked[rel] = True
                        except (OSError, ValueError) as error:
                            checked[rel] = False
                            issues.append({'path': rel.as_posix(), 'reason': str(error)})
                    success = checked[source] and checked[target]
                    verified += success
                    if source.name.casefold() != 'contents.html':
                        authored.append({'page': source.as_posix(), 'href': link,
                                         'target': target.as_posix(), 'verified': success})
                scope_counts.append({'scope': scope.as_posix(), 'native_pages_scanned': pages,
                                     'projected_crossings': len(hits), 'verified': verified})
        finally:
            server.shutdown()
            runner.join()
    if (pointer_path.read_bytes() != initial or any(file_digest(p) != h for p, h in dependencies.items())
            or file_digest(reader) != reader_digest or file_digest(auditor) != auditor_digest):
        raise ValueError('A cutover or reader binding changed during verification')
    return {
        'schema_version': 1,
        'scope': 'Split historical Figure Outputs scopes listed in the active PC manifest',
        'cutover_pointer': {'path': str(pointer_path), 'sha256': sha256(initial).hexdigest()},
        'cutover_manifest': {'path': str(manifest_path), 'sha256': manifest_digest},
        'reader': {'path': str(reader), 'sha256': reader_digest},
        'auditor': {'path': str(auditor), 'sha256': auditor_digest},
        'scope_counts': scope_counts,
        'projected_crossings': sum(row['projected_crossings'] for row in scope_counts),
        'verified_crossings': sum(row['verified'] for row in scope_counts),
        'http_files_verified': sum(checked.values()),
        'authored_links': authored,
        'issues': issues,
        'limitations': [
            'Relative href, src and literal fetch references in HTML and SVG were scanned.',
            'Absolute file links, generated links and routes outside the scoped folders were excluded.',
            'J-only requests require the original JOAQUIM volume. Its source bytes were unchanged.',
            'The 10sTrace historical starting SVG relocation conflict is a separate build-input issue.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_writable_storage(args.output)
    report = audit()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: report[key] for key in ('projected_crossings', 'verified_crossings',
                                                  'http_files_verified', 'issues')}))
    return bool(report['issues'])


if __name__ == '__main__':
    raise SystemExit(main())
