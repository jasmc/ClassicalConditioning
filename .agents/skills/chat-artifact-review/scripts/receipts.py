"""Record producer-attributed files and read their current identities at chat close."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sqlite3
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'src'))
from classical_conditioning.external_artifacts import relocated_external_directory, resolve_artifact
from classical_conditioning.pc_working_storage import LOGICAL_HOME, on_working_pc, pc_destination
from classical_conditioning.protected_storage import require_writable_storage


SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    chat TEXT, host TEXT, path TEXT, digest TEXT, bytes INTEGER, operation TEXT,
    evidence TEXT, artifact_group TEXT, before_digest TEXT, head TEXT,
    python TEXT, recorded_utc TEXT,
    UNIQUE (chat, host, path, digest, operation, evidence, artifact_group, before_digest)
)
"""


# A separate table keeps both old ledgers and older writers compatible.
FILE_IDS = """
CREATE TABLE IF NOT EXISTS receipt_file_ids (
    receipt_id INTEGER PRIMARY KEY, device TEXT NOT NULL, inode TEXT NOT NULL, links INTEGER
)
"""

# Append-only review notes never become writes or change the original receipt.
REVIEWS = """
CREATE TABLE IF NOT EXISTS receipt_reviews (
    id INTEGER PRIMARY KEY, receipt_id INTEGER, original_digest TEXT, original_utc TEXT,
    reviewed_state TEXT, evidence TEXT, reviewed_utc TEXT
)
"""


def identity(path):
    before = path.stat()
    if not path.is_file():
        raise ValueError(f'Expected a file or bundle manifest: {path}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'File changed during capture: {path}')
    return digest, before


def record(ledger, args):
    require_writable_storage(ledger)
    if args.before_sha256 and (args.operation != 'modified' or
            len(args.paths) != 1 or len(args.before_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in args.before_sha256)):
        raise ValueError('A starting SHA-256 binds one modified file')
    entries = []
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                   text=True).strip()
    for path in args.paths:
        path = path.resolve(strict=True)
        if path == ledger.resolve() or (ledger.exists() and path.samefile(ledger)):
            raise ValueError('A receipt cannot describe its own ledger')
        digest, stat = identity(path)
        receipt = (args.chat, socket.gethostname(), str(path), digest, stat.st_size,
                   args.operation, args.evidence, args.group, args.before_sha256,
                   head, platform.python_version(), datetime.now(timezone.utc).isoformat())
        entries.append((receipt, stat))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger, timeout=15)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        db.execute(SCHEMA)
        db.execute(FILE_IDS)
        for receipt, stat in entries:
            inserted = db.execute('INSERT OR IGNORE INTO receipts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', receipt)
            if inserted.rowcount and stat.st_ino:
                db.execute('INSERT INTO receipt_file_ids VALUES(?,?,?,?)',
                           (inserted.lastrowid, str(stat.st_dev), str(stat.st_ino), stat.st_nlink))
    return {'receipt_paths': [receipt[2] for receipt, stat in entries], 'chat': args.chat}


def reconcile(ledger, chat, path, original, state, evidence):
    """Bind a reviewed retirement or successor to the latest direct local write."""
    from closeout import DIGEST, inspect_path, local_path, read_file

    home = REPO.parent
    path = local_path(home, path, home)
    repo = path.relative_to(home).parts[0]
    if repo not in ("Analysis", "Manuscript") or not evidence.strip() or not DIGEST.fullmatch(original):
        raise ValueError("Expected a repository path, original receipt digest and review evidence")
    if state == original or (state != "retired" and not DIGEST.fullmatch(state)):
        raise ValueError("Expected a distinct successor digest or retired")
    inspect_path(home, home / repo)
    try:
        _, current, _ = read_file(home, path, 64 * 1024 ** 2)
    except FileNotFoundError:
        current = "retired"
    if current != state:
        raise ValueError(f"Reviewed state no longer matches: {path}")
    require_writable_storage(ledger)
    with closing(sqlite3.connect(ledger.as_uri() + '?mode=rw', uri=True, timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute(
            """SELECT rowid, digest, recorded_utc FROM receipts WHERE chat=? AND host=? AND path=?
               AND operation IN ('created','modified') ORDER BY recorded_utc DESC, rowid DESC LIMIT 1""",
            (chat, socket.gethostname(), str(path))).fetchone()
        if not latest or latest[1] != original:
            raise ValueError(f"Latest local receipt changed or missing: {path}")
        db.execute(REVIEWS)
        last = db.execute(
            """SELECT reviewed_state FROM receipt_reviews WHERE receipt_id=? AND original_digest=?
               AND original_utc=? ORDER BY id DESC LIMIT 1""", latest).fetchone()
        if last != (state,):
            db.execute("INSERT INTO receipt_reviews VALUES(NULL,?,?,?,?,?,?)",
                       (*latest, state, evidence, datetime.now(timezone.utc).isoformat()))
    return {"path": str(path), "reviewed_state": state}


def receipt_path(path, recorded_id):
    """Distinguish a live chat instruction file from a former checkout alias."""
    if path.name.casefold() == 'agents.md' and recorded_id and path.is_file():
        stat = path.stat()
        if (str(stat.st_dev), str(stat.st_ino)) == (recorded_id['device'], recorded_id['inode']):
            # The launch folder and active checkout can both have instructions.
            # The caller still verifies the actual bytes against this receipt.
            return path
    return resolve_artifact(path, allow_historical=False)


def receipt_rows(ledger, chat, *, immutable=False):
    """Fetch attribution and shared writers without resolving any artifact paths."""
    uri = ledger.as_uri() + '?mode=ro' + ('&immutable=1' if immutable else '')
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        has_file_ids = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipt_file_ids'").fetchone()
        has_reviews = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipt_reviews'").fetchone()
        rows = [dict(r) for r in db.execute(
            'SELECT rowid, * FROM receipts WHERE chat=? ORDER BY artifact_group, path, recorded_utc', (chat,))]
        for row in rows:
            row['analysis_head'] = row['head']
            rowid = row.pop('rowid')
            if has_reviews:
                row["reviews"] = [dict(r) for r in db.execute(
                    """SELECT reviewed_state, evidence, reviewed_utc FROM receipt_reviews
                       WHERE receipt_id=? AND original_digest=? AND original_utc=? ORDER BY id""",
                    (rowid, row["digest"], row["recorded_utc"]))]
            file_id = db.execute('SELECT * FROM receipt_file_ids WHERE receipt_id=?',
                                 (rowid,)).fetchone() if has_file_ids else None
            row['recorded_file_id'] = ({k: file_id[k] for k in ('device', 'inode', 'links')}
                                       if file_id else None)
            row['possible_alias_writers'] = None
            if file_id:
                row['possible_alias_writers'] = [dict(r) for r in db.execute(
                    """SELECT DISTINCT r.chat, r.path FROM receipts r
                       JOIN receipt_file_ids f ON f.receipt_id=r.rowid
                       WHERE r.host=? AND r.path<>? AND r.chat<>? AND r.operation<>'observed'
                         AND f.device=? AND f.inode=? ORDER BY r.chat, r.path""",
                    (row['host'], row['path'], chat, file_id['device'], file_id['inode']))]
            row['other_writing_chats'] = [r[0] for r in db.execute(
                "SELECT DISTINCT chat FROM receipts WHERE host=? AND path=? AND chat<>? AND operation<>'observed'",
                (row['host'], row['path'], chat))]
    return rows


def report(ledger, chat, catalogue):
    result = {'chat': chat, 'catalogue': str(catalogue), 'items': []}
    if not ledger.is_file():
        return result
    rows = receipt_rows(ledger, chat)
    catalog_db = sqlite3.connect(catalogue.as_uri() + '?mode=ro', uri=True) if catalogue.is_file() else None
    try:
        roots = [r[0] for r in catalog_db.execute('SELECT DISTINCT root FROM directories')] if catalog_db else []
        for row in rows:
            path = Path(row['path'])
            status = 'recorded on another host'
            row['in_dated_catalogue'] = None
            if row['host'] == socket.gethostname():
                if catalog_db:
                    row['in_dated_catalogue'] = any(
                        catalog_db.execute('SELECT 1 FROM files WHERE root=? AND path=?',
                                           (r, path.relative_to(r).as_posix())).fetchone()
                        for r in roots if path.is_relative_to(r))
                try:
                    if on_working_pc():
                        current = receipt_path(path, row['recorded_file_id'])
                        row['current_path'] = str(current)
                    else:
                        current = path
                    digest, stat = identity(current)
                    status = 'matches receipt' if (digest, stat.st_size) == (row['digest'], row['bytes']) else 'changed'
                except (OSError, ValueError) as error:
                    status = f'unverified: {error}'
            row['current_identity'] = status
            result['items'].append(row)
    finally:
        if catalog_db:
            catalog_db.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture = commands.add_parser('record')
    note = commands.add_parser('reconcile', help='Append evidence for one historical repository receipt')
    note.add_argument('--original-sha256', required=True)
    note.add_argument('--state', required=True, help='Verified successor SHA-256 or retired for an absent file')
    note.add_argument('--evidence', required=True)
    note.add_argument('path', type=Path, help='Absolute or project-home relative path')
    show = commands.add_parser('report')
    review = commands.add_parser('closeout', help='Read-only pre-archive review without external resolution')
    review.add_argument('--json', action='store_true', help='Include individual paths and evidence')
    review.add_argument('--milestone', action='store_true', help='Request a full pre-publication guide review')
    review.add_argument('--hash-mib', type=int, default=64, help='Maximum MiB to hash per file')
    for command in (capture, show, review, note):
        command.add_argument('--chat', default=os.environ.get('CODEX_THREAD_ID'))
    capture.add_argument('--operation', choices=('created', 'modified', 'observed'), required=True)
    capture.add_argument('--evidence', required=True)
    capture.add_argument('--group', required=True)
    capture.add_argument('--before-sha256', default='')
    capture.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    if not args.chat or not args.chat.strip():
        parser.error('Supply --chat when CODEX_THREAD_ID is unavailable')
    if args.command == 'closeout':
        if args.hash_mib < 1:
            parser.error('--hash-mib must be positive')
        # Bypass historical resolution and writer checks even when the ledger is absent.
        from closeout import run
        run(REPO, args, receipt_rows)
        return
    maintenance = relocated_external_directory(LOGICAL_HOME + 'Maintenance', for_write=on_working_pc())
    if not maintenance.is_dir():
        parser.error('The project Maintenance directory is unavailable')
    ledger = maintenance / 'chat-artifact-review' / 'receipts.sqlite'
    if on_working_pc() and pc_destination(
        LOGICAL_HOME + 'Maintenance/chat-artifact-review/receipts.sqlite'
    ) != ledger:
        parser.error('The receipt ledger has no verified PC enrollment')
    catalogue = maintenance / 'repository-history/2026-12-06-cross-drive-catalogue/catalogue.sqlite'
    if args.command == 'record':
        if not args.group.strip() or not args.evidence.strip():
            parser.error('A group and specific producer evidence are required')
        result = record(ledger, args)
    elif args.command == 'reconcile':
        result = reconcile(ledger, args.chat, args.path, args.original_sha256, args.state, args.evidence)
    else:
        result = report(ledger, args.chat, catalogue)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
