"""Advisory project hooks. Only reconcile a known pilot commit for its initiating session."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from scripts.reviews.delay_inventory_publication import EXPORT, STUDY, PC_HOME, digest, read
from classical_conditioning.pc_working_storage import pc_destination


def handle(event):
    kind = event.get('hook_event_name')
    chat = event.get('session_id')
    if not chat or not isinstance(chat, str):
        return {}
    if kind == 'SessionStart':
        return {'hookSpecificOutput': {'hookEventName': kind, 'additionalContext':
                'Use the output routing table in docs/project-maintenance/structure.md. '
                'Record durable publications through the project receipt skill. '
                'Pass the initiating session ID to background producers.'}}
    if kind not in ('PostToolUse', 'Stop') or os.name != 'nt':
        return {}
    result = json.dumps(event.get('tool_response', ''), ensure_ascii=False)
    if kind == 'PostToolUse' and 'manifest SHA-256' not in result:
        return {}
    ledger = pc_destination(PC_HOME / 'Maintenance/chat-artifact-review/receipts.sqlite')
    if not ledger:
        return {}
    for folder in (EXPORT, STUDY):
        path = folder / 'manifest.json'
        if not path.is_file():
            continue
        raw = read(path)
        if json.loads(raw)['initiating_chat'] != chat:
            continue
        sha = digest(raw)
        if kind == 'PostToolUse' and not re.search(r'manifest SHA-256 ' + sha + r'\b', result):
            continue
        with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=1)) as db:
            found = db.execute('SELECT 1 FROM receipts WHERE chat=? AND path=? COLLATE NOCASE '
                               'AND digest=? AND operation=?', (chat, str(path), sha, 'created')).fetchone()
        if found:
            continue
        if kind == 'PostToolUse':
            # The receipt helper prints CLI JSON. Keep the hook protocol on stdout clean.
            subprocess.run([sys.executable, '-m', 'scripts.reviews.delay_inventory_publication',
                            'export' if folder == EXPORT else 'study', '--recover', sha],
                           check=True, stdout=sys.stderr)
        else:
            return {'systemMessage': f'Missing publication receipt for {path}. '
                    f'Reconcile the committed manifest with --recover {sha}.'}
    return {}


if __name__ == '__main__':
    try:
        print(json.dumps(handle(json.load(sys.stdin))))
    except (ValueError, KeyError, OSError, sqlite3.Error, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({'systemMessage': f'Publication receipt check unavailable: {error}'}))
