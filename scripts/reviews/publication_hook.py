"""Advisory project hooks. Only reconcile a known pilot commit for its initiating session."""
import json
import os
import sqlite3
import subprocess
import sys


def _commit_lines(value):
    """Look for publisher output in plain or structured tool responses, never keys."""
    if isinstance(value, str):
        if 'manifest SHA-256 ' in value:
            yield from (line for line in value.splitlines() if line.startswith('Committed '))
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _commit_lines(item)


def handle(event):
    kind = event.get('hook_event_name')
    chat = event.get('session_id')
    if not chat or not isinstance(chat, str):
        return {}
    if kind == 'SessionStart':
        return {'hookSpecificOutput': {'hookEventName': kind, 'additionalContext':
                'Start or resume with AGENTS.md and docs/project-maintenance/analysis-and-paper.md. '
                'Under F:/Analysis + Paper use Analysis for commands, Processed Data for runs, '
                'Paper Figures/Workspace for figures and studies, Manuscript for writing. '
                'See docs/project-maintenance/structure.md. '
                'Check new PC paths with scripts/maintenance/check_work_locations.py. '
                'Pass paths and initiating session ID to workers. Record receipts. '
                'Verify claims against saved evidence per docs/running-analysis/outputs-and-provenance.md. '
                'Evidence alone does not grant approval.'}}
    if kind not in ('PostToolUse', 'Stop') or os.name != 'nt':
        return {}
    if kind == 'PostToolUse':
        commits = set(_commit_lines(event.get('tool_response')))
        if not commits:
            return {}
    # Keep SessionStart within its hook timeout even on a cold analysis environment.
    from scripts.reviews.delay_inventory_publication import (
        EXPORT, STUDY, PC_HOME, digest, has_publication_receipt, pc_destination, read,
    )
    ledger = pc_destination(PC_HOME / 'Maintenance/chat-artifact-review/receipts.sqlite')
    if not ledger:
        return {}
    for folder in (EXPORT, pc_destination(STUDY)):
        if folder is None:
            continue
        path = folder / 'manifest.json'
        if not path.is_file():
            continue
        raw = read(path)
        if json.loads(raw)['initiating_chat'] != chat:
            continue
        sha = digest(raw)
        if kind == 'PostToolUse' and f'Committed {folder} manifest SHA-256 {sha}' not in commits:
            continue
        if has_publication_receipt(ledger, path, chat, sha):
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
