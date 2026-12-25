"""Advisory project hooks. Only reconcile a known pilot commit for its initiating session."""
import json
import os
import re
import sqlite3
import subprocess
import sys


def handle(event):
    kind = event.get('hook_event_name')
    chat = event.get('session_id')
    if not chat or not isinstance(chat, str):
        return {}
    if kind == 'SessionStart':
        return {'hookSpecificOutput': {'hookEventName': kind, 'additionalContext':
                'Read AGENTS.md and docs/project-maintenance/analysis-and-paper.md at launch or resume. '
                'On the working PC use F:/Analysis + Paper/Analysis for code and commands, '
                'Processed Data for numerical runs, Paper Figures/Workspace for figures and studies, '
                'and Manuscript for writing, all under F:/Analysis + Paper. '
                'Use the host storage procedure elsewhere. Check new PC destinations with '
                'scripts/maintenance/check_work_locations.py and pass explicit working paths to workers. '
                'Use the output routing table in docs/project-maintenance/structure.md. '
                'Record durable publications through the project receipt skill. '
                'Pass the initiating session ID to background producers. '
                'For a scientific claim, follow the output-review checklist in '
                'docs/running-analysis/outputs-and-provenance.md and report the saved evidence. '
                'Verify unfamiliar results from their sources. Distinguish evidence from approval.'}}
    if kind not in ('PostToolUse', 'Stop') or os.name != 'nt':
        return {}
    result = json.dumps(event.get('tool_response', ''), ensure_ascii=False)
    if kind == 'PostToolUse' and 'manifest SHA-256' not in result:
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
        if kind == 'PostToolUse' and not re.search(r'manifest SHA-256 ' + sha + r'\b', result):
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
