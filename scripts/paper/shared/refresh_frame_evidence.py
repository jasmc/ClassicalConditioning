"""Bind fresh browser frame evidence to an unchanged selected figure draft.

This changes only the draft's frame-evidence pointer and its refresh history;
it does not modify artwork, legends, scientific selections, or freeze status.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.figure_workspace import Snapshot, bind_loaded_state, publish_state, sha
from classical_conditioning.figures.layout_frames import COLLECTOR, POLICY, assess


def refresh(state_path, expected_state_sha256, browser_path, evidence_path):
    state_path, browser_path, evidence_path = map(Path, (state_path, browser_path, evidence_path))
    before = state_path.read_bytes()
    if sha(before) != expected_state_sha256:
        raise ValueError('Starting figure state changed since browser measurement')
    state = json.loads(before)
    if state.get('default_display', 'draft') != 'draft':
        raise ValueError('Only selected working drafts can receive frame evidence')
    draft = state['draft']
    svg_ref = draft['working_svg']
    svg = resolve_artifact(svg_ref['path'], expected_sha256=svg_ref['sha256'], allow_historical=False)
    old_ref = draft['layout_frames']
    old_evidence = resolve_artifact(old_ref['path'], expected_sha256=old_ref['sha256'])
    if evidence_path.exists() or not evidence_path.parent.is_dir():
        raise ValueError('Evidence destination must be new with an existing parent')
    if evidence_path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Frame evidence must be stored outside the repository')
    browser_bytes = browser_path.read_bytes()
    browser = json.loads(browser_bytes)
    if 'artifact_sha256' not in browser:
        if len(browser) != 1:
            raise ValueError('Browser report must contain one measured SVG')
        browser = next(iter(browser.values()))
    svg_bytes = svg.read_bytes()
    if sha(svg_bytes) != svg_ref['sha256']:
        raise ValueError('Selected SVG changed before frame assessment')
    report = assess(svg_bytes, browser)
    if report['status'] != 'passed':
        raise ValueError('Frame evidence unresolved: ' + '; '.join(report['issues']))
    if report.get('calibration_only'):
        raise ValueError('Calibration evidence cannot bind a selected draft')
    evidence = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    snapshot = Snapshot([state_path, svg, old_evidence, browser_path, POLICY, COLLECTOR,
                         Path(__file__), ROOT / 'src/classical_conditioning/figures/layout_frames.py'])
    bind_loaded_state(snapshot, state, before, state_path)
    for path, expected in ((svg, svg_ref['sha256']), (old_evidence, old_ref['sha256']),
                           (POLICY, report['policy_sha256']),
                           (COLLECTOR, report['collector_sha256']),
                           (ROOT / 'src/classical_conditioning/figures/layout_frames.py', report['helper_sha256'])):
        if snapshot.hashes[str(path.resolve())] != expected:
            raise ValueError('Frame input changed while measuring: ' + str(path))
    if snapshot.hashes[str(browser_path.resolve())] != sha(browser_bytes):
        raise ValueError('Browser report changed while reading')
    draft['layout_frames'] = {'path': str(evidence_path.resolve()), 'sha256': sha(evidence)}
    draft.setdefault('frame_evidence_refreshes', []).append({
        'previous': old_ref, 'svg_sha256': svg_ref['sha256'],
        'browser_report_sha256': sha(browser_bytes),
        'scope': 'Frame measurements only; no artwork or scientific selection changed',
    })
    publish_state(state_path, state, snapshot, artifacts=[(evidence_path, evidence)])
    return draft['layout_frames']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--expected-state-sha256', required=True)
    parser.add_argument('--browser-report', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(refresh(args.state, args.expected_state_sha256, args.browser_report, args.evidence), indent=2))


if __name__ == '__main__':
    main()
