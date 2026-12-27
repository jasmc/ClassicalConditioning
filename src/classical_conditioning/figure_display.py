"""Resolve the selected display or edit inputs without importing a figure command."""
from __future__ import annotations

import json
from pathlib import Path

from classical_conditioning.external_artifacts import REPOSITORY as ROOT, resolve_artifact
from classical_conditioning.figure_workspace import StaleFigureState, sha

STATE = ROOT / 'docs/paper/figures/figure-01/current-state.json'


def selected_scope(state):
    if 'draft' in state or state.get('default_display') == 'frozen_display':
        scope = state.get(state.get('default_display', 'draft'))
    else:
        scope = state
    standalone = state.get('default_display') == 'frozen_display' and state.get('default_display_format') == 'svg'
    if standalone:
        required = ('working_svg', 'freeze_manifest')
    else:
        required = ('working_svg', 'legend')
        if state.get('default_display_format') != 'svg-and-legend':
            required = ('review', *required)
    if not isinstance(scope, dict) or not all(k in scope for k in required):
        raise ValueError('Unsupported figure state, missing display inputs: ' + ', '.join(required))
    return scope


def figure2_presentation_scope(state):
    """Resolve the locked assembly used by Figure 2 presentation readers."""
    presentation = state.get('presentation_lock', {})
    if state.get('figure_id') != 'fig2' or presentation.get('status') != 'locked' or not presentation.get('review'):
        return None
    lock_path = resolve_artifact(presentation['path'], expected_sha256=presentation['sha256'],
                                 repo=ROOT, allow_historical=False)
    raw = lock_path.read_bytes()
    if sha(raw) != presentation['sha256']:
        raise StaleFigureState('Figure 2 presentation lock changed while being read')
    lock = json.loads(raw)
    files = lock['files_relative_to_package']
    review = Path(presentation['review']['path']).name
    if files[review]['sha256'] != presentation['review']['sha256']:
        raise StaleFigureState('Figure 2 review differs from the presentation lock')
    names = {'review': review, 'working_svg': Path(review).with_suffix('.svg').name, 'legend': 'Legend.md'}
    return {role: {**files[name], 'path': str(lock_path.parent / name)} for role, name in names.items()}


def display_target(path=STATE, *, for_edit=False):
    from classical_conditioning.external_artifacts import ResolutionSession
    with ResolutionSession():
        raw = Path(path).read_bytes()
        state = json.loads(raw)
        frozen = state.get('default_display') == 'frozen_display'
        scope = (None if for_edit or frozen else figure2_presentation_scope(state)) or selected_scope(state)
        resolved = {}
        records = state.get('scientific_selection', {}).get('records', [])
        for ref in records:
            resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT)
        for key, output in [('review', 'html'), ('working_svg', 'svg'), ('legend', 'legend')]:
            if frozen and state.get('default_display_format') == 'svg' and key in ('review', 'legend'):
                continue
            if key == 'review' and key not in scope and state.get('default_display_format') == 'svg-and-legend':
                continue
            ref = scope[key]
            local = resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT,
                                     allow_historical=False)
            resolved[output] = {**ref, 'path': str(local)}
        if frozen and 'freeze_manifest' in scope:
            ref = scope['freeze_manifest']
            manifest = resolve_artifact(ref['path'], expected_sha256=ref['sha256'], repo=ROOT)
            exports = {item['sha256'] for item in json.loads(manifest.read_bytes())['exports']}
            if any(resolved[role]['sha256'] not in exports for role in ('svg', 'legend') if role in resolved):
                raise StaleFigureState('Selected artwork or legend is not a frozen export')
            resolved['freeze_manifest'] = {**ref, 'path': str(manifest)}
        if Path(path).read_bytes() != raw:
            raise StaleFigureState('Current state advanced while being read')
        return dict(figure_id=state.get('figure_id', state.get('scope')),
                    format=state.get('default_display_format', 'html-svg-and-legend'),
                    **resolved, state_sha256=sha(raw), policy=state.get('display_policy'))
