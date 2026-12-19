"""Route accepted panel scopes to exact saved artwork in the version browser."""
from __future__ import annotations

import html
import json
from pathlib import Path
from urllib.parse import urlencode

from classical_conditioning.external_artifacts import resolve_artifact


def selection_inputs(number, repo):
    folder = Path(repo) / f'docs/paper/figures/figure-{number:02}'
    states = [folder / 'current-state.json'] if number != 4 else sorted(folder.glob('*state.json'))
    records = {}
    for state in states:
        if state.is_file():
            for ref in json.loads(state.read_bytes()).get('scientific_selection', {}).get('records', []):
                path = resolve_artifact(ref['path'], repo=repo, expected_sha256=ref['sha256'], allow_historical=False)
                records[ref['sha256']] = path
    return [p for p in states if p.is_file()], records


def is_assembly_release(record):
    return record.get('whole_figure_frozen') is True and 'assembly' in record and 'panels' in record


def panel_artwork(record):
    if is_assembly_release(record):
        scopes = record['panels']
        if isinstance(scopes, dict):
            return [('/'.join(scope.upper().split('-')), refs['working_svg'], refs['legend']['sha256'])
                    for scope, refs in scopes.items()]
        return [('/'.join(refs['panel_ids']), refs['artwork'], refs['legend']['sha256']) for refs in scopes]
    if 'approved_panels' in record:
        return [(p['id'], p, None) for p in record['panels'] if p['id'] in record['approved_panels']]
    if 'current_panels' in record:
        return [(panel, refs['svg'], None) for panel, refs in record['current_panels'].items()]
    panels = record.get('panel_ids') or [record['panel_id']]
    scope = '/'.join(panel.upper() for panel in panels)
    if 'svg' in record:
        return [(scope, record['svg'], None)]
    exports = record['exports']
    svg, = [ref for ref in exports if ref['path'].endswith('.svg')]
    legend = next((ref for ref in exports if ref['path'].endswith('/legend.md')), {})
    return [(scope, svg, legend.get('sha256'))]


def frozen_navigation(number, versions, repo, url=None):
    if not number:
        return ''
    states, records = selection_inputs(number, repo)
    if not states:
        return ''
    if not records:
        return '<section><h2>Frozen panels</h2><p>No accepted panel freeze is recorded for this figure.</p></section>'
    documents = {digest: json.loads(path.read_bytes()) for digest, path in records.items()}
    # A presentation freeze can supersede one panel in a multi-panel source record.
    overrides = {(d['previous_scoped_science']['sha256'], panel.upper())
                 for d in documents.values() if 'previous_scoped_science' in d for panel in d['panel_ids']}
    released_scopes = {scope for document in documents.values() if is_assembly_release(document)
                       for scope, _, _ in panel_artwork(document)}
    panels = {}
    for digest, document in documents.items():
        release = is_assembly_release(document)
        for scope, ref, legend_hash in panel_artwork(document):
            if (digest, scope) in overrides or (scope in released_scopes and not release):
                continue
            if scope in panels:
                raise ValueError(f'Conflicting accepted records for Figure {number} {scope}')
            candidates = [v for v in versions if number in v['figures'] and v.get('artifact_sha256') == ref['sha256']
                          and (not legend_hash or v['legend'].get('sha256') == legend_hash)]
            label = html.escape(('Panels ' if '/' in scope else 'Panel ') + scope)
            if not candidates:
                if release and url:
                    original = resolve_artifact(ref['path'], repo=repo, expected_sha256=ref['sha256'],
                                                allow_historical=False)
                    panels[scope] = f'<a href="{html.escape(url(Path(original)), quote=True)}">{label} SVG</a>'
                else:
                    panels[scope] = label + ' (exact saved view unavailable)'
                continue
            original = (ref.get('path') or ref.get('source') or '').replace('\\', '/').rsplit('/', 1)[-1]
            def rank(v):
                source = v['source']
                return (source['sha256'] != ref['sha256'],
                        source['path'].replace('\\', '/').rsplit('/', 1)[-1] != original,
                        v['scope'] == 'assembly', bool(v['legend'].get('text')) and not legend_hash, v['id'])
            view = min(candidates, key=rank)
            query = urlencode(dict(scope=view['scope'], family=view['family'], version=view['id']))
            panels[scope] = f'<a href="#{html.escape(query, quote=True)}">{label}</a>'
    return ('<section><h2>Frozen panels</h2><p>Accepted artwork by panel scope. '
            'The version viewer identifies the legend saved with each view.</p><nav aria-label="Frozen panels">'
            + ' · '.join(panels[key] for key in sorted(panels)) + '</nav></section>')
