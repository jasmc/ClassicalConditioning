"""Panel navigation from the scoped scientific and presentation records."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from classical_conditioning.external_artifacts import resolve_artifact
from scripts.reviews.frozen_navigation import panel_artwork


PANELS = {1: 'ABCDEFGH', 2: 'ABCDEFGHI', 3: 'ABCDE', 4: 'ABC'}
# These exact data-bearing views already existed at the 3 December checkpoint
# 296f6adef1d208b8a4c5876f661e3789460ab0cf. A later selection needs its own review.
PRE_DECEMBER_PIPELINE_ARTWORK = {
    'fe95502d26c8c5301536192d00a8084dadc8c4271427b64f995e2abdd825a2f1',
    'b59762ec789801abf7ad6d925c3e938f268253122bebed8d4bc7a1ff9ebf6b25',
    '74eec889c2b27c88a0f47df7eeaaba56aed996621582053bc5c78fbb61847c0b',
}
COMPARISONS = {
    1: [('DEFGH', 'trace10-learner-selection/current-state.json', 'Fixed-10s example candidates')],
    2: [('G', 'panel-g/exploratory/current-state.json', 'Exploratory G model')],
    3: [('ABCDE', 'exploratory-state.json', 'Exploratory all-fish comparison')],
    4: [],
}


def home_panel_links(raw):
    """Keep the original navigation and make the panel routes visible on entry."""
    marker = '<nav id="current-panel-nav"'
    page = raw.decode('utf-8')
    if marker in page:
        return raw
    links = ' · '.join(f'<a href="figures/figure-{n:02}/INDEX.html#current-panels">Figure {n}</a>'
                       for n in PANELS)
    return page.replace('</h1>', '</h1><nav id="current-panel-nav" aria-label="Current panels">'
                        f'<strong>Current panels</strong>　{links}</nav>', 1).encode()


def panel_defaults(number, repo, url, bind):
    if number not in PANELS:
        return ''
    folder = Path(repo) / f'docs/paper/figures/figure-{number:02}'
    cache = {}
    resolved = {}

    def document(path):
        if path not in cache:
            raw = path.read_bytes()
            bind({str(path.resolve()): hashlib.sha256(raw).hexdigest()})
            cache[path] = json.loads(raw)
        return cache[path]

    def target(ref):
        key = (ref['path'], ref['sha256'])
        if key in resolved:
            return resolved[key]
        path = resolve_artifact(ref['path'], repo=repo, expected_sha256=ref['sha256'])
        bind({str(path.resolve()): ref['sha256']})
        resolved[key] = path
        return path

    def link(path, label):
        return f'<a href="{html.escape(url(path), quote=True)}">{html.escape(label)}</a>'

    def pair(file):
        state = document(folder / file)
        selected = state.get(state.get('default_display'))
        if not isinstance(selected, dict) or 'path' in selected:
            selected = state
        return selected

    if not folder.exists():
        return ''
    main = 'export-current-state.json' if number == 4 else 'current-state.json'
    main_state = document(folder / main)
    base = pair(main)
    if number == 4 and 'png' in base:
        items = [link(target(base[key]), label) for key, label in
                 [('png', 'Delay PNG'), ('legend', 'Legend'), ('manifest', 'Evidence')]]
        return '<section id="current-panels"><h2>Delay response</h2>' + ' · '.join(items) + '</section>'
    lock_ref = main_state.get('presentation_lock', {})
    frozen = number in (1, 2) and main_state.get('default_display') == 'frozen_display' and 'freeze_manifest' in base
    if lock_ref.get('review') and not frozen:
        lock_path = target(lock_ref)
        lock = document(lock_path)
        view = lock_ref['review']
        files = lock['files_relative_to_package']
        review = target(view)
        if files[review.name]['sha256'] != view['sha256']:
            raise ValueError('Selected review differs from the presentation lock')
        # A newer presentation checkpoint can coexist with an older draft pointer.
        base = {'review': view}
        for role, name in [('working_svg', review.with_suffix('.svg').name), ('legend', 'Legend.md')]:
            matched = [f for f in files if f.casefold() == name.casefold()]
            if len(matched) == 1:
                base[role] = dict(files[matched[0]], path=str(lock_path.parent / matched[0]))

    sciences = {}
    science_details = []
    records = [(ref['sha256'], document(target(ref)), target(ref).name)
               for ref in main_state.get('scientific_selection', {}).get('records', [])]
    overrides = {(r['previous_scoped_science']['sha256'], p.upper())
                 for _, r, _ in records if 'previous_scoped_science' in r for p in r['panel_ids']}
    for digest, record, name in records:
        anchor = 'science-' + digest
        science_details.append(f'<details id="{anchor}"><summary>{html.escape(name)}</summary>'
                               f'<pre>{html.escape(json.dumps(record, indent=2, ensure_ascii=False))}</pre></details>')
        for scope, _, _ in panel_artwork(record):
            for letter in scope.upper().split('/'):
                if (digest, letter) in overrides:
                    continue
                label = f'Accepted {scope.upper()}'
                if record.get('selected_version'):
                    label += ' · ' + str(record['selected_version'])
                sciences[letter] = f'<a href="#{anchor}">{html.escape(label)}</a>'

    def selected_link(view, key, label):
        ref = view.get(key)
        if not ref:
            return 'No associated ' + ('legend' if key == 'legend' else 'artwork')
        return link(target(ref), label)

    comparison_routes = {}
    registry = Path(repo) / 'configs/paper-figures/panel-comparisons.json'
    if registry.is_file() and not frozen:
        for ref in document(registry).get(str(number), []):
            if 'windows_path' in ref:
                page = Path(ref['windows_path'])
                entry = html.escape(ref['label']) + ' · unavailable on this host'
                if page.is_absolute() and page.is_file():
                    if hashlib.sha256(page.read_bytes()).hexdigest() != ref['sha256']:
                        raise ValueError(f'Comparison changed: {page}')
                    bind({str(page.resolve()): ref['sha256']})
                    entry = link(page, ref['label'])
            else:
                entry = link(target(ref), ref['label'])
            for panel in ref['panels']:
                comparison_routes.setdefault(panel, []).append(entry)

    rows = []
    for letter in PANELS[number]:
        view = base
        if frozen:
            groups = main_state['december_as_assembled_panel_freezes']['panel_groups']
            group, = (item for item in groups if letter in item['panel_ids'])
            view = dict(group, working_svg=group['artwork'])
        generation = 'Input generation unverified'
        if view.get('working_svg', {}).get('sha256') in PRE_DECEMBER_PIPELINE_ARTWORK:
            generation = 'Historical data-bearing artwork, already recorded on 3 December'
        if number == 1 and letter in 'ABC':
            generation = 'Protocol or schematic'
        art_label = 'Full assembly'
        if not frozen and number == 2 and letter in 'GHI' and (folder / 'panels-g-h-i/current-state.json').exists():
            view = pair('panels-g-h-i/current-state.json')
            art_label = 'G–I checkpoint'
            checkpoint = document(folder / 'panels-g-h-i/current-state.json').get('presentation_lock', {})
            # This review applies only to the exact mixed-generation checkpoint.
            if checkpoint.get('sha256') == 'de8c87a7905212d3d04aaf4dd4b905d0351035a46c208f4ae444f1a4f07029aa':
                provenance = ('5 December Delay refit, snapshot 81029c7f; cohort review open'
                              if letter == 'G' else 'Historical Trace model reused in the December artwork')
                generation = provenance + ' · ' + link(target(checkpoint), 'Input record')
        if number == 4:
            art_label = 'Two-panel export'
            if letter == 'C':
                view = {}
                generation = 'No selected inputs'
        if frozen:
            art = selected_link(view, 'freeze_manifest', 'Panel freeze record')
        else:
            art = selected_link(view, 'review', art_label) if view else 'No selected artwork'
        if view.get('working_svg'):
            art += ' · ' + selected_link(view, 'working_svg', 'SVG')
        legend = selected_link(view, 'legend', 'Matching legend')
        comparison = list(comparison_routes.get(letter, []))
        if frozen and number == 2 and letter == 'G':
            standalone = pair('panel-g/exploratory/current-state.json')
            comparison.append(selected_link(standalone, 'working_svg', 'Standalone frozen G'))
            comparison.append(selected_link(standalone, 'freeze_manifest', 'G freeze record'))
        for letters, state_file, label in (() if frozen else COMPARISONS[number]):
            if letter in letters and (folder / state_file).is_file():
                comparison.append(selected_link(pair(state_file), 'review', label))
        if not frozen and number == 2 and letter == 'A' and (folder / 'panel-a/current-state.json').is_file():
            comparison.append(selected_link(pair('panel-a/current-state.json'), 'review', 'Standalone frozen A'))
        note = {'F': ' · source H', 'G': ' · source F', 'H': ' · source G'}.get(letter, '') if number == 1 else ''
        rows.append(f'<tr id="current-panel-{letter.lower()}"><th scope="row">{letter}{note}</th>'
                    f'<td>{art}</td><td>{legend}</td><td>{sciences.get(letter, "No scoped freeze")}</td>'
                    f'<td>{" · ".join(comparison) or "No active comparison recorded"}</td>'
                    f'<td>{generation}</td></tr>')
    return ('<section id="current-panels"><h2>Current panels</h2>'
            '<p>These links identify the selected artwork and its recorded scientific decisions. '
            'For current numerical use, verify that the inputs came from the 4 December 2026 pipeline '
            'with the applicable 5 December refinements. Earlier processed results are historical. '
            'A new artwork date alone does not establish input validity.</p><table><thead><tr>'
            '<th>Panel</th><th>Current artwork</th><th>Legend</th><th>Accepted science</th>'
            '<th>Active comparison</th><th>Processed inputs</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
            + ''.join(science_details) + '</section>')
