"""Build the Windows current-work gateway from the existing scoped selections.

Run only after copying and verifying the intended packages. The gateway is
create-only: an existing landing page is never overwritten. The copied layout
must mirror the project-home-relative layout on JOAQUIM. A matching F: copy is
linked only after its bytes match the authenticated source; otherwise the link
continues to the retained source on JOAQUIM.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from classical_conditioning.external_artifacts import relocated_external_directory, resolve_artifact
from classical_conditioning.figure_workspace import state_lock
from classical_conditioning.pc_working_storage import OUTPUTS, TECHNICAL, activation, canonical_pc_reference, _physical_names
from scripts.maintenance.storage_migration import publish_controls
from scripts.reviews.panel_defaults import PANELS, panel_defaults

REPO = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(home, source, repo=REPO, *, activation_pointer=None):
    home, source, repo = map(lambda p: Path(p).resolve(), (home, source, repo))
    figures = relocated_external_directory(home / 'ClassicalConditioning Outputs/figures', repo=repo)
    bindings = {}
    routes = {}
    figure_roots = {}

    def local_copy(relative):
        root, *parts = PurePosixPath(relative).parts
        return home.joinpath(figure_roots.get(root, root), *parts)
    if activation() is not None:
        pointer = activation_pointer or home / '.pc-working-storage.json'
        pointer_raw = pointer.read_bytes()
        pointer_info = json.loads(pointer_raw)
        figure_roots = _physical_names(pointer_info)
        manifest_path = home / pointer_info['manifest']
        manifest_raw = manifest_path.read_bytes()
        bind_pointer = {str(pointer): hashlib.sha256(pointer_raw).hexdigest(),
                        str(manifest_path): hashlib.sha256(manifest_raw).hexdigest()}
        manifest = json.loads(manifest_raw)
        for row in manifest['files']:
            rel = row['relative_path']
            routes[str(source / rel).replace('\\', '/')] = str(local_copy(rel)).replace('\\', '/')
            if rel.startswith(TECHNICAL + '/'):
                old_rel = OUTPUTS + rel[len(TECHNICAL):]
                routes[(source / old_rel).as_posix()] = local_copy(rel).as_posix()
        retired_roles = set()
        for row in manifest.get('retired_source_files', []):
            rel, target = row['relative_path'], row['target']
            role = rel.split('/', 1)[0]
            if role != 'Raw Data':
                retired_roles.add(role)
            if rel != target:
                routes[(source / rel).as_posix()] = local_copy(target).as_posix()
        complete_roles = set(manifest.get('retired_complete_roles', []))
        for role in sorted(complete_roles):
            routes[(source / role).as_posix() + '/'] = local_copy(role).as_posix() + '/'
    else:
        bind_pointer = {}
        retired_roles = set()
        complete_roles = set()

    def bind(entries):
        for path, digest in entries.items():
            previous = bindings.setdefault(Path(path), digest)
            if previous != digest:
                raise ValueError(f'Conflicting identities: {path}')

    bind(bind_pointer)

    def url(path):
        path = Path(path).resolve()
        try:
            old_path = source / path.relative_to(home)
        except ValueError:
            old_path = None
        old_route = routes.get(old_path.as_posix()) if old_path is not None else None
        has_verified_root = old_path is not None and old_path.relative_to(source).parts[:1] in {
            (role,) for role in complete_roles
        }
        if (old_path is not None and not has_verified_root and (old_route is None or old_route == path.as_posix())
                and old_path.is_file() and path.is_file()):
            if sha(old_path) != sha(path):
                raise ValueError(f'Copied file differs from source: {path}')
            bind({str(old_path): sha(old_path), str(path): sha(path)})
            routes[str(old_path).replace('\\', '/')] = str(path).replace('\\', '/')
        try:
            candidate = local_copy(path.relative_to(source).as_posix())
        except ValueError:
            candidate = None
        if candidate is not None and candidate.is_file():
            if sha(candidate) != sha(path):
                raise ValueError(f'Copied file differs from source: {candidate}')
            bind({str(candidate): sha(candidate)})
            routes[str(path).replace('\\', '/')] = str(candidate).replace('\\', '/')
            path = candidate
        try:
            relative = os.path.relpath(path, home).replace('\\', '/')
        except ValueError:
            return path.as_uri()
        return quote(relative, safe='/')

    panels = ''
    for n in PANELS:
        try:
            panels += f'<h2>Figure {n}</h2>' + panel_defaults(n, repo, url, bind)
        except FileNotFoundError:
            panels += f'<h2>Figure {n}</h2><p>Some historical selection evidence is unavailable while JOAQUIM is disconnected.</p>'
    library = repo / 'docs/paper/figures/review-library.json'
    raw = library.read_bytes()
    bind({str(library): hashlib.sha256(raw).hexdigest()})
    studies = []
    for group in json.loads(raw)['groups']:
        for entry in group['entries']:
            if entry.get('storage') != 'outputs' or '/studies/' not in entry.get('path', ''):
                continue
            if not entry.get('sha256'):
                continue
            ref = source / 'ClassicalConditioning Outputs' / entry['path']
            try:
                path = resolve_artifact(ref, repo=repo, expected_sha256=entry['sha256'])
            except FileNotFoundError:
                studies.append(f'<li>{html.escape(entry["title"])} — historical item unavailable while JOAQUIM is disconnected.</li>')
                continue
            bind({str(path): entry['sha256']})
            studies.append(f'<li><a href="{html.escape(url(path), quote=True)}">'
                           f'{html.escape(entry["title"])}</a> — {html.escape(entry["status"])}</li>')
    catalogue = source / 'Maintenance/repository-history/2026-12-06-cross-drive-catalogue/index.html'
    copied_catalogue = local_copy('Maintenance/repository-history/2026-12-06-cross-drive-catalogue/index.html')
    catalogue_input = copied_catalogue if copied_catalogue.is_file() else catalogue
    if not catalogue_input.is_file():
        raise FileNotFoundError(catalogue_input)
    bind({str(catalogue_input): sha(catalogue_input)})
    pc_catalogue = local_copy('Maintenance/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html')
    data = local_copy('Digested Data')
    if not data.is_dir():
        data = canonical_pc_reference(home.parent / 'Digested Data')
    if not data.is_dir():
        raise FileNotFoundError(data)
    freshness_script = repo / 'scripts/paper/figure_02/check_provisional_freshness.py'
    package = figures / 'figure-02/assembly/versions/figure-02-latest-pipeline-20261206-v1'
    cohort = data / 'paper-behavioral-reanalysis/cohort-observation-review-20261205-v1'
    run = subprocess.run([sys.executable, str(freshness_script), '--package', str(package),
                          '--cohort-root', str(cohort), '--repo', str(repo)],
                         text=True, capture_output=True, check=False)
    try:
        checked = json.loads(run.stdout)
    except json.JSONDecodeError as error:
        raise ValueError('Figure 2 freshness check returned no evidence: ' + run.stderr) from error
    issues = checked.get('integrity_issues')
    common_checks = (checked.get('saved_fish') == 7 and checked.get('saved_memberships') == 8
                     and not checked.get('selected_fish_changed_fields'))
    fresh = (run.returncode == 0 and common_checks and not issues and
             checked.get('status') in ('same_snapshot_provisional', 'snapshot_changed_selected_fields_unchanged'))
    retained = (common_checks and checked.get('status') == 'unverified' and issues and
                all(issue.startswith('Runtime differs from checkout: ') for issue in issues))
    if not (fresh or retained):
        raise ValueError('Figure 2 freshness check failed: ' + run.stdout + run.stderr)
    old_review = package / 'Figure-2.html'
    if retained:
        version_manifest = package / 'manifest.json'
        version_bytes = version_manifest.read_bytes()
        version = json.loads(version_bytes)
        if version['version'] != package.name or version['date'] != '2026-12-06':
            raise ValueError('Figure 2 retained review has unexpected version identity')
        bind({str(version_manifest): hashlib.sha256(version_bytes).hexdigest(),
              str(old_review): version['artifacts'][old_review.name],
              str(package / 'Legend.md'): version['artifacts']['Legend.md']})
        old_review_label = 'Figure 2 retained observational subset · 6 December'
        freshness_note = ''
    else:
        old_review_label = 'Figure 2 provisional review · 7 gate-cleared fish / 8 assay entries; whole-fish review pending'
        freshness_note = (f"<p>The seven-fish draft inputs matched the producer snapshot at "
                          f"{html.escape(checked['checked_at_utc'])}. "
                          f"Snapshot <code>{html.escape(checked['current_snapshot_sha256'])}</code>.</p>")
    index = cohort / 'index.html'
    bind({str(index): checked['producer_index_sha256'], str(freshness_script): sha(freshness_script)})
    state_path = repo / 'docs/paper/figures/figure-02/current-state.json'
    state_bytes = state_path.read_bytes()
    presentation = json.loads(state_bytes)['presentation_lock']
    review = presentation['review']
    review_path = resolve_artifact(review['path'], repo=repo, expected_sha256=review['sha256'])
    bind({str(state_path): hashlib.sha256(state_bytes).hexdigest(), str(review_path): review['sha256']})
    recent = [
        ('Figure 2 selected presentation · ' + presentation['scope'], review_path),
        (old_review_label, old_review),
        ('Figure 3 Delay event-window draft · 7 December', figures / 'figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/preview.html'),
        ('Figure 3 retained Delay draft · 5 December', figures / 'figure-03/assembly/versions/figure3-delay-expression-20261205/preview.html'),
        ('Figure 1 December example review', figures / 'figure-01/assembly/versions/figure-01-december-reanalysis-20261206-1533/Figure-1.html'),
    ]
    recent_links = []
    for label, path in recent:
        if not path.is_file():
            raise FileNotFoundError(path)
        bind({str(path): sha(path)})
        recent_links.append(f'<li><a href="{html.escape(url(path), quote=True)}">{html.escape(label)}</a></li>')
    for path, digest in bindings.items():
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f'Source changed during landing build: {path}')
    historical_storage = ('Retained project material is available on F:.'
                          if retired_roles else 'Historical versions and recovery remain on JOAQUIM.')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Analysis + Paper · current work</title>
<style>body{{max-width:90rem;margin:2rem auto;padding:0 1rem;font:1rem/1.5 system-ui;color:#183037}}a{{color:#075968}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd8d8;padding:.5rem;text-align:left;vertical-align:top}}section{{overflow-x:auto}}details pre{{white-space:pre-wrap}}</style>
<h1>Analysis + Paper · current work</h1><p>Windows entry point. The selections and scientific decisions remain in the project records. Copies on F: are linked only when their bytes match the authenticated retained source. {historical_storage}</p>
<nav><a href="{html.escape(url(local_copy('ClassicalConditioning Outputs')), quote=True)}/">Paper figures in Explorer</a> · <a href="#panels">Current panels</a> · <a href="#studies">Studies</a> · <a href="{html.escape(url(data), quote=True)}">Processed data on F:</a> · <a href="{html.escape(url(pc_catalogue), quote=True)}">Dated cross-drive catalogue</a> · <a href="{html.escape(url(copied_catalogue), quote=True)}">Original dated catalogue on F:</a></nav>
<section><h2>Recent reviews</h2><ul>{''.join(recent_links)}</ul>{freshness_note}</section><main id="panels">{panels}</main><section id="studies"><h2>Studies and comparisons</h2><ul>{''.join(studies)}</ul></section></html>'''
    from scripts.reviews.folder_routes import ADG56, annotate
    raw_page = page.encode('utf-8')
    if (relocated_external_directory(home / ADG56, repo=repo) / 'storage-manifest.json').is_file():
        raw_page = annotate(raw_page, home)
    return raw_page, routes, catalogue_input, (index, checked['producer_index_sha256'])


def pc_catalogue(source, routes):
    """Keep the dated payload untouched; rebase only verified copied links."""
    raw = Path(source).read_text(encoding='utf-8')
    needle = "function link(e,p,label){const a=document.createElement('a');"
    prefixes = {key: value for key, value in routes.items() if key.endswith('/')}
    exact = {key: value for key, value in routes.items() if key not in prefixes}
    replacement = ('const pcRoutes=' + json.dumps(exact, ensure_ascii=True) + ';\n' +
                   'const pcRoots=' + json.dumps(prefixes, ensure_ascii=True) + ';\n' +
                   "function link(e,p,label){const root=Object.keys(pcRoots).find(k=>typeof p==='string'&&p.startsWith(k));"
                   "p=pcRoutes[p]||(root?pcRoots[root]+p.slice(root.length):p);const a=document.createElement('a');")
    if raw.count(needle) != 1:
        raise ValueError('Unrecognized historical catalogue reader')
    raw = raw.replace(needle, replacement)
    old = "entry.href='../../../ClassicalConditioning%20Outputs/'+folder+'/INDEX.html#'"
    new = "entry.href='file:///J:/Analysis%20%2B%20Paper/ClassicalConditioning%20Outputs/'+folder+'/INDEX.html#'"
    if raw.count(old) != 1:
        raise ValueError('Unrecognized historical artwork navigation')
    return (raw if any('ClassicalConditioning Outputs/' in key for key in prefixes)
            else raw.replace(old, new)).encode('utf-8')


def create_atomic(destination, content):
    descriptor, temporary = tempfile.mkstemp(prefix='.landing-', dir=destination.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link creation fails if the destination already exists.
        os.link(temporary, destination)
    finally:
        os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--publish', action='store_true', help='Create START-HERE.html; never replace an existing file')
    parser.add_argument('--refresh', action='store_true', help='Preserve existing reader bytes and guardedly replace them')
    args = parser.parse_args()
    if args.publish and args.refresh:
        parser.error('Choose either --publish or --refresh')
    if args.refresh:
        page, routes, source_catalogue, freshness_guard = build(args.home, args.source)
        reader = pc_catalogue(source_catalogue, routes)
        destination = args.home / 'START-HERE.html'
        target_catalogue = relocated_external_directory(args.home / 'Maintenance/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html')
        pairs = [(target_catalogue, reader), (destination, page)]
        originals = [(target, target.read_bytes(), new) for target, new in pairs]
        base = relocated_external_directory(args.home / 'Maintenance/repository-history/2026-12-06-pc-working-storage')
        backup = Path(tempfile.mkdtemp(prefix='reader-refresh-originals-', dir=base))
        receipt = []
        for target, old, new in originals:
            name = hashlib.sha256(old).hexdigest()+'.html'
            (backup/name).write_bytes(old)
            receipt.append({'path': str(target), 'original_sha256': hashlib.sha256(old).hexdigest(),
                            'recovery': name, 'published_sha256': hashlib.sha256(new).hexdigest()})
        (backup/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        pointer = args.home / '.pc-working-storage.json'
        pointer_raw = pointer.read_bytes(); manifest = args.home / json.loads(pointer_raw)['manifest']
        with tempfile.TemporaryDirectory() as temp:
            controls = []
            for i, (target, old, new) in enumerate(originals):
                staged = Path(temp)/str(i); staged.write_bytes(new)
                controls.append({'path': str(target), 'source': str(staged),
                                 'sha256': hashlib.sha256(new).hexdigest(), 'bytes': len(new),
                                 'expected_sha256': hashlib.sha256(old).hexdigest(),
                                 'role': 'state' if target == destination else 'control'})
            guards = [{'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size}
                      for p in (pointer, manifest, source_catalogue)]
            guards.append({'path': str(freshness_guard[0]), 'sha256': freshness_guard[1],
                           'bytes': freshness_guard[0].stat().st_size})
            publish_controls({'lock': str(args.home/'pc-reader-publication'), 'controls': controls,
                              'guards': guards, 'guard_checkpoints': 'publication-phases'})
        print('Refreshed PC readers; original bytes and receipt retained at', backup)
        return
    if args.publish:
        destination = args.home / 'START-HERE.html'
        with state_lock(destination):
            if destination.exists():
                raise FileExistsError(destination)
            page, routes, source_catalogue, freshness_guard = build(args.home, args.source)
            target_catalogue = relocated_external_directory(args.home / 'Maintenance/repository-history/2026-12-06-cross-drive-catalogue/pc-index.html')
            if sha(source_catalogue) != sha(target_catalogue.with_name('index.html')):
                raise ValueError('Copied dated catalogue differs from retained original')
            reader = pc_catalogue(source_catalogue, routes)
            if sha(freshness_guard[0]) != freshness_guard[1]:
                raise ValueError('Figure 2 producer pointer changed before publication; retry')
            create_atomic(target_catalogue, reader)
            create_atomic(destination, page)
    else:
        page, routes, source_catalogue, freshness_guard = build(args.home, args.source)
        pc_catalogue(source_catalogue, routes)
    print(f'Validated {len(page)} bytes' + (' and created landing page' if args.publish else '; not published'))


if __name__ == '__main__':
    main()
