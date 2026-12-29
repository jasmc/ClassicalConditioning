"""Read-only ownership, active-link, relocation and evidence checks.

Use --external to authenticate current external artifacts and archive payloads.
No rendering, transfer, pruning or scientific selection is performed.
"""
from __future__ import annotations

from pathlib import Path as _CommandPath
import sys as _command_sys
_COMMAND_REPOSITORY = next(p for p in _CommandPath(__file__).resolve().parents
                           if (p / "pyproject.toml").is_file() and (p / "src/classical_conditioning").is_dir())
_command_sys.path[:0] = [str(_COMMAND_REPOSITORY), str(_COMMAND_REPOSITORY / "src")]

import argparse
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = _COMMAND_REPOSITORY
sys.path.insert(0, str(ROOT / 'src'))
from classical_conditioning.external_artifacts import resolve_artifact, sha256, check_study_sources, relocated_external_directory, normalized_reference, joaquim_root
from classical_conditioning.pc_working_storage import pc_destination
from classical_conditioning.evidence_routes import routes, verify

LINK = re.compile(r'(?<!!)\[[^\]]+\]\((<[^>]+>|[^)]+)\)')


def link_parts(reference: str) -> tuple[str, str]:
    """Split before decoding so escaped #, + and % remain filename characters."""
    if reference.lower().startswith('file:'):
        url = urlsplit(reference)
        if url.netloc.lower() not in ('', 'localhost') or not url.path.startswith('/'):
            raise ValueError('Expected an absolute local file URL')
        target = unquote(url.path, errors='strict')
        if re.match(r'^/[a-zA-Z]:/', target):
            target = target[1:]
        if target.startswith('//') or '\x00' in target:
            raise ValueError('Invalid local file path')
        return target, url.fragment
    target, _, fragment = reference.partition('#')
    return unquote(target), fragment


def recorded_path(value: str, repo: Path, aliases=(), *, base: Path | None = None) -> Path:
    """Resolve explicit old checkout roots without rewriting recorded bytes.

    This is a local verification alias, not an external-payload substitution.
    Unknown absolute paths retain their external identity.
    """
    text = re.sub('/+', '/', str(value).replace('\\', '/'))
    for alias in (str(repo), *aliases):
        root = alias.replace('\\', '/').rstrip('/')
        if text == root or text.startswith(root + '/'):
            relative = text[len(root):].lstrip('/')
            if '..' in Path(relative).parts:
                raise ValueError('Recorded repository path escapes its checkout alias')
            return (repo / relative).resolve()
    # This recorded alias has a fixed meaning. Translate it lexically on every host.
    if text.upper().startswith('J:/'):
        return Path('/Volumes/JOAQUIM') / text[3:]
    if PureWindowsPath(text).drive and PureWindowsPath(text).drive.casefold() != repo.drive.casefold():
        return Path(text)
    path = Path(normalized_reference(text, repo))
    if (PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()) and not path.is_absolute():
        return path
    if path.is_absolute() and not path.is_relative_to(repo):
        return path
    return (path if path.is_absolute() else (base or repo) / path).resolve()


def markdown_anchors(path: Path) -> set[str]:
    body = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
    anchors = set(re.findall(r'<a\b[^>]*\bid=["\']([^"\']+)', body))
    counts: dict[str, int] = {}
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*$', body, flags=re.M):
        heading = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', heading)
        slug = re.sub(r'[^\w -]', '', heading.casefold()).replace(' ', '-')
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        anchors.add(slug if not count else f'{slug}-{count}')
    return anchors


def check_study_index(repo):
    """Validate identities lexically. Resolving study roots would mount external storage."""
    index = repo / 'docs/paper/study-sources.json'
    if not index.is_file():
        return []
    data = json.loads(index.read_bytes())
    issues, seen = [], set()
    for root in {data['root'], *(e['root'] for e in data['entries'] if 'root' in e)}:
        if (not (PurePosixPath(root).is_absolute() or PureWindowsPath(root).is_absolute())
                or '..' in PureWindowsPath(root).parts or Path(root).is_relative_to(repo)):
            issues.append('Study source root must be absolute and external: ' + root)
    for entry in data['entries']:
        ref = entry['reference']
        if ref in seen:
            issues.append('Duplicate study reference: ' + ref)
        seen.add(ref)
        for field in ('reference', 'path'):
            value = entry[field]
            if not value or ':' in value or PureWindowsPath(value).anchor or '..' in PureWindowsPath(value).parts:
                issues.append('Invalid study ' + field + ': ' + value)
        if not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
            issues.append('Invalid study source SHA-256: ' + ref)
    return issues


def check(repo: Path = ROOT, *, external: bool = False, project_evidence: bool = False) -> dict:
    repo = repo.resolve()
    issues: list[str] = []
    unavailable: list[str] = []
    historical_gaps = []
    issues.extend(check_study_sources(repo, external=True) if external else check_study_index(repo))
    policy = json.loads((repo / 'docs/project-maintenance/structure-policy.json').read_text(encoding='utf-8'))
    moved = routes(repo)
    if policy.get('requires_evidence_routes') and not moved:
        issues.append('Missing evidence routes')
    authenticated = {}
    deferred = set()
    for key, entry in moved.items():
        if project_evidence or external:
            try:
                authenticated[key] = verify(repo, entry)
            except (OSError, ValueError) as error:
                issues.append(f'Unavailable or changed evidence: {key} ({error})')
        else:
            deferred.add(entry[0])
    aliases = policy.get('recorded_repository_roots', [])
    reading_catalogue = repo / 'docs/paper/figures/review-library.json'
    if reading_catalogue.is_file():
        spec = importlib.util.spec_from_file_location('review_library', repo / 'scripts/reviews/library.py')
        library = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(library)
        reading_report = library.check(json.loads(reading_catalogue.read_text(encoding='utf-8')), repo, external=external)
        issues.extend('Review library: ' + issue for issue in reading_report['issues'])
        historical_gaps = reading_report.get('historical_gaps', [])
    exceptions = set(policy['compatibility_files'])
    for path in (repo / 'docs').rglob('*'):
        if not path.is_file():
            continue
        key = path.relative_to(repo).as_posix()
        if key not in exceptions and not any(key.startswith(prefix) for prefix in policy['active_doc_prefixes']):
            issues.append('Misplaced documentation: ' + key)
        if key.startswith('docs/running-analysis/') and path.suffix == '.md':
            body = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
            headings = re.findall(r'^#{1,6}\s+(.+)$', body, flags=re.M)
            for heading in headings:
                if any(heading.casefold().startswith(prefix.casefold()) for prefix in policy.get('future_work_headings', [])):
                    issues.append('Future work/progress in operational guide: ' + key + ' -> ' + heading)
    for path in (repo / 'Plans').rglob('*'):
        if path.is_relative_to(repo / 'Plans' / 'extra'):
            continue
        if path.is_file() and path.name not in {'README.md', 'IMPLEMENTATION_STEP_INDEX.md'} and not re.fullmatch(r'\d{2}(?:\.\d+)?_[A-Z0-9_]+\.md', path.name):
            issues.append('Misplaced plan material: ' + path.name)
    for key in policy['forbidden_paths']:
        if (repo / key).exists():
            issues.append('Superseded layout remains: ' + key)
    archive = repo / 'records/repository-archive'
    moves = json.loads((archive / 'relocations.json').read_text(encoding='utf-8'))['repository_moves']
    if policy.get('requires_evidence_routes'):
        for key, (name, _) in moved.items():
            target = moves.get(key, '').replace('\\', '/')
            if not target.endswith('/' + name) or (project_evidence and Path(target) != repo.parent / name):
                issues.append('Evidence route disagrees with reader: ' + key)
    for original in moves:
        key = original
        seen = set()
        while key in moves:
            if key in seen:
                issues.append('Relocation cycle: ' + original)
                break
            seen.add(key)
            key = moves[key]
        else:
            if key not in moved and not (PurePosixPath(key).is_absolute() or PureWindowsPath(key).is_absolute()) and not (repo / key).is_file():
                issues.append('Missing relocation destination: ' + original + ' -> ' + key)
    index = json.loads((repo / 'records/frozen-analyses/index.json').read_text(encoding='utf-8'))
    main_manifest = repo / policy['migration_manifest']
    manifests = [main_manifest, *[p for p in sorted((repo / 'records/repository-history').glob('*/migration.json')) if p != main_manifest]]
    # Frozen-index requirements cannot be relaxed by mutable-index policy.
    protected = [(entry, False) for entry in index['files']]
    relocated_originals = {}
    for manifest in manifests:
        transaction = json.loads(manifest.read_text(encoding='utf-8'))
        protected.extend((entry, True) for entry in transaction.get('protected_files', []))
        for row in transaction.get('dispositions', []):
            original = row.get('preserved_original')
            if original in moved:
                for alias in (row['original_path'], row['canonical_path']):
                    relocated_originals[alias.replace('\\', '/'), row['sha256']] = original
    protected_documents = {entry['path'] for entry, _ in protected}
    originals = {(entry['path'], entry['sha256']): entry['preserved_original']
                 for entry in policy.get('mutable_index_originals', [])}
    checked = set()
    for entry, migration_original in protected:
        key = entry['path']
        identity = (key, entry['sha256'], migration_original)
        if identity in checked:
            continue
        checked.add(identity)
        path = repo / key
        original = originals.get((key, entry['sha256'])) if migration_original else None
        if key in moved and not original:
            if moved[key][1] != entry['sha256']:
                issues.append('Preserved bytes changed: ' + key)
            continue
        if original:
            # Only named live recovery indexes can have evolving bytes. Their
            # migration originals remain checked independently and exactly.
            if key not in {'records/repository-archive/ARTIFACT_INDEX.md',
                           'records/repository-archive/verified-artifact-locations.json'}:
                issues.append('Invalid mutable index exception: ' + key)
                continue
            snapshot = repo / original
            if (not snapshot.resolve().is_relative_to(repo / 'records/repository-history')
                    or not path.is_file() or not snapshot.is_file()
                    or sha256(snapshot) != entry['sha256']):
                issues.append('Preserved index original changed: ' + key)
            continue
        if not path.is_file() or sha256(path) != entry['sha256']:
            issues.append('Preserved bytes changed: ' + key)
    # Current links must work directly. Historical evidence is byte-preserved
    # and uses the resolver; its old relative links are not current guidance.
    documents = [repo / 'README.md', repo / 'AGENTS.md']
    for folder in ('docs', 'Plans'):
        documents.extend((repo / folder).rglob('*.md'))
    documents.extend((repo / '.agents/skills').rglob('*.md'))
    for key in policy.get('active_navigation', []):
        if key in moved:
            continue
        if not (repo / key).is_file():
            issues.append('Missing active navigation: ' + key)
        documents.append(repo / key)
    catalogue = policy.get('script_catalogue')
    if catalogue:
        catalogue_path = repo / catalogue
        if not catalogue_path.is_file():
            issues.append('Missing script catalogue: ' + catalogue)
        else:
            body = catalogue_path.read_text(encoding='utf-8')
            for path in (repo / 'scripts').rglob('*'):
                if path.is_file() and path.suffix.lower() in {'.py', '.js', '.cjs', '.mjs', '.r', '.html', '.ps1'}:
                    relative = path.relative_to(repo / 'scripts').as_posix()
                    if f']({relative})' not in body:
                        issues.append('Uncatalogued script: ' + relative)
    documents.extend((repo / 'records/frozen-analyses').rglob('README.md'))
    documents.extend([repo / 'records/frozen-analyses/selections.md', repo / 'records/README.md',
                      repo / 'configs/README.md', repo / 'scripts/README.md', repo / 'legacy/README.md'])
    anchor_cache: dict[Path, set[str]] = {}
    for path in documents:
        key = path.relative_to(repo).as_posix()
        if not path.is_file():
            continue
        body = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
        for match in LINK.finditer(body):
            target = match[1].strip('<>')
            if target.startswith(('http:', 'https:', 'app:', 'codex:', 'mailto:')):
                continue
            try:
                target, fragment = link_parts(target)
            except ValueError as error:
                issues.append(f'Invalid active link: {key} -> {target} ({error})')
                continue
            if PureWindowsPath(target).drive:
                # Normalization can enumerate physical Windows drives. Decide on
                # ordinary off-volume links before that call, including file URLs.
                if not external and PureWindowsPath(target).drive.casefold() != repo.drive.casefold():
                    deferred.add(target)
                    continue
                logical = normalized_reference(target, repo)
                if not external and PureWindowsPath(logical).drive:
                    deferred.add(target)
                    continue
                if logical.startswith('/Volumes/JOAQUIM/'):
                    target = logical
            if target.startswith('/Volumes/'):
                if not external:
                    deferred.add(target)
                if external:
                    try:
                        if key not in protected_documents:
                            # Current navigation must name its existing home.
                            # Map the host volume, but do not recover an old link.
                            working = pc_destination(target.rstrip('/'), directory=target.endswith('/'))
                            candidate = working or Path(target)
                            if working is None and (target == '/Volumes/JOAQUIM' or target.startswith('/Volumes/JOAQUIM/')):
                                root = joaquim_root()
                                relative = PurePosixPath(target).relative_to('/Volumes/JOAQUIM')
                                candidate = root.joinpath(*relative.parts)
                                if '..' in relative.parts or not candidate.resolve().is_relative_to(root.resolve()):
                                    raise ValueError('Active external link escapes JOAQUIM')
                            if not candidate.exists():
                                raise FileNotFoundError(target)
                        elif target.endswith('/'):
                            if not relocated_external_directory(target.rstrip('/'), repo=repo).is_dir():
                                raise FileNotFoundError(target)
                        else:
                            resolve_artifact(target, repo=repo)
                    except FileNotFoundError:
                        unavailable.append(key + ': ' + target)
                    except ValueError as error:
                        prefix = 'Historical external link changed: ' if key in protected_documents else ''
                        issues.append(prefix + key + ': ' + str(error))
                continue
            # Classify relative links lexically, before resolving a sibling drive or mount.
            if not external and target and not PureWindowsPath(target).drive:
                candidate = Path(os.path.abspath(path.parent / target))
                if not candidate.is_relative_to(repo):
                    if not project_evidence or not candidate.is_relative_to(repo.parent):
                        deferred.add(target)
                        continue
                    try:
                        for part in reversed((candidate, *candidate.parents)):
                            if part == repo.parent or not part.is_relative_to(repo.parent):
                                continue
                            if part.is_symlink() or part.is_junction():
                                raise ValueError(f'Redirected project link: {part}')
                    except (OSError, ValueError) as exc:
                        issues.append(str(exc))
                        continue
            destination = recorded_path(target, repo, aliases, base=path.parent) if target else path
            if destination.is_relative_to(repo):
                logical = destination.relative_to(repo).as_posix()
                if logical in moved:
                    if logical not in authenticated:
                        continue
                    destination = authenticated[logical]
            if not destination.exists():
                issues.append('Broken active link: ' + key + ' -> ' + target)
            elif fragment and destination.suffix == '.md':
                destination = destination.resolve()
                if destination not in anchor_cache:
                    anchor_cache[destination] = markdown_anchors(destination)
                if unquote(fragment) not in anchor_cache[destination]:
                    issues.append('Broken heading link: ' + key + ' -> ' + target + '#' + fragment)
    state_paths = sorted((repo / 'docs/paper/figures').rglob('current-state.json'))
    state_paths += [repo / key for key in policy.get('additional_figure_states', [])]
    collection = repo / 'docs/paper/figures/main-paper-current-state.json'
    if collection.is_file():
        state_paths.append(collection)
    registry_path = repo / 'configs/paper-figures/behavior-paper.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8')).get('panels', {}) if registry_path.is_file() else {}
    for panel_id, panel in registry.items():
        selection = panel.get('scoped_selection_record')
        if selection and ('/history/' in selection or not (repo / selection).is_file()):
            issues.append('Invalid current scientific selection: ' + panel_id + ' -> ' + selection)
    for state_path in state_paths:
        if not state_path.is_file():
            issues.append('Missing figure state: ' + str(state_path.relative_to(repo)))
            continue
        state = json.loads(state_path.read_text(encoding='utf-8'))
        def resolved(value):
            return recorded_path(value, repo, aliases)
        entries = list(state.get('scientific_selection', {}).get('records', []))
        selected_paths = {resolved(item['path']) for item in entries}
        # A panel-only/exploratory state must not be compared with every panel
        # of its parent figure. Only the whole-figure summary owns that check.
        whole_figure = re.fullmatch(r'figure-(\d+)', state_path.parent.name)
        if whole_figure:
            figure_number = int(whole_figure[1])
            for panel_id, panel in registry.items():
                selection = panel.get('scoped_selection_record')
                if re.match(rf'^fig-{figure_number}[A-Za-z]', panel_id) and selection:
                    if resolved(selection) not in selected_paths:
                        issues.append('Scientific registry/state disagreement: ' + panel_id)
                    elif panel.get('scientific_definition'):
                        source = repo / selection
                        if source.is_file():
                            definition = json.loads(source.read_text(encoding='utf-8')).get('scientific_definition')
                            if definition is not None and definition != panel['scientific_definition']:
                                issues.append('Scientific definition/selection disagreement: ' + panel_id)
            for mapping in state.get('draft', {}).get('condition_order', []):
                panel_id = f"fig-{figure_number}{mapping['display_panel']}"
                recorded = registry.get(panel_id, {}).get('presentation_mapping')
                if recorded is not None and any(recorded.get(k) != mapping.get(k)
                                                for k in ('display_panel', 'source_panel', 'condition', 'fish_id')):
                    issues.append('Presentation mapping/state disagreement: ' + panel_id)
        entries += list(state.get('preserved_figures', {}).values())
        # Direct bound objects are current requirements. Do not recursively
        # demand that historical provenance inside evidence match today's code.
        entries += [value for value in state.values()
                    if isinstance(value, dict) and 'path' in value and 'sha256' in value]
        frozen_entries = [value for value in state.get('frozen_display', {}).values()
                          if isinstance(value, dict) and 'path' in value and 'sha256' in value]
        entries += frozen_entries
        # A start ticket describes the bytes before an edit, not today's live
        # checkout. Like a frozen legend, it may need exact historical recovery.
        historical_entries = list(frozen_entries)
        if isinstance(state.get('start_ticket'), dict):
            historical_entries.append(state['start_ticket'])
        entries += [value for value in state.get('draft', {}).values()
                    if isinstance(value, dict) and 'path' in value and 'sha256' in value]
        for figure in state.get('figures', []):
            if not (repo / figure['state']).is_file():
                issues.append('Missing collection figure state: ' + figure['state'])
        for item in entries:
            path = resolved(item['path'])
            if path.is_relative_to(repo):
                logical = path.relative_to(repo).as_posix()
                if logical in moved:
                    if moved[logical][1] != item['sha256']:
                        issues.append('Bound figure record changed: ' + str(path))
                    continue
                if not path.is_file() or sha256(path) != item['sha256']:
                    # Historical evidence may retain a mutable logical path.
                    # Only exact recorded recovery is permitted;
                    # active draft edits must still fail on the direct bytes.
                    try:
                        if not any(item is entry for entry in historical_entries):
                            raise ValueError('Active draft requires direct bytes')
                        original = relocated_originals.get((logical, item['sha256']))
                        if original:
                            if moved[original][1] != item['sha256']:
                                raise ValueError('Incorrect historical binding')
                            # The route loop authenticates these bytes in project mode.
                            # Checkout-only validation must not open project storage.
                            continue
                        resolve_artifact(path, expected_sha256=item['sha256'], repo=repo)
                    except (ValueError, FileNotFoundError):
                        issues.append('Bound figure record changed: ' + str(path))
            elif external:
                try:
                    resolve_artifact(item['path'], expected_sha256=item['sha256'], repo=repo)
                except FileNotFoundError as error:
                    unavailable.append(str(error))
                except ValueError as error:
                    issues.append(str(error))
    verified_transactions = []
    dispositions = []
    for binding in policy.get('archive_dispositions', []):
        path = repo / binding['path']
        if (not path.resolve().is_relative_to(archive) or not path.is_file()
                or sha256(path) != binding['sha256']):
            issues.append('Archive disposition changed: ' + binding['path'])
        else:
            dispositions.append(json.loads(path.read_text(encoding='utf-8')))
    if external:
        try:
            volume = relocated_external_directory('/Volumes/JOAQUIM', repo=repo)
        except (FileNotFoundError, ValueError):
            volume = None
        if volume is None:
            unavailable.append('Historical archive unavailable. External verification is incomplete.')
        else:
            spec = importlib.util.spec_from_file_location('repository_archive_check', repo / 'scripts/maintenance/archive.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for manifest_path in [archive / 'transfer-inventory.json', *sorted(archive.glob('*/transfer-inventory.json'))]:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                try:
                    audit = module.audit_payload(manifest, Path(manifest['archive_root']), dispositions=dispositions)
                    verified_transactions.append({'manifest': str(manifest_path.relative_to(repo)), **audit})
                except FileNotFoundError as error:
                    unavailable.append(str(error))
                except (ValueError, OSError) as error:
                    issues.append(str(error))
            locations = json.loads((archive / 'verified-artifact-locations.json').read_text(encoding='utf-8'))['entries']
            for entry in locations:
                try:
                    resolve_artifact(entry['references'][0], expected_sha256=entry['sha256'], repo=repo)
                except FileNotFoundError as error:
                    unavailable.append(str(error))
                except ValueError as error:
                    issues.append(str(error))
    return {'issues': sorted(set(issues)), 'unavailable_external_evidence': sorted(set(unavailable)),
            'verified_project_files': len(authenticated), 'unchecked_external_links': sorted(deferred),
            'historical_browser_gaps': historical_gaps,
            'protected_files_checked': len(checked), 'current_states_checked': len(state_paths),
            'verified_transactions': verified_transactions,
            'external_verification': 'not-requested' if not external else 'incomplete' if unavailable else 'passed' if not issues else 'failed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external', action='store_true')
    parser.add_argument('--project-evidence', action='store_true',
                        help='Verify routed files and sibling links without resolving other drives.')
    args = parser.parse_args()
    result = check(external=args.external, project_evidence=args.project_evidence)
    print(json.dumps(result, indent=2))
    return int(bool(result['issues'] or (args.external and result['unavailable_external_evidence'])))


if __name__ == '__main__':
    raise SystemExit(main())
