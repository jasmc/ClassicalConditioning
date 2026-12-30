"""Guarded publication of the ordered figure browser and its reading catalogue."""
from contextlib import ExitStack
from pathlib import Path, PureWindowsPath
from scripts.reviews.figure_shelf import browser_path
from collections import defaultdict
import hashlib
import html
import json
import os
import shutil
import tempfile
from urllib.parse import quote

from scripts.reviews.versions import Catalogue, figure_page, natural, packed, sha, scope_key, source_files, GENERATED
from scripts.reviews.versions import version_references
from scripts.reviews.panel_defaults import home_panel_links
from classical_conditioning.figure_workspace import Snapshot
from scripts.maintenance.storage_migration import publish_controls, digest
from classical_conditioning.figure_workspace import state_lock
from classical_conditioning.external_artifacts import normalized_reference, resolve_artifact, relocated_external_directory


def ordered_groups(catalogue):
    grouped=defaultdict(list);shared=[]
    import re
    for group in catalogue['groups']:
        match=re.match(r'figure-0*(\d+)',group['id'])
        for entry in group['entries']:
            figure=int(match[1]) if match else None
            if figure is None:
                m=re.search(r'(?:^|/)figures/figure-0*(\d+)(?:/|$)',entry['path'])
                if m:figure=int(m[1])
            (grouped[figure] if figure is not None else shared).append(entry)
    result=[]
    def key(entry):
        match=re.search(r'/(panels?-[a-z](?:-[a-z])*)/',entry['path'])
        return (0 if entry.get('kind')=='generated_navigation' else 1,
                scope_key(match[1] if match else 'assembly'),natural(entry['title']))
    for number in sorted(grouped):
        result.append(dict(id='figure-'+str(number),figure=number,title='Figure '+str(number),
                           context='Panels, retained versions, legends and studies.',entries=sorted(grouped[number],key=key)))
    if shared:result.append(dict(id='shared-studies',title='Shared discussions and recovery',
                                 context='Shared material has one maintained home.',entries=sorted(shared,key=key)))
    return result


def retained_reconciliation_source(row, locator, current_rows, repo):
    """Authenticate a former live source from an explicitly declared retained location."""
    expected = row['sha256']
    size = row['bytes']
    if set(locator) == {'embedded_in'} and Path(row['path']).suffix.lower() == '.svg':
        from scripts.reviews.versions import SavedHTML
        enclosing = current_rows[locator['embedded_in']]
        path = resolve_artifact(enclosing['path'], repo=repo, expected_sha256=enclosing['sha256'],
                                allow_historical=False)
        raw = path.read_bytes()
        if sha(raw) != enclosing['sha256'] or len(raw) != enclosing['bytes']:
            raise ValueError('Reconciliation wrapper changed: ' + str(path))
        visuals = SavedHTML(raw.decode('utf-8')).visuals
        matches = [item['raw'] for item in visuals if item.get('ext') == '.svg'
                   and len(item['raw']) == size and sha(item['raw']) == expected]
        if len(matches) != 1:
            raise ValueError('No unique exact embedded reconciliation source: ' + row['path'])
        return
    if set(locator) == {'git_commit', 'live_sha256', 'live_bytes'}:
        import re
        import subprocess
        commit = locator['git_commit']
        path = Path(row['path'])
        if (not re.fullmatch('[a-f0-9]{40}', commit) or path.anchor or '..' in path.parts
                or not path.is_relative_to(Path('docs/paper/figures'))):
            raise ValueError('Invalid Git location for reconciliation source: ' + row['path'])
        result = subprocess.run(
            ['git', '-C', str(repo), 'cat-file', 'blob', commit + ':' + path.as_posix()],
            capture_output=True, check=False,
        )
        if result.returncode or len(result.stdout) != size or sha(result.stdout) != expected:
            raise ValueError('Git reconciliation source changed or unavailable: ' + row['path'])
        return
    raise ValueError('Unsupported retained reconciliation source: ' + row['path'])


def reconciled_history(outputs, publication, *, historical_gaps=None, repo=None):
    """Authenticate explicit historical dispositions and the replacement live bytes."""
    return _reconciliation_exclusions(outputs, publication, historical_gaps=historical_gaps,
                                      repo=repo, missing_recoveries=None)


def _version_sources(versions):
    for version in versions:
        for ref in version_references(version):
            if ref.get('path') and ref.get('sha256'):
                yield (ref['path'], ref['sha256']), ref


def _source_index(ledger, versions, excluded, summary):
    """Check each exact identity once. Preserve ledger metadata and verification order."""
    refs = {(r['path'], r['sha256']): r for r in ledger}
    ledger_keys = set(refs)
    version_keys = set()
    for key, ref in _version_sources(versions):
        version_keys.add(key)
        refs.setdefault(key, ref)
    groups = {}
    if summary is not None:
        for name, keys in [('version_only', version_keys - ledger_keys),
                           ('both', version_keys & ledger_keys),
                           ('ledger_only', ledger_keys - version_keys)]:
            summary[name] = dict(registered=len(keys), reconciled=len(keys & excluded),
                                 checked=0, failed=0)
            groups.update(dict.fromkeys(keys, name))
    return {k: v for k, v in refs.items() if k not in excluded}, groups


def _reconciliation_exclusions(outputs, publication, *, historical_gaps, repo, missing_recoveries):
    """Identify old identities that must not be checked against today's live bytes.

    Only package diagnostics can collect missing recoveries and continue. A
    missing copy still fails verification and is never an approved historical gap.
    """
    if 'reconciliation' not in publication:
        return set()
    from classical_conditioning.external_artifacts import REPOSITORY
    repo = REPOSITORY if repo is None else Path(repo)
    ref = publication['reconciliation']
    def read_bound(path, expected):
        path = Path(path)
        # Stored control and recovery paths may come from the other host.
        path = resolve_artifact(path if path.anchor or PureWindowsPath(path).drive else outputs / path,
                                expected_sha256=expected)
        raw = path.read_bytes()
        if sha(raw) != expected:
            raise ValueError('Reconciliation record changed: ' + str(path))
        return json.loads(raw)
    receipt = read_bound(ref['path'], ref['sha256'])
    rows = read_bound(receipt['prior_ledger_path'], receipt['prior_ledger_sha256'])
    previous = read_bound(receipt['prior_model_path'], receipt['prior_model_sha256'])
    identities = {(r['path'], r['sha256']) for r in rows}
    identities.update(key for key, _ in _version_sources(previous['versions']))
    def historical_identity(reference):
        normalized = normalized_reference(reference, repo)
        pc_prefix = '/Volumes/JOAQUIM/Analysis + Paper/ClassicalConditioning Outputs/'
        if normalized.startswith(pc_prefix):
            return '/Volumes/JOAQUIM/ClassicalConditioning Outputs/' + normalized[len(pc_prefix):]
        return normalized

    # A later inventory can identify the exact original without changing
    # a historical receipt or replacing the current selection.
    registry = repo / 'records/repository-archive/verified-artifact-locations.json'
    originals = json.loads(registry.read_bytes()).get('entries', []) if registry.is_file() else []

    def recovered_since_receipt(reference, expected):
        key = normalized_reference(reference, repo)
        if not any(item['sha256'] == expected and any(
                normalized_reference(ref, repo) == key for ref in item['references'])
                for item in originals):
            return False
        resolve_artifact(reference, expected_sha256=expected, repo=repo)
        return True

    current = set()
    former = set()
    history = set()
    current_rows = {row['path']: row for row in receipt['current_sources']}
    retained = publication.get('retained_reconciliation_sources', {})
    if not set(retained).issubset(current_rows):
        raise ValueError('Retained source was never bound by reconciliation')
    for row in current_rows.values():
        reference = row['path']
        if reference in retained:
            retained_reconciliation_source(row, retained[reference], current_rows, repo)
            former.add(historical_identity(reference))
            if 'git_commit' in retained[reference]:
                locator = retained[reference]
                live = resolve_artifact(reference, repo=repo, expected_sha256=locator['live_sha256'],
                                        allow_historical=False)
                if live.stat().st_size != locator['live_bytes']:
                    raise ValueError('Replacement reconciliation state changed: ' + str(live))
                current.add(live.resolve())
            history.add((reference, row['sha256']))
        else:
            path = resolve_artifact(reference, expected_sha256=row['sha256'], allow_historical=False)
            if path.stat().st_size != row['bytes']:
                raise ValueError('Reconciled source size changed: ' + str(path))
            current.add(path.resolve())
    gaps = []
    for row in receipt['transitions']:
        identity = (row['path'], row['sha256'])
        if (identity not in identities or
                (historical_identity(row['path']) not in former and
                 resolve_artifact(row['path'], allow_historical=False).resolve() not in current)):
            raise ValueError('Reconciliation does not bind both source generations: ' + row['path'])
        recovery = row.get('recovered_path')
        if bool(recovery) == bool(row.get('unavailable_reason')):
            raise ValueError('Historical transition needs an exact recovery or a recorded gap')
        if recovery:
            try:
                resolve_artifact(recovery, expected_sha256=row['sha256'])
            except FileNotFoundError as exc:
                if missing_recoveries is None:
                    raise
                missing_recoveries.append('Browser reconciliation verification failed: ' + str(exc))
        elif row['kind'] == 'legend':
            raise ValueError('Recovered legend required for this transition')
        elif identity not in history and not recovered_since_receipt(*identity):
            gaps.append({key: row[key] for key in ('path', 'sha256', 'unavailable_reason')})
        history.add(identity)
    if historical_gaps is not None:
        historical_gaps.extend(gaps)
    return history


def _reading_members(review, publication):
    """Resolve the active reading set, including files bound by older snapshots."""
    snapshot = (review.parent / publication['snapshot']).resolve()
    name = publication.get('snapshot_manifest', 'manifest.json')
    if snapshot.parent != review.resolve() or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid reading snapshot location')
    manifest_path = (snapshot / name).resolve()
    if manifest_path.parent != snapshot:
        raise ValueError('Reading manifest outside snapshot')
    raw = manifest_path.read_bytes()
    if sha(raw) != publication['manifest_sha256']:
        raise ValueError('Active reading manifest changed')
    manifest = json.loads(raw)
    members = {}
    reused = manifest.get('retained_readings', [])
    if len(reused) != publication.get('retained_readings', 0):
        raise ValueError('Reading reference count changed')
    for row in manifest['files'] + reused:
        key = row['path']
        if not key.startswith('reading/'):
            continue
        owner = row.get('snapshot', snapshot.name)
        directory = (review / owner).resolve()
        path = (directory / key).resolve()
        if (directory.parent != review.resolve() or directory.name != owner
                or not path.is_relative_to(directory / 'reading') or key in members):
            raise ValueError('Invalid reading member: ' + key)
        if digest(path) != row['sha256'] or path.stat().st_size != row['bytes']:
            raise ValueError('Active reading member changed: ' + key)
        members[key] = dict(row, snapshot=owner)
    return manifest, members


def verify_package(outputs, *, sources=True, historical_gaps=None, source_summary=None):
    """Authenticate the generated browser and its exact declared source identities."""
    outputs=relocated_external_directory(outputs);control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    if not control.is_file():
        return [] if source_summary is None else ['Browser publication missing: ' + str(control)]
    publication=json.loads(control.read_text(encoding='utf-8'));issues=[]
    if publication.get('retained_readings'):
        try:
            _reading_members(control.parent, publication)
        except (OSError, ValueError, KeyError) as error:
            issues.append(str(error))
    if publication.get('snapshot_manifest'):
        # The previous full manifest remains historical evidence. The active
        # inventory authenticates the files retained by the current publication.
        snapshot = (outputs / publication['snapshot']).resolve()
        name = Path(publication['snapshot_manifest'])
        try:
            if not snapshot.is_relative_to(outputs.resolve()) or name.name != str(name):
                raise ValueError('Invalid active reading manifest location')
            active_manifest = snapshot / name
            if digest(active_manifest) != publication['manifest_sha256']:
                raise ValueError('Active reading manifest changed')
            for item in json.loads(active_manifest.read_bytes())['files']:
                member = (snapshot / item['path']).resolve()
                if not member.is_relative_to(snapshot) or digest(member) != item['sha256']:
                    raise ValueError('Active reading member changed: ' + item['path'])
        except (OSError, ValueError, KeyError) as error:
            issues.append(str(error))
    for item in publication.get('generated_pages',[]):
        p=outputs/item['path']
        if not p.is_file() or digest(p)!=item['sha256']:issues.append('Generated browser changed: '+str(p))
    if publication.get('versions'):
        row=publication['versions'];p=outputs/row['path']
        if not p.is_file() or digest(p)!=row['sha256']:issues.append('Version catalogue changed: '+str(p));return issues
        data=json.loads(p.read_bytes())
        seen=set()
        for item in data.get('versions',[]):
            if item['id'] in seen:issues.append('Duplicate version identity: '+item['id'])
            seen.add(item['id'])
        if sources:
            import zipfile
            archives=defaultdict(list)
            for item in data.get('inventory',[]):
                if item.get('archive_member'):
                    archives[item.get('archive_path')].append(item)
            for name,rows in archives.items():
                try:
                    matches=[r for r in data['inventory'] if r.get('path')==name and r.get('storage')=='archive']
                    if len(matches)!=1:raise ValueError('Missing unique ZIP inventory identity')
                    archive=resolve_artifact(name,expected_sha256=matches[0]['sha256'],allow_historical=False)
                    if archive.stat().st_size!=matches[0]['bytes']:raise ValueError('ZIP size mismatch')
                    with zipfile.ZipFile(archive) as z:
                        names=z.namelist(); declared=[r['archive_member'] for r in rows]
                        if len(names)!=len(set(names)) or len(declared)!=len(set(declared)) or set(names)!=set(declared)|{'MANIFEST.json'}:
                            raise ValueError('ZIP member set differs from catalogue')
                        if sha(z.read('MANIFEST.json'))!=matches[0].get('archive_control_sha256'):
                            raise ValueError('ZIP control member changed')
                        for row in rows:
                            raw=z.read(row['archive_member'])
                            if len(raw)!=row['bytes'] or sha(raw)!=row['sha256']:
                                raise ValueError('ZIP member identity changed: '+row['archive_member'])
                except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
                    issues.append('Archived supporting files changed: '+str(exc))
        for row in publication.get('payloads',[]):
            p=outputs/row['path']
            if not p.is_file() or digest(p)!=row['sha256']:issues.append('Generated artwork payload changed: '+str(p))
        if sources:
            guard=publication['source_guards'];p=outputs/guard['path']
            if not p.is_file() or digest(p)!=guard['sha256']:issues.append('Source identity ledger changed');return issues
            try:
                excluded = _reconciliation_exclusions(
                    outputs, publication, historical_gaps=historical_gaps, repo=None,
                    missing_recoveries=issues,
                )
            except (ValueError, KeyError, OSError) as exc:
                return issues + ['Browser reconciliation verification failed: ' + str(exc)]
            refs, groups = _source_index(json.loads(p.read_bytes()), data['versions'], excluded, source_summary)
            for key, item in refs.items():
                if source_summary is not None:
                    source_summary[groups[key]]['checked'] += 1
                try:
                    p=resolve_artifact(item['path'],expected_sha256=item['sha256'])
                    if 'bytes' in item and p.stat().st_size!=item['bytes']:
                        raise ValueError('Source size mismatch')
                except (ValueError, FileNotFoundError) as error:
                    if source_summary is not None:
                        source_summary[groups[key]]['failed'] += 1
                    issues.append('Browser source advanced: '+item['path']+'; '+str(error))
    return issues


def verify_previous_sources(outputs, catalogue, repo):
    """Changing a historical source requires reconciliation, never blind rebinding.

    Explicit current-state or catalogue identities may advance through their
    supported authoring flows; discovery still authenticates those exact bytes.
    """
    control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    if not control.is_file():return
    publication=json.loads(control.read_bytes());guard=publication.get('source_guards')
    if not guard:return
    model_ref=publication.get('versions')
    if model_ref:
        model_path=outputs/model_ref['path']
        if digest(model_path)!=model_ref['sha256']:raise ValueError('Version model changed')
    p=outputs/guard['path']
    if not p.is_file() or digest(p)!=guard['sha256']:raise ValueError('Source identity ledger changed')
    allowed={}
    for p in (repo/'docs/paper/figures').rglob('*state.json'):
        d=json.loads(p.read_bytes());active=d.get(d.get('default_display','draft'),{})
        if isinstance(active,dict):
            for key in ('working_svg','review','legend'):
                ref=active.get(key,{})
                if isinstance(ref,dict) and ref.get('path') and ref.get('sha256'):allowed[ref['path']]=ref['sha256']
    # The main-paper wrapper has its own guarded state, rather than a draft
    # subsection. Authenticate its selected figures/evidence before allowing
    # that exact HTML to advance like individual working reviews.
    collection_state = repo/'docs/paper/figures/main-paper-current-state.json'
    if collection_state.is_file():
        from scripts.paper.shared.collection import display_target
        selected = display_target(collection_state)['html']
        target = resolve_artifact(selected['path'], expected_sha256=selected['sha256'])
        allowed[str(target.resolve())] = selected['sha256']
    for group in catalogue['groups']:
        for entry in group['entries']:
            if entry.get('sha256') and entry.get('kind')!='generated_navigation' and entry['storage']=='outputs':allowed[str(outputs/entry['path'])]=entry['sha256']
    history = reconciled_history(outputs, publication)
    for row in json.loads((outputs/guard['path']).read_bytes()):
        if (row['path'], row['sha256']) in history:
            continue
        target=resolve_artifact(row['path'])
        if not target.is_file():raise ValueError('Browser source missing: '+str(target))
        observed=digest(target)
        if observed!=row['sha256'] and observed!=allowed.get(str(target)):raise ValueError('Historical browser source changed; preserve and reconcile: '+str(target))


def carry_archived_support(inventory, prior_inventory):
    """Reattach historic member identities only to the same rediscovered ZIP bytes."""
    members = [r for r in prior_inventory if r.get('archive_member')]
    if not members:
        return
    old_containers = {r['path']:r for r in prior_inventory if r.get('archive_control_sha256')}
    current = {normalized_reference(r['path']).casefold():r for r in inventory
               if r.get('storage') == 'archive' and r.get('path', '').lower().endswith('.zip')}
    mappings = {}
    for path in {r['archive_path'] for r in members}:
        old = old_containers.get(path)
        new = current.get(normalized_reference(path).casefold())
        if not old or not new or (old['sha256'], old['bytes']) != (new['sha256'], new['bytes']):
            raise ValueError('Archived supporting ZIP missing or changed: ' + path)
        new.update(archive_control_sha256=old['archive_control_sha256'], role=old['role'])
        mappings[path] = new['path']
    inventory.extend(dict(row, archive_path=mappings[row['archive_path']]) for row in members)


def build(catalogue, output_root, archive_root, repo, *, check, page):
    outputs=relocated_external_directory(output_root, for_write=True).resolve();archive=relocated_external_directory(archive_root).resolve();repo=Path(repo).resolve()
    if not outputs.is_dir() or outputs.is_relative_to(repo):raise ValueError('Use an existing external output root')
    if str(outputs).startswith('/Volumes/') and not Path('/Volumes/JOAQUIM').is_mount():raise ValueError('JOAQUIM unavailable')
    report=check(catalogue,repo,outputs,archive,external=True,check_browser_sources=False)
    if report['issues']:raise ValueError('\n'.join(report['issues']))
    review=outputs/browser_path(outputs,'review-library');review.mkdir(exist_ok=True)
    control=review/'catalogue-publication.json';prior=json.loads(control.read_bytes()) if control.is_file() else {}
    from scripts.reviews.figure_shelf import compact_navigation, guide, landing_path, publish_landing
    landing=landing_path(outputs)
    consolidated=landing!=outputs/'START-HERE.html'
    for path,key in [(landing,'html_sha256'),(outputs/'REVIEW-LIBRARY.md','markdown_sha256')]:
        if path.exists() and sha(path.read_bytes())!=prior.get(key):raise ValueError(str(path.name)+' has unrecorded edits; preserve and reconcile them')
    verify_previous_sources(outputs,catalogue,repo)
    groups=ordered_groups(catalogue)
    before_pages={p:p.read_bytes() if p.is_file() else None for p in
                  [outputs/browser_path(outputs,'shared/INDEX.html'),landing,outputs/'REVIEW-LIBRARY.md',control,review/'versions.json',
                   *[relocated_external_directory(outputs/e['path'], repo=repo) for g in catalogue['groups'] for e in g['entries'] if e.get('kind')=='generated_navigation']]}
    for g in catalogue['groups']:
        for e in g['entries']:
            if e.get('kind')=='generated_navigation':
                observed=next((r['sha256'] for r in report['checked'] if r['id']==e['id']),None)
                if before_pages[relocated_external_directory(outputs/e['path'], repo=repo)] is None or sha(before_pages[relocated_external_directory(outputs/e['path'], repo=repo)])!=observed:raise ValueError('Navigation advanced before preparation')
    with tempfile.TemporaryDirectory(dir=review,prefix='.prepare-') as temp:
        temp=Path(temp);discovery=Catalogue(outputs,archive,repo,temp)
        # Bind supported implementation and catalogue inputs as well as artwork.
        for p in [Path(__file__),Path(__file__).with_name('library.py'),Path(__file__).with_name('versions.py'),Path(__file__).parents[1]/'maintenance/storage_migration.py',repo/'docs/paper/figures/review-library.json']:
            if p.is_file():discovery.read(p)
        data=discovery.discover()
        if prior.get('supporting_archive'):
            old_model = before_pages[review/'versions.json']
            if old_model is None or sha(old_model) != prior['versions']['sha256']:
                raise ValueError('Archived supporting inventory advanced before preparation')
            carry_archived_support(data['inventory'], json.loads(old_model)['inventory'])
        initial_sources=discovery.source_names
        roots={'repo':repo,'outputs':outputs,'archive':archive}
        previous_manifest, previous = _reading_members(review, prior) if prior.get('manifest_sha256') else ({}, {})
        reading_keys = {}
        snapshot_files={};reading={};cards=[];markdown=['# Figure and review library','',catalogue['purpose'],'']
        source_identities=[]
        topics, aliases = [], defaultdict(list)
        # A generated navigation destination is an output, not its own source input.
        for group in groups:
            sections=[];markdown.extend(['## '+group['title'],''])
            for entry in group['entries']:
                target=roots[entry['storage']]/entry['path'];generated=entry.get('kind')=='generated_navigation'
                if entry['storage'] == 'outputs':target=relocated_external_directory(target, repo=repo)
                if generated:href=Path(os.path.relpath(target,outputs)).as_posix()
                else:
                    raw=discovery.read(target);identity=sha(raw)
                    if entry.get('sha256') and entry['sha256']!=identity:raise ValueError('Reading source changed: '+str(target))
                    source_identities.append(dict(id=entry['id'],path=str(target),sha256=identity))
                    if entry['storage']=='repo' or target.suffix=='.md':
                        key='reading/'+('' if entry['storage']=='repo' else entry['storage']+'/')+entry['path']
                        snapshot_files[key] = raw
                        keys = [key]
                        if target.suffix=='.md' and landing==outputs/'START-HERE.html':
                            canonical=quote(Path(os.path.relpath(target,(outputs/browser_path(outputs,'review-library/@SNAPSHOT@')/key).parent)).as_posix(),safe='/._-')
                            snapshot_files[key+'.html']=page(entry['title'],f'<h1>{html.escape(entry["title"])}</h1><p><a href="{canonical}">Canonical editable source</a> Â· <a href="{quote(target.name)}">Read-only Markdown snapshot</a></p><pre>{html.escape(raw.decode())}</pre>')
                            key+='.html'
                            keys.append(key)
                        reading_keys[key] = keys
                        href=browser_path(outputs,'review-library/@SNAPSHOT@/')+key
                    else:href=Path(os.path.relpath(target,outputs)).as_posix()
                escaped=quote(href,safe='/._-@');title=html.escape(entry['title']);description=html.escape(entry['description'])
                if consolidated:
                    topics.append((group.get('figure'), escaped, entry['title'], entry['status'], entry['description']))
                sections.append(f'<article data-search><span class="status">{html.escape(entry["status"])}</span><h3><a href="{escaped}">{title}</a></h3><p>{description}</p></article>')
                markdown.append(f'- [{entry["title"]}]({escaped}) â€” {entry["status"]}')
            reading[group.get('figure')]=''.join(sections)
            alias=''
            # Preserve previous topic anchors beneath their owning figure.
            for old in catalogue['groups']:
                import re
                m=re.match(r'figure-0*(\d+)',old['id'])
                if group.get('figure') is not None and m and int(m[1])==group['figure'] and old['id']!=group['id']:
                    aliases[group['figure']].append(old['id'])
                    alias+='<span id="'+html.escape(old['id'])+'"></span>'
            if not consolidated:
                cards.append('<section id="'+group['id']+'">'+alias+'<h2>'+group['title']+'</h2>'+''.join(sections)+'</section>')
        numbers=[g['figure'] for g in groups if g.get('figure') is not None]
        # Viewer layout is authenticated by generated_pages, independently of readings.
        model = packed(data)
        reading_hashes = {key: sha(raw) for key, raw in sorted(snapshot_files.items())}
        identity = sha(packed(dict(catalogue=catalogue, versions_sha256=sha(model),
                                   sources=source_identities, master_landing=consolidated,
                                   readings=reading_hashes)))[:16]
        # A legacy snapshot may have included the viewer layout in its name.
        # Match its actual inventory before assigning a new destination.
        files = {row['path']: row['sha256'] for row in previous_manifest.get('files', [])}
        if (files.get('versions.json') == sha(model)
                and ('ALL-REVIEWS.html' in files) == (not consolidated)
                and previous_manifest.get('catalogue_sha256') == sha(packed(catalogue))
                and previous_manifest.get('source_identities') == source_identities
                and previous_manifest.get('coverage') == data['coverage']
                and reading_hashes == {key: row['sha256'] for key, row in previous.items()}):
            identity = Path(prior['snapshot']).name
        relative = browser_path(outputs,'review-library/') + identity
        snapshot = outputs / relative
        if snapshot.exists() and relative != prior.get('snapshot'):
            # Reverting an edit must restore the original snapshot's link choices.
            previous = {}
            historical = json.loads((snapshot / 'manifest.json').read_bytes())
            for row in historical.get('retained_readings', []):
                owner = (review / row['snapshot']).resolve()
                if owner.parent != review.resolve() or owner.name != row['snapshot']:
                    raise ValueError('Invalid historical reading snapshot')
                previous[row['path']] = row
        retained = {}
        destinations = {}
        for key, keys in reading_keys.items():
            # Keep each HTML wrapper together with its Markdown sibling.
            owner = identity
            if all(previous.get(k, {}).get('sha256') == reading_hashes[k] for k in keys):
                owners = {previous[k]['snapshot'] for k in keys}
                if len(owners) == 1:
                    owner = owners.pop()
            if owner != identity:
                for member in keys:
                    retained[member] = previous[member]
                    del snapshot_files[member]
            old = quote(browser_path(outputs, 'review-library/@SNAPSHOT@/') + key, safe='/._-@')
            destinations[old] = old.replace('@SNAPSHOT@', owner, 1)

        ordered_links = sorted(destinations, key=len, reverse=True)

        def link_readings(markup):
            for old in ordered_links:
                markup = markup.replace(old, destinations[old])
            return markup

        reading = {n: link_readings(raw) for n, raw in reading.items()}
        cards = [link_readings(raw) for raw in cards]
        markdown = [link_readings(raw) for raw in markdown]
        topics = [(n, destinations.get(href, href), *labels) for n, href, *labels in topics]
        viewer_pages={}
        panel_inputs = Snapshot([Path(__file__).with_name(name) for name in
                                ('panel_defaults.py', 'legacy_exports.py', 'frozen_navigation.py')])
        for n in numbers:
            viewer_pages[outputs/f'figures/figure-{n:02}/INDEX.html']=figure_page(n,data,outputs,
                 reading_html='<h2>Studies and reading</h2>'+reading.get(n,'').replace('href="','href="../../'),figure_links=numbers,
                 repo=repo,bind=panel_inputs.bind_hashes)
        viewer_pages[outputs/browser_path(outputs,'shared/INDEX.html')]=figure_page(0,data,outputs,figure_links=numbers)
        snapshot_files['versions.json']=model
        generated_assets=[]
        for item in discovery.payloads.values():
            target=review/item['path'];raw=Path(item['source']).read_bytes();target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=raw:raise ValueError('Generated payload has manual edits: '+str(target))
            else:
                with target.open('xb') as stream:stream.write(raw)
            generated_assets.append(dict(path=target.relative_to(outputs).as_posix(),sha256=item['sha256'],bytes=item['bytes']))
        # Complete file accounting is linked after the four figure sections.
        if not consolidated:
            all_links=[]
            for item in data['inventory']:
                if item.get('path') and item.get('relative_path') and not item.get('archive_member'):
                    target=Path(item['path']);href=quote(Path(os.path.relpath(target,snapshot)).as_posix(),safe='/._-')
                    all_links.append('<li data-search><a href="'+href+'">'+html.escape(item['relative_path'])+'</a> <small>'+html.escape(item['role'])+'</small></li>')
            snapshot_files['ALL-REVIEWS.html']=page('All retained files','<h1>All retained files and source roles</h1><p><a href="'+quote(Path(os.path.relpath(landing,snapshot)).as_posix(),safe='/')+'">Figure library</a></p><label>Filter files <input id="search"></label><ul>'+''.join(all_links)+'</ul><script>document.querySelector("input").oninput=e=>document.querySelectorAll("[data-search]").forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(e.target.value.toLowerCase()))</script>')
        snapshot_files['catalogue.json']=packed(catalogue)
        snapshot_files['source-guards.json']=packed([r for r in discovery.guards.values() if Path(r['path']).suffix.lower() in {'.svg','.png','.jpg','.jpeg','.gif','.webp','.pdf','.html','.zip'} and Path(r['path']).name not in GENERATED])
        manifest_name = prior.get('snapshot_manifest', 'manifest.json') if relative == prior.get('snapshot') else 'manifest.json'
        snapshot_files[manifest_name]=packed(dict(catalogue_sha256=sha(packed(catalogue)),source_identities=source_identities,
            coverage=data['coverage'],files=[dict(path=p,sha256=sha(raw),bytes=len(raw)) for p,raw in sorted(snapshot_files.items())],
            **({'retained_readings': list(retained.values())} if retained else {})))
        if relative == prior.get('snapshot') and json.loads(snapshot_files[manifest_name]) == previous_manifest:
            original = (snapshot / manifest_name).read_bytes()
            if sha(original) != prior['manifest_sha256']:
                raise ValueError('Reading manifest advanced')
            snapshot_files[manifest_name] = original
        if snapshot.exists():
            if any(not (snapshot/p).is_file() or (snapshot/p).read_bytes()!=raw for p,raw in snapshot_files.items()):raise ValueError('Existing reading snapshot differs; preserve its edits')
        else:
            stage=temp/'snapshot';stage.mkdir()
            for name,raw in snapshot_files.items():p=stage/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            os.replace(stage,snapshot)
        if consolidated:
            home = compact_navigation(outputs, numbers, topics, aliases, panel_inputs.bind_hashes)
        else:
            navigation=' · '.join('<a href="#'+g['id']+'">'+g['title']+'</a>' for g in groups)
            shared=('<section><h2>Shared inventory and recovery</h2><p><a href="'+relative+
                    '/ALL-REVIEWS.html">All retained files, source illustrations and recovery material</a> · <a href="'+
                    relative+'/versions.json">Version coverage and exceptions</a></p><p>'+
                    str(len(data['versions']))+' source-bound artwork views; '+
                    str(len(data['issues']))+' recorded coverage exceptions. Viewing does not select science.</p></section>')
            home=page('Classical Conditioning — figures and versions','<h1>Classical Conditioning<br>Figures and versions</h1><p>'+html.escape(catalogue['purpose'])+'</p><nav>'+navigation+'</nav><label>Find a topic <input id="search" type="search"></label>'+''.join(cards)+shared+'<script>document.querySelector("input").oninput=e=>document.querySelectorAll("[data-search]").forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(e.target.value.toLowerCase()))</script>')
            home=guide(outputs, 0, home_panel_links(home), panel_inputs.bind_hashes)
        generated=dict(viewer_pages);generated[review/'versions.json']=model
        generated[outputs/'REVIEW-LIBRARY.md']=('\n'.join(markdown)+'\n').encode()
        home=publish_landing(outputs,home,before_pages[landing])
        generated[landing]=home
        publication=dict(html_sha256=sha(home),markdown_sha256=sha(generated[outputs/'REVIEW-LIBRARY.md']),snapshot=relative,
            manifest_sha256=sha(snapshot_files[manifest_name]),entries=report['entries'],coverage=data['coverage'],
            versions=dict(path=browser_path(outputs,'review-library/versions.json'),sha256=sha(model)),
            source_guards=dict(path=relative+'/source-guards.json',sha256=sha(snapshot_files['source-guards.json'])),payloads=generated_assets,
            generated_pages=[dict(path=Path(os.path.relpath(p,outputs)).as_posix(),sha256=sha(raw)) for p,raw in generated.items()])
        if manifest_name != 'manifest.json':
            publication['snapshot_manifest'] = manifest_name
        if retained:
            publication['retained_readings'] = len(retained)
        if prior.get('supporting_archive'):
            publication['supporting_archive'] = prior['supporting_archive']
        generated[control]=packed(publication)
        # Preserve replaced navigation identities for exact historical requests.
        locations=repo/'records/repository-archive/verified-artifact-locations.json';location_before=None
        if locations.is_file():
            location_before=locations.read_bytes();registry=json.loads(location_before);changed=False
            history=archive/'repository-history/ordered-figure-library-20261027/navigation-originals';history.mkdir(parents=True,exist_ok=True)
            for target,raw in generated.items():
                if target==control or (consolidated and target==landing) or not target.is_file():continue
                old=target.read_bytes()
                if old==raw:continue
                h=sha(old);backup=history/(h+target.suffix);backup.parent.mkdir(exist_ok=True)
                if backup.exists():
                    if backup.read_bytes()!=old:raise ValueError('Historical navigation collision')
                else:backup.write_bytes(old)
                if not any(e['sha256']==h and str(target) in e['references'] for e in registry['entries']):
                    registry['entries'].append(dict(references=[str(target)],sha256=h,archive_root=str(history),relative_path=backup.name,recovery_method='Exact prior generated navigation; no artwork selection'));changed=True
            if changed:generated[locations]=packed(registry)
        prepared=[]
        unchanged=[]
        for i,(target,raw) in enumerate(generated.items()):
            if before_pages.get(target) == raw:
                unchanged.append(dict(path=str(target),sha256=sha(raw),bytes=len(raw)))
                continue
            target.parent.mkdir(parents=True,exist_ok=True);source=temp/('control-'+str(i));source.write_bytes(raw)
            prepared.append(dict(path=str(target),source=str(source),sha256=sha(raw),bytes=len(raw),expected_sha256=sha(before_pages[target]) if target in before_pages and before_pages[target] is not None else (None if target in before_pages else digest(target) if target.is_file() else None),role='state' if target in {landing,control} else 'control'))
        # Dependencies, viewer pages and evidence precede home/control pointers.
        prepared.sort(key=lambda r:(r['path'] in {str(landing),str(control)},r['path']==str(control)))
        guards=list(discovery.guards.values()) + unchanged
        guards.extend(dict(path=str(review/row['snapshot']/key),sha256=row['sha256'],bytes=row['bytes'])
                      for key,row in retained.items())
        guards.extend(dict(path=p,sha256=h,bytes=Path(p).stat().st_size) for p,h in panel_inputs.hashes.items())
        guards.extend(dict(path=str(outputs/r['path']),sha256=r['sha256'],bytes=r['bytes']) for r in generated_assets)
        guards.extend(dict(path=str(snapshot/name),sha256=sha(raw),bytes=len(raw)) for name,raw in snapshot_files.items())
        if location_before is not None:guards.append(dict(path=str(locations),sha256=sha(location_before),bytes=len(location_before)))
        actual={(storage,str(path)) for storage,path in source_files(outputs,archive) if path.name not in GENERATED}
        if actual!=initial_sources:raise ValueError('Unexpected source files appeared during preparation')
        with ExitStack() as locks:
            for path in sorted(p for p in discovery.guards if p.endswith('state.json')):locks.enter_context(state_lock(Path(path)))
            checkpoints = 'publication-phases' if any(r['role']=='state' for r in prepared) else 'every-control'
            publish_controls(dict(lock=str(review/'browser-publication'),controls=prepared,guards=guards,guard_checkpoints=checkpoints))
        return publication
