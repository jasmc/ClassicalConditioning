"""Append explicitly retained bundles without scanning unrelated archive trees."""
from pathlib import Path
from scripts.reviews.figure_shelf import browser_path, landing_path, refresh_landing
import copy
import json
import re
import tempfile
from contextlib import ExitStack
from scripts.reviews.versions import Catalogue, figure_page, location
from classical_conditioning.figure_workspace import Snapshot, sha, publish_state, state_lock
from classical_conditioning.external_artifacts import normalized_reference, relocated_external_directory, resolve_artifact


def _extend_ledger(outputs, prior, original, additions, artifacts, snapshot):
    """Keep distinct source versions and the exact prior ledger when nothing advances."""
    rows = json.loads(original)
    seen = {json.dumps(row, sort_keys=True) for row in rows}
    size = len(rows)
    for row in additions:
        key = json.dumps(row, sort_keys=True)
        if key not in seen:
            rows.append(row)
            seen.add(key)
    if len(rows) == size:
        return prior
    data = (json.dumps(rows, indent=2) + '\n').encode()
    target = outputs / browser_path(outputs, 'review-library') / ('incremental-' + sha(data)[:16] + '.json')
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError('Ledger collision')
        snapshot.bind_hashes({str(target.resolve()): sha(data)})
    else:
        artifacts.append((target, data))
    return dict(path=target.relative_to(outputs).as_posix(), sha256=sha(data))


def build_changed(output_root, archive_root, repo, changed, scopes):
    outputs=relocated_external_directory(output_root, for_write=True).resolve()
    archive=relocated_external_directory(archive_root).resolve();repo=Path(repo).resolve()
    control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    if not control.is_file():raise ValueError('Incremental update requires an explicit full build first')
    raw=control.read_bytes();prior=json.loads(raw);publication=copy.deepcopy(prior)
    paths=[control,*(outputs/r['path'] for r in prior['generated_pages'])]
    snapshot=Snapshot(paths)
    if snapshot.hashes[str(control.resolve())]!=sha(raw):raise ValueError('Publication advanced')
    for r in prior['generated_pages']:
        if snapshot.hashes[str((outputs/r['path']).resolve())]!=r['sha256']:
            raise ValueError('Generated navigation has unrecorded edits')
    model_path=outputs/prior['versions']['path'];model_raw=model_path.read_bytes()
    if sha(model_raw)!=prior['versions']['sha256']:raise ValueError('Version model changed')
    snapshot.bind_hashes({str(model_path.resolve()):sha(model_raw)})
    model=json.loads(model_raw)
    known={r['path']:r for r in model['inventory'] if r.get('path')}
    sources=[]; advanced=set(); seen_paths=set()
    for value in changed:
        p=Path(value).resolve()
        if not p.is_relative_to(outputs) or p.is_relative_to(outputs/browser_path(outputs,'review-library')):
            raise ValueError('Changed bundles must be retained under the output root')
        if p.is_dir() and ('versions' not in p.relative_to(outputs).parts or p.name=='versions'):
            raise ValueError('Directory updates require one explicit retained version bundle; use file arguments otherwise')
        files=sorted(p.rglob('*')) if p.is_dir() else [p]
        for f in files:
            if f.is_symlink():raise ValueError('Source symlink requires review')
            if not f.is_file() or f in seen_paths:continue
            seen_paths.add(f)
            if str(f) in known:
                if known[str(f)].get('sha256') != sha(f.read_bytes()):
                    expected=known[str(f)].get('sha256')
                    if not expected:raise ValueError('Registered source lacks a recovery identity; run full reconciliation')
                    # Only an authenticated retained original can support a new byte version.
                    original=resolve_artifact(f,expected_sha256=expected,repo=repo)
                    if sha(original.read_bytes())!=expected:raise ValueError('Historical source recovery failed')
                    snapshot.include([original]);advanced.add(str(f))
                else:continue
            sources.append(('outputs',f))
    if not sources:return {'status':'unchanged','coverage':'no global scan'}
    with tempfile.TemporaryDirectory(dir=outputs/browser_path(outputs,'review-library'),prefix='.incremental-') as tmp:
        discovery=Catalogue(outputs,archive,repo,Path(tmp),load_history=False)
        allowed={int(re.search(r'figure-0*(\d+)',s)[1]) for s in scopes if re.search(r'figure-0*(\d+)',s)}
        state_paths=[p for n in allowed for p in (repo/f'docs/paper/figures/figure-{n:02}').rglob('*state.json')]
        delta=discovery.discover(source_list=sources,include_states=True,state_paths=state_paths,reconcile=False)
        selections = {
            (figure, row['scope']): row['id']
            for row in delta['versions'] if row['selected'] and row['role'] == 'version'
            for figure in row['figures']
        }
        for entry in model['versions']:
            superseded = any(
                selections.get((figure, entry['scope']), entry['id']) != entry['id']
                for figure in entry['figures']
            )
            if entry.get('selected') and (entry['source']['path'] in advanced or superseded):
                entry['selected']=False;entry['status']='Retained historical byte version'
        existing={r['id'] for r in model['versions']}
        additions=[r for r in delta['versions'] if r['id'] not in existing]
        figures={n for r in additions for n in r['figures']}
        for storage, path in sources:
            row=discovery.path_rows[str(path)]
            if row['role']=='supporting file' and 'sha256' not in row:
                ref=discovery.ref(path)
                row.update(sha256=ref['sha256'],bytes=ref['bytes'])
            figures.update(location(path,outputs)[0])
        allowed={int(re.search(r'figure-0*(\d+)',s)[1]) for s in scopes if re.search(r'figure-0*(\d+)',s)}
        if not allowed or figures-allowed:raise ValueError('Declare every affected figure using --scope figure-NN')
        model['versions'].extend(additions);model['inventory'].extend(delta['inventory']);model['issues'].extend(delta['issues'])
        model['incremental_coverage']={'changed':[str(p) for _,p in sources], 'scopes':list(scopes),
            'last_full_snapshot':prior.get('last_full_snapshot',prior['snapshot']),'global_scan_performed':False}
        generated={};artifacts=[]
        for item in discovery.payloads.values():
            target=outputs/browser_path(outputs,'review-library')/item['path'];payload=Path(item['source']).read_bytes()
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if sha(target.read_bytes())!=sha(payload):raise ValueError('Payload collision')
            else:artifacts.append((target,payload))
            payload_path = target.relative_to(outputs).as_posix()
            existing = next((row for row in publication['payloads'] if row['path'] == payload_path), None)
            if existing is None:
                publication['payloads'].append({'path':payload_path,'sha256':sha(payload),'bytes':len(payload)})
            elif existing['sha256'] != sha(payload) or existing['bytes'] != len(payload):
                raise ValueError('Published payload identity changed')
        for n in figures:
            target=outputs/f'figures/figure-{n:02}/INDEX.html';old=target.read_text(encoding='utf-8')
            match=re.search(r'(<h2>Studies and reading</h2>.*?)<details><summary>All retained files',old,re.S)
            generated[target]=figure_page(n,model,outputs,reading_html=match[1] if match else '',figure_links=[1,2,3,4],repo=repo,bind=snapshot.bind_hashes)
        generated[model_path]=(json.dumps(model,indent=2,ensure_ascii=False)+'\n').encode()
        home=landing_path(outputs)
        generated[home]=re.sub(r'\d+ source-bound artwork views; \d+ recorded coverage exceptions',
            f"{len(model['versions'])} source-bound artwork views; {len(model['issues'])} recorded coverage exceptions",home.read_bytes().decode('utf-8')).encode()
        # Keep exact previous navigation bytes reachable through the existing recovery resolver.
        locations=repo/'records/repository-archive/verified-artifact-locations.json'
        snapshot.include([locations]);registry=json.loads(locations.read_bytes())
        previous_count = len(registry['entries'])
        history=archive/'repository-history/incremental-browser/navigation-originals';history.mkdir(parents=True,exist_ok=True)
        generated = {p: raw for p, raw in generated.items() if raw != p.read_bytes()}
        for target,payload in generated.items():
            if target == home and home != outputs / 'START-HERE.html':continue
            old=target.read_bytes();h=sha(old);retained=history/(h+target.suffix)
            if not retained.exists():artifacts.append((retained,old))
            elif sha(retained.read_bytes())!=h:raise ValueError('Recovery collision')
            else:snapshot.bind_hashes({str(retained.resolve()):h})
            if not any(r['sha256']==h and str(target) in r['references'] for r in registry['entries']):
                registry['entries'].append({'references':[str(target)],'sha256':h,'archive_root':str(history),
                    'relative_path':retained.name,'recovery_method':'Exact previous incremental navigation'})
        if len(registry['entries']) != previous_count:
            generated[locations]=(json.dumps(registry,indent=2)+'\n').encode()
        # Extend, rather than replace, the full source identity ledger.
        guard_ref=prior['source_guards'];guard_path=outputs/guard_ref['path'];guard_raw=guard_path.read_bytes()
        if sha(guard_raw)!=guard_ref['sha256']:raise ValueError('Source ledger changed')
        publication['source_guards'] = _extend_ledger(
            outputs, guard_ref, guard_raw, discovery.guards.values(), artifacts, snapshot)
        publication['last_full_snapshot']=prior.get('last_full_snapshot',prior['snapshot'])
        publication['incremental_coverage']=model['incremental_coverage']
        publication['versions']['sha256']=sha(generated.get(model_path, model_raw))
        if home in generated:publication['html_sha256']=sha(generated[home])
        for row in publication['generated_pages']:
            target=outputs/row['path']
            if target in generated:row['sha256']=sha(generated[target])
        snapshot.bind_hashes({str(guard_path.resolve()):sha(guard_raw)})
        snapshot.include([p for _,p in sources])
        snapshot.bind_hashes({str(Path(p).resolve()):r['sha256'] for p,r in discovery.guards.items()})
        with ExitStack() as locks:
            for path in sorted(state_paths):locks.enter_context(state_lock(path))
            publish_state(control,publication,snapshot,artifacts=artifacts,evidence_updates=list(generated.items()))
    return {'status':'published','added_versions':len(additions),'coverage':publication['incremental_coverage']}


def classified_supporting_rows(classification, outputs, archive, actual_sources, existing_inventory):
    """Authenticate explicitly classified additions without creating figure versions.

    Classification is evidence for storage and supporting role only; it does not
    select artwork. Every newly discovered path must have an exact size/hash row.
    """
    roots={'outputs':Path(outputs).resolve(), 'archive':Path(archive).resolve()}
    def key(storage, path):
        return storage,Path(path).relative_to(roots[storage]).as_posix().casefold()
    known={(r['storage'],r['relative_path'].casefold()) for r in existing_inventory
           if r.get('storage') in roots and r.get('path') and r.get('relative_path')}
    actual={key(storage,path):(storage,Path(path)) for storage,path in actual_sources}
    declared={}
    for row in classification:
        path=Path(row['path']).resolve()
        matches=[name for name,root in roots.items() if path.is_relative_to(root)]
        if len(matches)!=1 or path.is_symlink():raise ValueError('Classified source outside storage roots: '+str(path))
        storage=matches[0];identity=key(storage,path)
        if identity in declared:raise ValueError('Duplicate classified source: '+str(path))
        if not path.is_file() or path.stat().st_size!=row['size'] or sha(path.read_bytes())!=row['sha256']:
            raise ValueError('Classified source changed: '+str(path))
        declared[identity]=(storage,path,row)
    missing=set(actual)-known
    if set(declared)!=missing:
        raise ValueError('Classified sources do not match unregistered storage: '
                         +str(len(missing-set(declared)))+' unclassified, '+str(len(set(declared)-missing))+' unexpected')
    result=[]
    for identity in sorted(declared):
        storage,path,row=declared[identity]
        result.append(dict(path=str(path),storage=storage,relative_path=path.relative_to(roots[storage]).as_posix(),
                           role='supporting file',sha256=row['sha256'],bytes=row['size'],
                           classification=row['classification']))
    return result


def archive_supporting_rows(inventory, entries, zip_path, archive_root):
    """Bind exact supporting rows to authenticated ZIP members; never create views."""
    import zipfile
    result=copy.deepcopy(inventory)
    archive=Path(zip_path).resolve(); root=Path(archive_root).resolve()
    if not archive.is_relative_to(root) or not archive.is_file():
        raise ValueError('Archive outside available archive root')
    by_path={}
    for row in result:
        if row.get('path'):
            key=normalized_reference(row['path']).casefold()
            by_path.setdefault(key,[]).append(row)
    seen=set(); members=set()
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP member names')
        for entry in entries:
            key=normalized_reference(entry['path']).casefold(); member=entry['member']
            if key in seen or member in members:raise ValueError('Duplicate archive mapping')
            seen.add(key);members.add(member)
            rows=by_path.get(key,[])
            if len(rows)!=1:raise ValueError('Expected exactly one supporting inventory row: '+entry['path'])
            row=rows[0]
            if row.get('role')!='supporting file' or row.get('sha256')!=entry['sha256'] or row.get('bytes')!=entry['bytes']:
                raise ValueError('Supporting inventory identity mismatch: '+entry['path'])
            data=z.read(member)
            if len(data)!=entry['bytes'] or sha(data)!=entry['sha256']:
                raise ValueError('ZIP member identity mismatch: '+member)
            row.update(archive_path=str(archive),archive_member=member)
        if set(names)!=members|{'MANIFEST.json'}:raise ValueError('ZIP contents differ from declared members')
        control_hash=sha(z.read('MANIFEST.json'))
    h=sha(archive.read_bytes()); archive_rows=by_path.get(normalized_reference(str(archive)).casefold(),[])
    if archive_rows:
        if len(archive_rows)!=1 or archive_rows[0].get('sha256')!=h:raise ValueError('Archive inventory collision')
    else:
        result.append(dict(path=str(archive),storage='archive',relative_path=archive.relative_to(root).as_posix(),
                           role='supporting file',sha256=h,bytes=archive.stat().st_size,
                           archive_control_sha256=control_hash))
    return result


def reconcile_version_bindings(versions, transitions, *, repo=None):
    """Preserve version IDs while binding exact recovered originals or reporting gaps.

    Each transition names an exact reference, not a filename family. A missing
    container may be marked unavailable, but a missing legend must stop the
    operation because its download cannot be truthfully rebound.
    """
    result=copy.deepcopy(versions); guards={}; seen=set()
    resolver_args={'repo':Path(repo)} if repo is not None else {}
    mapping={}
    for row in transitions:
        k=(row['kind'],row['path'],row['sha256'])
        if row['kind'] not in {'source','legend'} or k in mapping:
            raise ValueError('Invalid or duplicate version binding transition')
        recovery=row.get('recovered_path'); reason=row.get('unavailable_reason')
        if bool(recovery)==bool(reason) or (reason and row['kind']!='source'):
            raise ValueError('Specify exact recovery or an unavailable source reason')
        if recovery:
            try:
                p=resolve_artifact(recovery,expected_sha256=row['sha256'],allow_historical=False,**resolver_args).resolve()
            except (OSError,ValueError) as error:
                raise ValueError('Recovered original SHA-256 mismatch or unavailable: '+str(recovery)) from error
            guards[str(p)]={'path':str(p),'sha256':row['sha256'],'bytes':p.stat().st_size}
            row={**row,'recovered_path':normalized_reference(p,**resolver_args)}
        mapping[k]=row
    for entry in result:
        for kind in ('source','legend'):
            ref=entry.get(kind) or {};k=(kind,ref.get('path'),ref.get('sha256'))
            if k not in mapping:continue
            row=mapping[k];seen.add(k)
            if row.get('recovered_path'):ref['recovered_path']=row['recovered_path']
            else:ref['unavailable_reason']=row['unavailable_reason']
    if set(mapping)!=seen:raise ValueError('Transition did not match a retained version binding')
    return result,list(guards.values())


def reconcile_browser(output_root, archive_root, repo, classification, transitions, current_sources,
                      prior_model_path, extra_views, *, classification_source,
                      expected_publication_sha256=None, classification_sha256=None):
    """Publish an explicit, hash-bound browser reconciliation without replacing old IDs."""
    from scripts.reviews.versions import source_files, GENERATED
    from scripts.reviews.ordered_library import verify_package
    outputs=relocated_external_directory(output_root, for_write=True).resolve()
    archive=relocated_external_directory(archive_root).resolve();repo=Path(repo).resolve()
    control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    prior_raw=control.read_bytes()
    if expected_publication_sha256 and sha(prior_raw)!=expected_publication_sha256:
        raise ValueError('Expected browser publication changed')
    prior=json.loads(prior_raw);publication=copy.deepcopy(prior)
    failures=verify_package(outputs,sources=False)
    if failures:raise ValueError('Previous browser has unrecorded edits: '+str(failures[:3]))
    model_path=outputs/prior['versions']['path'];model_raw=model_path.read_bytes()
    if sha(model_raw)!=prior['versions']['sha256']:raise ValueError('Prior model changed')
    prior_model_path=Path(prior_model_path).resolve()
    if not prior_model_path.is_relative_to(outputs) or sha(prior_model_path.read_bytes())!=sha(model_raw):
        raise ValueError('Exact prior model is not preserved on Outputs')
    ledger_path=outputs/prior['source_guards']['path'];ledger_raw=ledger_path.read_bytes()
    if sha(ledger_raw)!=prior['source_guards']['sha256']:raise ValueError('Prior ledger changed')
    model=json.loads(model_raw);old_ids={v['id'] for v in model['versions']}
    classification_raw=Path(classification_source).read_bytes()
    if classification_sha256 and sha(classification_raw)!=classification_sha256:
        raise ValueError('Expected classification changed')
    saved_classification=json.loads(classification_raw)['entries']
    supplied=classification[:len(saved_classification)]
    if len(supplied)!=len(saved_classification):raise ValueError('Classification changed since preparation')
    for given,saved in zip(supplied,saved_classification):
        if ({k:v for k,v in given.items() if k!='path'}!={k:v for k,v in saved.items() if k!='path'}
                or normalized_reference(given['path'],repo=repo).casefold()!=normalized_reference(saved['path'],repo=repo).casefold()):
            raise ValueError('Classification changed since preparation')
    if len(old_ids)!=len(model['versions']):raise ValueError('Prior model has duplicate version IDs')
    current=[];current_files=[]
    for row in current_sources:
        p=resolve_artifact(row['path'],expected_sha256=row['sha256'],repo=repo,allow_historical=False)
        if p.stat().st_size!=row['bytes']:raise ValueError('Current source size changed: '+str(p))
        current.append(dict(path=normalized_reference(p,repo=repo),sha256=row['sha256'],bytes=row['bytes']))
        current_files.append(dict(path=str(p.resolve()),sha256=row['sha256'],bytes=row['bytes']))
    transitions=copy.deepcopy(transitions)
    for row in transitions:
        if row.get('recovered_path'):
            recovered_file=resolve_artifact(row['recovered_path'],expected_sha256=row['sha256'],repo=repo,allow_historical=False)
            row['recovered_path']=normalized_reference(recovered_file,repo=repo)
    vtrans=[r for r in transitions if r['kind'] in {'source','legend'}]
    model['versions'],recovered=reconcile_version_bindings(model['versions'],vtrans,repo=repo)
    actual=[(s,p) for s,p in source_files(outputs,archive) if p.name not in GENERATED]
    additions=classified_supporting_rows(classification,outputs,archive,actual,model['inventory'])
    model['inventory'].extend(additions)
    pages=[outputs/r['path'] for r in prior['generated_pages']]
    paths=[control,model_path,ledger_path,prior_model_path,Path(classification_source),*pages,
           *[Path(r['path']) for r in current_files],*[Path(r['path']) for r in recovered],
           *[Path(r['path']) for r in additions]]
    snapshot=Snapshot(paths)
    expected={str(control.resolve()):sha(prior_raw),str(model_path.resolve()):sha(model_raw),
              str(ledger_path.resolve()):sha(ledger_raw),str(prior_model_path.resolve()):sha(model_raw),
              str(Path(classification_source).resolve()):sha(classification_raw)}
    expected.update({str((outputs/r['path']).resolve()):r['sha256'] for r in prior['generated_pages']})
    expected.update({str(Path(r['path']).resolve()):r['sha256'] for r in [*current_files,*recovered,*additions]})
    for row in transitions:
        if row.get('recovered_path'):
            p=resolve_artifact(row['recovered_path'],expected_sha256=row['sha256'],repo=repo,allow_historical=False)
            expected[str(p.resolve())]=row['sha256']
    snapshot.bind_hashes(expected)
    snapshot.include([Path(__file__),Path(__file__).with_name('versions.py'),
                      Path(__file__).with_name('ordered_library.py'),
                      repo/'src/classical_conditioning/external_artifacts.py'])
    snapshot.check()
    receipt=dict(prior_ledger_path=ledger_path.relative_to(outputs).as_posix(),
                 prior_ledger_sha256=sha(ledger_raw),prior_model_path=prior_model_path.relative_to(outputs).as_posix(),
                 prior_model_sha256=sha(model_raw),transitions=transitions,current_sources=current,
                 classification_sha256=sha(classification_raw),
                 classified_supporting_files=len(additions))
    with tempfile.TemporaryDirectory(dir=outputs/browser_path(outputs,'review-library'),prefix='.reconcile-') as tmp:
        discovery=Catalogue(outputs,archive,repo,Path(tmp),load_history=False)
        discovery.discover_states()
        selected_paths={Path(path) for path,_,_ in discovery.current}
        view_paths={Path(p).resolve() for p in extra_views}|selected_paths
        if any(not p.is_relative_to(outputs) for p in view_paths):raise ValueError('View outside Outputs')
        delta=discovery.discover(source_list=[('outputs',p) for p in sorted(view_paths)],include_states=False,reconcile=False)
        selected={(n,v['scope']) for v in delta['versions'] if v.get('selected') for n in v['figures']}
        for v in model['versions']:
            if v.get('selected') and any((n,v['scope']) in selected for n in v['figures']):
                v['selected']=False;v['status']='Retained historical byte version'
        existing={v['id']:v for v in model['versions']}
        for view in delta['versions']:
            if view.get('selected') and view['id'] in existing:
                previous=existing[view['id']]
                if previous.get('state')!=view.get('state'):
                    previous.setdefault('previous_state_bindings',[]).append(previous.get('state'))
                previous['selected']=True;previous['status']=view['status'];previous['state']=view.get('state')
        new=[v for v in delta['versions'] if v['id'] not in old_ids]
        model['versions'].extend(new);model['issues'].extend(delta['issues'])
        selected_after={(n,v['scope']) for v in model['versions'] if v.get('selected') for n in v['figures']}
        if not selected.issubset(selected_after):raise ValueError('Current selected scopes lost')
        if not old_ids.issubset({v['id'] for v in model['versions']}):raise ValueError('Retained version identity lost')
        model['incremental_coverage']={'classified_supporting_files':len(additions),
              'added_version_views':len(new),'global_scan_performed':True,
              'previous_model_sha256':sha(model_raw)}
        generated={};artifacts=[]
        for item in discovery.payloads.values():
            target=outputs/browser_path(outputs,'review-library')/item['path'];data=Path(item['source']).read_bytes()
            if target.exists():
                if sha(target.read_bytes())!=sha(data):raise ValueError('Payload collision')
            else:artifacts.append((target,data))
            payload_path=target.relative_to(outputs).as_posix()
            if not any(r['path']==payload_path for r in publication['payloads']):
                publication['payloads'].append({'path':payload_path,'sha256':sha(data),'bytes':len(data)})
        for number in [1,2,3,4,0]:
            target=outputs/(f'figures/figure-{number:02}/INDEX.html' if number else browser_path(outputs,'shared/INDEX.html'))
            old=target.read_text(encoding='utf8')
            match=re.search(r'(<h2>Studies and reading</h2>.*?)<details><summary>All retained files',old,re.S)
            generated[target]=figure_page(number,model,outputs,reading_html=match[1] if match else '',figure_links=[1,2,3,4],repo=repo,bind=snapshot.bind_hashes)
        generated[model_path]=(json.dumps(model,indent=2,ensure_ascii=False)+'\n').encode()
        home=landing_path(outputs)
        generated[home]=re.sub(r'\d+ source-bound artwork views; \d+ recorded coverage exceptions',
            f"{len(model['versions'])} source-bound artwork views; {len(model['issues'])} recorded coverage exceptions",home.read_text(encoding='utf8')).encode()
        locations=repo/'records/repository-archive/verified-artifact-locations.json';snapshot.include([locations])
        registry=json.loads(locations.read_bytes());history=archive/'repository-history/incremental-browser/navigation-originals'
        previous_count = len(registry['entries'])
        if not history.is_dir():raise FileNotFoundError('Existing navigation recovery directory unavailable')
        generated = {p: raw for p, raw in generated.items() if raw != p.read_bytes()}
        for target in generated:
            if target == home and home != outputs / 'START-HERE.html':continue
            old=target.read_bytes();h=sha(old);retained=history/(h+target.suffix)
            if not retained.exists():artifacts.append((retained,old))
            elif sha(retained.read_bytes())!=h:raise ValueError('Recovery collision')
            else:snapshot.bind_hashes({str(retained.resolve()):h})
            if not any(r['sha256']==h and str(target) in r['references'] for r in registry['entries']):
                registry['entries'].append(dict(references=[str(target)],sha256=h,archive_root=str(history),
                                                relative_path=retained.name,recovery_method='Exact prior reconciled navigation'))
        if len(registry['entries']) != previous_count:
            generated[locations]=(json.dumps(registry,indent=2)+'\n').encode()
        publication['source_guards'] = _extend_ledger(
            outputs, prior['source_guards'], ledger_raw, [*discovery.guards.values(), *current], artifacts, snapshot)
        receipt_data=(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n').encode();receipt_target=outputs/browser_path(outputs,'review-library')/('reconciliation-'+sha(receipt_data)[:16]+'.json')
        if not receipt_target.exists():artifacts.append((receipt_target,receipt_data))
        elif receipt_target.read_bytes()!=receipt_data:raise ValueError('Receipt collision')
        publication['reconciliation']=dict(path=receipt_target.relative_to(outputs).as_posix(),sha256=sha(receipt_data))
        publication['incremental_coverage']=model['incremental_coverage']
        publication['versions']['sha256']=sha(generated.get(model_path, model_raw))
        if home in generated:publication['html_sha256']=sha(generated[home])
        for row in publication['generated_pages']:
            target=outputs/row['path']
            if target in generated:row['sha256']=sha(generated[target])
        snapshot.bind_hashes({str(Path(p).resolve()):r['sha256'] for p,r in discovery.guards.items()})
        if {(s,str(p)) for s,p in source_files(outputs,archive) if p.name not in GENERATED}!={(s,str(p)) for s,p in actual}:
            raise ValueError('Source inventory advanced during preparation')
        with ExitStack() as locks:
            for path in sorted(p for p in discovery.guards if p.endswith('state.json')):locks.enter_context(state_lock(Path(path)))
            publish_state(control,publication,snapshot,artifacts=artifacts,evidence_updates=list(generated.items()))
    return dict(status='published',old_versions=len(old_ids),new_views=len(new),supporting_files=len(additions),
                receipt=publication['reconciliation'],model_sha256=publication['versions']['sha256'])


def republish_pages(output_root, archive_root, repo):
    """Regenerate viewer pages from the unchanged, authenticated model only."""
    outputs=relocated_external_directory(output_root, for_write=True).resolve()
    archive=Path(archive_root).resolve(); repo=Path(repo).resolve()
    control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    control_raw=control.read_bytes(); publication=json.loads(control_raw)
    model_path=outputs/publication['versions']['path']; model_raw=model_path.read_bytes()
    if sha(model_raw)!=publication['versions']['sha256']:raise ValueError('Version model changed')
    model=json.loads(model_raw)
    targets={outputs/(f'figures/figure-{n:02}/INDEX.html' if n else browser_path(outputs,'shared/INDEX.html')):n for n in [1,2,3,4,0]}
    home = landing_path(outputs)
    targets[home] = None
    recorded={outputs/r['path']:r['sha256'] for r in publication['generated_pages']}
    if not set(targets).issubset(recorded):raise ValueError('Viewer pages missing from publication')
    locations=repo/'records/repository-archive/verified-artifact-locations.json'
    from scripts.reviews.frozen_navigation import selection_inputs
    selected_inputs=[selection_inputs(n,repo) for n in [1,2,3,4]]
    selection_files=[p for states,records in selected_inputs for p in [*states,*records.values()]]
    bindings=[control,model_path,locations,Path(__file__),Path(__file__).with_name('versions.py'),
              Path(__file__).with_name('frozen_navigation.py'),Path(__file__).with_name('panel_defaults.py'),
              Path(__file__).with_name('legacy_exports.py'),repo/'records/frozen-analyses/selections.md',*selection_files,*targets]
    snapshot=Snapshot(bindings)
    snapshot.bind_hashes({str(control.resolve()):sha(control_raw),str(model_path.resolve()):sha(model_raw),
                          **{str(p.resolve()):recorded[p] for p in targets}})
    registry_raw=locations.read_bytes()
    snapshot.bind_hashes({str(locations.resolve()):sha(registry_raw)})
    registry=json.loads(registry_raw)
    history=archive/'repository-history/incremental-browser/navigation-originals'
    if not history.is_dir():raise FileNotFoundError('Existing navigation recovery directory unavailable')
    artifacts=[];generated={}
    for target,number in targets.items():
        old=target.read_bytes()
        match=re.search(r'(<h2>Studies and reading</h2>.*?)<details><summary>All retained files',old.decode('utf-8'),re.S)
        generated[target] = (refresh_landing(outputs, old, snapshot.bind_hashes) if target == home else
                             figure_page(number,model,outputs,reading_html=match[1] if match else '',figure_links=[1,2,3,4],repo=repo,bind=snapshot.bind_hashes))
        if generated[target]==old:
            del generated[target]
            continue
        if target == home and home != outputs / 'START-HERE.html':continue
        h=sha(old); retained=history/(h+target.suffix)
        if retained.exists():
            if sha(retained.read_bytes())!=h:raise ValueError('Recovery collision')
            snapshot.include([retained])
        else:artifacts.append((retained,old))
        if not any(r['sha256']==h and str(target) in r['references'] for r in registry['entries']):
            registry['entries'].append(dict(references=[str(target)],sha256=h,archive_root=str(history),
                relative_path=retained.name,recovery_method='Exact prior generated viewer page'))
    if not generated:
        snapshot.check()
        return {'status':'unchanged','pages':0,'model_sha256':sha(model_raw)}
    for row in publication['generated_pages']:
        target=outputs/row['path']
        if target in generated:row['sha256']=sha(generated[target])
    generated[locations]=(json.dumps(registry,indent=2)+'\n').encode()
    if home in generated:
        publication['html_sha256'] = sha(generated[home])
    with state_lock(outputs/browser_path(outputs,'review-library/browser-publication')):
        publish_state(control,publication,snapshot,artifacts=artifacts,evidence_updates=list(generated.items()))
    return {'status':'published','pages':len(generated)-1,'model_sha256':sha(model_raw)}
