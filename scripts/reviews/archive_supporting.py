"""Publish a hash-bound ZIP relocation of already classified supporting files."""
import copy
import base64
import json
import os
from pathlib import Path
from scripts.reviews.figure_shelf import browser_path
import re
from scripts.reviews.incremental import archive_supporting_rows
from scripts.reviews.versions import figure_page
from scripts.reviews.ordered_library import verify_package
from classical_conditioning.figure_workspace import Snapshot, sha, publish_state, state_lock
from classical_conditioning.external_artifacts import relocated_external_directory, normalized_reference


def recover_interrupted(journal, control):
    """Restore only known prior bytes if the pointer was not committed."""
    if not journal.exists():return
    record=json.loads(journal.read_bytes()); current=sha(control.read_bytes())
    if current==record['new_control']:
        journal.unlink();return
    if current!=record['old_control']:raise ValueError('Interrupted publication pointer changed; manual recovery required')
    for row in record['updates']:
        path=Path(row['path']); actual=sha(path.read_bytes())
        if actual not in (row['old'],row['new']):raise ValueError('Interrupted publication has unrelated edits: '+str(path))
    for row in record['updates']:
        path=Path(row['path']); old=base64.b64decode(row['bytes'])
        if sha(old)!=row['old']:raise ValueError('Recovery journal corrupt')
        temp=path.with_name('.'+path.name+'.archive-recovery')
        if temp.exists():raise ValueError('Recovery temporary collision')
        temp.write_bytes(old);os.replace(temp,path)
    journal.unlink()


def publish(output_root, archive_root, repo, manifest_path, expected_publication_sha256):
    outputs=Path(output_root).resolve(); archive=Path(archive_root).resolve(); repo=Path(repo).resolve()
    manifest_path=Path(manifest_path).resolve(); manifest_raw=manifest_path.read_bytes(); manifest=json.loads(manifest_raw)
    zip_path=relocated_external_directory(manifest['archive']['path']).resolve()
    backup=relocated_external_directory(manifest['backup']['path']).resolve()
    for path,ref in ((zip_path,manifest['archive']),(backup,manifest['backup'])):
        if not path.is_file() or path.stat().st_size!=ref['bytes'] or sha(path.read_bytes())!=ref['sha256']:
            raise ValueError('Archive or backup identity mismatch: '+str(path))
    control=outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    journal=outputs/browser_path(outputs,'review-library/supporting-archive-journal.json')
    with state_lock(outputs/browser_path(outputs,'review-library/browser-publication')):
        recover_interrupted(journal,control)
    control_raw=control.read_bytes()
    current=json.loads(control_raw).get('supporting_archive',{})
    if current.get('manifest_sha256')==sha(manifest_raw) and current.get('archive_sha256')==manifest['archive']['sha256']:
        failures=verify_package(outputs)
        if failures:raise ValueError('Published browser failed verification: '+str(failures[:3]))
        return dict(status='unchanged',count=current['count'],publication_sha256=sha(control_raw))
    if sha(control_raw)!=expected_publication_sha256:raise ValueError('Browser publication changed')
    prior=json.loads(control_raw); publication=copy.deepcopy(prior)
    failures=verify_package(outputs,sources=False)
    if failures:raise ValueError('Browser changed: '+str(failures[:3]))
    model_path=outputs/prior['versions']['path']; model_raw=model_path.read_bytes(); model=json.loads(model_raw)
    ledger_path=outputs/prior['source_guards']['path']; ledger_raw=ledger_path.read_bytes()
    if sha(ledger_raw)!=prior['source_guards']['sha256']:raise ValueError('Browser ledger changed')
    original_keys={normalized_reference(e['path']).casefold() for e in manifest['entries']}
    for version in model['versions']:
        for ref in [version['source'],version.get('legend') or {},version.get('state') or {},*version.get('source_bindings',[])]:
            if ref.get('path') and normalized_reference(ref['path']).casefold() in original_keys:
                raise ValueError('Supporting file is bound to an artwork view')
    for row in json.loads(ledger_raw):
        if normalized_reference(row['path']).casefold() in original_keys:
            raise ValueError('Supporting file is guarded as an artwork source')
    model['inventory']=archive_supporting_rows(model['inventory'],manifest['entries'],zip_path,archive)
    zip_row=next(r for r in model['inventory'] if r.get('path')==str(zip_path))
    if zip_row.get('archive_control_sha256')!=manifest['embedded_manifest_sha256']:
        raise ValueError('Embedded archive manifest identity mismatch')
    pages=[outputs/r['path'] for r in prior['generated_pages']]
    locations=repo/'records/repository-archive/verified-artifact-locations.json'
    bindings=[control,model_path,ledger_path,locations,manifest_path,zip_path,backup,*pages,Path(__file__),Path(__file__).with_name('incremental.py'),Path(__file__).with_name('versions.py')]
    snapshot=Snapshot(bindings)
    snapshot.bind_hashes({str(control):sha(control_raw),str(model_path):sha(model_raw),str(ledger_path):sha(ledger_raw),str(manifest_path):sha(manifest_raw),str(zip_path):manifest['archive']['sha256'],str(backup):manifest['backup']['sha256'],**{str((outputs/r['path']).resolve()):r['sha256'] for r in prior['generated_pages']}})
    generated={}
    for number in [1,2,3,4,0]:
        target=outputs/(f'figures/figure-{number:02}/INDEX.html' if number else browser_path(outputs,'shared/INDEX.html'))
        old=target.read_text(encoding='utf8'); match=re.search(r'(<h2>Studies and reading</h2>.*?)<details><summary>All retained files',old,re.S)
        generated[target]=figure_page(number,model,outputs,reading_html=match[1] if match else '',figure_links=[1,2,3,4],repo=repo,bind=snapshot.bind_hashes)
    generated[model_path]=(json.dumps(model,indent=2,ensure_ascii=False)+'\n').encode()
    history=archive/'repository-history/incremental-browser/navigation-originals'
    if not history.is_dir():raise ValueError('Navigation recovery directory unavailable')
    registry=json.loads(locations.read_bytes()); artifacts=[]
    for target in generated:
        old=target.read_bytes(); h=sha(old); retained=history/(h+target.suffix)
        if retained.exists():
            if sha(retained.read_bytes())!=h:raise ValueError('Recovery collision')
            snapshot.include([retained])
        else:artifacts.append((retained,old))
        if not any(r['sha256']==h and str(target) in r['references'] for r in registry['entries']):
            registry['entries'].append(dict(references=[str(target)],sha256=h,archive_root=str(history),relative_path=retained.name,recovery_method='Exact prior navigation before supporting ZIP relocation'))
    generated[locations]=(json.dumps(registry,indent=2)+'\n').encode()
    publication['versions']['sha256']=sha(generated[model_path])
    for row in publication['generated_pages']:
        target=outputs/row['path']
        if target in generated:row['sha256']=sha(generated[target])
    publication['supporting_archive']=dict(manifest=str(manifest_path),manifest_sha256=sha(manifest_raw),archive_sha256=manifest['archive']['sha256'],count=len(manifest['entries']))
    new_control=(json.dumps(publication,indent=2,allow_nan=False)+'\n').replace('\n',os.linesep).encode()
    recovery=dict(old_control=sha(control_raw),new_control=sha(new_control),updates=[dict(path=str(p),old=sha(p.read_bytes()),new=sha(data),bytes=base64.b64encode(p.read_bytes()).decode()) for p,data in generated.items()])
    with state_lock(outputs/browser_path(outputs,'review-library/browser-publication')):
        snapshot.check()
        with journal.open('xb') as f:f.write(json.dumps(recovery).encode());f.flush();os.fsync(f.fileno())
        try:
            publish_state(control,publication,snapshot,artifacts=artifacts,evidence_updates=list(generated.items()))
        except BaseException:
            recover_interrupted(journal,control)
            raise
        journal.unlink()
    return dict(status='published',count=len(manifest['entries']),publication_sha256=sha(control.read_bytes()))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',required=True);parser.add_argument('--archive',required=True)
    parser.add_argument('--repo',required=True);parser.add_argument('--manifest',required=True)
    parser.add_argument('--expected-publication-sha256',required=True)
    args=parser.parse_args()
    print(json.dumps(publish(args.outputs,args.archive,args.repo,args.manifest,args.expected_publication_sha256),indent=2))
