"""Prepare a navigation-only Windows repair of the existing JOAQUIM browser.

Run only after the PC activation manifest has been verified and activated.
The embedded version models remain byte-identical. Prior pages and control are
saved in a new recovery directory before the guarded publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from scripts.reviews.figure_shelf import browser_path

from classical_conditioning.pc_working_storage import (
    activation, _physical_names, read_storage_manifest,
)
from classical_conditioning.external_artifacts import relocated_external_directory
from scripts.maintenance.storage_migration import publish_controls


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def repair(raw, paths, roots=None):
    text = raw.decode('utf-8')
    if 'id="pc-working-storage-routes"' in text:
        raise ValueError('Browser already has a PC route overlay')
    routes = json.dumps(paths, ensure_ascii=True).replace('</', '<\\/')
    physical = json.dumps(roots or {}, ensure_ascii=True).replace('</', '<\\/')
    overlay = '''<script id="pc-working-storage-routes">
(()=>{const paths=new Set(ROUTES.map(x=>x.toLowerCase()));const roots=ROOT_PATHS;
function fix(e){for(const attr of ['href','src']){if(!e.hasAttribute?.(attr))continue;
 const original=e.getAttribute(attr);if(!original||original.startsWith('#'))continue;
 let u;try{u=new URL(original,document.baseURI)}catch{continue}
 if(u.protocol!=='file:')continue;let p;try{p=decodeURIComponent(u.pathname)}catch{continue}
 const base='/J:/Analysis + Paper/';if(!p.toLowerCase().startsWith(base.toLowerCase()))continue;
 const relative=p.slice(base.length);if(!paths.has(relative.toLowerCase()))continue;
 const [role,...rest]=relative.split('/');const nested=roots[role+'/'+rest[0]] || (role==='ClassicalConditioning Outputs' && roots['ClassicalConditioning Technical/'+rest[0]]);
 const physical=nested?nested.split('/').concat(rest.slice(1)):(roots[role]||role).split('/').concat(rest);
 const target=new URL('file:///F:/Analysis%20%2B%20Paper/'+physical.map(encodeURIComponent).join('/'));
 target.search=u.search;target.hash=u.hash;e.setAttribute(attr,target.href);}}
function walk(node){if(node.nodeType!==1)return;fix(node);node.querySelectorAll('[href],[src]').forEach(fix)}
new MutationObserver(ms=>ms.forEach(m=>{if(m.type==='attributes')fix(m.target);else m.addedNodes.forEach(walk)}))
 .observe(document.documentElement,{subtree:true,childList:true,attributes:true,attributeFilter:['href','src']});
document.addEventListener('DOMContentLoaded',()=>walk(document.documentElement));})();
</script>'''.replace('ROUTES', routes).replace('ROOT_PATHS', physical)
    opening = '<html lang="en">'
    if text.count(opening) != 1:
        raise ValueError('Unrecognized browser page')
    return text.replace(opening, opening + overlay, 1).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='J: project home')
    parser.add_argument('--home', required=True, type=Path, help='F: project home')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if activation() is None:
        raise FileNotFoundError('PC working storage is not activated')
    pointer = args.home / '.pc-working-storage.json'
    pointer_raw = pointer.read_bytes(); p = json.loads(pointer_raw)
    manifest_path = args.home / p['manifest']; manifest_raw = manifest_path.read_bytes()
    if sha(manifest_raw) != p['sha256']:
        raise ValueError('PC activation manifest changed')
    dependencies = {}
    manifest = read_storage_manifest(manifest_path, p, dependencies.setdefault)
    paths = [r['relative_path'] for r in manifest['files']]
    outputs = args.source / 'ClassicalConditioning Outputs'
    control = outputs/browser_path(outputs,'review-library/catalogue-publication.json')
    control_raw = control.read_bytes(); publication = json.loads(control_raw)
    prepared = []
    for row in publication['generated_pages']:
        if row['path'].lower() not in {f'figures/figure-{n:02}/index.html' for n in range(1, 5)}:
            continue
        target = outputs / row['path']; old = target.read_bytes()
        if sha(old) != row['sha256']:
            raise ValueError(f'Browser has unrecorded edits: {target}')
        new = repair(old, paths, _physical_names(p))
        prepared.append((target, old, new)); row['sha256'] = sha(new)
    if len(prepared) != 4:
        raise ValueError('Expected exactly four registered figure entry pages')
    new_control = (json.dumps(publication, indent=2, ensure_ascii=False)+'\n').encode()
    print(f'Prepared {len(prepared)} browser pages for {len(paths)} enrolled files')
    if not args.publish:
        return
    backup = relocated_external_directory(args.home / 'Maintenance/repository-history/2026-12-06-pc-working-storage/browser-originals')
    backup.mkdir(parents=True, exist_ok=False)
    receipt = []
    for target, old, new in [*prepared, (control, control_raw, new_control)]:
        name = sha(old) + '.json' if target == control else sha(old) + '.html'
        (backup / name).write_bytes(old)
        receipt.append({'path': str(target), 'original_sha256': sha(old), 'recovery': name,
                        'published_sha256': sha(new)})
    (backup / 'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    with tempfile.TemporaryDirectory() as temp:
        rows = []
        for i, (target, old, new) in enumerate([*prepared, (control, control_raw, new_control)]):
            source = Path(temp) / str(i); source.write_bytes(new)
            rows.append({'path': str(target), 'source': str(source), 'sha256': sha(new),
                         'bytes': len(new), 'expected_sha256': sha(old),
                         'role': 'state' if target == control else 'control'})
        dependencies[pointer] = sha(pointer_raw)
        guards = [{'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}
                  for path, digest in dependencies.items()]
        guards.extend({'path': str(args.home / row['relative_path']), 'sha256': row['sha256'],
                       'bytes': row['bytes']} for row in manifest['files'])
        publish_controls({'lock': str(outputs/browser_path(outputs,'review-library/browser-publication')),
                          'controls': rows, 'guards': guards, 'guard_checkpoints': 'publication-phases'})
    print('Browser repair published; original bytes and receipt retained at', backup)


if __name__ == '__main__':
    main()
