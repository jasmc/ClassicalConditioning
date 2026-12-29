"""Reconstruct one historical review in an isolated temporary PC directory.

Windows file symlinks may require privileges unavailable to the user. This
fallback copies only the requested page, explicitly requested navigation
targets, and local resources referenced by those pages. Originals stay intact.
It prints unresolved navigation links and does not claim to resolve dynamic JS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from classical_conditioning.pc_working_storage import (
    activation, pc_destination, read_storage_manifest,
)
from scripts.reviews.pc_union_reader import enrolled_review_files


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.resources = []; self.navigation = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get('src'):
            self.resources.append(values['src'])
        if tag == 'link' and values.get('href') and 'stylesheet' in values.get('rel', '').lower():
            self.resources.append(values['href'])
        elif tag == 'a' and values.get('href'):
            self.navigation.append(values['href'])


def relative_path(text):
    path = PurePosixPath(text)
    if path.is_absolute() or path.as_posix() != text or not path.parts or any(x in ('.', '..') for x in path.parts) or '\\' in text or ':' in text:
        raise ValueError(f'Unsafe relative path: {text}')
    return path


def package_members(pc, old, package, enrolled, *, pc_scope=None):
    """List the union, rejecting unsafe entries and unequal duplicate bytes."""
    members = {}
    for root, is_pc in ((old, False), (pc, True)):
        scope = pc_scope if is_pc and pc_scope is not None else root.joinpath(*package.parts)
        if not scope.is_relative_to(root):
            raise ValueError(f'Package scope escapes project root: {scope}')
        if not scope.is_dir():
            if not is_pc:
                raise FileNotFoundError(f'Cannot verify the complete package. Recorded historical scope unavailable: {scope}')
            continue
        for parent in [scope, *scope.parents]:
            if parent == root:
                break
            info = parent.lstat()
            if parent.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError(f'Reparse point in package path: {parent}')
        for directory, dirs, names in os.walk(scope, followlinks=False):
            for name in [*dirs, *names]:
                path = Path(directory)/name
                stat = path.lstat()
                if path.is_symlink() or getattr(stat, 'st_file_attributes', 0) & 0x400:
                    raise ValueError(f'Reparse point in package: {path}')
            for name in names:
                path = Path(directory)/name
                rel = package / path.relative_to(scope).as_posix()
                key = rel.as_posix().casefold()
                if is_pc and key not in enrolled:
                    raise ValueError(f'Unenrolled PC package member: {path}')
                prior = members.get(key)
                if prior is not None and (prior[0].as_posix() != rel.as_posix() or digest(prior[1]) != digest(path)):
                    raise ValueError(f'Conflicting package members: {prior[1]} and {path}')
                members[key] = (rel, path)
    return [member[0] for member in members.values()]


def reconstruct(pc, old, relative, includes=(), complete_package=None):
    if activation() is None:
        raise ValueError('PC working storage is not activated')
    pc, old = Path(pc).resolve(), Path(old).resolve()
    pointer = json.loads((pc/'.pc-working-storage.json').read_bytes())
    manifest_path = pc / pointer['manifest']
    if digest(manifest_path) != pointer['sha256']:
        raise ValueError('Activation manifest changed')
    rows = read_storage_manifest(manifest_path, pointer)['files']
    enrolled = enrolled_review_files(rows)
    requested = [relative_path(relative), *(relative_path(x) for x in includes)]
    if complete_package:
        package = relative_path(complete_package)
        if not requested[0].is_relative_to(package):
            raise ValueError('Requested page must be inside the complete package')
        pc_scope = pc_destination(pc.joinpath(*package.parts), directory=True)
        requested.extend(package_members(pc, old, package, enrolled, pc_scope=pc_scope))
    # Each invocation uses a new directory; no existing user path is replaced.
    base = pc/'Maintenance/repository-history/2026-12-06-pc-working-storage'
    destination = Path(tempfile.mkdtemp(prefix='review-reconstruction-', dir=base))
    pending = list(requested); copied = {}; navigation = []
    while pending:
        rel = pending.pop(0); key = rel.as_posix().casefold()
        if key in copied:
            continue
        row = enrolled.get(key)
        physical = relative_path(row['relative_path']) if row else rel
        source = (pc if row else old).joinpath(*physical.parts)
        if not source.is_file():
            raise FileNotFoundError(f'Required review resource unavailable: {source}')
        root = pc if row else old
        if not source.resolve().is_relative_to(root):
            raise ValueError(f'Resource escapes project root: {source}')
        for path in [source, *source.parents]:
            if path == root:
                break
            info = path.lstat()
            if path.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError(f'Reparse point in resource path: {path}')
        before = digest(source)
        if row and (before != row['sha256'] or source.stat().st_size != row['bytes']):
            raise ValueError(f'Enrolled PC file changed: {source}')
        target = destination.joinpath(*rel.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        if digest(target) != before or digest(source) != before:
            raise ValueError(f'Source changed during reconstruction: {source}')
        copied[key] = {'relative_path': rel.as_posix(), 'source': str(source), 'sha256': before}
        if source.suffix.lower() not in ('.html', '.htm'):
            continue
        parser = Links(); parser.feed(target.read_text(encoding='utf-8', errors='strict'))
        for value, is_resource in [(x, True) for x in parser.resources] + [(x, False) for x in parser.navigation]:
            u = urlsplit(value)
            if u.scheme or u.netloc or not u.path or value.startswith('#'):
                continue
            native = (target.parent / unquote(u.path)).resolve()
            if not native.is_relative_to(destination):
                navigation.append({'from': rel.as_posix(), 'href': value, 'reason': 'outside reconstruction'})
                continue
            child = PurePosixPath(native.relative_to(destination).as_posix())
            if is_resource:
                pending.append(child)
            else:
                navigation.append({'from': rel.as_posix(), 'href': value, 'target': child.as_posix()})
    unresolved = [item for item in navigation if item.get('target', '').casefold() not in copied]
    receipt = {'files': list(copied.values()), 'unresolved_navigation': unresolved,
               'limitations': 'Dynamic JavaScript, CSS url() and arbitrary later navigation require explicit review.'}
    (destination/'reconstruction-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    return destination, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page', help='Project-home-relative review page')
    parser.add_argument('--include', action='append', default=[], help='Additional project-home-relative navigation target')
    parser.add_argument('--complete-package', help='Copy the verified union under this project-home-relative package')
    parser.add_argument('--pc', type=Path, default=Path('F:/Analysis + Paper'))
    parser.add_argument('--old', type=Path, default=Path('J:/Analysis + Paper'))
    args = parser.parse_args()
    output, receipt = reconstruct(args.pc, args.old, args.page, args.include, args.complete_package)
    print('Reconstructed:', output / args.page)
    print('Verified files:', len(receipt['files']), '; unresolved navigation:', len(receipt['unresolved_navigation']))
    print('Receipt:', output/'reconstruction-receipt.json')


if __name__ == '__main__':
    main()
