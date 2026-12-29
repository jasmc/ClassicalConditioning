"""Translate historical identities to verified project evidence without drive discovery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat


CONFIG = 'configs/evidence-routes.json'
OWNERS = ('Paper Figures/Workspace/Figures/', 'Paper Figures/Workspace/Shared Studies/studies/',
          'Paper Figures/Recovery/Maintenance Records/repository-history/',
          'Processed Data/paper-behavioral-reanalysis/')


def _relative(value):
    path = PurePosixPath(value)
    if (path.is_absolute() or path.as_posix() != value or PureWindowsPath(value).drive
            or '\\' in value or ':' in value or '..' in path.parts
            or any(p.rstrip(' .') != p for p in path.parts)):
        raise ValueError(f'Unsafe evidence path: {value}')
    return path


def routes(repo):
    """Read the checkout only. A map is optional for earlier checkouts and test fixtures."""
    path = repo / CONFIG
    if not path.exists():
        return {}
    doc = json.loads(path.read_bytes())
    if doc.get('schema') != 1 or not isinstance(doc.get('files'), dict):
        raise ValueError('Invalid evidence route configuration')
    files = doc['files']
    destinations = set()
    for key, (target, digest) in files.items():
        _relative(key)
        _relative(target)
        if (not key.startswith('records/') or not target.startswith(OWNERS)
                or not re.fullmatch('[a-f0-9]{64}', digest) or target.casefold() in destinations):
            raise ValueError(f'Invalid evidence route: {key}')
        destinations.add(target.casefold())
    return files


def verify(repo, entry, expected=None):
    """Verify every path component before opening bytes, including Windows junctions."""
    name, digest = entry
    if expected is not None and digest != expected:
        raise ValueError('Requested evidence version differs: ' + name)
    root = repo.parent
    path = root
    device = root.lstat().st_dev
    for part in _relative(name).parts:
        path /= part
        info = path.lstat()
        if (info.st_dev != device or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & 1024):
            raise ValueError(f'Redirected evidence: {path}')
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected an evidence file: {path}')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'Changed evidence: {path}')
    return path


def evidence_path(repo, key, *, expected=None):
    """Preserve direct file semantics for items that have not moved."""
    entry = routes(repo).get(key)
    return verify(repo, entry, expected) if entry else repo / key
