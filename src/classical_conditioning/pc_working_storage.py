"""Host-local cutover for verified working files on the internal Windows drive."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import socket

from classical_conditioning.protected_storage import (
    PC_VOLUME_GUID, RAW_VOLUME_GUID, _volume_guid, require_writable_storage,
)


PC_HOME = Path('F:/Analysis + Paper')
SOURCE_VOLUME_GUID = '5d44422c-0000-0000-0000-100000000000'
ACTIVATION = '.pc-working-storage.json'
OUTPUTS = 'ClassicalConditioning Outputs'
TECHNICAL = 'ClassicalConditioning Technical'
ROLES = (OUTPUTS, TECHNICAL, 'Maintenance')
FIGURE_ROOT_NAMES = {OUTPUTS: 'Paper Figures', TECHNICAL: 'Figure Workspace'}
TECHNICAL_MEMBERS = frozenset({
    'figures', 'for-review', 'review-library', 'shared', 'workspace',
    'current', 'orger-joaquim', 'readme.md', 'review-library.md', 'start-here.html',
})
ARCHIVE = 'ClassicalConditioning-Archive'
DIGESTED = 'Digested Data'
DATA_ROOT_NAMES = {DIGESTED: 'Processed Data', ARCHIVE: 'Archive'}
NESTED_FIGURE_ROOT_NAMES = {**FIGURE_ROOT_NAMES, TECHNICAL: 'Paper Figures/Workspace'}
NESTED_DATA_ROOT_NAMES = {**DATA_ROOT_NAMES, ARCHIVE: 'Paper Figures/Recovery/Archive'}
NESTED_MAINTENANCE_ROOT = 'Paper Figures/Recovery/Records'
MIGRATED_MAINTENANCE_ROOT = 'Paper Figures/Recovery/Maintenance Records'
MIGRATED_DATA_ROOT_NAMES = {**NESTED_DATA_ROOT_NAMES, ARCHIVE: 'Paper Figures/Recovery/Scientific Archive'}
MIGRATED_TECHNICAL_ROOTS = {
    'figures': 'Paper Figures/Workspace/Figures',
    'shared': 'Paper Figures/Workspace/Shared Studies',
    'review-library': 'Paper Figures/Workspace/Review Library',
    'workspace': 'Paper Figures/Workspace/Figures/Panel Browser',
    'for-review': 'Paper Figures/Workspace/Figures/Draft Review',
}
PREVIOUS_ROOT_NAMES = {**FIGURE_ROOT_NAMES, **DATA_ROOT_NAMES, 'Maintenance': 'Maintenance'}
CHECKOUT_ROOT_NAMES = {'ClassicalConditioning': 'Analysis', 'ClassicalConditioningPaper': 'Manuscript'}
RAW = 'Raw Data'
LOGICAL_HOME = '/Volumes/JOAQUIM/Analysis + Paper/'


def on_working_pc():
    return os.name == 'nt' and socket.gethostname().casefold() == 'orger-joaquim'


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value)


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError('Invalid PC storage relative path')
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(
        p in {'.', '..'} or p.endswith(('.', ' ')) for p in path.parts
    ):
        raise ValueError(f'Invalid PC storage relative path: {value}')
    return path


def _managed_relative(value, roles=ROLES):
    path = _relative(value)
    if not path.parts or path.parts[0] not in roles:
        raise ValueError(f'Invalid PC storage role: {value}')
    return path


def _under_home(relative, roots=None):
    if roots:
        # Longest logical prefix wins, including relocated technical members.
        for logical, physical in sorted(roots.items(), key=lambda item: -len(PurePosixPath(item[0]).parts)):
            prefix = PurePosixPath(logical)
            if relative.is_relative_to(prefix):
                return _unredirected(PC_HOME.joinpath(physical, *relative.relative_to(prefix).parts))
        return _unredirected(PC_HOME.joinpath(*relative.parts))
    return _unredirected(PC_HOME.joinpath(*relative.parts))


def _unredirected(candidate):
    if candidate.resolve() != candidate.absolute():
        raise ValueError(f'PC working-storage path is redirected: {candidate}')
    return candidate


def canonical_pc_reference(path):
    """Translate only this PC's exact working-root junctions, rejecting nested redirects."""
    path = Path(path)
    if on_working_pc():
        checkout_path = _checkout_path(path)
        if checkout_path is not None:
            return checkout_path
        checkout = 'ClassicalConditioning'
        old_data = PC_HOME.parent / DIGESTED
        for former in (old_data, PC_HOME / DIGESTED):
            if not path.is_relative_to(former):
                continue
            data = data_root(DIGESTED)
            if data.name != DIGESTED:
                suffix = path.relative_to(former)
                if '..' in suffix.parts:
                    raise ValueError(f'Invalid working-root reference: {path}')
                return _unredirected(data / suffix)
        aliases = ((old_data, PC_HOME / DIGESTED),
                   (Path('C:/Users/joaquim/Documents') / checkout, PC_HOME / checkout))
        for former, current in aliases:
            if not path.is_relative_to(former) or not former.is_junction():
                continue
            target = Path(os.readlink(former).removeprefix('\\\\?\\'))
            if target != current or _volume_guid(PC_HOME.anchor) != PC_VOLUME_GUID:
                raise ValueError(f'Unexpected working-root junction: {former}')
            suffix = path.relative_to(former)
            if '..' in suffix.parts:
                raise ValueError(f'Invalid working-root reference: {path}')
            candidate = current / suffix
            for part in reversed((candidate, *candidate.parents)):
                try:
                    flags = part.lstat().st_file_attributes
                except FileNotFoundError:
                    break
                if flags & 1024:
                    raise ValueError(f'Redirected working-root component: {part}')
            return _unredirected(candidate)
    return _unredirected(path)


def recorded_input_hash(bindings, path):
    """Look up one exact input across enrolled PC roots without changing ledger keys."""
    target = canonical_pc_reference(path)
    matches = [sha for name, sha in bindings.items() if canonical_pc_reference(name) == target]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one recorded input for {path}, found {len(matches)}')
    return matches[0]


def _file_identities(rows, roles):
    files = {}
    for row in rows:
        relative = _managed_relative(row['relative_path'], roles)
        key = relative.as_posix().casefold()
        if (len(relative.parts) < 2 or key in files or type(row['bytes']) is not int
                or row['bytes'] < 0 or not _digest(row['sha256'])):
            raise ValueError(f'Invalid PC working-storage file entry: {relative}')
        files[key] = row['bytes'], row['sha256']
    return files


def _dependency(path, expected):
    if path.stat().st_size != expected[0]:
        raise ValueError(f'PC working-storage dependency size mismatch: {path}')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected[1]:
            raise ValueError(f'PC working-storage dependency SHA-256 mismatch: {path}')
    return path


def _retired_routes(rows):
    identities = _file_identities(rows, (*ROLES, ARCHIVE, DIGESTED, RAW))
    routes = {}
    directories = set()
    for row in rows:
        relative = PurePosixPath(row['relative_path'])
        key = relative.as_posix().casefold()
        if relative.parts[0] == RAW:
            target = Path(row['target'])
            if (not target.is_relative_to(Path('D:/')) or '..' in target.parts
                    or target.suffix.casefold() != '.txt'):
                raise ValueError(f'Invalid retained raw original: {target}')
        else:
            target = _managed_relative(row['target'], (*ROLES, ARCHIVE, DIGESTED))
            if target != relative and target.parts[0] != ARCHIVE:
                raise ValueError(f'Invalid PC historical copy destination: {target}')
            directories.update(p.as_posix() for p in PurePosixPath(key).parents if p.parts)
        routes[key] = (target, identities[key])
    return routes, directories


def _base_manifest(path, expected):
    if not _digest(expected):
        raise ValueError('Invalid PC base manifest digest')
    return _unredirected(path.with_name(f'activation-{expected[:16]}.json'))


def _verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'PC working-storage manifest SHA-256 mismatch: {path}')
    return json.loads(raw)


def read_storage_manifest(path, pointer, bind=None):
    """Expand a single authenticated maintenance update over its immutable sibling."""
    doc = _verified_json(path, pointer['sha256'])
    if bind:
        bind(path, pointer['sha256'])
    if 'base_sha256' not in pointer:
        if doc.get('schema') == 2:
            raise ValueError('PC storage update is missing its base binding')
        return doc
    expected = pointer['base_sha256']
    if (doc.get('schema') != 2 or doc.get('base_sha256') != expected
            or set(doc) != {'schema', 'base_sha256', 'files', 'retired_source_files'}):
        raise ValueError('Invalid PC storage update')
    base = _base_manifest(path, expected)
    manifest = _verified_json(base, expected)
    if manifest.get('schema') != 1:
        raise ValueError('PC storage updates require a full base manifest')
    if bind:
        bind(base, expected)
    return _apply_storage_update(manifest, doc)


def _apply_storage_update(manifest, doc):
    for key in ('files', 'retired_source_files'):
        edits = doc[key]
        if not isinstance(edits, dict):
            raise ValueError('Invalid PC storage edit list')
        edits = edits.copy()
        rows = []
        for row in manifest[key]:
            name = row['relative_path']
            if name in edits:
                value = edits.pop(name)
                if key == 'retired_source_files':
                    if (value is not None or not name.startswith(OUTPUTS + '/')
                            or row['target'] != name):
                        raise ValueError('Only redundant output self-routes may be removed')
                elif not name.startswith(TECHNICAL + '/'):
                    raise ValueError('Only technical file entries may change')
                if value is None:
                    continue
                if not isinstance(value, dict) or set(value) != {'bytes', 'sha256'}:
                    raise ValueError('Expected only size and digest for a file update')
                row = {**row, **value}
                _file_identities([row], (TECHNICAL,))
            rows.append(row)
        if edits:
            raise ValueError('PC storage update refers to unknown paths')
        manifest[key] = rows
    return manifest


def storage_update(base_path, base_sha256, current):
    """Encode cumulative edits against the full index. Never chain updates."""
    base = _verified_json(base_path, base_sha256)
    if base.get('schema') != 1 or base_path != _base_manifest(base_path, base_sha256):
        raise ValueError('Choose a full, digest-named PC storage base')
    update = dict(schema=2, base_sha256=base_sha256)
    for key in ('files', 'retired_source_files'):
        new = {r['relative_path']: r for r in current[key]}
        edits = {}
        for row in base[key]:
            name = row['relative_path']
            replacement = new.get(name)
            if replacement != row:
                edits[name] = (None if replacement is None else
                               {k: replacement[k] for k in ('bytes', 'sha256')})
        update[key] = edits
    if _apply_storage_update(base, update) != current:
        raise ValueError('Storage changes require a new full manifest')
    return (json.dumps(update, ensure_ascii=False, indent=2) + '\n').encode()


@lru_cache(maxsize=4)
def _manifest(path, expected, size, mtime_ns, inode, base_identity=None):
    pointer = {'sha256': expected}
    if base_identity is not None:
        pointer['base_sha256'] = base_identity[0]
    manifest = read_storage_manifest(path, pointer)
    if manifest.get('schema') != 1:
        raise ValueError('Unsupported PC working-storage manifest')
    files = _file_identities(manifest['files'], (*ROLES, ARCHIVE))
    existing = _file_identities(manifest.get('existing_pc_files', []), (DIGESTED,))
    directories = set()
    prefixes = {_managed_relative(p).as_posix().casefold() for p in manifest['prefixes']}
    for key in files:
        relative = PurePosixPath(key)
        if relative.parts[0] in {r.casefold() for r in ROLES}:
            directories.update(p.as_posix() for p in relative.parents if p.parts)
    for prefix in prefixes:
        directories.update(p.as_posix() for p in PurePosixPath(prefix).parents if p.parts)
    retired, retired_directories = _retired_routes(manifest.get('retired_source_files', []))
    return files, directories, prefixes, existing, retired, retired_directories


def _activation_info(read_pointer=None):
    if _volume_guid(PC_HOME.anchor) != PC_VOLUME_GUID:
        raise ValueError(f'Unexpected F: volume identity for PC working storage: {PC_HOME.anchor}')
    pointer = _under_home(PurePosixPath(ACTIVATION))
    try:
        info = read_pointer(pointer) if read_pointer is not None else json.loads(pointer.read_bytes())
    except FileNotFoundError:
        return None
    if (info.get('schema') != 1 or info.get('source_volume_guid') != SOURCE_VOLUME_GUID
            or info.get('pc_volume_guid') != PC_VOLUME_GUID
            or not _digest(info.get('sha256'))):
        raise ValueError(f'Invalid PC working-storage activation or F: volume identity: {pointer}')
    if 'checkout_roots' in info and (not isinstance(info['checkout_roots'], dict) or
            not info['checkout_roots'] or any(CHECKOUT_ROOT_NAMES.get(role) != name
                                            for role, name in info['checkout_roots'].items())):
        raise ValueError(f'Unsupported physical checkout roots in {pointer}')
    nested = 'maintenance_root' in info
    if 'technical_roots' in info:
        if (info['technical_roots'] != MIGRATED_TECHNICAL_ROOTS
                or info.get('maintenance_root') != MIGRATED_MAINTENANCE_ROOT
                or info.get('data_roots') != MIGRATED_DATA_ROOT_NAMES
                or info.get('figure_roots') != NESTED_FIGURE_ROOT_NAMES
                or not _relative(info['manifest']).is_relative_to(PurePosixPath(MIGRATED_MAINTENANCE_ROOT))):
            raise ValueError(f'Unsupported migrated physical roots in {pointer}')
    elif nested:
        if (info['maintenance_root'] != NESTED_MAINTENANCE_ROOT
                or info.get('data_roots') != NESTED_DATA_ROOT_NAMES
                or info.get('figure_roots') != NESTED_FIGURE_ROOT_NAMES
                or not _relative(info['manifest']).is_relative_to(PurePosixPath(NESTED_MAINTENANCE_ROOT))):
            raise ValueError(f'Unsupported consolidated physical roots in {pointer}')
    else:
        if 'data_roots' in info and info['data_roots'] != DATA_ROOT_NAMES:
            raise ValueError(f'Unsupported physical data roots in {pointer}')
        if 'figure_roots' in info and info['figure_roots'] != FIGURE_ROOT_NAMES:
            raise ValueError(f'Unsupported physical figure roots in {pointer}')
    return info


def _checkout_path(path, read_pointer=None):
    documents = Path('C:/Users/joaquim/Documents')
    for role, name in CHECKOUT_ROOT_NAMES.items():
        for former in (PC_HOME / role, documents / role):
            if not path.is_relative_to(former):
                continue
            roots = (_activation_info(read_pointer) or {}).get('checkout_roots', {})
            if role in roots:
                relative = path.relative_to(former)
                if '..' in relative.parts:
                    raise ValueError(f'Invalid historical checkout reference: {path}')
                return _unredirected(PC_HOME / name / relative)
    return None


def _physical_names(info):
    info = info or {}
    roots = {**info.get('figure_roots', {}), **info.get('data_roots', {})}
    if 'maintenance_root' in info:
        roots['Maintenance'] = info['maintenance_root']
    roots.update({f'{TECHNICAL}/{member}': path
                  for member, path in info.get('technical_roots', {}).items()})
    return roots


def _physical_reference(relative, roots):
    # A nested role wins over the Paper Figures parent. Part comparisons use
    # Windows path rules and never match an incomplete component.
    relative = PureWindowsPath(relative)
    for role, name in sorted(roots.items(), key=lambda item: -len(PureWindowsPath(item[1]).parts)):
        prefix = PureWindowsPath(name)
        if relative.is_relative_to(prefix):
            return role, '/'.join(relative.relative_to(prefix).parts)
    return None, ''


def data_root(role, read_pointer=None):
    if role not in DATA_ROOT_NAMES:
        raise ValueError(f'Invalid data role: {role}')
    info = _activation_info(read_pointer) if on_working_pc() else None
    return _under_home(PurePosixPath(role), _physical_names(info))


def figure_root(role, read_pointer=None):
    # Return the physical home of an enrolled logical figure role.
    if role not in FIGURE_ROOT_NAMES:
        raise ValueError(f'Invalid figure role: {role}')
    info = _activation_info(read_pointer) if on_working_pc() else None
    return _under_home(PurePosixPath(role), (info or {}).get('figure_roots'))


def enrolled_relative(path):
    # Translate a physical PC path back to its stable enrollment key.
    relative = Path(path).relative_to(PC_HOME)
    info = _activation_info() if on_working_pc() else None
    role, suffix = _physical_reference(relative, _physical_names(info))
    return PurePosixPath(role, suffix) if role is not None else PurePosixPath(relative)


def activation(read_pointer=None, bind_manifest=None):
    # Load the authenticated enrollment bound by the cutover pointer.
    info = _activation_info(read_pointer)
    if info is None:
        return None
    manifest = _under_home(_relative(info['manifest']))
    stat = manifest.stat()
    if bind_manifest is not None:
        bind_manifest(manifest, info['sha256'])
    base_identity = None
    if 'base_sha256' in info:
        expected = info['base_sha256']
        base = _base_manifest(manifest, expected)
        if bind_manifest is not None:
            bind_manifest(base, expected)
        status = base.stat()
        base_identity = (expected, status.st_size, status.st_mtime_ns, status.st_ino)
    return _manifest(manifest, info['sha256'], stat.st_size, stat.st_mtime_ns, stat.st_ino,
                     base_identity)


def pc_destination(value, *, write=False, directory=False, read_pointer=None,
                   bind_manifest=None, expected_sha256=None):
    """Map a managed PC reference. Return None for historical fallback."""
    if not on_working_pc():
        return None
    text = str(value).replace('\\', '/')
    checkout = _checkout_path(Path(text), read_pointer)
    if checkout is not None:
        if write:
            require_writable_storage(checkout)
        return checkout
    explicit = PureWindowsPath(text).is_relative_to(PureWindowsPath(PC_HOME))
    former_data = PureWindowsPath(PC_HOME.parent / DIGESTED)
    is_former_data = PureWindowsPath(text).is_relative_to(former_data)
    if is_former_data:
        suffix = PureWindowsPath(text).relative_to(former_data).as_posix()
        relative_text = DIGESTED + ('' if suffix == '.' else '/' + suffix)
        explicit = True
    elif explicit:
        relative_text = PureWindowsPath(text).relative_to(PureWindowsPath(PC_HOME)).as_posix()
    elif text.startswith(LOGICAL_HOME):
        relative_text = text[len(LOGICAL_HOME):]
    else:
        return None
    role, _, suffix = relative_text.partition('/')
    role_name = next((name for name in (*ROLES, ARCHIVE, DIGESTED, RAW)
                      if role.casefold() == name.casefold()), None)
    previous_maps = (PREVIOUS_ROOT_NAMES, {**NESTED_FIGURE_ROOT_NAMES,
                     **NESTED_DATA_ROOT_NAMES, 'Maintenance': NESTED_MAINTENANCE_ROOT})
    previous_matches = []
    for old_roots in previous_maps:
        name, tail = _physical_reference(relative_text, old_roots)
        if name is not None:
            previous_matches.append((len(PureWindowsPath(old_roots[name]).parts), name, tail))
    _, previous_name, previous_suffix = max(previous_matches, default=(0, None, ''))
    if role_name is None and previous_name is None:
        return None
    info = _activation_info(read_pointer)
    roots = _physical_names(info)
    canonical_name, canonical_suffix = _physical_reference(relative_text, roots)
    # Legacy nested paths can lie under the broader current Paper Figures root.
    if previous_name is not None and (previous_name != 'Maintenance' or 'Maintenance' in roots):
        old_depth = max(item[0] for item in previous_matches)
        current_prefix = roots.get(canonical_name, '')
        if canonical_name is None or old_depth > len(PureWindowsPath(current_prefix).parts):
            canonical_name, canonical_suffix = previous_name, previous_suffix
    if is_former_data and DIGESTED not in roots:
        return None
    if canonical_name is not None:
        if canonical_name not in roots:
            raise FileNotFoundError(f'Physical PC root has no verified activation: {role}')
        logical = PurePosixPath(canonical_name, canonical_suffix)
        role_name, *suffix_parts = logical.parts
        suffix = '/'.join(suffix_parts)
    relative = _relative(role_name + ('/' + suffix if suffix else ''))
    if write and role_name not in ROLES:
        raise ValueError(f'PC storage dependency is read-only for working outputs: {value}')
    enrollment = activation(lambda _: info, bind_manifest) if info is not None else None
    if enrollment is None:
        if write or explicit:
            raise FileNotFoundError(f'PC working storage has no verified activation: {PC_HOME / ACTIVATION}')
        return None
    files, directories, prefixes, existing, retired, retired_directories = enrollment
    key = relative.as_posix().casefold()
    technical_active = TECHNICAL.casefold() in prefixes
    legacy_technical = role_name == OUTPUTS and canonical_name is None and technical_active and (
        (not suffix and (not explicit or write))
        or suffix.partition('/')[0].casefold() in TECHNICAL_MEMBERS
    )
    live_relative = PurePosixPath(TECHNICAL, suffix) if legacy_technical else relative
    if not explicit and not write and key in retired:
        target, identity = retired[key]
        if role_name == RAW:
            if _volume_guid(target.anchor) != RAW_VOLUME_GUID:
                raise ValueError(f'Unexpected raw-data volume for {target}')
            return _dependency(_unredirected(target), identity)
        if target != relative:
            if expected_sha256 is None and live_relative.as_posix().casefold() in files:
                return _under_home(live_relative, roots)
            if expected_sha256 is not None and expected_sha256 != identity[1]:
                current = _under_home(live_relative, roots)
                if current.is_file():
                    return _dependency(current, (current.stat().st_size, expected_sha256))
        return _dependency(_under_home(live_relative if target == relative else target, roots), identity)
    if not explicit and not write and directory and key in retired_directories:
        return _under_home(live_relative, roots)
    if role_name == DIGESTED:
        if DIGESTED in roots:
            target = _under_home(relative, roots)
            if key in existing and not explicit:
                return _dependency(target, existing[key])
            if explicit or directory and target.is_dir():
                return target
        if key in existing and not explicit:
            return _dependency(canonical_pc_reference(PC_HOME.parent.joinpath(*relative.parts)), existing[key])
        return None
    if role_name == ARCHIVE:
        if key in files:
            return _dependency(_under_home(relative, roots), files[key])
        if ARCHIVE in roots and directory and (explicit or not suffix):
            return _under_home(relative, roots)
        if ARCHIVE in roots and explicit and expected_sha256:
            target = _under_home(relative, roots)
            return _dependency(target, (target.stat().st_size, expected_sha256))
        if explicit and not directory:
            raise FileNotFoundError(f'PC archive dependency has no verified enrollment: {relative}')
        return None
    if legacy_technical:
        relative = live_relative
        key = relative.as_posix().casefold()
    enrolled = (key in files or (directory and key in directories)
                or any(parent.as_posix() in prefixes for parent in PurePosixPath(key).parents)
                or key in prefixes)
    if not (write or explicit or enrolled):
        return None
    result = _under_home(relative, roots)
    if write:
        role = relative.parts[0].casefold()
        if role not in directories and role not in prefixes:
            raise FileNotFoundError(f'PC working-storage role has no verified enrollment: {relative.parts[0]}')
        root = _under_home(PurePosixPath(relative.parts[0]), roots)
        if not root.is_dir():
            raise FileNotFoundError(f'PC working-storage role is missing: {root}')
        require_writable_storage(result)
    return result
