"""Read-only work locations for the enrolled Windows PC, independent of launch cwd."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from classical_conditioning import pc_working_storage as pc
from classical_conditioning.protected_storage import require_writable_storage


def locations(home, info):
    """Use the authenticated PC role names. A library shelf is a reader."""
    checkouts = info['checkout_roots']
    technical = info['technical_roots']
    shared = home / technical['shared']
    return {
        'code': home / checkouts['ClassicalConditioning'],
        'manuscript': home / checkouts['ClassicalConditioningPaper'],
        'data': home / info['data_roots'][pc.DIGESTED],
        'figure': home / technical['figures'],
        'study': home / technical['figures'],
        'shared-study': shared / 'studies',
        'cross-figure': shared / 'cross-figure-reviews',
        'maintenance': home / info['maintenance_root'],
    }


def physical(path):
    if path.resolve() != path.absolute() or any(
        p.is_symlink() or p.is_junction() for p in (path, *path.parents)
    ):
        raise ValueError(f'Use the actual physical path, found a redirect at {path}')
    require_writable_storage(path)


def check_acquisition(value):
    """Only explicit physical acquisition folders on the enrolled read-only HDD."""
    raw = Path(value)
    if (not pc.on_working_pc() or not raw.is_absolute() or raw.drive.casefold() != 'd:'
            or len(raw.parts) < 2 or any(':' in p or p.rstrip(' .') != p for p in raw.parts[1:])
            or pc._volume_guid(raw.anchor) != pc.RAW_VOLUME_GUID
            or raw.resolve(strict=True) != raw or not raw.is_dir()
            or any(p.is_junction() or p.is_symlink() for p in (raw, *raw.parents))):
        raise ValueError(f'Expected an explicit physical acquisition directory on the enrolled raw HDD: {raw}')
    return raw


def check_code_path(root, target, parts):
    reserved = {
        'outputs', 'output', 'build', 'dist', 'staging', 'stage', 'tmp', 'temp',
        'scratch', 'node_modules', 'env', 'venv', '__pycache__', 'site-packages',
        'processed data', 'paper figures', 'raw data', 'recovery',
    }
    for folder in (target, *target.parents):
        if folder == root:
            break
        if (folder / 'pyvenv.cfg').is_file():
            raise ValueError(f'Environment directory in code path {target}')
    generated = ('.venv', '.codex-', '.uv-', '.tmp', '.staging', '.pytest',
                 '.mypy', '.ruff', '.tox', '.cache', '.nox', '.coverage')
    if parts[0] == 'reviews' or any(
        p in reserved or p.startswith(generated) or p.endswith('.egg-info') for p in parts
    ):
        raise ValueError(f'Generated or reserved code path {target}')


def check_target(roots, kind, value):
    """Validate the destination family only. The publisher owns exact scope and revision."""
    if kind not in roots:
        raise ValueError(f'Unknown output kind {kind}. Choose from {", ".join(roots)}')
    root = roots[kind]
    target = Path(value)
    if not target.is_absolute() or not target.is_relative_to(root) or target == root:
        raise ValueError(f'{kind} requires an absolute target under {root}, got {value}')
    parts = [part.casefold() for part in target.relative_to(root).parts]
    if any(p in ('..', '.git', '.venv', '.codex-attachments') or ':' in p or
           p.rstrip(' .') != p for p in parts):
        raise ValueError(f'Invalid project output path {target}')
    if kind == 'data' and len(parts) < 2:
        raise ValueError(f'Use a project and run under {root}')
    if kind in ('shared-study', 'cross-figure'):
        # A new topic or layout directory may not exist yet. Keep historical
        # source resolution separate from placement checks for new writes.
        if len(parts) == 1 and (target.is_file() or target.suffix) and not (
                kind == 'shared-study' and parts[0] == 'readme.md'):
            raise ValueError(f'Use a topic or version directory under {root} for {kind}')
        if len(parts) > 1 and (parts[0] in ('studies', 'cross-figure-reviews', 'readme.md')
                               or (root / parts[0]).is_file()):
            raise ValueError(f'Use the owning topic or version directly under {root}')
    if kind in ('figure', 'study'):
        container = 'versions' if kind == 'figure' else 'studies'
        if len(parts) < 4 or not parts[0].startswith('figure-') or parts[2] != container:
            raise ValueError(f'Expected {root}/<figure>/<scope>/{container}/<name> for {kind}')
    if not root.is_dir():
        raise FileNotFoundError(f'Unavailable destination {root}')
    physical(target)
    if kind == 'code':
        check_code_path(root, target, parts)
    return target


def check_checkout(path, marker):
    top = subprocess.check_output(
        ['git', '-c', 'core.fsmonitor=false', '-C', str(path), 'rev-parse', '--show-toplevel'],
        text=True, encoding='utf-8').strip()
    if Path(top).resolve() != path or not (path / marker).is_file() or not (path / 'AGENTS.md').is_file():
        raise ValueError(f'Unrecognized checkout {path}')


def inspect_pc(expectations):
    if not pc.on_working_pc():
        raise ValueError('This PC check is host-specific. Follow the verified host setup in storage.md.')
    home = pc.PC_HOME
    info = pc._activation_info()
    if not info or not pc.activation(read_pointer=lambda _: info):
        raise ValueError(f'No authenticated project storage under {home}')
    roots = locations(home, info)
    if REPO != roots['code']:
        raise ValueError(f'Use the active Analysis checkout at {roots["code"]}, found {REPO}')
    library = home / info['figure_roots'][pc.OUTPUTS]
    if not (home / 'AGENTS.md').is_file():
        raise FileNotFoundError(home / 'AGENTS.md')
    # A missing destination must not silently become a new local tree.
    status = {}
    for kind, root in roots.items():
        physical(root)
        status[kind] = {'path': str(root), 'present': root.is_dir()}
    check_checkout(roots['code'], 'pyproject.toml')
    if roots['manuscript'].is_dir():
        check_checkout(roots['manuscript'], 'main.tex')
    targets = [str(check_acquisition(path) if kind == 'raw' else check_target(roots, kind, path))
               for kind, path in expectations]
    return {
        'launched_from': str(Path.cwd()), 'project_home': str(home),
        'run_analysis_from': str(roots['code']), 'already_in_analysis_root': Path.cwd() == roots['code'],
        'roles': status, 'browse_only': str(library), 'checked_targets': targets,
        'routing_table': str(REPO / 'docs/project-maintenance/structure.md'),
        'activation_sha256': info['sha256'],
        'scope': 'Placement only. Verify producer, inputs, eligibility and write permission separately.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expect', nargs=2, action='append', default=[], metavar=('KIND', 'ABSOLUTE_PATH'),
                        help='Check a planned destination or a read-only raw input (raw). Repeat as needed.')
    args = parser.parse_args()
    try:
        report = inspect_pc(args.expect)
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Work location check failed. {exc}\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
