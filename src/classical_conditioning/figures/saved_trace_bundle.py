"""Read historical Trace members by identity without assuming one physical bundle root."""
import json

from classical_conditioning.external_artifacts import (
    relocated_external_directory, relocated_external_path, sha256,
)
from classical_conditioning.pc_working_storage import (
    PC_HOME, TECHNICAL, activation, enrolled_relative, figure_root, on_working_pc,
)


def saved_path(value):
    """Resolve a saved name or a producer's path/digest reference."""
    expected = None
    if isinstance(value, dict):
        expected = value['sha256']
        value = value['path']
    candidate = relocated_external_path(value, expected_sha256=expected).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f'Saved Trace member is missing: {candidate}')
    if on_working_pc() and candidate.is_relative_to(PC_HOME):
        enrolled = activation()
        identity = enrolled[0].get(enrolled_relative(candidate).as_posix().casefold()) if enrolled else None
        if identity:
            size, transferred_sha = identity
            if candidate.stat().st_size != size or (expected and expected != transferred_sha):
                raise ValueError(f'Saved Trace member conflicts with the PC transfer identity: {candidate}')
            expected = transferred_sha
    if expected and sha256(candidate) != expected:
        raise ValueError(f'Saved Trace member SHA-256 mismatch: {candidate}')
    return candidate


def load_saved(path):
    return json.loads(saved_path(path).read_text(encoding='utf-8'))


def trace_output_directory(path):
    """Keep newly generated historical candidates in the PC figure output role."""
    destination = relocated_external_directory(path, for_write=True).resolve()
    if on_working_pc() and not destination.is_relative_to(figure_root(TECHNICAL)):
        raise ValueError(f'Choose a destination under PC figure output storage: {destination}')
    return destination


def verify_calculation(path):
    """Authenticate saved tabular products and their per-fish manifests and caches."""
    calculation = load_saved(path)
    members = [saved_path(calculation['plan'])]
    members.extend(saved_path(ref) for ref in calculation['outputs'])
    for ref in calculation['fish_records']:
        record_path = saved_path(ref)
        members.append(record_path)
        record = json.loads(record_path.read_text(encoding='utf-8'))
        members.extend(saved_path(output) for output in record['outputs'])
    return calculation, members
