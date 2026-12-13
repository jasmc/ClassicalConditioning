"""Include the verified PC figure guide when regenerating review pages."""
import hashlib
import json
import re
from pathlib import Path


def guide(outputs, number, raw, bind=None):
    root = Path(outputs)
    path = root / 'review-library' / f'guide-{number:02}.json'
    if not path.exists():
        return raw
    data = path.read_bytes()
    model = json.loads(data)
    if model['figure'] != number:
        raise ValueError(f'Wrong figure in {path}')
    guards = {str(path.resolve()): hashlib.sha256(data).hexdigest()}
    for name, expected in model['files'].items():
        target = (root / name).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ValueError(name)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Figure guide needs refreshing. Changed file {target}')
        guards[str(target)] = actual
    if bind:
        bind(guards)
    return insert(raw, model['html'])


def insert(raw, html):
    marker = b'<!--figure-guide-->'
    if marker in raw:
        before, _, after = raw.split(marker)
        return before + marker + html.encode() + marker + after
    body = re.search(rb'<(?:body|main)\b[^>]*>', raw, re.I)
    if not body:
        raise ValueError('Missing browser body')
    return raw[:body.end()] + marker + html.encode() + marker + raw[body.end():]

