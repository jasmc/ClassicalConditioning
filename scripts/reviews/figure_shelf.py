"""Include the verified PC figure guide when regenerating review pages."""
import hashlib
import json
import re
from pathlib import Path

OUTPUTS = Path("/Volumes/JOAQUIM/ClassicalConditioning Outputs")


def guide(outputs, number, raw, bind=None):
    root = Path(outputs)
    path = root/browser_path(root,'review-library') / f'guide-{number:02}.json'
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
    page = insert(raw, model['html'])
    if model.get('retired_packages'):
        page = retire_versions(page, model['retired_packages'])
    return page


def insert(raw, html):
    marker = b'<!--figure-guide-->'
    if marker in raw:
        before, _, after = raw.split(marker)
        return before + marker + html.encode() + marker + after
    body = re.search(rb'<(?:body|main)\b[^>]*>', raw, re.I)
    if not body:
        raise ValueError('Missing browser body')
    return raw[:body.end()] + marker + html.encode() + marker + raw[body.end():]



def retire_versions(raw,packages):
 page=raw.decode()
 names=set(packages)
 pattern=r'(<script type="application/json" id="version-catalogue">)(.*?)(</script>)'
 def update(match):
  data=json.loads(match[2])
  def retired(entry):
   return any(name in str(entry.get(key,'')) for name in names for key in ('source','preview','url','source_url'))
  data['versions']=[entry for entry in data['versions'] if not retired(entry)]
  return match[1]+json.dumps(data,ensure_ascii=False).replace('</','<\\/')+match[3]
 page=re.sub(pattern,update,page,flags=re.S)
 page=re.sub(r'<li(?:\s[^>]*)?>.*?</li>',lambda m:'' if any(name in m[0] for name in names) else m[0],page,flags=re.S)
 return page.encode()


def browser_path(outputs, relative):
    '''Translate logical navigation paths only in a migrated workspace.'''
    if not (Path(outputs) / 'Review Library').is_dir():
        return relative
    member, sep, tail = relative.partition('/')
    folders = {'review-library': 'Review Library', 'shared': 'Shared Studies',
               'workspace': 'Figures/Panel Browser', 'for-review': 'Figures/Draft Review',
               'figures': 'Figures'}
    return folders.get(member, member) + sep + tail
