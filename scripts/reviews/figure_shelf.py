"""Include the verified PC figure guide when regenerating review pages."""
import hashlib
import html
import json
import re
import os
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from urllib.request import url2pathname

OUTPUTS = Path("/Volumes/JOAQUIM/ClassicalConditioning Outputs")
COMPACT = b'<!--compact-figure-navigation-->'


def compact_navigation(outputs, numbers, topics, aliases, bind=None):
    """Render the ordered master without copying the standalone recovery desk."""
    guide_model(outputs, 0, bind)
    viewers = []
    for n in numbers:
        path = quote(browser_path(outputs, f'figures/figure-{n:02}/INDEX.html'))
        names = [f'figure-{n:02}-folders', *aliases.get(n, ())]
        anchors = ''.join(f'<span id="{html.escape(name)}"></span>'
                          for name in dict.fromkeys(names) if name != f'figure-{n}')
        viewers.append(f'<div id="figure-{n}">{anchors}'
                       f'<a href="{path}#current-panels">Figure {n}</a></div>')

    # Keep alternative descriptions searchable even when two cards share a link.
    results = {}
    for number, href, title, status, description in topics:
        scope = f'Figure {number}' if number else 'Shared'
        label = f'{scope} · {title}'
        terms = results.setdefault((href, label), {})
        terms.update(dict.fromkeys((status, description)))
    items = ''.join(
        f'<li data-terms="{html.escape(" ".join(terms))}">'
        f'<a href="{html.escape(href)}">{html.escape(label)}</a></li>'
        for (href, label), terms in results.items()
    )
    return ("""<main><!--compact-figure-navigation--><!--figure-guide-->
<style>
#workspace-catalogue{margin:1.75rem 0;border-block:1px solid #cad8d5;padding:1.25rem 0}
#workspace-catalogue nav{border:0;padding:0;gap:.65rem;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(9rem,100%),1fr))}
#workspace-catalogue nav a{display:block;text-align:center;padding:.5rem;border:1px solid #a9c5c1;border-radius:.5rem;background:white;font-weight:600}
#workspace-catalogue label{font-weight:600;display:block;margin-top:1rem}
#workspace-catalogue input{box-sizing:border-box;width:100%;margin-top:.35rem;padding:.55rem .75rem;border-radius:.4rem;border:1px solid #8da7a3;font:inherit}
#workspace-catalogue ul{padding-left:1.25rem}
#workspace-catalogue h2{margin:0 0 .85rem}
</style>
<h2 id="desk">Figure viewers</h2>
<nav id="current-panel-nav" aria-label="Figure viewers">""" + ''.join(viewers) + """</nav>
<!--figure-guide-->
<label id="shared-studies" for="workspace-guide-search">Find a study or panel</label>
<input id="search" type="search" placeholder="Search by topic, figure or method" autocomplete="off">
<div id="match-count" role="status"></div>
<ul id="topic-results" hidden>""" + items + """</ul>
<script>
(() => {
  const field = document.getElementById("search");
  const list = document.getElementById("topic-results");
  const count = document.getElementById("match-count");
  function filterTopics() {
    const query = field.value.trim().toLowerCase();
    const words = query.match(/figure\\s+[1-4]\\b|\\S+/g) || [];
    let matches = 0;
    for (const row of list.children) {
      const text = (row.textContent + ' ' + row.dataset.terms).toLowerCase();
      row.hidden = !query || !words.every(word => text.includes(word.replace(/\\s+/g, ' ')));
      if (!row.hidden) matches++;
    }
    list.hidden = !matches;
    count.textContent = !query ? '' : matches ? matches + (matches === 1 ? ' result' : ' results') : 'No matches. Try another topic.';
  }
  field.addEventListener('input', filterTopics);
  filterTopics();
})();
</script></main>""").encode('utf-8')


def merge_workspace_guide(master, workspace, master_path, workspace_path):
    """Embed a workspace body and rebase its local links into the master page.

    Both inputs and the result are UTF-8 bytes. Existing marker contents are
    replaced, allowing the publisher to refresh the section idempotently.
    """
    start = '<!-- workspace-guide-start -->'
    end = '<!-- workspace-guide-end -->'
    page = master.decode('utf-8')
    source = workspace.decode('utf-8')
    body = re.search(r'<body\b[^>]*>(.*?)</body\s*>', source, re.I | re.S)
    if not body:
        body = re.search(r'<main\b[^>]*>(.*?)</main\s*>', source, re.I | re.S)
    if not body:
        raise ValueError('Workspace guide has no body')
    content = body.group(1)
    identifiers = set(re.findall(r'\bid=["\']([^"\']+)["\']', content))
    prefix = 'workspace-guide-'

    def attribute(match):
        name, delimiter, value = match.groups()
        if name.lower() == 'id':
            value = prefix + value
        elif value.startswith('#'):
            if value[1:] in identifiers:
                value = '#' + prefix + value[1:]
        else:
            parsed = urlsplit(urljoin(Path(workspace_path).resolve().as_uri(), value))
            if parsed.scheme == 'file' and parsed.netloc in ('', 'localhost'):
                target = Path(url2pathname(parsed.path))
                relative = os.path.relpath(target, Path(master_path).resolve().parent)
                value = urlunsplit(('', '', quote(Path(relative).as_posix(), safe='/'),
                                    parsed.query, parsed.fragment))
        return name + '=' + delimiter + value + delimiter

    content = re.sub(r'\b(id|href|src)\s*=\s*(["\'])(.*?)\2', attribute,
                     content, flags=re.I | re.S)
    for identifier in identifiers:
        pattern = r'(getElementById\(\s*["\'])' + re.escape(identifier) + r'(["\']\s*\))'
        content = re.sub(pattern, lambda m: m[1] + prefix + identifier + m[2], content)
    content = re.sub(r"""document\.querySelector\((["'])input\1\)""",
                     'document.getElementById("workspace-guide-search")', content)
    content = re.sub(r"""document\.querySelector\((["'])#search\1\)""",
                     'document.getElementById("workspace-guide-search")', content)
    content = re.sub(r'document\.querySelectorAll\(', 'document.getElementById("workspace-catalogue").querySelectorAll(', content)
    content = re.sub(r'</?main\b[^>]*>', '', content, flags=re.I)
    block = start + '\n<section id="workspace-catalogue">\n' + content + '\n</section>\n' + end
    if start in page or end in page:
        if page.count(start) != 1 or page.count(end) != 1 or page.index(start) > page.index(end):
            raise ValueError('Malformed workspace guide markers')
        page = page[:page.index(start)] + block + page[page.index(end) + len(end):]
    else:
        closing = re.search(r'</body\s*>', page, re.I)
        if not closing:
            raise ValueError('Master page has no closing body')
        page = page[:closing.start()] + block + page[closing.start():]
    return page.encode('utf-8')

def landing_path(outputs):
    """Use the master only when this migrated workspace has an embedded catalogue."""
    outputs = Path(outputs)
    if outputs.name == 'Workspace' and outputs.parent.name == 'Paper Figures':
        master = outputs / '../../START-HERE.html'
        if master.is_file() and b'<!-- workspace-guide-start -->' in master.read_bytes():
            return master
    return outputs / 'START-HERE.html'


def publish_landing(outputs, generated, previous):
    """Refresh the catalogue without overwriting the surrounding master content."""
    outputs = Path(outputs)
    target = landing_path(outputs)
    if target == outputs / 'START-HERE.html':
        return generated
    if previous is None:
        raise ValueError('The master landing page disappeared during publication')
    if COMPACT in previous and COMPACT not in generated:
        raise ValueError('Use the ordered publisher for the compact figure navigation')
    return merge_workspace_guide(previous, generated, target, outputs / 'START-HERE.html')


def refresh_landing(outputs, raw, bind):
    """Apply the current guide links to the standalone or embedded catalogue."""
    outputs = Path(outputs)
    target = landing_path(outputs)
    if target == outputs / 'START-HERE.html':
        from scripts.reviews.panel_defaults import home_panel_links
        return guide(outputs, 0, home_panel_links(raw), bind)
    marker = b'<!--figure-guide-->'
    if COMPACT in raw:
        if raw.count(COMPACT) != 1 or raw.count(marker) != 2:
            raise ValueError('Invalid compact figure navigation markers')
        # Pages-only refreshes do not change the reading catalogue. Authenticate
        # its legend inputs without injecting the superseded instructions.
        guide_model(outputs, 0, bind)
        return raw
    fragment = guide(outputs, 0, b'<main></main>', bind)
    if marker not in fragment:
        return raw
    mapped = merge_workspace_guide(b'<body></body>', fragment, target, outputs / 'START-HERE.html')
    _, snippet, _ = mapped.split(marker)
    if raw.count(marker) != 2:
        raise ValueError('Master catalogue has invalid figure guide markers')
    before, _, after = raw.split(marker)
    return before + marker + snippet + marker + after


def guide_model(outputs, number, bind=None):
    root = Path(outputs)
    path = root/browser_path(root,'review-library') / f'guide-{number:02}.json'
    if not path.exists():
        return None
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
    return model


def guide(outputs, number, raw, bind=None):
    model = guide_model(outputs, number, bind)
    if model is None:
        return raw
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
