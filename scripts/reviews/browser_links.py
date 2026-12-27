"""Validate figure viewer links, optionally including static HTML anchors."""
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import url2pathname

from scripts.reviews.figure_shelf import browser_path


MODEL = re.compile(r"""<script\b[^>]*\bid=["']version-catalogue["'][^>]*>(.*?)</script\s*>""",
                   re.IGNORECASE | re.DOTALL)


class _Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a' and (href := dict(attrs).get('href')):
            self.hrefs.append(href)


def _local_target(page, href):
    """Return (path, expects_directory) for a local anchor, ignoring UNC URLs."""
    value = href.strip().replace('\\', '/')
    if re.match(r'^[A-Za-z]:', value):
        value = 'file:///' + value
    url = urlsplit(value)
    if url.scheme not in ('', 'file') or value.startswith('//'):
        return None
    if url.netloc.lower() not in ('', 'localhost') or not url.path:
        return None
    if re.search(r'%(?![0-9a-fA-F]{2})', url.path):
        raise ValueError('invalid percent escape')
    path = unquote(url.path, errors='strict').replace('\\', '/')
    if path.startswith('//'):
        return None  # UNC path, including encoded separators and file:////host.
    if '\0' in path:
        raise ValueError('NUL in file path')
    if re.match(r'^/?[A-Za-z]:(?!/)', path):
        raise ValueError('drive-relative file path')
    if os.name == 'nt' and re.match(r'^/[A-Za-z]:/', path):
        path = path[1:]
    return Path(os.path.normpath(page.parent / path)), path.endswith('/')


def _check_anchors(html, page, rel, report, checked):
    parser = _Anchors()
    parser.feed(html)
    parser.close()
    seen = set()
    for href in parser.hrefs:
        try:
            key = _local_target(page, href)
            if key is None or key in seen:
                continue
            seen.add(key)
            target, directory = key
            if key not in checked:
                checked[key] = target.is_dir() if directory else target.is_file()
            if not checked[key]:
                kind = 'directory ' if directory else ''
                report['issues'].append(f'{rel} href: missing {kind}{target}')
        except (OSError, ValueError) as error:
            report['issues'].append(f'{rel} href {href!r}: {error}')
    report['static_paths'][rel.as_posix()] = len(seen)
    report['references']['href'] += len(seen)


def check_links(outputs, *, require_publication=True, static=False):
    """Optionally check each local file and trailing-slash directory per page too."""
    outputs = Path(outputs).absolute()
    control = outputs / browser_path(outputs, 'review-library/catalogue-publication.json')
    report = dict(pages=0, versions=0, references=Counter(), selected=[], issues=[])
    if static:
        report['static_paths'] = {}
    issues = report['issues']
    if not require_publication and not control.exists():
        return report  # Initial publication has no previous viewers.
    try:
        publication = json.loads(control.read_bytes())
        pages = {Path(row['path']): row['sha256'] for row in publication['generated_pages']}
    except (OSError, ValueError, TypeError, KeyError) as error:
        issues.append(f'Cannot verify browser publication {control}: {error}')
        return report

    checked = {}
    for number in range(5):
        rel = Path(browser_path(outputs, f'figures/figure-{number:02}/INDEX.html'
                                if number else 'shared/INDEX.html'))
        page = outputs / rel
        try:
            raw = page.read_bytes()
            if hashlib.sha256(raw).hexdigest() != pages.get(rel):
                issues.append(f'Viewer missing from publication or changed: {page}')
            html = raw.decode('utf-8-sig')
            if static:
                _check_anchors(html, page, rel, report, checked)
            matches = MODEL.findall(html)
            if len(matches) != 1:
                raise ValueError('expected one embedded version-catalogue')
            model = json.loads(matches[0])
            rows = model['versions']
            if not isinstance(rows, list) or model['figure'] != number:
                raise ValueError('incorrect viewer or invalid version list')
            report['pages'] += 1
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(f'{page}: {error}')
            continue

        seen = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
                issues.append(f'{rel}: missing version ID')
                continue
            version = row['id']
            if version in seen:
                issues.append(f'{rel}: duplicate version ID {version}')
            seen.add(version)
            report['versions'] += 1
            if row.get('selected'):
                report['selected'].append(f'{rel.as_posix()}#{version}')
            for field in ('url', 'source_url', 'legend_url'):
                value = row.get(field)
                label = f'{rel} version {version} {field}'
                if not value:
                    if field == 'legend_url' and not (row.get('legend') or {}).get('path'):
                        continue
                    if field == 'source_url' and (row.get('source') or {}).get('unavailable_reason'):
                        continue
                    issues.append(f'{label}: required reference absent')
                    continue
                try:
                    if not isinstance(value, str) or not urlsplit(value).path.strip():
                        raise ValueError('expected a local file URL')
                    url = urlsplit(urljoin(page.as_uri(), value.replace("\\", "/")))
                    if url.scheme != 'file' or url.netloc not in ('', 'localhost'):
                        raise ValueError('expected a local file URL')
                    target = Path(url2pathname(url.path))
                    report['references'][field] += 1
                    key = (target, False)  # Picker references always require files.
                    if key not in checked:
                        checked[key] = target.is_file()
                    if not checked[key]:
                        issues.append(f'{label}: missing {target}')
                except (OSError, ValueError, TypeError) as error:
                    issues.append(f'{label}: {error}')
    report['selected'].sort()
    return report


if __name__ == '__main__':
    import argparse
    from scripts.reviews.figure_shelf import OUTPUTS
    from classical_conditioning.external_artifacts import relocated_external_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static', action='store_true', help='also check local HTML anchor targets')
    result = check_links(relocated_external_directory(OUTPUTS), static=parser.parse_args().static)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['issues']))
