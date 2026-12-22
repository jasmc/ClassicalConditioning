"""Read-only validation of the links constructed by the figure version viewers."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit
from urllib.request import url2pathname

from scripts.reviews.figure_shelf import browser_path


MODEL = re.compile(r"""<script\b[^>]*\bid=["']version-catalogue["'][^>]*>(.*?)</script\s*>""",
                   re.IGNORECASE | re.DOTALL)


def check_links(outputs, *, require_publication=True):
    """Check all published rows, including unselected versions and shared work."""
    outputs = Path(outputs).absolute()
    control = outputs / browser_path(outputs, 'review-library/catalogue-publication.json')
    report = dict(pages=0, versions=0, references=Counter(), selected=[], issues=[])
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
            matches = MODEL.findall(raw.decode('utf-8-sig'))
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
                    if target not in checked:
                        checked[target] = target.is_file()
                    if not checked[target]:
                        issues.append(f'{label}: missing {target}')
                except (OSError, ValueError, TypeError) as error:
                    issues.append(f'{label}: {error}')
    report['selected'].sort()
    return report


if __name__ == '__main__':
    from scripts.reviews.figure_shelf import OUTPUTS
    from classical_conditioning.external_artifacts import relocated_external_directory
    result = check_links(relocated_external_directory(OUTPUTS))
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['issues']))
