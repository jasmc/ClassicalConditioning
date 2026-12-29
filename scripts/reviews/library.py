"""Check review navigation and publish a portable reading library on external storage.

This catalogue selects reading links, never scientific or presentation state.
Existing reviews, numerical files and notebook storage are never rewritten.
"""
from __future__ import annotations

from pathlib import Path as _CommandPath
import sys as _command_sys
_COMMAND_REPOSITORY = next(p for p in _CommandPath(__file__).resolve().parents
                           if (p / "pyproject.toml").is_file() and (p / "src/classical_conditioning").is_dir())
_command_sys.path[:0] = [str(_COMMAND_REPOSITORY), str(_COMMAND_REPOSITORY / "src")]


import argparse
from collections import Counter
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, unquote, urlsplit
from classical_conditioning.external_artifacts import relocated_external_directory
from scripts.reviews.figure_shelf import OUTPUTS, browser_path

ROOT = _COMMAND_REPOSITORY
CATALOGUE = ROOT / "docs/paper/figures/review-library.json"
ARCHIVE = Path("/Volumes/JOAQUIM/ClassicalConditioning-Archive")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def packed(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def contained(root, relative, *, offline=False):
    path = Path(relative)
    if path.anchor or ".." in path.parts or "\\" in relative or ":" in relative:
        raise ValueError("Catalogue paths must be relative without traversal: " + relative)
    if offline:
        return root / path
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Catalogue path escapes its root: " + relative)
    return result


def _checked_target(entry, path, outputs):
    """Authenticate one reading target, honoring the published navigation hash."""
    if not path.is_file():
        raise ValueError(f"Missing reading target: {path}")
    observed = digest(path.read_bytes())
    expected = entry.get("sha256")
    if entry.get("kind") == "generated_navigation":
        publication = outputs / browser_path(outputs, "review-library/catalogue-publication.json")
        saved = json.loads(publication.read_bytes()) if publication.is_file() else {}
        expected = next((row["sha256"] for row in saved.get("generated_pages", [])
                         if Path(row["path"]) == path.relative_to(outputs)), expected)
        if observed != expected:
            raise ValueError(f"Generated reading target has unrecorded edits: {path}")
    elif expected and observed != expected:
        raise ValueError(f"Reading target changed: {path}")
    return {"id": entry["id"], "path": str(path), "sha256": observed}


def _source_identities(rows, repo, issues):
    """Resolve both sides of the inventory comparison using the same storage rules."""
    from classical_conditioning.external_artifacts import normalized_reference
    result = set()
    for storage, path in rows:
        try:
            value = normalized_reference(path, repo)
            if value.startswith("/Volumes/JOAQUIM") or Path(value).is_absolute():
                value = str(relocated_external_directory(value, repo=repo))
            result.add((storage, value.replace("\\", "/")))
        except (OSError, ValueError) as error:
            issues.append(f"Browser source resolution failed: {path} ({error})")
    return result


def _inventory_issues(inventory, repo, outputs, archive):
    from classical_conditioning.external_artifacts import ResolutionSession, resolve_artifact
    from scripts.reviews.versions import GENERATED, source_files

    issues = []
    with ResolutionSession():
        for row in inventory:
            if not row.get("classification") or row.get("archive_member"):
                continue
            try:
                target = resolve_artifact(row["path"], repo=repo, expected_sha256=row["sha256"],
                                          allow_historical=False)
                if target.stat().st_size != row["bytes"]:
                    raise ValueError("Classified size differs")
            except (KeyError, OSError, ValueError) as error:
                issues.append(f"Classified supporting file changed: {row.get('path', '<missing path>')} ({error})")

    with ResolutionSession():
        entries = ((r["storage"], r["path"]) for r in inventory
                   if r.get("storage") and r.get("path") and not r.get("archive_member")
                   and Path(r["path"]).name not in GENERATED)
        recorded = _source_identities(entries, repo, issues)
        files = ((storage, str(path)) for storage, path in source_files(outputs.resolve(), archive.resolve())
                 if path.name not in GENERATED)
        observed = _source_identities(files, repo, issues)
    for _, path in sorted(observed - recorded):
        issues.append("Uninventoried browser source; rebuild required: " + path)
    for storage, path in sorted(recorded - observed):
        if Path(path).is_absolute() and Path(path).is_file():
            issues.append(f"Inventoried browser source outside current {storage} inventory: {path}")
        else:
            issues.append("Inventoried browser source missing: " + path)
    return issues


def _browser_issues(repo, outputs, archive, *, live_library, sources, historical_gaps):
    from classical_conditioning.external_artifacts import ResolutionSession
    from scripts.reviews.browser_links import check_links
    from scripts.reviews.ordered_library import verify_package

    issues = list(check_links(outputs, require_publication=live_library)["issues"])
    with ResolutionSession():
        issues.extend(verify_package(outputs, sources=sources, historical_gaps=historical_gaps))
    model = outputs / browser_path(outputs, "review-library/versions.json")
    if sources and model.is_file():
        issues.extend(_inventory_issues(json.loads(model.read_bytes())["inventory"], repo, outputs, archive))
    return issues


def check(catalogue, repo=ROOT, outputs=OUTPUTS, archive=ARCHIVE, *, external=False, check_browser_sources=True):
    live_library = outputs == OUTPUTS
    if external:
        try:
            if outputs == OUTPUTS:
                outputs = relocated_external_directory(OUTPUTS, repo=repo)
            if archive == ARCHIVE:
                archive = relocated_external_directory(ARCHIVE, repo=repo)
        except (FileNotFoundError, ValueError) as error:
            return {'issues': [str(error)], 'groups': 0, 'entries': 0, 'checked': [], 'external': True}
    roots = {"repo": repo, "outputs": outputs, "archive": archive}
    issues, checked, ids = [], [], set()
    historical_gaps = []
    groups = set()
    bindings = {}
    for group in catalogue["groups"]:
        if group["id"] in groups:
            issues.append("Duplicate group: " + group["id"])
        groups.add(group["id"])
        for entry in group["entries"]:
            if entry["id"] in ids:
                issues.append("Duplicate entry: " + entry["id"])
            ids.add(entry["id"])
            storage = entry["storage"]
            try:
                path = contained(roots[storage], entry["path"], offline=not external and storage != "repo")
                if external and storage == "outputs":
                    path = relocated_external_directory(path, repo=repo)
                if storage != "repo" and not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
                    raise ValueError("External review needs its exact observed hash")
                # Multiple panel IDs may share one study. Check every declared
                # identity even when the external drive is offline.
                if entry.get("sha256") and entry.get("kind") != "generated_navigation":
                    expected, owner = bindings.setdefault(
                        (storage, entry["path"]), (entry["sha256"], entry["id"]))
                    if expected != entry["sha256"]:
                        issues.append(f"{entry['id']}: conflicting reading hash with {owner}: {entry['path']}")
                if storage == "repo" or external:
                    checked.append(_checked_target(entry, path, outputs))
            except (KeyError, ValueError, OSError) as error:
                issues.append(entry["id"] + ": " + str(error))
    if external and catalogue.get('version_browser') == 1:
        issues.extend(_browser_issues(repo, outputs, archive, live_library=live_library,
                                      sources=check_browser_sources, historical_gaps=historical_gaps))
    return {"issues": issues, "groups": len(groups), "entries": len(ids),
            "checked": checked, "external": external, "historical_gaps": historical_gaps}


CSS = """body{font:17px/1.6 system-ui,sans-serif;color:#20272b;background:#f7f5ef;
margin:0}main{max-width:1050px;margin:auto;padding:32px 24px 80px}h1{line-height:1.15}
nav{display:flex;gap:16px;flex-wrap:wrap}a{color:#125b76;text-underline-offset:3px}
section{margin-top:40px}article{background:white;border:1px solid #d7dcd9;
border-radius:8px;padding:18px 22px;margin:14px 0}h3{margin:0 0 8px;font-size:1.1em}
.status{font-size:.8em;font-weight:650;color:#4d5960}p{margin:8px 0}
code,pre{font:14px/1.6 ui-monospace,monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:white;padding:24px;border:1px solid #d7dcd9}small{overflow-wrap:anywhere}
input{font:inherit;padding:10px;width:min(90%,550px)}[hidden]{display:none!important}
@media print{input{display:none}body{background:white}article{break-inside:avoid}}
"""


def page(title, content):
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style><main>{content}</main></html>").encode()


def atomic(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(raw)
        name = temp.name
    os.replace(name, path)


def build(catalogue, output_root, archive_root=ARCHIVE, repo=ROOT):
    if catalogue.get('version_browser') == 1:
        from scripts.reviews.ordered_library import build as ordered_build
        return ordered_build(catalogue, output_root, archive_root, repo, check=check, page=page)
    output_root = relocated_external_directory(output_root, for_write=True).resolve()
    if not output_root.is_dir() or output_root.is_relative_to(repo.resolve()):
        raise ValueError("Use an existing output root outside the repository")
    if str(output_root).startswith("/Volumes/") and not os.path.ismount("/Volumes/JOAQUIM"):
        raise ValueError("The historical output location is unavailable")
    report = check(catalogue, repo, output_root, archive_root, external=True)
    if report["issues"]:
        raise ValueError("\n".join(report["issues"]))
    from scripts.reviews.figure_shelf import landing_path, publish_landing
    index = landing_path(output_root)
    consolidated = index != output_root / "START-HERE.html"
    consolidated = index.resolve() != (output_root / "START-HERE.html").resolve()
    markdown_index = output_root / "REVIEW-LIBRARY.md"
    control = output_root/browser_path(output_root,"review-library/catalogue-publication.json")
    before = index.read_bytes() if index.exists() else None
    markdown_before = markdown_index.read_bytes() if markdown_index.exists() else None
    if before is not None:
        if not control.is_file() or digest(before) != json.loads(control.read_text(encoding='utf-8'))["html_sha256"]:
            raise ValueError("START-HERE.html has unrecorded edits; preserve and reconcile them")
    if markdown_before is not None:
        if not control.is_file() or digest(markdown_before) != json.loads(control.read_text(encoding='utf-8')).get("markdown_sha256"):
            raise ValueError("REVIEW-LIBRARY.md has unrecorded edits; preserve and reconcile them")
    identities = {row["id"]: row["sha256"] for row in report["checked"]}
    inventory = []
    for storage, root in (("outputs", output_root), ("archive", archive_root)):
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            if catalogue.get('storage_layout') == 'figure-panel-v1':
                if rel.parts[0] not in {'figures','shared','Figures','Shared Studies'} or 'reading-originals' in rel.parts:
                    continue
            if (path.is_file() and path.suffix.lower() in {".html", ".md"}
                    and not {"Review Library","review-library"}.intersection(rel.parts) and not path.name.startswith("._")
                    and path.name not in {"START-HERE.html", "REVIEW-LIBRARY.md"}):
                inventory.append({"storage": storage, "path": rel.as_posix()})
    fingerprint = digest(packed({"catalogue": catalogue, "sources": identities,
                                "inventory": inventory, **({"master_landing": True} if index != output_root / "START-HERE.html" else {})}))[:16]
    relative = browser_path(output_root, "review-library/") + fingerprint
    destination = output_root / relative
    files = {"catalogue.json": packed(catalogue)}
    roots = {"repo": repo, "outputs": output_root, "archive": archive_root}
    cards = []
    landing_from_snapshot = quote(Path(os.path.relpath(index, destination)).as_posix(), safe="/.")
    landing_from_outputs = quote(Path(os.path.relpath(index, output_root)).as_posix(), safe="/.")
    markdown = ["# Review library", "", catalogue["purpose"], "",
                f"Open [START-HERE.html]({landing_from_snapshot}) for the main reading page.", ""]
    stable_markdown = ["# Review library", "", catalogue["purpose"], "",
        f"[Searchable HTML index]({landing_from_outputs}). Reading navigation does not select science or artwork.", ""]
    for group in catalogue["groups"]:
        entries = []
        markdown.extend(["## " + group["title"], "", group["context"], ""])
        stable_markdown.extend(["## " + group["title"], "", group["context"], ""])
        for entry in group["entries"]:
            source = contained(roots[entry["storage"]], entry["path"])
            if entry["storage"] == "outputs":
                source = relocated_external_directory(source, repo=repo)
            raw = source.read_bytes()
            if digest(raw) != identities[entry["id"]]:
                raise ValueError("Source changed during build: " + str(source))
            if entry["storage"] == "repo" or source.suffix == ".md":
                snapshot = "reading/" + ("" if entry["storage"] == "repo" else entry["storage"] + "/") + entry["path"]
                files[snapshot] = raw
                href = relative + "/" + snapshot
                if source.suffix == ".md" and not consolidated:
                    viewer = snapshot + ".html"
                    back = quote(os.path.relpath(index, (destination / viewer).parent), safe="/.")
                    files[viewer] = page(entry["title"], f"<p><a href='{back}'>Back to review library</a></p>"
                        f"<h1>{html.escape(entry['title'])}</h1><p>Verbatim Markdown reading snapshot · {html.escape(catalogue['reviewed'])}</p>"
                        f"<p><a href='{quote(source.name)}'>Read-only Markdown snapshot</a> · <a href='{quote(os.path.relpath(source, (destination / viewer).parent), safe='/ .').replace(' ', '%20')}'>Canonical source</a></p><pre>{html.escape(raw.decode())}</pre>")
                    href = relative + "/" + viewer
            else:
                href = os.path.relpath(source, output_root).replace(os.sep, "/")
            link = quote(href, safe="/.")
            stable_markdown.append(f"- [{entry['title']}]({link}) — {entry['status']}. {entry['description']}")
            markdown.append(f"- [{entry['title']}]({quote(os.path.relpath(output_root / href, destination), safe='/ .').replace(' ', '%20')}) — {entry['status']}. {entry['description']}")
            extra = (f" · <a href='{quote(relative + '/reading/' + entry['path'], safe='/ .').replace(' ', '%20')}'>Markdown/source</a>"
                     if entry["storage"] == "repo" else "")
            entries.append(f"<article data-search><span class='status'>{html.escape(entry['status'])}</span>"
                f"<h3><a href='{link}'>{html.escape(entry['title'])}</a></h3><p>{html.escape(entry['description'])}</p>"
                f"<small>{html.escape(entry['path'])}{extra}</small></article>")
        cards.append(f"<section id='{html.escape(group['id'])}'><h2>{html.escape(group['title'])}</h2><p>{html.escape(group['context'])}</p>{''.join(entries)}</section>")
    files["README.md"] = ("\n".join(markdown) + "\n").encode()
    if consolidated:
        files["inventory.json"] = packed(inventory)
        inventory_href = "inventory.json"
    else:
        inventory_href = "ALL-REVIEWS.html"
        all_links = []
        for item in inventory:
            source = contained(roots[item["storage"]], item["path"])
            link = quote(os.path.relpath(source, destination), safe="/.")
            role = "Archive" if item["storage"] == "archive" else "Saved output"
            if any(part in Path(item['path']).parts for part in ('sources', 'code-snapshot')):
                role += ' · source snapshot'
            if any(token in item["path"].lower() for token in ("/history/", "previous-selected", "preview", "-qa", "render-history")):
                role += " · history/QA"
            all_links.append(f"<article data-search><span class='status'>{role}</span>"
                             f"<a href='{link}'>{html.escape(item['path'])}</a></article>")
        files["ALL-REVIEWS.html"] = page("All saved reviews", f"<h1>All saved HTML and Markdown reviews</h1><p><a href='{landing_from_snapshot}'>Back to curated review library</a></p>"
            "<p>This file inventory includes older reviews, source copies and QA. Its order does not select a current result.</p>"
            "<label>Filter paths <input id='search' type='search'></label>" + "".join(all_links)
            + "<script>document.querySelector('#search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('[data-search]').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(q))})</script>")
    manifest = {"catalogue_sha256": digest(packed(catalogue)), "source_identities": report["checked"],
                "files": [{"path": key, "sha256": digest(raw)} for key, raw in sorted(files.items())]}
    files["manifest.json"] = packed(manifest)
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        if any(not (destination / key).is_file() or (destination / key).read_bytes() != raw for key, raw in files.items()):
            raise ValueError("Existing reading snapshot differs; preserve its edits")
    else:
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir()
            for key, raw in files.items():
                path = stage / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            os.replace(stage, destination)
    navigation = " · ".join(f"<a href='#{html.escape(g['id'])}'>{html.escape(g['title'])}</a>" for g in catalogue["groups"])
    content = (f"<h1>Classical Conditioning<br>Review library</h1><p>{html.escape(catalogue['purpose'])}</p>"
        f"<p>Reviewed {html.escape(catalogue['reviewed'])}. These are reading links. Accepted science and selected artwork remain in repository selection/state records.</p>"
        f"<nav>{navigation}</nav><p><label>Find a topic or approach <input id='search' type='search' placeholder='e.g. GAMM, 10sTrace, model'></label></p>"
        f"<p><a href='REVIEW-LIBRARY.md'>Markdown index</a> · <a href='{relative}/manifest.json'>Source identities</a> · <a href='{relative}/{inventory_href}'>Saved file inventory</a></p>"
        + "".join(cards) + "<script>document.querySelector('#search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('[data-search]').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(q))})</script>")
    result = publish_landing(output_root, page("Classical Conditioning — Review library", content), before)
    markdown_result = ("\n".join(stable_markdown) + "\n").encode()
    if (index.read_bytes() if index.exists() else None) != before:
        raise ValueError("Navigation edited during build; completed snapshot preserved, pointer unchanged")
    if (markdown_index.read_bytes() if markdown_index.exists() else None) != markdown_before:
        raise ValueError("Markdown navigation edited during build; pointer unchanged")
    atomic(index, result)
    atomic(markdown_index, markdown_result)
    publication = {"html_sha256": digest(result), "snapshot": relative,
                   "markdown_sha256": digest(markdown_result),
                   "manifest_sha256": digest(files["manifest.json"]), "entries": report["entries"]}
    atomic(control, packed(publication))
    return publication


def reconcile_request(request_path, output_root, archive_root):
    """Apply one reviewed request to its authenticated starting publication."""
    from classical_conditioning.external_artifacts import resolve_artifact
    from scripts.reviews.incremental import reconcile_browser
    request = json.loads(request_path.read_bytes())
    source = resolve_artifact(request['classification_source'],
                              expected_sha256=request['classification_sha256'], allow_historical=False)
    classification = json.loads(source.read_bytes())['entries'] + request['additional_classifications']
    rows = [dict(row, path=str(relocated_external_directory(row['path']))) for row in classification]
    return reconcile_browser(
        output_root, archive_root, ROOT, rows, request['transitions'], request['current_sources'],
        relocated_external_directory(request['prior_model_path']),
        [relocated_external_directory(path) for path in request['extra_views']],
        classification_source=source, expected_publication_sha256=request['expected_publication_sha256'],
        classification_sha256=request['classification_sha256'])


class _ReadingAnchors(HTMLParser):
    """Count actual bookmark IDs, ignoring comments, scripts and data attributes."""

    def __init__(self):
        super().__init__()
        self.ids = Counter()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == 'id' and value and value.startswith('reading-'):
                self.ids[value] += 1


def markdown_links(path, *, content=None):
    """Check saved or proposed Workspace text relative to its intended index path."""
    issues, anchors, count = [], {}, 0
    if content is None:
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            return {"links": 0, "issues": [str(error)]}
    for angle, bare in re.findall(r"\]\((?:<([^>]+)>|([^\s)]+))\)", content):
        href = angle or bare
        url = urlsplit(href)
        if url.scheme or url.netloc:
            continue
        count += 1
        target = path.parent / unquote(url.path) if url.path else path
        if not target.is_file():
            issues.append("Missing target: " + href)
        elif (fragment := unquote(url.fragment)).startswith("reading-"):
            if target not in anchors:
                parser = _ReadingAnchors()
                try:
                    parser.feed(target.read_text(encoding="utf-8"))
                    parser.close()
                except (OSError, ValueError) as error:
                    issues.append(f"Unreadable reading target: {href} ({error})")
                    continue
                anchors[target] = parser.ids
            if not anchors[target][fragment]:
                issues.append("Missing reading anchor: " + href)
            elif anchors[target][fragment] > 1:
                issues.append("Duplicate reading anchor: " + href)
    if not count:
        issues.append("No local links in " + str(path))
    return {"links": count, "issues": issues}


def audit_navigation(catalogue, repo, outputs, archive):
    """Read-only route diagnostics, independent of the full publication inventory check."""
    from classical_conditioning.external_artifacts import (
        ResolutionSession, check_study_sources, resolve_artifact,
    )
    from scripts.reviews.browser_links import check_links
    from scripts.reviews.retired_inventory import audit_retired_inventory

    direct = dict(catalogue)
    direct.pop("version_browser", None)
    workspace = relocated_external_directory(outputs, repo=repo)
    local = check(direct, repo, outputs, archive)
    local["issues"].extend(check_study_sources(repo))
    studies = {"checked": [], "issues": []}
    registry = json.loads((repo / "docs/paper/study-sources.json").read_bytes())
    with ResolutionSession():
        for entry in registry["entries"]:
            ref = entry["reference"]
            try:
                source = resolve_artifact(ref, repo=repo)
                observed = digest(source.read_bytes())
                if observed != entry["sha256"]:
                    raise ValueError("Unexpected manuscript identity")
                studies["checked"].append(dict(reference=ref, path=str(source), sha256=observed))
            except (OSError, ValueError) as error:
                studies["issues"].append(f"{ref}: {error}")
        targets = check(direct, repo, outputs, archive, external=True)
    reports = {"local": local, "studies": studies, "targets": targets,
               "README.md": markdown_links(workspace / "README.md"),
               "REVIEW-LIBRARY.md": markdown_links(workspace / "REVIEW-LIBRARY.md"),
               "retired_archive": audit_retired_inventory(workspace, archive, repo=repo),
               "viewers": check_links(workspace, static=True)}
    issues = [f"{name}: {issue}" for name, result in reports.items() for issue in result["issues"]]
    return dict(reports, issues=issues)


def _navigation_summary(result):
    """Keep the original units and order without repeating paths or diagnostics."""
    sections = {}
    for name, report in result.items():
        if name == "issues":
            continue
        counts = {key: report[key] for key in ("entries", "links", "pages", "versions")
                  if key in report}
        if "checked" in report:
            counts["verified"] = len(report["checked"])
        if name == "viewers":
            counts["references"] = dict(report["references"])
        if name == "retired_archive":
            counts.update(status=report["status"], **report["summary"])
        sections[name] = dict(counts, issue_count=len(report["issues"]))
    return dict(issue_count=len(result["issues"]), sections=sections,
                details="Omit --summary for all navigation diagnostics.")


def audit_sources(outputs):
    """Compare published version bindings and ledger entries without republishing."""
    from classical_conditioning.external_artifacts import ResolutionSession
    from scripts.reviews.ordered_library import verify_package
    groups, gaps = {}, []
    with ResolutionSession():
        issues = verify_package(outputs, historical_gaps=gaps, source_summary=groups)
    if not groups and not issues:
        issues.append('No version catalogue available for source comparison')
    return dict(sources=groups, issue_count=len(issues), historical_gaps=gaps, issues=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "build", "reconcile", "audit-navigation", "audit-sources"])
    parser.add_argument("--request", type=Path, help="Reviewed reconciliation request JSON")
    parser.add_argument("--summary", action="store_true",
                        help="show audit-navigation or audit-sources counts only, keeping failure status")
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    parser.add_argument("--output-root", type=Path, default=OUTPUTS)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--pages-only", action="store_true", help="Refresh viewer pages from the authenticated existing model")
    parser.add_argument("--changed",type=Path,action="append",default=[])
    parser.add_argument("--scope",action="append",default=[])
    args = parser.parse_args()
    if args.summary and args.command not in ("audit-navigation", "audit-sources"):
        parser.error("--summary applies only to audit-navigation and audit-sources")
    if args.command != 'audit-sources':
        catalogue = json.loads(args.catalogue.read_text(encoding='utf-8'))
    if (args.command == 'reconcile') != bool(args.request):
        parser.error('reconcile requires --request, which applies only to reconcile')
    if args.pages_only and (args.command != 'build' or args.changed or args.scope or args.request):
        parser.error('--pages-only applies to build without other update arguments')
    if args.command == "audit-sources":
        if args.changed or args.scope or args.external or args.catalogue != CATALOGUE or args.archive_root != ARCHIVE:
            parser.error("audit-sources reads the full published package and accepts only --output-root")
        result = audit_sources(args.output_root)
    elif args.command == "audit-navigation":
        if args.changed or args.scope:
            parser.error("audit-navigation checks all routes")
        result = audit_navigation(catalogue, ROOT, args.output_root, args.archive_root)
    elif args.pages_only:
        from scripts.reviews.incremental import republish_pages
        result=republish_pages(args.output_root, args.archive_root, ROOT)
    elif args.command == 'reconcile':
        if args.changed or args.scope:
            parser.error('reconcile takes its affected sources and scopes from the request')
        result = reconcile_request(args.request, args.output_root, args.archive_root)
    elif args.changed:
        if args.command!="build":parser.error("--changed applies to build")
        from scripts.reviews.incremental import build_changed
        result=build_changed(args.output_root,args.archive_root,ROOT,args.changed,args.scope)
    elif args.command == "build":
        result = build(catalogue, args.output_root, args.archive_root)
    else:
        result = check(catalogue, ROOT, args.output_root, args.archive_root, external=args.external)
    if args.summary and args.command == "audit-navigation":
        print(json.dumps(_navigation_summary(result), indent=2))
    elif args.summary:
        groups = result['sources']
        print(json.dumps(dict(sources=groups, issue_count=result['issue_count'],
                              other_issues=result['issue_count'] - sum(g['failed'] for g in groups.values()),
                              historical_gap_count=len(result['historical_gaps']),
                              details='Omit --summary for all diagnostics and declared gaps.'), indent=2))
    else:
        print(json.dumps(result, indent=2))
    if result.get("issues"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
