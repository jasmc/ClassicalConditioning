"""Read-only evidence for a chat handoff. No external path resolver or cleanup actions."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import socket
import sqlite3
import stat
import subprocess

from classical_conditioning.protected_storage import PC_VOLUME_GUID, _volume_guid

MAINTENANCE = Path("Paper Figures/Recovery/Maintenance Records")
HISTORY = MAINTENANCE / "repository-history"
SELECTOR = Path("Manuscript/variants/delay-trace/manifest.json")
PROOFS = {Path(f"Manuscript/build/{draft}.pdf"): draft for draft in ("main", "delay-trace")}
DIGEST = re.compile(r"[0-9a-f]{64}", re.I)
TABLES = {".parquet", ".npy", ".npz", ".pkl", ".h5", ".hdf5"}
ART = {".png", ".svg", ".pdf", ".tif", ".tiff", ".html"}
TEMP = re.compile(r"(^|[/._ -])(temp|tmp|scratch|cache|__pycache__|failed|pending|bak)([/._ -]|$)", re.I)


def local_path(home, value, base):
    """Lexical checks first. Never resolve a recorded drive or follow a junction."""
    windows = PureWindowsPath(value)
    path = Path(value)
    if windows.drive and not path.is_absolute():
        raise ValueError("foreign or drive-relative path")
    if path.root and not path.is_absolute():
        raise ValueError("ambiguous root")
    if not path.is_absolute():
        path = (home if path.parts[:1] in (("Paper Figures",), ("Processed Data",),
                                           ("Analysis",), ("Manuscript",)) else base) / path
    if not path.is_relative_to(home) or ".." in windows.parts:
        raise ValueError("outside project")
    reserved = getattr(os.path, "isreserved", lambda part: PureWindowsPath(part).is_reserved())
    if path == home or any(":" in p or p.rstrip(". ") != p or p.lower() == ".git"
                           or reserved(p) for p in path.relative_to(home).parts):
        raise ValueError("unsafe component")
    return path


def inspect_path(home, path):
    path = local_path(home, path, home)
    device = None
    for part in [*reversed(path.parents), path]:
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("redirected path")
        if part == home:
            device = info.st_dev
        if device is not None and info.st_dev != device:
            raise ValueError("different volume")
    return info


def fingerprint(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def read_file(home, path, limit, *, manifest=False):
    info = inspect_path(home, path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    if info.st_size > limit:
        return info, None, None
    with path.open("rb") as stream:
        if manifest:
            raw = stream.read()
            digest = hashlib.sha256(raw).hexdigest()
        else:
            raw = None
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if fingerprint(os.fstat(stream.fileno())) != fingerprint(info):
            raise ValueError("file changed while reading")
    return info, digest, raw


def members(doc):
    """Expand output collections only. Inputs, locks and source lists are not outputs."""
    entries = doc
    if isinstance(doc, dict):
        entries = doc.get("members", doc.get("files", doc.get("outputs", doc)))
    if isinstance(entries, dict):
        entries = [{"path": name, "sha256": value.get("sha256") if isinstance(value, dict) else value}
                   for name, value in entries.items()]
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty or unsupported member collection")
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("unsupported member")
        name = item.get("path") or item.get("file") or item.get("name")
        digest = item.get("sha256")
        if not isinstance(name, str) or not name or not DIGEST.fullmatch(str(digest)):
            raise ValueError("missing member path or SHA-256")
        yield name, digest.lower()


def flags(relative):
    """Conservative placement hints. Producer metadata and tracked fixtures take precedence."""
    top = relative.parts[0]
    suffix = relative.suffix.lower()
    result = []
    audit_record = relative.is_relative_to(HISTORY) and suffix in {".json", ".jsonl", ".csv", ".md"}
    location = relative.parent if audit_record else relative
    if TEMP.search(location.as_posix()) or relative.name.startswith(("fontlist-", "._")):
        result.append("temporary or failed work")
    if top == "Analysis" and suffix in TABLES | ART | {".xlsx", ".zip", ".csv", ".log"}:
        result.append("check generated output or tracked fixture")
    if len(relative.parts) == 1 and suffix not in {".md", ".html", ".json"}:
        result.append("check loose project file")
    if top == "Processed Data" and len(relative.parts) < 4:
        result.append("check project and run folder")
    if top == "Paper Figures" and suffix in TABLES and "Recovery" not in relative.parts:
        result.append("check numerical source or bound display input")
    if top == "Processed Data" and suffix == ".txt":
        result.append("protect possible acquisition or staged input")
    return result


def git_changes(repo):
    raw = subprocess.check_output(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "status",
         "--porcelain=v1", "--no-renames", "--untracked-files=all", "-z"],
        cwd=repo, encoding="utf-8", errors="replace")
    return [(line[:2], repo / line[3:]) for line in raw.split("\0") if line]


def ledger_rows(home, chat, reader):
    ledger = home / MAINTENANCE / "chat-artifact-review/receipts.sqlite"
    start = inspect_path(home, ledger)
    # Immutable SQLite opens cannot see uncheckpointed WAL transactions.
    for suffix in ("-wal", "-journal"):
        try:
            inspect_path(home, Path(str(ledger) + suffix))
        except FileNotFoundError:
            continue
        raise ValueError("ledger journal present, defer until idle")
    rows = reader(ledger, chat, immutable=True)
    if fingerprint(start) != fingerprint(inspect_path(home, ledger)):
        raise ValueError("ledger changed during review")
    return rows


def review(home, chat, reader, limit, changes=git_changes):
    issues, local, bundles, git = [], [], [], []
    files = {}
    pending = []
    done = set()

    def include(path, relation, digest, evidence):
        relative = path.relative_to(home)
        item = files.setdefault(path, {"path": str(relative), "evidence": [], "flags": flags(relative)})
        item["evidence"].append({"relation": relation, "sha256": digest, "source": evidence})
        # A draft selector is an input. Verify its digest like any other source.
        # Its replacement names are never authority to read or attribute files.
        if relative == SELECTOR:
            item["role"] = "manuscript selector"
            return item
        if relative in PROOFS:
            item["role"] = "local proof"
            item["draft"] = PROOFS[relative]
        # A scientific input manifest listed inside a receipt is evidence, not a second
        # receipt. Only expand nested bundles with the standard receipt file name.
        if path.name.lower() == "manifest.json" or (relation != "manifest member"
                and path.suffix.lower() == ".json" and "manifest" in path.stem.lower()):
            pending.append(path)
        return item

    try:
        rows = ledger_rows(home, chat, reader)
    except (OSError, sqlite3.Error, ValueError) as error:
        rows = []
        issues.append(f"Ledger unavailable: {error}")
    # Revisions of the same path are history. Compare only the latest local write.
    for row in sorted(rows, key=lambda x: x["recorded_utc"]):
        if row["host"] != socket.gethostname() or row["operation"] == "observed":
            issues.append(f"Observation or remote receipt, verify separately: {row['path']}")
            continue
        try:
            path = local_path(home, row["path"], home)
        except ValueError as error:
            issues.append(f"Excluded receipt {row['path']}: {error}")
            continue
        if row["operation"] not in ("created", "modified") or not DIGEST.fullmatch(str(row["digest"])):
            issues.append(f"Invalid write receipt: {path}")
            continue
        item = include(path, row["operation"], row["digest"].lower(), row["artifact_group"])
        item["evidence"][-1].update(recorded=row["recorded_utc"], head=row.get("analysis_head"),
                                    action=row.get("evidence"))
        if row.get("reviews"):
            item["evidence"][-1]["reviews"] = row["reviews"]
        item["latest_write"] = row["digest"].lower()
        if row["other_writing_chats"] or row["possible_alias_writers"]:
            if "other writer or possible alias" not in item["flags"]:
                item["flags"].append("other writer or possible alias")
        item["other_writing_chats"] = row["other_writing_chats"]
        item["possible_alias_writers"] = row["possible_alias_writers"]

    history = home / HISTORY
    try:
        inspect_path(home, history)
        directories = list(history.iterdir())
    except (OSError, ValueError) as error:
        directories = []
        issues.append(f"Local manifest discovery unavailable: {error}")
    for directory in directories:
        path = directory / "manifest.json"
        if path in files:
            continue
        try:
            if not stat.S_ISDIR(inspect_path(home, directory).st_mode):
                continue
            _, digest, raw = read_file(home, path, limit, manifest=True)
            if raw is None:
                raise ValueError("manifest above read limit")
            doc = json.loads(raw)
            if isinstance(doc, dict) and doc.get("chat") == chat:
                include(path, "local receipt", digest, doc.get("group", "local"))
                local.append(str(path.relative_to(home)))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            issues.append(f"Could not check {path}: {error}")

    while pending:
        path = pending.pop()
        if path in done:
            continue
        done.add(path)
        item = files[path]
        try:
            _, digest, raw = read_file(home, path, limit, manifest=True)
            if not digest or digest != item.get("latest_write", item["evidence"][-1]["sha256"]):
                raise ValueError("unverified manifest, do not expand")
            doc = json.loads(raw)
            if isinstance(doc, dict) and doc.get("chat", chat) != chat:
                raise ValueError("conflicting chat ID")
            entries = [(local_path(home, name, path.parent), expected) for name, expected in members(doc)]
            for member, expected in entries:
                include(member, "manifest member", expected, item["path"])
            bundles.append({"path": item["path"], "members": len(entries)})
        except (OSError, ValueError) as error:
            issues.append(f"Manifest {item['path']}: {error}")

    # Look only beside this chat's maintenance receipts. Never infer ownership of siblings.
    neighbors = []
    for bundle in bundles:
        folder = home / Path(bundle["path"]).parent
        if folder.parent == history:
            try:
                inspect_path(home, folder)
                neighbors.extend(str(p.relative_to(home)) for p in folder.iterdir() if p not in files)
            except (OSError, ValueError) as error:
                issues.append(f"Unverified receipt folder {folder}: {error}")

    hashes = defaultdict(list)
    for path, item in files.items():
        # A disposition only explains a direct write. Never clear a bundle
        # conflict, an inaccessible file or a subsequent unreviewed change.
        direct = all(e["relation"] in ("created", "modified") for e in item["evidence"])
        reviews = item["evidence"][-1].get("reviews") if direct else None
        reviewed = reviews[-1]["reviewed_state"] if reviews else None
        try:
            info, digest, _ = read_file(home, path, limit)
            item.update(bytes=info.st_size, links=info.st_nlink, current_sha256=digest)
            expected = {x["sha256"] for x in item["evidence"]
                        if x["relation"] in ("manifest member", "local receipt")}
            if "latest_write" in item:
                expected.add(item["latest_write"])
            if info.st_nlink > 1:
                item["flags"].append("shared storage")
            if not digest:
                item["status"] = "above hash limit"
            elif reviewed == digest:
                item["status"] = "superseded"
            elif reviewed:
                item["status"] = "changed since review"
            elif expected == {digest}:
                item["status"] = "matches"
            elif digest in expected:
                item["status"] = "matches one of several versions"
            else:
                item["status"] = "changed or conflicting evidence"
            if digest and info.st_size:
                hashes[digest].append(item)
        except FileNotFoundError as error:
            item.update(status="unverified", error=str(error))
            if reviewed == "retired":
                try:
                    inspect_path(home, home / path.relative_to(home).parts[0])
                except (OSError, ValueError):
                    continue
                item.update(status="retired")
                del item["error"]
        except (ValueError, OSError) as error:
            item.update(status="unverified", error=str(error))

    repeats = [[i["path"] for i in group] for group in hashes.values() if len(group) > 1]
    try:
        for index, path in changes(home / "Analysis"):
            git.append({"path": str(path.relative_to(home)), "status": index,
                        "known_path": path in files, "flags": flags(path.relative_to(home))})
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        issues.append(f"Working tree not checked: {error}")
    if not files:
        issues.append("No attributed outputs found. Check the actual chat actions.")
    return dict(chat=chat, receipts=len(rows), local_manifests=local, bundles=bundles, neighbors=sorted(neighbors),
                items=list(files.values()), repeated_content=repeats, git=git, gaps=issues)


def summarize(report):
    items = report["items"]
    categories = Counter()
    for item in items:
        rel = Path(item["path"])
        area = "Project root" if len(rel.parts) == 1 else rel.parts[0]
        if rel.is_relative_to(MAINTENANCE):
            area = "Maintenance"
        categories[area] += 1
    statuses = Counter(x["status"] for x in items)
    return dict(paths=len(items), areas=categories, verification=statuses,
                logical_bytes=sum(x.get("bytes", 0) for x in items),
                temporary=[x["path"] for x in items if x["status"] != "unverified"
                           and "temporary or failed work" in x["flags"]],
                placement=[x["path"] for x in items if x["status"] != "unverified"
                           and any(f.startswith("check ") for f in x["flags"])],
                shared=sum(any(f.startswith(("other writer", "shared")) for f in x["flags"]) for x in items),
                repeated_groups=len(report["repeated_content"]),
                readiness="incomplete evidence" if report["gaps"] or set(statuses) - {"matches", "retired", "superseded"}
                else "author review pending")


def verify_checkout(repo):
    home = repo.parent
    if Path.cwd() != repo or repo.name != "Analysis":
        raise SystemExit("Run from the Analysis checkout.")
    if os.name == "nt" and (home != Path("F:/Analysis + Paper") or _volume_guid(home.anchor) != PC_VOLUME_GUID):
        raise SystemExit("Expected the enrolled F: project volume.")
    inspect_path(home, repo)


def run(repo, args, reader):
    from guide_review import check_guide

    verify_checkout(repo)
    home = repo.parent
    report = review(home, args.chat, reader, args.hash_mib * 1024 ** 2)
    guide = check_guide(home, inspect_path, milestone=args.milestone)
    report["guide_review"] = guide
    report["gaps"].extend("Reading guide — " + issue for issue in guide["issues"])
    summary = summarize(report)
    if args.json:
        print(json.dumps(dict(report, summary=summary), ensure_ascii=True))
        return
    def show(label, paths):
        for path in paths[:10]:
            print(label, path)
        if len(paths) > 10:
            print(label, "and", len(paths) - 10, "more")

    print("Pre-archive review", args.chat)
    print("1. Recorded work", report["receipts"], "receipts and", len(report["bundles"]), "bundles")
    show("Local receipt", report["local_manifests"])
    print("2. Inventory", summary["paths"], "paths · logical bytes", summary["logical_bytes"])
    print("3. Analysis Git changes", len(report["git"]), "· ownership unconfirmed")
    show("Git", [g["status"] + " " + g["path"] for g in report["git"]])
    print("4. Data, figures and other areas", dict(summary["areas"]))
    for item in report["items"]:
        if item.get("role") == "local proof":
            print("Local proof", item["draft"], "·", item["status"], "·", item["path"])
    print("5. Placement checks", len(summary["placement"]), "· unassigned neighbors", len(report["neighbors"]))
    show("Placement", summary["placement"])
    show("Unassigned", report["neighbors"])
    print("6. Possible clutter · repeated content groups", summary["repeated_groups"])
    show("Review", summary["temporary"])
    print("7. Verification", dict(summary["verification"]), "· shared paths", summary["shared"])
    show("Unverified", [x["path"] for x in report["items"] if x["status"] == "unverified"])
    show("Gap", report["gaps"])
    print("Reading guide", len(guide["pages"]), "pages ·", guide["verified_links"], "links ·",
          len(guide["skipped_external"]), "external links skipped")
    show("Full guide review required", guide["full_review_due"])
    print(guide["manual_check"])
    print("8. Readiness", summary["readiness"])
    print("Check --json, successful chat actions and consumers before any disposition.")
