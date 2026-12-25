"""Explain obsolete PC archive paths without changing publication or source checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from classical_conditioning import pc_working_storage as pc
from classical_conditioning.external_artifacts import (
    ResolutionSession, _read_json, relocated_external_directory, sha256,
)
from scripts.reviews.figure_shelf import browser_path
from scripts.reviews.versions import GENERATED


def _archive_rows(inventory):
    """Only direct archive files named under the former physical PC root."""
    prefix = (pc.PC_HOME / pc.ARCHIVE).as_posix() + "/"
    records = {}
    for row in inventory:
        path = row.get("path", "")
        if (row.get("storage") != "archive" or row.get("archive_member")
                or not path.startswith(prefix)):
            continue
        suffix = path[len(prefix):]
        relative = pc._relative(suffix)
        if relative.name in GENERATED:
            continue
        key = (pc.ARCHIVE + "/" + suffix).casefold()
        if key in records or row.get("relative_path") != suffix:
            raise ValueError(f"Ambiguous archive inventory path: {path}")
        records[key] = row
    return records


def _check_binding(row, identity):
    if "bytes" not in row and "sha256" not in row:
        return False
    if type(row.get("bytes")) is not int or (row["bytes"], row.get("sha256")) != identity:
        raise ValueError(f"Archive inventory identity disagrees: {row['path']}")
    return True


def _observed_target(archive, target, identity):
    """Inspect only the named archive member, never a fallback or raw location."""
    relative = target.relative_to(pc.ARCHIVE)
    if (relative.parts[0] == "repository-history"
            or set(relative.parts) & {".git", "Review Library", "review-library"}):
        raise ValueError("Target outside normal archive inventory")
    path = pc._unredirected(archive.joinpath(*relative.parts))
    before = path.stat()
    if not path.is_file() or before.st_size != identity[0] or sha256(path) != identity[1]:
        raise ValueError("Retained archive target changed")
    after = path.stat()
    if (before.st_dev != after.st_dev or before.st_ino != after.st_ino
            or before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size):
        raise ValueError("Retained archive target changed during audit")
    return {"path": str(path), "bytes": identity[0], "sha256": identity[1]}


def _classify(inventory, archive, active, retired):
    rows = _archive_rows(inventory)
    retained, unresolved, targets = [], [], {}
    for key, row in rows.items():
        if key not in retired:
            continue
        target, identity = retired[key]
        target_key = target.as_posix().casefold()
        if key == target_key:
            continue
        try:
            if key in active:
                raise ValueError("Source also has an active enrollment")
            source = pc._unredirected(archive / row["relative_path"])
            try:
                source.lstat()
            except FileNotFoundError:
                pass
            else:
                raise ValueError("Original path is present")
            if (target_key not in rows or active.get(target_key) != identity
                    or target_key in retired):
                raise ValueError("Target needs a unique active archive binding")
            recorded = _check_binding(row, identity)
            _check_binding(rows[target_key], identity)
            name = target.as_posix()
            if name not in targets:
                targets[name] = _observed_target(archive, target, identity)
            retained.append({"source": row["path"], "target": name,
                             "browser_digest_recorded": recorded})
        except (OSError, ValueError) as error:
            unresolved.append({"source": row["path"], "reason": str(error)})
    bound = sum(item["browser_digest_recorded"] for item in retained)
    return {
        "summary": {"retained_aliases": len(retained), "distinct_targets": len(targets),
                    "browser_and_retirement": bound, "retirement_only": len(retained) - bound,
                    "unresolved_aliases": len(unresolved)},
        "retained": retained, "targets": targets, "unresolved": unresolved,
    }


def audit_retired_inventory(workspace, archive, *, repo):
    """Supplementary audit of retired aliases only. Never clears a publication error."""
    empty = {"issues": [], "status": "not-applicable", "summary": {},
             "retained": [], "targets": {}, "unresolved": []}
    if not pc.on_working_pc():
        return empty
    try:
        with ResolutionSession() as session:
            if Path(workspace) != pc.figure_root(pc.TECHNICAL, _read_json):
                return empty
            root = pc.data_root(pc.ARCHIVE, _read_json)
            if relocated_external_directory(archive, repo=repo) != root:
                raise ValueError("Archive differs from enrolled PC archive")
            enrollment = pc.activation(_read_json, session.external_metadata.setdefault)
            if enrollment is None:
                raise ValueError("Missing PC activation")
            active, _, _, _, retired, _ = enrollment
            pointer = _read_json(pc.PC_HOME / pc.ACTIVATION)
            folder = pc._unredirected(Path(workspace) / browser_path(workspace, "review-library"))
            control = pc._unredirected(folder / "catalogue-publication.json")
            model = pc._unredirected(folder / "versions.json")
            publication = control.read_bytes()
            binding = json.loads(publication)["versions"]
            raw = model.read_bytes()
            if (binding["path"] != model.relative_to(workspace).as_posix()
                    or binding["sha256"] != hashlib.sha256(raw).hexdigest()):
                raise ValueError("Published archive inventory changed")
            result = _classify(json.loads(raw)["inventory"], root, active, retired)
            if control.read_bytes() != publication or sha256(model) != binding["sha256"]:
                raise ValueError("Publication changed during archive audit")
        return {**result, "status": "partial" if result["unresolved"] else "checked",
                "issues": [], "versions_sha256": binding["sha256"],
                "publication_sha256": hashlib.sha256(publication).hexdigest(),
                "activation_manifest": pointer["manifest"], "activation_sha256": pointer["sha256"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {**empty, "status": "failed", "issues": [str(error)]}
