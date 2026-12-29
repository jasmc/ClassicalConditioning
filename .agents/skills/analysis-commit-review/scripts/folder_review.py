"""Read the folder map without traversing results, redirected folders or caches."""
import os
from pathlib import PurePosixPath
import re
import stat


def parse_roles(markdown):
    roles = {}
    for line in markdown.splitlines():
        if not line.startswith("| `"):
            continue
        _, names, role, purpose, _ = (part.strip() for part in line.split("|", 4))
        if role not in {"Index", "Tree", "Hold", "Local"} or not purpose:
            raise ValueError(f"Missing role or purpose in {names}")
        for cell in names.split(", "):
            if not re.fullmatch(r"`[^`]+`", cell):
                raise ValueError(f"Invalid folder cell {cell}")
            path = cell[1:-1]
            if path in roles or ":" in path or "\\" in path or ".." in path.split("/") or path.startswith("/"):
                raise ValueError(f"Duplicate or unsafe folder {path}")
            roles[path] = role
    if roles.get(".") != "Index":
        raise ValueError("Missing project home")
    for path in roles:
        if path != "." and str(PurePosixPath(path).parent) not in roles:
            raise ValueError(f"Missing parent role for {path}")
    return roles


def role_for(roles, path):
    if "__pycache__" in path.split("/"):
        return "Local"
    if re.fullmatch(r"Paper Figures/figure-[0-9]{2}", path):
        path = "Paper Figures/figure-NN"
    return roles.get(path)


def new_path_issue(roles, name):
    file = PurePosixPath("Analysis") / name
    for folder in reversed(file.parents):
        role = role_for(roles, str(folder))
        if role is None:
            return f"Unassigned folder: {folder}"
        if role in {"Local", "Hold"}:
            return f"New file under {role}: {file}"
        if role == "Tree":
            break
    if str(file.parent) in {"Analysis", "Analysis/src", "Analysis/scripts",
                            "Analysis/docs", "Analysis/records"}:
        return f"Check new top-level file: {file}"
    if name.startswith(("src/", "scripts/")) and file.suffix == ".py":
        if not re.fullmatch(r"(?:[a-z][a-z0-9_]*|_[a-z][a-z0-9_]*|__init__|__main__)\.py", file.name):
            return f"Check Python name: {file}"
    if name.startswith("docs/") and file.suffix == ".md" and file.name not in {"README.md", "SKILL.md"}:
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.md", file.name):
            return f"Check topic name: {file}"
    return None


def check_folders(home, changes, inspect_path, *, include_manuscript=False):
    source = home / "Analysis/docs/project-maintenance/folder-roles.md"
    issues = []
    checked = []
    try:
        inspect_path(home, source)
        roles = parse_roles(source.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return dict(checked=checked, issues=[f"Cannot read folder roles: {exc}"])
    for path, role in roles.items():
        if role != "Index":
            continue
        if not include_manuscript and PurePosixPath(path).is_relative_to("Manuscript"):
            continue
        parent = home / path
        try:
            # The map check already inspected home. inspect_path takes descendants only.
            if parent != home:
                inspect_path(home, parent)
            with os.scandir(parent) as entries:
                for entry in entries:
                    if path == "." and not include_manuscript and entry.name.casefold() == "manuscript":
                        continue
                    info = entry.stat(follow_symlinks=False)
                    child = (PurePosixPath(path) / entry.name).as_posix()
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
                        issues.append(f"Redirect skipped: {child}")
                    elif stat.S_ISDIR(info.st_mode) and not role_for(roles, child):
                        issues.append(f"Unassigned folder: {child}")
            checked.append(path)
        except (ValueError, OSError) as exc:
            issues.append(f"Unverified folder {path}: {exc}")
    for change in changes:
        if change["status"] in {"??", " A"} or change["status"].startswith("A"):
            issue = new_path_issue(roles, change["path"])
            if issue:
                issues.append(issue)
    return dict(checked=checked, issues=sorted(set(issues)))
