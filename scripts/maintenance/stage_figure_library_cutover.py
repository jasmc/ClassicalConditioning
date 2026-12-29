"""Verify the copied technical tree and prepare, but do not activate, its enrollment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from classical_conditioning import pc_working_storage as pc


def fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def tree(root):
    root = pc.canonical_pc_reference(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    members = {}
    directories = set()
    for folder, children, names in os.walk(root):
        for name in children + names:
            path = Path(folder, name)
            attributes = getattr(path.lstat(), "st_file_attributes", 0)
            if path.is_symlink() or attributes & 1024:
                raise ValueError(f"Redirected member in cutover tree: {path}")
        directories.update((Path(folder, name).relative_to(root).as_posix()) for name in children)
        for name in names:
            path = Path(folder, name)
            key = path.relative_to(root).as_posix()
            members[key] = fingerprint(path)
    if len({key.casefold() for key in members}) != len(members):
        raise ValueError(f"Case-insensitive path collision in {root}")
    return directories, members


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("xb") as stream:
        stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def stage(output):
    home = pc.PC_HOME
    pc.activation()
    output = output.resolve()
    if not output.is_relative_to(home / "Maintenance"):
        raise ValueError("Cutover controls must be staged under Maintenance")
    if output.exists():
        raise FileExistsError(output)
    old = home / pc.OUTPUTS
    technical = home / pc.TECHNICAL
    original_pointer = home / pc.ACTIVATION
    pointer_bytes = original_pointer.read_bytes()
    pointer = json.loads(pointer_bytes)
    original_manifest = home / pc._relative(pointer["manifest"])
    manifest_raw = original_manifest.read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != pointer["sha256"]:
        raise ValueError("Current storage manifest differs from its pointer")
    manifest = pc.read_storage_manifest(original_manifest, pointer)
    old_tree, new_tree = tree(old), tree(technical)
    if old_tree[0] != new_tree[0] or old_tree[1].keys() != new_tree[1].keys():
        raise ValueError("Technical copy has different directory or file membership")
    files = []
    for key, stat in sorted(old_tree[1].items()):
        digest = sha(old / key)
        if stat[0] != new_tree[1][key][0] or sha(technical / key) != digest:
            raise ValueError(f"Technical copy differs: {key}")
        files.append({"relative_path": f"{pc.TECHNICAL}/{key}",
                      "bytes": stat[0], "sha256": digest})
    if tree(old) != old_tree or tree(technical) != new_tree:
        raise ValueError("A cutover tree changed during verification")
    if original_pointer.read_bytes() != pointer_bytes:
        raise ValueError("The live activation pointer changed during verification")
    manifest["files"] = [row for row in manifest["files"]
                         if not row["relative_path"].startswith((pc.OUTPUTS + "/", pc.TECHNICAL + "/"))]
    manifest["files"].extend(files)
    manifest["prefixes"] = sorted({
        prefix for prefix in manifest["prefixes"]
        if not prefix.startswith((pc.OUTPUTS + "/", pc.TECHNICAL + "/"))
    } | {pc.OUTPUTS, pc.TECHNICAL})
    output.mkdir()
    staged = output / "activation-manifest.json"
    save(staged, manifest)
    pointer.pop("base_sha256", None)
    pointer.update(manifest=staged.relative_to(home).as_posix(), sha256=sha(staged))
    save(output / "activation-candidate.json", pointer)
    (output / "activation-before.json").write_bytes(pointer_bytes)
    save(output / "copy-verification.json", {
        "source": str(old), "destination": str(technical),
        "files": len(files), "logical_bytes": sum(row["bytes"] for row in files),
        "source_stats": old_tree[1], "destination_stats": new_tree[1],
        "status": "bytes verified; activation not published",
    })
    print(f"Verified {len(files)} files under {technical}; activation staged under {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    stage(parser.parse_args().output)


if __name__ == "__main__":
    main()
