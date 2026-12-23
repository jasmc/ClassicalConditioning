"""Dependency bindings for read-only evidence checks."""
from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class Binding:
    path: Path
    sha256: str
    needs: tuple[str, ...] = ()


def evidence_path(recorded):
    """Resolve enrolled PC moves for reading only. Keep manifest keys and hashes intact."""
    from classical_conditioning.external_artifacts import pc_read_path
    from classical_conditioning.pc_working_storage import canonical_pc_reference, on_working_pc
    path = Path(recorded)
    return pc_read_path(canonical_pc_reference(path)) if on_working_pc() else path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_graph(nodes, changed=None):
    """Check all or the downstream closure of named changes plus required inputs.

    Memoization lasts one invocation. Never reuse an earlier session's stat data.
    """
    if not nodes:
        raise ValueError("No dependencies supplied")
    selected = set(nodes if changed is None else changed)
    if not selected or selected - nodes.keys():
        raise ValueError(f"Unknown or empty dependency selection: {selected - nodes.keys()}")
    while True:
        before = len(selected)
        selected.update(k for k, v in nodes.items() if selected.intersection(v.needs))
        if len(selected) == before:
            break
    active, results, hashes = set(), {}, {}

    def visit(key):
        if key in results:
            return results[key]
        if key in active or key not in nodes:
            raise ValueError(f"Cyclic or absent dependency: {key}")
        active.add(key)
        node = nodes[key]
        failed = [dep for dep in node.needs if visit(dep)["status"] != "matched"]
        item = {"path": str(node.path), "expected": node.sha256, "needs": node.needs}
        if failed:
            item.update(status="blocked", causes=failed)
        else:
            try:
                if node.path not in hashes:
                    hashes[node.path] = digest(node.path)
                actual = hashes[node.path]
                item.update(observed=actual, status="matched" if actual == node.sha256 else "stale")
            except OSError as exc:
                item.update(status="unavailable", reason=str(exc))
        active.remove(key)
        results[key] = item
        return item

    for key in sorted(selected):
        visit(key)
    return results


def require_matches(results):
    failures = {k: v for k, v in results.items() if v["status"] != "matched"}
    if failures or not results:
        raise ValueError(f"Evidence incomplete: {failures}")


def package_nodes(root, manifest):
    """The event-window producer declares input hashes and inherited A–F tables."""
    inputs = manifest["inputs_and_sources"]
    if not inputs or not manifest["files"]:
        raise ValueError("Missing inputs or products")
    nodes = {str(path): Binding(Path(path), sha) for path, sha in inputs.items()}
    for name, sha in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or name in nodes:
            raise ValueError(f"Invalid member: {name}")
        # A–F tables come from the parent, not the new G–I model.
        needs = tuple(inputs)
        if Path(name).name in {"fish-blocks.csv", "heatmap-cells.csv", "block-Holm18.csv",
                              "paired-block-changes.csv", "block-models.csv", "block-model-fit.json"}:
            parents = tuple(k for k in inputs if Path(k).name == "version-lock.json")
            needs = parents or needs
        nodes[name] = Binding(path, sha, needs)
    render_inputs = tuple(k for k in manifest["files"] if k.endswith(".csv") or k == "render.py")
    for key in ("Figure-2.svg", "Figure-2.png", "Figure-2.pdf", "Figure-2.html", "Supplement.html"):
        if key in nodes:
            node = nodes[key]
            embedded = tuple(k for k in ("Legend.md", "Figure-2.svg") if k in nodes and key == "Figure-2.html")
            nodes[key] = Binding(node.path, node.sha256, node.needs + render_inputs + embedded)
    return nodes
