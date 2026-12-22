"""Read-only evidence checks. Only explicit dependency bindings supply authority."""
import argparse
from dataclasses import dataclass
import hashlib
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["inspect", "verify", "changed", "explain", "review"])
    parser.add_argument("scope", choices=["figure2", "cohort", "delay", "stillness", "vigor", "trajectory"])
    parser.add_argument("--changed", action="append", help="Exact input path or member key from inspect")
    parser.add_argument("--measure", choices=["log-difference", "arithmetic-ratio"])
    args = parser.parse_args()
    if args.scope != "figure2" and (args.measure or args.changed):
        parser.error("Only figure2 takes panel measures or named dependencies")
    if args.measure and args.operation in ("inspect", "changed"):
        parser.error("Use verify, explain or review to check a measure")
    if args.changed and args.operation != "changed":
        parser.error("--changed requires changed")
    result = {"scope": args.scope, "scientific_validity": "requires scientific review",
              "author_approval": "not inferred", "release_ready": False,
              "lineage": "raw processing not independently verified here",
              "execution": "not verified", "computation": "not checked"}
    try:
        if args.scope in {"stillness", "vigor", "trajectory"}:
            from scripts.reviews.delay_cases import review
            result.update(review(args.scope))
        elif args.scope == "delay":
            from scripts.paper.figure_03.learner_pilot import DEFAULT_DATA, replay
            pilot = replay(DEFAULT_DATA)
            result.update(status="supported", computation="early-Test calls reproduced",
                          execution=pilot["evidence"], integrity="pinned pilot inputs checked",
                          scientific_status=pilot["status"], limits=pilot["limits"])
            if args.operation != "inspect":
                result.update(thresholds=pilot["thresholds"], threshold_switches=pilot["threshold_switches"])
        elif args.scope == "cohort":
            from scripts.reviews.check_figure2_cohort_claim import PACKAGE, REVIEW, ROOT, check
            report = check(REVIEW, evidence_path(ROOT.parent / PACKAGE))
            result.update(report, computation=report["status"], integrity="roster and dispositions matched")
        else:
            from scripts.reviews.figure2_evidence import assess
            assess(result, args.operation, args.changed, args.measure)
    except (OSError, ValueError, TypeError, KeyError, AssertionError, ImportError) as exc:
        result.update(status="insufficient evidence", reason=str(exc) or type(exc).__name__)
    print(json.dumps(result, indent=2, default=str))
    return int(result["status"] not in {"supported", "inspected", "matched"})


if __name__ == "__main__":
    raise SystemExit(main())
