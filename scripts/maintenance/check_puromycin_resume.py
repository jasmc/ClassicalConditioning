"""Compare saved puromycin B processing inputs with this checkout, without running it."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = (ROOT.parent / "Processed Data/paper-behavioral-reanalysis"
       / "puromycin-B-20261206-v1/current-cohort-20261224-v1")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def producers(repo, run):
    # Mirror the file set in the saved spaced-retention.py process() function.
    return [run / "spaced-retention.py", repo / "uv.lock",
            *(repo / "src/classical_conditioning").rglob("*.py"),
            run.parent / "queue.json", run.parent / "admission-decision.json"]


def check(repo=ROOT, run=RUN):
    ledger_path, intake_path = run / "analysis.json", run / "manifest.json"
    records = {p: p.read_bytes() for p in (ledger_path, intake_path)}
    ledger, intake = (json.loads(records[p]) for p in (ledger_path, intake_path))
    inputs = ledger["inputs"]
    expected = inputs["producers"]
    intake_inputs = intake["input_sha256"]
    if not expected or not intake_inputs:
        raise ValueError("Missing processing or intake identities")
    current = {str(p) for p in producers(repo, run)}
    added = sorted(current.difference(expected))
    missing = sorted(set(expected).difference(current))
    changed = []
    for group, bindings in (("processing", expected), ("intake", intake_inputs)):
        for key, wanted in bindings.items():
            path = Path(key)
            if not path.is_absolute() or path.resolve() != path:
                raise ValueError(f"Expected a direct absolute input: {key}")
            if not path.is_file() or digest(path) != wanted:
                changed.append({"group": group, "path": key})
    inventory = json.dumps(intake["inventory"], sort_keys=True).encode()
    checks = {
        "inventory": hashlib.sha256(inventory).hexdigest() == inputs["inventory_sha256"],
        "decision": intake["decision"] == inputs["author_approval"],
        "intake_path": str(intake_path) == inputs["intake_manifest"],
        "stable_records": all(p.read_bytes() == raw for p, raw in records.items()),
        "stable_source_set": current == {str(p) for p in producers(repo, run)},
    }
    return {
        "ledger": str(ledger_path), "recorded_status": ledger["status"],
        "ledger_sha256": hashlib.sha256(records[ledger_path]).hexdigest(),
        "processing": len(expected), "intake": len(intake_inputs),
        "added": added, "missing": missing, "changed": changed, "checks": checks,
        "matches": not (added or missing or changed) and all(checks.values()),
        "scope": "Input comparison only. Check live processes, command, interpreter, "
                 "settings, roster and authorization separately before any resume.",
    }


def main():
    try:
        result = check()
    except (OSError, KeyError, TypeError, ValueError) as error:
        result = {"matches": False, "error": str(error)}
    print(json.dumps(result, indent=2))
    return int(not result["matches"])


if __name__ == "__main__":
    raise SystemExit(main())
