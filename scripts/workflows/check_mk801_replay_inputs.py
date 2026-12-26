"""Verify the December MK-801 replay code before use. Read only, no producer imports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[2]
EARLIER = "mk801-delay-fixed3s-20261206-v1"
INTERMEDIATE = "mk801-raw-triplet-reanalysis-20261206-v1"
CONTINUATION = "resume-after-analysis-cutover-v2"
REFERENCE = "standard-observation-20261205-v1"
EXPORTS = ("compact_export.py", "figure_inputs_export.py", "numerical_replay.py")
VERIFIER = "verify_treated_case.py"

# Independent evidence for the two verifier generations, the helper omitted
# from case receipts, and the reader after the intermediate-run retirement.
CHECKPOINT = "c76428153204fdf7defccd406db59f3f24721ce822d88bca79441e78d46305b6"
RETIREMENT = "c1621e3aabf0a216374523d034534433de6dce85b61e71ee6e037592caf47f2d"
# Sorted JSON map from run-relative-to-data receipt paths to their raw SHA-256.
# Binds all 45 earlier and two intermediate receipts, including shared IDs.
RECEIPTS = "4d3e2fcec7c5fc76c7a7d7183d45b28b9a73f099fe57b34c5adec1db333fed95"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_json(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Evidence SHA-256 mismatch at {path}")
    return json.loads(raw)


def check(repo=ROOT):
    data = repo.parent / "Processed Data" / "paper-behavioral-reanalysis"
    earlier = data / EARLIER
    continuation = earlier / CONTINUATION
    checkpoint = checked_json(continuation / "checkpoint.json", CHECKPOINT)
    retirement = checked_json(data / INTERMEDIATE / "parquet-retirement.json", RETIREMENT)
    if retirement["status"] != "completed":
        raise ValueError("Incomplete intermediate-run retirement")

    sources = {}

    def verify(path, expected):
        actual = digest(path.read_bytes())
        if actual != expected:
            raise ValueError(f"Source SHA-256 mismatch at {path}")
        sources[str(path)] = actual

    # Keep the original receipt immutable. Its reader was superseded by the
    # exact-byte reconstruction reader and its pinned Parquet helper.
    reader = retirement["reader_after_sha256"]
    if reader == "d04781623009b94911bb89b11601a599ff88effa66ca8155f85f667d177f0c3f":
        reader = "939649250ab436dbc7e1cff9ebe4791a435b134c0bbb7c62cf14452c96371e87"
        verify(repo / "scripts/workflows/verify_historical_trials.py",
               "5076685b235880919c903479928b367be2700954070011278071674f0ee52a48")
    verify(repo / "scripts/workflows/replay_mk801_historical.py", reader)
    # The reader imports the continuation helper even for original verifier cases.
    successor = checkpoint["successor_producers"]
    verify(continuation / "run_pilots.py", successor["run_pilots.py"])
    verify(earlier / VERIFIER, checkpoint["original_producers"][VERIFIER])
    verify(continuation / VERIFIER, successor[VERIFIER])

    receipts = {}
    hashes = {}
    counts = Counter()
    for run in (EARLIER, INTERMEDIATE):
        for path in (data / run / "cases").glob("*/observation-verification.json"):
            raw = path.read_bytes()
            hashes[path.relative_to(data).as_posix()] = digest(raw)
            receipts[path] = json.loads(raw)
            counts[run] += 1
    if digest(json.dumps(hashes, sort_keys=True).encode()) != RECEIPTS:
        raise ValueError(f"Saved receipt set or bytes changed under {data}: {dict(counts)}")

    # Recorded paths predate storage moves. Never open a path taken from a receipt.
    exports = {}
    for path, saved in receipts.items():
        if saved["recording_id"] != path.parent.name:
            raise ValueError(f"Recording ID mismatch at {path}")
        bound = saved["verification_producers"]
        pins = {PureWindowsPath(name).name: value for name, value in bound.items()}
        if len(pins) != len(bound) or set(pins) != {*EXPORTS, VERIFIER}:
            raise ValueError(f"Unexpected producer list at {path}")
        if pins[VERIFIER] not in (checkpoint["original_producers"][VERIFIER], successor[VERIFIER]):
            raise ValueError(f"Unknown verifier at {path}")
        for name in EXPORTS:
            if exports.setdefault(name, pins[name]) != pins[name]:
                raise ValueError(f"Conflicting {name} receipts at {path}")
    for name in EXPORTS:
        verify(data / REFERENCE / name, exports[name])

    return {
        "status": "passed",
        "scope": "Source bytes and case receipts only. No data checks or replay.",
        "case_receipts": dict(counts),
        "source_sha256": sources,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        result = check()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "blocked", "reason": str(error)}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
