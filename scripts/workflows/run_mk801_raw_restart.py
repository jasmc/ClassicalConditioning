"""Rebuild MK-801 intake from verified raw text triplets in one lane."""
import argparse
from pathlib import Path
import sys

HOME = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
OLD = HOME / "mk801-delay-fixed3s-20261206-v1"
RUN = HOME / "mk801-raw-triplet-reanalysis-20261206-v1"
sys.path.insert(0, str(OLD / "resume-after-analysis-cutover-v2"))
from run_pilots import capacity_check, checked, digest, publish, read
import run_raw_cases
import verify_treated_case

run_raw_cases.RUN = RUN
verify_treated_case.RUN = RUN
SUFFIXES = {"camera": "cam.txt", "tracking": "mp tail tracking.txt", "protocol": "stim control.txt"}

# The follow-up runner expects the underscore before the stimulus suffix.
# Accept the mirror's original spelling without renaming any source files.
_recording_sources = run_raw_cases.RecordingSources


def recording_sources(name, rid, **raw):
    stem = raw["protocol"].name.removesuffix(SUFFIXES["protocol"]).rstrip("_")
    return _recording_sources(stem, rid, **raw)


run_raw_cases.RecordingSources = recording_sources


def sources(entry, extra):
    rid = entry["recording_id"]
    if rid in extra:
        return extra[rid]
    manifest = checked(Path(entry["intake_manifest"]))
    assert digest(manifest) == entry["intake_manifest_sha256"]
    original = read(manifest)["sources"]
    expected_root = Path(original["protocol"]["path"]).parent
    assert expected_root.drive == "D:"
    mirrors = [Path("G:/").joinpath(*expected_root.parts[1:])]
    if entry["assay"] == "delaymk801":
        mirrors.append(Path("L:/").joinpath(*expected_root.parts[1:]))
    else:
        mirrors.append(Path("L:/2023 04_Fixed 3-s trace with MK 801"))
    for mirror in mirrors:
        try:
            checked(mirror)
        except FileNotFoundError:
            continue
        paths = {}
        for kind, suffix in SUFFIXES.items():
            saved = original[kind]
            expected_name = Path(saved["path"]).name
            stem = expected_name[:-len(suffix)].rstrip("_")
            options = (mirror / (stem + "_" + suffix), mirror / (stem + suffix))
            for path in options:
                try:
                    checked(path)
                except FileNotFoundError:
                    continue
                if path.stat().st_size == saved["size_bytes"] and digest(path) == saved["sha256"]:
                    paths[kind] = {"path": str(path), "sha256": saved["sha256"]}
                    break
        if len(paths) == len(SUFFIXES):
            return {"sources": paths}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    checked(OLD)
    if any((OLD / name).exists() for name in ("treated-batch.lock", "raw-case.lock")):
        raise RuntimeError("The previous batch has not stopped")
    capacity_check()
    audit = checked(OLD / "source-audit.json")
    additional = checked(OLD / "additional-raw-sources.json")
    extra = read(additional)["verified_sources"]
    ledger = read(audit)["acquisitions"]
    queue = [entry for entry in ledger if entry.get("dose_uM", 0) in (10, 100)
             and entry["status"] != "hold: original outside named folders"]
    assert len(queue) == 98
    if not args.start:
        print(f"{len(queue)} treated cases; verified untreated results and author holds stay outside the new run")
        return
    RUN.mkdir()
    (RUN / "cases").mkdir()
    status = {"status": "running", "results": {},
              "inputs": {str(p): digest(p) for p in (audit, additional, Path(__file__))}}
    ledger_path = RUN / "progress.json"
    try:
        for entry in queue:
            capacity_check()
            rid = entry["recording_id"]
            status["current"] = rid
            publish(ledger_path, status)
            print(rid, "authenticating raw source triplet", flush=True)
            triplet = sources(entry, extra)
            if triplet is None:
                status["results"][rid] = "held: no complete hash-matched non-D raw triplet"
            else:
                status["results"][rid] = run_raw_cases.run(entry, triplet)
            publish(ledger_path, status)
        status.update(status="finished", current=None)
    except Exception as error:
        status.update(status="stopped", error=repr(error))
        raise
    finally:
        publish(ledger_path, status)


if __name__ == "__main__":
    main()
