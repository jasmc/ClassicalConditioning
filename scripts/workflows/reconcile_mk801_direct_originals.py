"""Reconcile the direct-original lanes and continue the remaining MK-801 queue."""
import argparse
from pathlib import Path

import run_mk801_raw_restart as raw

BASE = raw.HOME
MAIN = BASE / "mk801-direct-D-45-20261206-v1"
SECOND = BASE / "mk801-direct-D-second-lane-20261206-v1"
NEXT = BASE / "mk801-remaining-raw-triplets-20261207-v1"
COMPLETE = "observations and numerical replay complete"


def verified_cases():
    paths = [MAIN / "progress.json", SECOND / "progress.json"]
    first, second = [raw.read(raw.checked(path)) for path in paths]
    reserved = first["current"]
    guard = MAIN / "cases" / reserved / "parallel-reservation.json"
    assert first["status"] == "stopped" and first["error"].startswith("FileExistsError")
    assert second["status"] == "finished" and set(second["results"]) == {reserved}
    assert raw.read(raw.checked(guard))["recording_id"] == reserved
    assert not (MAIN / "direct-d.lock").exists()
    audited = raw.checked(raw.RUN / "superseded-original-triplets.json")
    assert raw.digest(audited) == first["sources"]["sha256"] == second["source_audit_sha256"]
    original = {x["recording_id"]: x for x in raw.read(audited)["acquisitions"]}
    verified = {}
    for root, progress in ((MAIN, first), (SECOND, second)):
        for rid, state in progress["results"].items():
            assert rid not in verified and state == COMPLETE
            case = raw.checked(root / "cases" / rid)
            path = case / "observation-verification.json"
            record = raw.read(path)
            assert record["recording_id"] == rid
            assert record["replayed"]["trial_rows"] == 94 and record["replayed"]["bin_rows"] == 3760
            for name, sha in record["outputs"].items():
                assert Path(name).name == name
                assert raw.digest(case / "observations" / name) == sha, (rid, name)
            manifest = case / "project" / "Metadata" / f"{rid}_source_manifest.json"
            assert raw.digest(manifest) == record["source_manifest_sha256"]
            for kind, source in raw.read(manifest)["sources"].items():
                expected = original[rid]["sources"][kind]
                assert Path(source["path"]) == Path(expected["original"])
                assert source["sha256"] == expected["recorded_sha256"]
            verified[rid] = {"case": str(case), "verification_sha256": raw.digest(path)}
    assert set(verified) == set(original) and len(verified) == 45
    inputs = {str(path): raw.digest(path) for path in (*paths, guard, audited)}
    return verified, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-run", action="store_true")
    args = parser.parse_args()
    verified, inputs = verified_cases()
    audit = raw.checked(raw.OLD / "source-audit.json")
    extra = raw.checked(raw.OLD / "additional-raw-sources.json")
    candidates = [x for x in raw.read(audit)["acquisitions"]
                  if x.get("dose_uM") in (10, 100)
                  and x["status"] != "hold: original outside named folders"]
    assert len(candidates) == 98
    queue = [entry for entry in candidates if entry["recording_id"] not in verified]
    assert len(queue) == 53
    print("45 direct-original results authenticated, 53 other treated cases remain.", flush=True)
    if not args.continue_run:
        return
    raw.capacity_check()
    assert raw.read(raw.RUN / "progress.json")["status"] == "stopped"
    raw.checked(BASE)
    NEXT.mkdir()
    (NEXT / "cases").mkdir()
    inputs.update({str(p): raw.digest(p) for p in (audit, extra, Path(__file__), Path(raw.__file__))})
    raw.publish(NEXT / "direct-original-completion.json", {
        "status": "verified across both lanes", "verified_count": len(verified),
        "records": verified, "inputs": inputs,
        "handoff": "Main lane encountered the existing reservation for the completed second-lane case."
    })
    raw.run_raw_cases.RUN = NEXT
    raw.verify_treated_case.RUN = NEXT
    additional = raw.read(extra)["verified_sources"]
    state = {"status": "processing", "current": None, "results": {},
             "reconciled_direct_original_count": len(verified)}
    progress = NEXT / "progress.json"
    try:
        for entry in queue:
            raw.capacity_check()
            rid = entry["recording_id"]
            state["current"] = rid
            raw.publish(progress, state)
            triplet = raw.sources(entry, additional)
            if triplet is None:
                state["results"][rid] = "held: no complete hash-matched non-D raw triplet"
            else:
                state["results"][rid] = raw.run_raw_cases.run(entry, triplet)
            raw.publish(progress, state)
        state.update(status="finished", current=None)
    except Exception as error:
        state.update(status="stopped", error=repr(error))
        raise
    finally:
        raw.publish(progress, state)


if __name__ == "__main__":
    main()
