"""Resume the interrupted MK-801 continuation from its verified checkpoint."""
import argparse
import os
from pathlib import Path

import reconcile_mk801_direct_originals as workflow

raw = workflow.raw
RUN = workflow.NEXT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-progress", required=True)
    args = parser.parse_args()
    progress = raw.checked(RUN / "progress.json")
    assert raw.digest(progress) == args.expected_progress
    before = raw.read(progress)
    interrupted = before["current"]
    assert before["status"] == "processing" and interrupted == "20240610_06"
    cohort_path = raw.checked(RUN / "direct-original-completion.json")
    completed = raw.read(cohort_path)["records"]
    assert len(completed) == 45
    for rid, item in completed.items():
        case = raw.checked(Path(item["case"]))
        verification = raw.checked(case / "observation-verification.json")
        assert raw.digest(verification) == item["verification_sha256"]
        assert raw.read(verification)["recording_id"] == rid
    previous_count = len(completed)
    for rid, status in before["results"].items():
        assert rid not in completed and status == workflow.COMPLETE
        case = raw.checked(RUN / "cases" / rid)
        path = raw.checked(case / "observation-verification.json")
        verification = raw.read(path)
        assert verification["recording_id"] == rid
        for name, digest in verification["outputs"].items():
            assert Path(name).name == name and raw.digest(raw.checked(case / "observations" / name)) == digest
        completed[rid] = {"case": str(case), "verification_sha256": raw.digest(path)}
    assert len(completed) == 47 and interrupted not in completed
    audit = raw.checked(raw.OLD / "source-audit.json")
    additional = raw.checked(raw.OLD / "additional-raw-sources.json")
    queue = [entry for entry in raw.read(audit)["acquisitions"]
             if entry.get("dose_uM") in (10, 100)
             and entry["status"] != "hold: original outside named folders"
             and entry["recording_id"] not in completed]
    assert len(queue) == 51 and queue[0]["recording_id"] == interrupted
    raw.capacity_check()
    lock = RUN / "resume.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    state = {**before, "worker_pid": os.getpid()}
    try:
        assert raw.digest(progress) == args.expected_progress
        case = raw.checked(RUN / "cases" / interrupted)
        project = raw.checked(case / "project")
        assert case.parent == raw.checked(RUN / "cases")
        assert set(p.name for p in case.iterdir()) == {"project"}
        staging = list(project.iterdir())
        assert len(staging) == 1 and staging[0].name.startswith(f".{interrupted}-intake-")
        raw.checked(staging[0])
        retained = RUN / f"interrupted-{interrupted}-before-resume"
        assert not retained.exists()
        case.rename(retained)
        resume_record = RUN / "resume-20261207.json"
        assert not resume_record.exists()
        raw.publish(resume_record, {
            "previous_progress": before, "previous_progress_sha256": args.expected_progress,
            "retained_incomplete_case": str(retained), "verified_before_resume": completed,
            "remaining_queue": [entry["recording_id"] for entry in queue],
            "sources": {str(p): raw.digest(p) for p in
                        (cohort_path, audit, additional, Path(__file__), Path(raw.__file__))},
        })
        state["resume_record"] = str(resume_record)
        state["reconciled_direct_original_count"] = previous_count
        raw.run_raw_cases.RUN = RUN
        raw.verify_treated_case.RUN = RUN
        extras = raw.read(additional)["verified_sources"]
        for entry in queue:
            raw.capacity_check()
            rid = entry["recording_id"]
            state["current"] = rid
            raw.publish(progress, state)
            print(rid, "authenticating raw source triplet", flush=True)
            triplet = raw.sources(entry, extras)
            if triplet is None:
                state["results"][rid] = "held: no complete hash-matched non-D raw triplet"
            else:
                state["results"][rid] = raw.run_raw_cases.run(entry, triplet)
            raw.publish(progress, state)
        state.update(status="finished", current=None)
    except Exception as error:
        if "resume_record" in state:
            state.update(status="stopped", error=repr(error))
        raise
    finally:
        if "resume_record" in state:
            raw.publish(progress, state)
        lock.unlink()


if __name__ == "__main__":
    main()
