"""Rebuild the 45 superseded MK-801 cases directly from the protected originals."""
import argparse
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from classical_conditioning.intake import RecordingSources, intake_recording
from classical_conditioning.pc_working_storage import PC_VOLUME_GUID, _volume_guid
from classical_conditioning.protected_storage import RAW_VOLUME

BASE = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
OLD = BASE / "mk801-delay-fixed3s-20261206-v1"
MIRROR = BASE / "mk801-raw-triplet-reanalysis-20261206-v1"
RUN = BASE / "mk801-direct-D-45-20261206-v1"
sys.path.insert(0, str(OLD / "resume-after-analysis-cutover-v2"))
from run_pilots import ROOTS, capacity_check, checked, digest, publish, read
from run_treated_batch import STAGES
import verify_treated_case


def original_path(path, root):
    """Validate path identity before any file open. The caller only reads it."""
    if path.drive != "D:" or not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError(f"Outside the specified original experiment: {path}")
    for ancestor in (*reversed(path.parents), path):
        if ancestor.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Redirected original: {ancestor}")
    return path


def process(row, audit):
    rid = row["recording_id"]
    assay = row["assay"]
    originals = row["sources"]
    files = {kind: original_path(Path(info["original"]), ROOTS[assay])
             for kind, info in originals.items()}
    if len({file.parent for file in files.values()}) != 1:
        raise ValueError(f"Inconsistent source directory: {rid}")
    for kind, path in files.items():
        expected = originals[kind]
        if path.stat().st_size != expected["recorded_size_bytes"] or digest(path) != expected["recorded_sha256"]:
            raise ValueError(f"Original bytes differ from the selected acquisition: {path}")
    case = RUN / "cases" / rid
    case.mkdir()
    project = case / "project"
    stem = files["protocol"].name.removesuffix("stim control.txt").rstrip("_")
    print(rid, "fresh intake directly from D:", flush=True)
    intake_recording(files["protocol"].parent, project, sources=RecordingSources(stem, rid, **files))
    manifest_path = project / "Metadata" / f"{rid}_source_manifest.json"
    manifest = read(manifest_path)
    for kind, actual in manifest["sources"].items():
        assert Path(actual["path"]) == files[kind]
        assert actual["sha256"] == originals[kind]["recorded_sha256"]
    for stage in STAGES:
        command = [sys.executable, "-m", "classical_conditioning", stage,
                   "--project-dir", str(project), "--recording-id", rid]
        if stage in ("preprocess", "temporal-profiles", "candidate-trial-outcomes"):
            command += ["--experiment", assay]
        print(rid, stage, flush=True)
        log = case / f"{stage}.log"
        with log.open("xb") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            if stage == "preprocess" and "CaptureClockUnavailable" in log.read_text(encoding="utf-8", errors="replace"):
                return "clock or camera review"
            completed.check_returncode()
    verify_treated_case.verify_case({**audit, "intake_manifest_sha256": digest(manifest_path)})
    return "observations and numerical replay complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    assert _volume_guid(Path("F:/")) == PC_VOLUME_GUID
    assert "{" + _volume_guid(Path("D:/")) + "}" in RAW_VOLUME.casefold()
    source_path = checked(MIRROR / "superseded-original-triplets.json")
    index = {x["recording_id"]: x for x in read(source_path)["acquisitions"]}
    source_audit = checked(OLD / "source-audit.json")
    rosters = {x["recording_id"]: x for x in read(source_audit)["acquisitions"]}
    assert len(index) == 45 and all(rosters[rid]["dose_uM"] > 0 for rid in index)
    assert "20240626_05" not in index
    for row in index.values():
        assert set(row["sources"]) == {"camera", "tracking", "protocol"}
        for info in row["sources"].values():
            path = original_path(Path(info["original"]), ROOTS[row["assay"]])
            assert path.stat().st_size == info["recorded_size_bytes"]
    if not args.start:
        print("45 treated cases, 135 direct original paths, all size checks passed.", flush=True)
        return
    RUN.mkdir()
    (RUN / "cases").mkdir()
    lock = RUN / "direct-d.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    verify_treated_case.RUN = RUN
    state = {"status": "waiting for mirror worker checkpoint", "current": None, "results": {},
             "sources": {"path": str(source_path), "sha256": digest(source_path)},
             "roster_sha256": digest(source_audit), "producer_sha256": digest(Path(__file__)),
             "analysis_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             "input_mode": "direct original D: text files, read-only; fresh intake and results on F:"}
    progress = RUN / "progress.json"
    publish(progress, state)
    try:
        while read(MIRROR / "progress.json")["status"] == "running":
            time.sleep(10)
        state["status"] = "processing"
        ids = sorted(index, key=lambda rid: (rid != "20230419_02", rid))
        for rid in ids:
            capacity_check()
            state["current"] = rid
            publish(progress, state)
            state["results"][rid] = process(index[rid], rosters[rid])
            publish(progress, state)
        state.update(status="finished", current=None)
    except Exception as error:
        state.update(status="stopped", error=repr(error))
        raise
    finally:
        publish(progress, state)
        lock.unlink()


if __name__ == "__main__":
    main()
