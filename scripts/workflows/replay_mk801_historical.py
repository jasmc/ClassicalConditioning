"""Replay the earlier completed MK-801 cases against authenticated Parquets."""

import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile

from classical_conditioning.external_artifacts import (
    relocated_external_directory,
    resolve_artifact,
)


REPOSITORY = Path(__file__).resolve().parents[2]
DATA = "F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis"
EARLIER_RUN = "mk801-delay-fixed3s-20261206-v1"
INTERMEDIATE_RUN = "mk801-raw-triplet-reanalysis-20261206-v1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parquet_hashes(project, recording_id):
    def marker(name):
        return read(project / "Metadata" / f"{recording_id}_{name}.json")

    source = marker("source_manifest")["artifacts"]
    preprocess = marker("grid700-preprocess_complete")
    trials = marker("candidate-trial-outcomes-grid700_complete")["artifact_sha256"]
    return {
        "camera.parquet": source["camera"]["sha256"],
        "tracking.parquet": source["tracking"]["sha256"],
        "stimulus_events.parquet": source["protocol"]["sha256"],
        "frame_preprocessed_grid700.parquet": preprocess["frames_sha256"],
        "grid700_stimulus_alignment.parquet": preprocess["alignment_sha256"],
        "frame_activity_candidates-grid700.parquet":
            marker("candidate-grid700_complete")["metrics_sha256"],
        "movement_state_candidates-grid700.parquet":
            marker("movement-candidate-grid700_complete")["movement_sha256"],
        "candidate-trial-outcomes-grid700.parquet": trials["outcomes"],
        "candidate-trial-outcomes-grid700_coverage.parquet": trials["coverage"],
        "candidate_temporal_outcomes-grid700.parquet":
            marker("candidate-temporal-outcomes-grid700_complete")["profiles_sha256"],
    }


def replay_intermediate(project, recording_id, name, scratch):
    """Recreate only the five retired exports for each completed mirror case."""
    if recording_id not in {"20230419_02", "20230419_04"}:
        raise FileNotFoundError(recording_id)
    if __package__:
        from .verify_historical_trials import reconstruct
    else:
        from verify_historical_trials import reconstruct

    data = project.parents[3]
    current = data / "mk801-direct-D-45-20261206-v1/cases" / recording_id / "project"
    if project != data / INTERMEDIATE_RUN / "cases" / recording_id / "project":
        raise ValueError(project)
    if current.resolve() != current or project.resolve() != project:
        raise ValueError("Unexpected intermediate replay source")
    old, new = (parquet_hashes(root, recording_id) for root in (project, current))
    sources = []
    for root in (project, current):
        manifest = read(root / "Metadata" / f"{recording_id}_source_manifest.json")
        if manifest["recording_id"] != recording_id:
            raise ValueError(root)
        sources.append(manifest["sources"])
    changes = {}
    for key, filename in (("camera", "camera.parquet"), ("tracking", "tracking.parquet"),
                          ("protocol", "stimulus_events.parquet")):
        if sources[0][key]["sha256"] != sources[1][key]["sha256"]:
            raise ValueError(f"Different acquisition for {recording_id}: {key}")
        changes[filename] = {"source_path": sources[0][key]["path"]}
    grid = "frame_preprocessed_grid700.parquet"
    changes[grid] = {"source_camera_sha256": old["camera.parquet"],
                     "source_tracking_sha256": old["tracking.parquet"]}
    changes["frame_activity_candidates-grid700.parquet"] = {
        "source_corrected_sha256": old[grid], "source_tracking_sha256": old["tracking.parquet"]}
    if name not in changes:
        raise FileNotFoundError(name)
    source = current / "Processed data" / recording_id / name
    reconstructed = scratch / name
    reconstruct(source, reconstructed, changes[name], new[name], old[name])
    return reconstructed, source


def load_verifier(case, reference, saved):
    earlier = case.parents[1]
    continuation = earlier / "resume-after-analysis-cutover-v2"
    verifier_paths = {
        digest(path): path for path in (
            earlier / "verify_treated_case.py",
            continuation / "verify_treated_case.py",
        )
    }
    expected = {
        Path(path).name: sha for path, sha in saved["verification_producers"].items()
    }
    verifier_path = verifier_paths[expected.pop("verify_treated_case.py")]
    producer_names = {"compact_export.py", "figure_inputs_export.py", "numerical_replay.py"}
    if expected.keys() != producer_names or any(
        digest(reference / name) != sha for name, sha in expected.items()
    ):
        raise ValueError(f"Historical producers changed for {case.name}")

    sys.path[:0] = [str(continuation), str(reference)]
    pilots = importlib.import_module("run_pilots")
    if Path(pilots.__file__).parent != continuation:
        raise ValueError("Unexpected MK-801 producer module")
    pilots.REFERENCE = reference
    spec = importlib.util.spec_from_file_location("_mk801_historical_verifier", verifier_path)
    if spec is None or spec.loader is None:
        raise ImportError(str(verifier_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in producer_names:
        loaded = sys.modules[Path(name).stem]
        if Path(loaded.__file__) != reference / name:
            raise ValueError(f"Unexpected historical producer module: {loaded.__file__}")
    return module


class ReplayDirectory:
    """Translate the legacy exporter's input paths while it builds them."""

    def __init__(self, path, redirects, virtual_directories):
        self.path = path
        self.redirects = redirects
        self.virtual_directories = virtual_directories

    def __truediv__(self, name):
        child = self.path / name
        if child in self.virtual_directories:
            return ReplayDirectory(child, self.redirects, self.virtual_directories)
        return self.redirects.get(child, child)


def replay(recording_id, *, repo=REPOSITORY, scratch_root=None, run_name=EARLIER_RUN):
    if re.fullmatch(r"[0-9]{8}_[0-9]{2}", recording_id) is None:
        raise ValueError(f"Invalid recording ID: {recording_id}")
    data = relocated_external_directory(DATA)
    if run_name not in (EARLIER_RUN, INTERMEDIATE_RUN):
        raise ValueError(f"Unsupported historical run: {run_name}")
    earlier = data / run_name
    retirement = earlier / "parquet-retirement.json"
    replacements = read(retirement)["files"] if retirement.is_file() else {}
    reference = data / "standard-observation-20261205-v1"
    case = earlier / "cases" / recording_id
    project = case / "project"
    saved = read(case / "observation-verification.json")
    if saved["recording_id"] != recording_id:
        raise ValueError(f"Mismatched receipt for {recording_id}")
    for name, sha in saved["outputs"].items():
        if Path(name).name != name or digest(case / "observations" / name) != sha:
            raise ValueError(f"Saved output changed for {recording_id}: {name}")
    entry = read(case / "observations" / "sources.json")
    verifier_case = data / EARLIER_RUN / 'cases' / recording_id
    verifier = load_verifier(verifier_case, reference, saved)

    if scratch_root is None:
        scratch_root = relocated_external_directory(
            "F:/Analysis + Paper/Maintenance/repository-history", for_write=True
        )
    # Feed the unmodified producers the authenticated files. Their writes
    # still go to the disposable replay case.
    with tempfile.TemporaryDirectory(prefix="mk801-replay-", dir=scratch_root) as tmp:
        run = Path(tmp)
        replay_case = run / "cases" / recording_id
        replay_project = replay_case / "project"
        redirects = {
            replay_project / name: project / name
            for name in ("Metadata", "Quality checks")
        }
        parquet_dir = Path("Processed data") / recording_id
        resolutions = {}
        for name, sha in parquet_hashes(project, recording_id).items():
            original = project / parquet_dir / name
            replacement = replacements.get(original.relative_to(earlier).as_posix())
            value = original
            if replacement is not None:
                if replacement["sha256"] != sha:
                    raise ValueError(f"Replacement digest disagrees with saved marker: {original}")
                value = data / replacement["retained_relative_to_reanalysis_root"]
                if not value.resolve().is_relative_to(data.resolve()):
                    raise ValueError(f"Replacement is outside the processed project: {value}")
            if run_name == INTERMEDIATE_RUN and replacement is None and not original.exists():
                path, source = replay_intermediate(project, recording_id, name, run)
                resolutions[name] = {"reconstructed_from": str(source), "historical_sha256": sha}
            else:
                path = resolve_artifact(value, expected_sha256=sha, repo=repo)
                resolutions[name] = str(path)
            redirects[replay_project / parquet_dir / name] = path
        virtual = {
            parent for path in redirects for parent in path.parents
            if parent.is_relative_to(run)
        }
        verifier.RUN = ReplayDirectory(run, redirects, virtual)
        verifier.verify_case(entry)
        actual = read(replay_case / "observation-verification.json")
        # Producer path locators differ in the replay. The code itself was
        # verified above against the original receipt.
        fields = saved.keys() - {"verification_producers"}
        differences = [name for name in sorted(fields) if actual.get(name) != saved[name]]
        if differences:
            raise ValueError(f"Replay differs for {recording_id}: {differences}")
    return {
        "recording_id": recording_id,
        "verified_outputs": len(saved["outputs"]),
        "resolved_parquets": resolutions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_id", nargs="+")
    parser.add_argument("--run", choices=(EARLIER_RUN, INTERMEDIATE_RUN), default=EARLIER_RUN)
    args = parser.parse_args()
    for recording_id in args.recording_id:
        print(json.dumps(replay(recording_id, run_name=args.run), indent=2), flush=True)


if __name__ == "__main__":
    main()
