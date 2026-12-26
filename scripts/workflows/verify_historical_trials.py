"""Check December 4 trial receipts against the historical event policy, without updating them.

This compatibility reader is limited to the three reviewed sentinel comparisons.
Current analyses must use the active verifier and the approved pipeline.
"""
import ast
import base64
from contextlib import contextmanager
import shutil
import struct
import tempfile
import pyarrow.parquet as pq
from classical_conditioning.protected_storage import require_writable_storage
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
HOME = REPO.parent
DATA = HOME / "Processed Data"
REVISION = "45e44f71570d52ff64d040adc681547e3b321296"
HELPER_REVISION = "30485635fbc70b0f12f510b554fd7104ab64940b"
RECORDINGS = ("20221115_07", "20221115_09", "20230419_10")


def recorded_path(value):
    """Only translate the old project root. The verifier still checks path and file digest."""
    path = Path(value)
    for former in (Path("F:/Digested Data"), HOME / "Digested Data"):
        if path.is_relative_to(former):
            return DATA / path.relative_to(former)
    return path


def git_source(revision, relative):
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "--no-replace-objects", "show",
         revision + ":" + relative], cwd=REPO
    )


def checked_helper(name):
    """Bind direct project imports to the checkout used for the compatibility test."""
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin:
        raise ImportError(name)
    path = Path(spec.origin).resolve()
    expected = REPO / "src" / Path(*name.split("."))
    if path not in (expected.with_suffix(".py"), expected / "__init__.py"):
        raise ValueError(f"Unexpected historical helper location: {path}")
    saved = git_source(HELPER_REVISION, path.relative_to(REPO).as_posix())
    if path.read_bytes().replace(b"\r\n", b"\n") != saved.replace(b"\r\n", b"\n"):
        raise ValueError(f"Historical helper differs from {HELPER_REVISION}: {path}")
    return path, saved


def load_reader():
    raw = git_source(REVISION, "src/classical_conditioning/analysis/trial_outcomes.py")
    names = {node.module for node in ast.walk(ast.parse(raw))
             if isinstance(node, ast.ImportFrom)
             and (node.module or "").startswith("classical_conditioning.")}
    helpers = {name: checked_helper(name) for name in sorted(names)}
    path, source = helpers["classical_conditioning.artifacts"]
    artifacts = types.ModuleType("classical_conditioning.artifacts")
    artifacts.__file__ = str(path)
    module = types.ModuleType("historical_trial_outcomes")
    # Rebuild the two translated functions from the pinned source even in a warm process.
    with patch.dict(sys.modules, {module.__name__: module, artifacts.__name__: artifacts}):
        exec(compile(source, str(path), "exec"), vars(artifacts))
        exec(compile(raw, "historical_trial_outcomes.py", "exec"), vars(module))
    for name in ("load_and_verify_source_manifest", "verify_completed_parquet_set"):
        fn = getattr(artifacts, name)
        bound = types.FunctionType(fn.__code__, dict(fn.__globals__, Path=recorded_path),
                                   name, fn.__defaults__)
        bound.__kwdefaults__ = fn.__kwdefaults__
        setattr(module, name, bound)
    return module



def binary(value):
    """Encode the compact Thrift length prefix of a Parquet metadata value."""
    count = len(value)
    prefix = bytearray()
    while count >= 128:
        prefix.append((count & 127) | 128)
        count >>= 7
    prefix.append(count)
    return bytes(prefix) + value

def footer(path, changes):
    """Rebuild historical metadata only. The data pages are never re-encoded."""
    with path.open('rb') as stream:
        stream.seek(-8, 2)
        size, magic = struct.unpack('<I4s', stream.read(8))
        if size > stream.tell() - 12 or magic != b'PAR1':
            raise ValueError(path)
        stream.seek(-8-size, 2)
        offset = stream.tell()
        buf = stream.read(size)
    if changes:
        meta = pq.read_metadata(path)
        schema = meta.schema.to_arrow_schema()
        fields = schema.metadata.copy()
        for key, value in changes.items():
            fields[key.encode()] = value.encode()
        encoded = base64.b64encode(schema.with_metadata(fields).serialize().to_pybytes())
        for key, new in [(k.encode(),v.encode()) for k,v in changes.items()] + [(b'ARROW:schema',encoded)]:
            old = binary(meta.metadata[key])
            if buf.count(old) != 1:
                raise ValueError(key)
            buf = buf.replace(old, binary(new))
    return offset, buf + struct.pack('<I4s',len(buf),magic)

def reconstruct(source, dest, changes, current_hash, original_hash):
    """Stream through the retained payload, requiring both complete SHA-256 values."""
    if source.resolve() != source:
        raise ValueError(source)
    offset, tail = footer(source, changes)
    current = hashlib.sha256()
    with source.open("rb") as stream, dest.open("xb") as out:
        while offset:
            chunk = stream.read(min(offset, 4194304))
            if not chunk:
                raise EOFError(source)
            out.write(chunk)
            current.update(chunk)
            offset -= len(chunk)
        current.update(stream.read())
        out.write(tail)
    with dest.open("rb") as stream:
        original = hashlib.file_digest(stream, "sha256").hexdigest()
    if current.hexdigest() != current_hash or original != original_hash:
        raise ValueError(f"Sentinel replay identity mismatch: {source}")


@contextmanager
def historical_inputs(project, rid, *, geometry=False):
    """Stage historical sources for the pinned reader without writing into either run."""
    root = DATA / "behavioral-reanalysis-review-20261204/sentinels"
    if rid not in RECORDINGS or project != root / rid / "processed" or project.resolve() != project:
        raise ValueError(project)
    live = DATA / "paper-behavioral-reanalysis/terminal-qc-20261205-v1/cases" / rid / "processed"
    scratch = HOME / "Paper Figures/Recovery/Maintenance Records/repository-history"
    if HOME != Path("F:/Analysis + Paper") or Path.cwd() != REPO:
        raise ValueError(HOME)
    require_writable_storage(scratch)
    if scratch.resolve() != scratch or live.resolve() != live:
        raise ValueError("Unexpected replay location")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="sentinel-check-") as temp:
        stage = Path(temp) / "sentinels" / rid / "processed"
        meta = Path("Metadata") / f"{rid}_source_manifest.json"
        (stage / meta).parent.mkdir(parents=True)
        shutil.copyfile(project / meta, stage / meta)
        old = json.loads((stage / meta).read_bytes())
        new = json.loads((live / meta).read_bytes())
        folder = Path("Processed data") / rid
        (stage / folder).mkdir(parents=True)
        for key in ("camera", "tracking", "protocol"):
            if new["sources"][key]["sha256"] != old["sources"][key]["sha256"]:
                raise ValueError(f"Acquisition mismatch: {rid} {key}")
            name = "stimulus_events.parquet" if key == "protocol" else key + ".parquet"
            path = folder / name
            if (project / path).resolve() != project / path:
                raise ValueError(path)
            if (project / path).is_file():
                shutil.copyfile(project / path, stage / path)
            elif key == "tracking" and rid in ("20221115_07", "20221115_09"):
                reconstruct(live / path, stage / path, {"source_path": old["sources"][key]["path"]},
                            new["artifacts"][key]["sha256"], old["artifacts"][key]["sha256"])
            else:
                raise FileNotFoundError(project / path)
        if geometry:
            marker = Path("Metadata") / f"{rid}_grid700-preprocess_complete.json"
            records = [json.loads((base / marker).read_bytes()) for base in (project, live)]
            if any(r["recording_id"] != rid or r["status"] != "complete" for r in records):
                raise ValueError(marker)
            path = folder / "frame_preprocessed_grid700.parquet"
            changes = {f"source_{k}_sha256": old["artifacts"][k]["sha256"] for k in ("camera", "tracking")}
            reconstruct(live / path, stage / path, changes, records[1]["frames_sha256"], records[0]["frames_sha256"])
            summary = Path("Quality checks") / rid / "grid700_preprocessing_summary.json"
            (stage / summary).parent.mkdir(parents=True)
            shutil.copyfile(project / summary, stage / summary)
            if hashlib.sha256((stage / summary).read_bytes()).hexdigest() != records[0]["summary_sha256"]:
                raise ValueError(summary)
        yield stage


def verify_geometry():
    """Run the unchanged geometry check only inside a disposable replay directory."""
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    root = DATA / "behavioral-reanalysis-review-20261204"
    code = (root / "verify_grid_samples.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != "09b803243180f54e88e52252b89f9016ce485db8278c59b77e26c7098c17b919":
        raise ValueError("Geometry checker changed")
    reports = {}
    for rid in RECORDINGS:
        project = root / "sentinels" / rid / "processed"
        with historical_inputs(project, rid, geometry=True) as stage:
            check = stage.parents[2] / "verify_grid_samples.py"
            check.write_bytes(code)
            # The legacy checker holds a Parquet handle until interpreter exit.
            subprocess.run([sys.executable, "-B", str(check), rid], check=True)
            result = json.loads((stage.parent / "geometry-verification.json").read_bytes())
            if result != json.loads((project.parent / "geometry-verification.json").read_bytes()):
                raise ValueError(f"Geometry differs: {rid}")
            reports[rid] = result
    return reports


ACTIVITY = "frame_activity_candidates-grid700.parquet"
ACTIVITY_CASES = ("20221115_07", "20221115_09")


@contextmanager
def activity_input(project, rid):
    """Provide an authenticated historical metrics table only for retired inputs."""
    relative = Path("Processed data") / rid / ACTIVITY
    original = project / relative
    if original.is_file():
        yield original
        return
    root = DATA / "behavioral-reanalysis-review-20261204/sentinels"
    if rid not in ACTIVITY_CASES or project.resolve() != root / rid / "processed":
        raise FileNotFoundError(original)
    live = DATA / "paper-behavioral-reanalysis/terminal-qc-20261205-v1/cases" / rid / "processed"
    scratch = HOME / "Paper Figures/Recovery/Maintenance Records/repository-history"
    if HOME != Path("F:/Analysis + Paper") or scratch.resolve() != scratch:
        raise ValueError(scratch)
    require_writable_storage(scratch)
    def marker(base, suffix):
        path = base / "Metadata" / f"{rid}_{suffix}.json"
        result = json.loads(path.read_bytes())
        if result["recording_id"] != rid or result.get("status", "complete") != "complete":
            raise ValueError(path)
        return result

    old, new = (marker(base, "candidate-grid700_complete") for base in (project, live))
    for key in ("recipe", "tracking_support_version"):
        if old[key] != new[key]:
            raise ValueError(key)
    grid = marker(project, "grid700-preprocess_complete")
    manifest = marker(project, "source_manifest")
    changes = {"source_corrected_sha256": grid["frames_sha256"],
               "source_tracking_sha256": manifest["artifacts"]["tracking"]["sha256"]}
    with tempfile.TemporaryDirectory(dir=scratch, prefix="metrics-check-") as temp:
        dest = Path(temp) / ACTIVITY
        reconstruct(live / relative, dest, changes, new["metrics_sha256"], old["metrics_sha256"])
        yield dest


@contextmanager
def historical_project(project, rid):
    """Provide the original numerical inputs to historical analyses and compact_export."""
    grid = project / "Processed data" / rid / "frame_preprocessed_grid700.parquet"
    if grid.exists():
        yield project
        return
    with historical_inputs(project, rid, geometry=True) as stage:
        for folder in ("Processed data", "Quality checks", "Metadata"):
            for path in (project / folder).rglob("*"):
                if path.suffix not in (".json", ".parquet") or not path.is_file():
                    continue
                target = stage / path.relative_to(project)
                if path.resolve() != path:
                    raise ValueError(path)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
        activity = Path("Processed data") / rid / ACTIVITY
        if not (stage / activity).exists():
            with activity_input(project, rid) as source:
                shutil.copyfile(source, stage / activity)
        yield stage


def verify_bins():
    """Replay the original temporal and heatmap checks in isolated case folders."""
    root = DATA / "behavioral-reanalysis-review-20261204"
    code = (root / "verify_panel_bins.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != "2d2c0878d3db4b0e011ea95e883acabd450bda0c6a1477cb51a079f86c28f038":
        raise ValueError("Historical bin checker changed")
    scratch = HOME / "Paper Figures/Recovery/Maintenance Records/repository-history"
    require_writable_storage(scratch)
    if HOME != Path("F:/Analysis + Paper") or scratch.resolve() != scratch:
        raise ValueError(scratch)
    reports = {}
    for rid in ACTIVITY_CASES:
        case = root / "sentinels" / rid
        folder = Path("processed/Processed data") / rid
        with tempfile.TemporaryDirectory(dir=scratch, prefix="bin-check-") as temp:
            check = Path(temp) / "verify_panel_bins.py"
            check.write_bytes(code)
            stage = Path(temp) / "sentinels" / rid
            (stage / folder).mkdir(parents=True)
            shutil.copyfile(case / "heatmap-inputs.parquet", stage / "heatmap-inputs.parquet")
            for name in ("movement_state_candidates-grid700.parquet", "grid700_stimulus_alignment.parquet",
                         "candidate_temporal_outcomes-grid700.parquet"):
                shutil.copyfile(case / folder / name, stage / folder / name)
            with activity_input(case / "processed", rid) as source:
                shutil.copyfile(source, stage / folder / ACTIVITY)
            subprocess.run([sys.executable, "-B", str(check), rid], check=True)
            result = json.loads((stage / "bin-verification.json").read_bytes())
            if result != json.loads((case / "bin-verification.json").read_bytes()):
                raise ValueError(f"Different temporal or heatmap result for {rid}")
            reports[rid] = result
    return reports


def verify_project(project, rid):
    verifier = load_reader()
    with historical_project(project, rid) as stage:
        def translated(value):
            original = recorded_path(value)
            if original.is_relative_to(project):
                return stage / original.relative_to(project)
            return original
        for name in ("load_and_verify_source_manifest", "verify_completed_parquet_set"):
            fn = getattr(verifier, name)
            reader = types.FunctionType(fn.__code__, dict(fn.__globals__, Path=translated),
                                        fn.__name__, fn.__defaults__)
            reader.__kwdefaults__ = fn.__kwdefaults__
            setattr(verifier, name, reader)
        receipt = verifier.verify_candidate_trial_outcomes(stage, rid)
        hashes = {}
        for key, source in receipt.data_paths.items():
            with source.open("rb") as stream:
                hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        return project / receipt.data_paths["outcomes"].relative_to(stage), hashes


def verify_cases():
    if HOME != Path("F:/Analysis + Paper") or Path.cwd() != REPO:
        raise ValueError("Run from the Analysis checkout on the project PC")
    results = []
    for rid in RECORDINGS:
        projects = (
            DATA / "behavioral-reanalysis-review-20261204/sentinels" / rid / "processed",
            DATA / "paper-behavioral-reanalysis/terminal-qc-20261205-v1/cases" / rid / "processed",
        )
        expected = None
        for path in projects:
            if path.resolve() != path:
                raise ValueError(path)
            outcomes, hashes = verify_project(path, rid)
            if expected is not None and hashes != expected:
                raise ValueError(f"Trial records differ for {rid}")
            expected = hashes
            results.append({"path": str(outcomes), "files": hashes,
                            "rid": rid, "source": REVISION})
    return results


if __name__ == "__main__":
    if sys.argv[1:] == ["--bins"]:
        verify_bins()
    else:
        print(json.dumps(verify_cases(), indent=2))
        if sys.argv[1:] == ["--geometry"]:
            verify_geometry()
