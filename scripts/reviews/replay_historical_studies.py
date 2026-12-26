"""Recheck the archived Figure 1 fixed-bout and Step 3 inputs without writing to a study."""
import hashlib
import importlib.util
import json
import os
from contextlib import contextmanager
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch

from classical_conditioning.protected_storage import require_writable_storage

REPO = Path(__file__).resolve().parents[2]
HOME = REPO.parent
HISTORY = HOME / "Paper Figures/Recovery/Maintenance Records/repository-history"
REVIEW = HISTORY / "2026-12-23-figure-01-study-copy-review/review.json"
REVIEW_HASH = "5dc9f32e12cb47914ab35ebe516588f4c9776d38ec6180d023d4422cda718140"
WORK = HOME / "Paper Figures/Workspace/Figures/figure-01/panels-f-g-h/studies"
ARCHIVE = HOME / "Paper Figures/Recovery/Scientific Archive/figures/figure-01/reviewed-history/payload/figures/figure-01/panels-f-g-h/studies"
STEP = "2026-12-03-step3-bout-detection"
FIXED = "2026-12-04-fixed-bout-vigor"
RESOLVER = WORK / "figure_01_archive_inputs.py"
RESOLVER_HASH = "3a60367f6df2e9b478412790a5d58c6230982d508434a934d93f377670cf9125"
REPLAY_HASH = "0fdbe8aa8ce19137823ab246c932228f0d3a3e70ffba37f969e439d367d69c0b"


def verified(path, expected):
    if path.resolve() != path or not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed evidence: {path}")
    return path


def sources():
    review = json.loads(verified(REVIEW, REVIEW_HASH).read_bytes())
    records = {}
    for study in review["studies"]:
        for row in study["exact_members"]:
            name = Path(study["name"]) / row["relative"]
            path = ARCHIVE / name
            if not path.is_relative_to(ARCHIVE) or ".." in name.parts or path != Path(row["archive"]):
                raise ValueError(name)
            records[name] = verified(path, row["sha256"])
    return records


@contextmanager
def isolated_replay(replay):
    """Execute the verified sources, bypassing cached modules and compiled files."""
    with patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules):
        for path, digest in (
            (RESOLVER, RESOLVER_HASH),
            (replay, REPLAY_HASH),
        ):
            source = verified(path, digest).read_bytes()
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Source changed while opening {path}")
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[path.stem] = module
            exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))
        yield module


def verify_studies():
    if Path.cwd() != REPO or HOME != Path("F:/Analysis + Paper"):
        raise ValueError("Run from the Analysis checkout on the project PC")
    records = sources()
    replay = WORK / STEP / "replay.py"
    require_writable_storage(HISTORY)
    if HISTORY.resolve() != HISTORY:
        raise ValueError("Unexpected maintenance location")
    with tempfile.TemporaryDirectory(dir=HISTORY, prefix="study-check-") as temp:
        stage = Path(temp)
        outputs = {}
        # The producer resolves inputs relative to its own file. Never run it in the archive.
        for key, path in records.items():
            if key.parts[0] == FIXED and (key.suffix in {".json", ".csv", ".parquet"}
                                         or key.name == "savitzky_golay.py"):
                dest = stage / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        tables = ["filter-edge-support.csv", "sg-paired-measures.csv", "same-peak.csv"]
        for table in tables:
            (stage / FIXED / table).unlink()
        with patch.dict(os.environ, {"MPLCONFIGDIR": temp, "MPLBACKEND": "Agg"}):
            runpy.run_path(str(stage / FIXED / "savitzky_golay.py"))
            for table in tables:
                actual = (stage / FIXED / table).read_bytes()
                if actual != records[Path(FIXED) / table].read_bytes():
                    raise ValueError(f"Table replay differs: {table}")
                outputs[table] = hashlib.sha256(actual).hexdigest()
            # Use the maintained dependency resolver and the archived inputs, never the older launcher.
            with isolated_replay(replay) as module:
                module.ROOT = ARCHIVE / STEP
                for fish in module.FISH:
                    for member in ("summary.json", "frame-labels.npz"):
                        if Path(STEP) / fish / member not in records:
                            raise ValueError(f"Unverified Step 3 input: {fish}/{member}")
                reader = runpy.run_path(str(records[Path(STEP) / "case_extents.py"]))
                csv = stage / "case-intervals.csv"
                reader["case_intervals"]().to_csv(csv, index=False)
                if csv.read_bytes() != records[Path(STEP) / csv.name].read_bytes():
                    raise ValueError("Step 3 interval replay differs")
                outputs[csv.name] = hashlib.sha256(csv.read_bytes()).hexdigest()
    return {"archive_files_verified": len(records), "replayed_tables": outputs}


if __name__ == "__main__":
    print(json.dumps(verify_studies(), indent=2))
