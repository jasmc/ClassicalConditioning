"""Read-only review of the Analysis checkout and the local analysis handoff."""
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
OUTPUTS = {".xlsx", ".parquet", ".npy", ".npz", ".pkl", ".h5", ".hdf5",
           ".mat", ".tif", ".tiff", ".svg", ".pdf", ".png", ".html", ".zip",
           ".sqlite", ".log", ".tmp", ".bak", ".pyc", ".csv", ".tsv", ".ipynb"}
GUIDES = {"Analysis and Figures.md", "Analysis changes.md", "AGENTS.md",
          "START-HERE.html", ".pc-working-storage.json"}


def git(*args):
    return subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", check=True
    ).stdout


def flag(path):
    item = Path(path)
    reasons = []
    if item.suffix.lower() in OUTPUTS:
        reasons.append("verify output location or tracked fixture")
    if re.search(r"(?i)(?:^|[ _./-])(tmp|temp|old|backup|copy|final2|scratch|untitled)"
                 r"(?:[ _./-]|$)|(?: \(\d+\)|~)(?:\.\w+)?$|(?:^|/)\._", path):
        reasons.append("check name and supersession")
    if re.search(r"(?i)(^|/)(\.env($|\.)|credentials|id_rsa)|\.(key|pem)$", path):
        reasons.append("inspect for sensitive material")
    return reasons


def main():
    if Path.cwd().resolve() != ROOT or Path(git("rev-parse", "--show-toplevel").strip()).resolve() != ROOT:
        raise SystemExit("Run from the Analysis checkout")
    status = git("status", "--porcelain=v1", "--no-renames", "-z", "--untracked-files=all")
    changes = []
    for line in status.rstrip("\0").split("\0"):
        if not line:
            continue
        name = line[3:]
        reasons = flag(name)
        path = ROOT / name
        if path.is_file() and not path.is_symlink() and path.stat().st_size >= 5_000_000:
            reasons.append("review large file")
        changes.append(dict(status=line[:2], path=name, review=reasons))
    ignored = git("ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z")
    ignored_roots = sorted({s.split("/")[0] for s in ignored.split("\0") if s})
    home = ROOT.parent
    extra = sorted(q.name for q in home.iterdir()
                   if q.name not in GUIDES | {"Analysis", "Paper Figures", "Processed Data", "Manuscript"}
                   and not re.fullmatch(r"0[1-5] .+\.md", q.name))
    entry = [s for s in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
             if s.startswith("| Fish catalog and paper cohorts |")]
    links = re.findall(r"<([^>]+\.xlsx)>", "\n".join(entry))
    catalogue = len(entry) == len(links) == 1 and Path(links[0]).is_file()
    history = home / "Analysis changes.md"
    checks = {}
    for kind, args in [("working", []), ("staged", ["--cached"])]:
        try:
            git("-c", "core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
                "diff", *args, "--check")
            checks[kind] = "passed"
        except subprocess.CalledProcessError as error:
            checks[kind] = (error.stdout + error.stderr).strip() or "failed"
    result = dict(branch=git("status", "--short", "--branch", "-uno").splitlines()[0],
                  head=git("rev-parse", "HEAD").strip(), changes=changes, ignored_roots=ignored_roots,
                  review_project_root=extra, single_catalogue_link_present=catalogue,
                  history_present=history.is_file(), whitespace=checks)
    print(json.dumps(result, indent=2))
    return int(not catalogue or not history.is_file() or any(v != "passed" for v in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
