"""Read-only review of the Analysis checkout and the local analysis handoff."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".agents/skills/chat-artifact-review/scripts"))
from closeout import inspect_path, verify_checkout
from guide_review import PAGES, check_guide
from folder_review import check_folders

OUTPUTS = {".xlsx", ".parquet", ".npy", ".npz", ".pkl", ".h5", ".hdf5",
           ".mat", ".tif", ".tiff", ".svg", ".pdf", ".png", ".html", ".zip",
           ".sqlite", ".log", ".tmp", ".bak", ".pyc", ".csv", ".tsv", ".ipynb"}
GUIDES = {*PAGES, "AGENTS.md", "START-HERE.html", ".pc-working-storage.json"}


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


def manuscript_audit():
    """Explicit, offline check of the sibling index using its own draft resolver."""
    root = ROOT.parent / "Manuscript"
    # Git hooks can export the Analysis index and working directory to children.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"

    def run(*command):
        return subprocess.run(command, cwd=root, env=env, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=90, check=True).stdout.strip()

    try:
        for name in ("scripts/check.py", "scripts/inputs.py"):
            inspect_path(ROOT.parent, root / name)
        git_cmd = ("git", "-c", "core.fsmonitor=false")
        if Path(run(*git_cmd, "rev-parse", "--show-toplevel")) != root:
            raise ValueError("Expected the sibling Manuscript Git checkout")
        unstaged = run(*git_cmd, "diff", "--name-only", "--no-ext-diff").splitlines()
        output = run(sys.executable, "-B", "scripts/check.py", "--audit")
        return dict(passed=True, scope="Manuscript index", unstaged=unstaged, notices=output.splitlines())
    except subprocess.CalledProcessError as exc:
        return dict(passed=False, error=(exc.stderr or exc.stdout or str(exc)).strip())
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return dict(passed=False, error=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--guide-only", action="store_true", help="Only check the seven reading guide files")
    mode.add_argument("--manuscript", action="store_true", help="Also audit the sibling Manuscript index offline")
    parser.add_argument("--milestone", action="store_true", help="Request a full pre-publication review")
    options = parser.parse_args()
    verify_checkout(ROOT)
    if Path.cwd().resolve() != ROOT or Path(git("rev-parse", "--show-toplevel").strip()).resolve() != ROOT:
        raise SystemExit("Run from the Analysis checkout")
    guide = check_guide(ROOT.parent, inspect_path, milestone=options.milestone)
    if options.guide_only:
        print(json.dumps({"guide_review": guide}, indent=2))
        return int(bool(guide["issues"]))
    status = git("status", "--porcelain=v1", "--no-renames", "-z", "--untracked-files=all")
    changes = []
    for line in status.rstrip("\0").split("\0"):
        if not line:
            continue
        name = line[3:]
        reasons = flag(name)
        path = ROOT / name
        try:
            if inspect_path(ROOT.parent, path).st_size >= 5_000_000:
                reasons.append("review large file")
        except FileNotFoundError:
            pass  # Git also lists removed paths.
        except (ValueError, OSError):
            reasons.append("unverified path")
        changes.append(dict(status=line[:2], path=name, review=reasons))
    ignored = git("ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z")
    ignored_roots = sorted({s.split("/")[0] for s in ignored.split("\0") if s})
    home = ROOT.parent
    extra = sorted(q.name for q in home.iterdir()
                   if q.name not in GUIDES | {"Analysis", "Paper Figures", "Processed Data", "Manuscript"})
    inspect_path(home, ROOT / "README.md")
    entry = [s for s in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
             if s.startswith("| Fish catalog and paper cohorts |")]
    links = re.findall(r"<([^>]+\.xlsx)>", "\n".join(entry))
    catalogue = False
    if len(entry) == len(links) == 1:
        try:
            target = ROOT / links[0]
            inspect_path(home, target)
            catalogue = target.is_file()
        except (ValueError, OSError):
            pass
    history = PAGES[-1] in guide["pages"]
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
                  history_present=history, guide_review=guide, whitespace=checks,
                  folder_review=check_folders(home, changes, inspect_path, include_manuscript=options.manuscript))
    if options.manuscript:
        result["manuscript"] = manuscript_audit()
    print(json.dumps(result, indent=2))
    return int(not catalogue or not history or bool(guide["issues"])
               or (options.manuscript and not result["manuscript"]["passed"])
               or any(v != "passed" for v in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
