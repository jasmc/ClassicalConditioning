"""Checked inputs for new Figure 3 Delay work. Never publish or refit on read.

This version exposes the descriptive, historical-list sensitivity only.
The primary population needs its own author-reviewed membership binding.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import pandas as pd


HOME = Path(__file__).absolute().parents[4]
DB = HOME / "Processed Data/paper-behavioral-reanalysis"
RUN = DB / "delay-random-walk-after-discards-20261229-v01"
MANIFEST_SHA = "b2251785a50ce59640dfb433f8a1f46a034251a463cb175e6037ede1cf05fad0"
AUDIT = DB / "delay-vigor-three-pipelines-20261229-v01/audit.csv"
SOURCE_CATALOG = DB / "fish-experiment-memberships-20261229-v01"
CATALOG = DB / "fish-experiment-memberships-20261230-v05"
CATALOG_SHA = "ebb81b57c91ef046c8a3ef7b1bfbcdcfaa5236789a767cd66995699811d71505"
PENDING = "pending author adjudication"
IDENTITY = ["fish", "Fish key", "condition", "series", "day", "schedule", "code", "label"]


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, digest):
    _check(path.resolve(strict=True) == path, f"Redirected Figure 3 input {path.name}")
    raw = path.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == digest, f"Changed Figure 3 input {path.name}")
    return raw


def _catalog(inputs):
    """The imaging extension must preserve the bound behavioral evidence verbatim."""
    _check(max(DB.glob("fish-experiment-memberships-*/"), default=None) == CATALOG,
           "Review the current fish catalog before using this roster")
    digest = inputs[str(SOURCE_CATALOG / "manifest.json")]
    source = json.loads(_read(SOURCE_CATALOG / "manifest.json", digest))
    current = json.loads(_read(CATALOG / "manifest.json", CATALOG_SHA))
    _check(current["inputs"]["catalog"] == [SOURCE_CATALOG.name, digest]
           and current["execution"]["saved_readback"] == "passed"
           and current["execution"]["node_exit"] == current["execution"]["calculation_check_exit"] == 0,
           "Unverified catalog lineage")
    tables = {}
    for name, h in source["outputs"].items():
        if name.endswith((".tsv", ".json")):
            _check(current["outputs"].get(name) == h, f"Changed inherited catalog table {name}")
            tables[name] = _read(CATALOG / name, h)
            _check(tables[name] == _read(SOURCE_CATALOG / name, h), f"Catalog mismatch {name}")
    return tables


def _evidence():
    """Only the fixed producer manifest can name local inputs. Read checked bytes once."""
    meta = json.loads(_read(RUN / "manifest.json", MANIFEST_SHA))
    _check(meta["revision"] == RUN.name and meta["status"] == "complete"
           and meta["elapsed_end"] > meta["started_utc"], "Incomplete retained Delay run")
    tables = _catalog(meta["input_sha256"])
    needed = {AUDIT, SOURCE_CATALOG / "processing.tsv", SOURCE_CATALOG / "fish-catalogue.tsv"}
    lists = {"Discarded_fish_IDs.txt", "Fish to discard.txt"}
    data = {}
    for name, digest in meta["input_sha256"].items():
        path = Path(name)
        raw = _read(path, digest)
        if path in needed or path.name in lists:
            data[path.name] = raw
    for name, digest in meta["files"].items():
        data[name] = _read(RUN / name, digest)
    for name in ("processing.tsv", "fish-catalogue.tsv"):
        _check(data[name] == tables[name], f"Changed roster evidence {name}")
    return {**data, **tables}


def _selection(data):
    audit = pd.read_csv(BytesIO(data["audit.csv"]), keep_default_na=False).set_index(
        "fish", verify_integrity=True)
    _check(audit["Fish key"].is_unique and audit.code.is_unique, "Ambiguous acquisition identity")
    membership = pd.read_csv(BytesIO(data["membership-evidence.tsv"]), sep="\t", dtype=str,
                             keep_default_na=False)
    membership = membership.loc[membership["Figure 2 assay"].eq("Delay")].set_index(
        "Fish ID", verify_integrity=True)
    _check(set(membership.index) == set(audit.index) and all(
        membership.loc[audit.index, field].equals(audit[col])
        for field, col in [("Fish key", "Fish key"), ("Group", "condition"),
                           ("Training schedule", "schedule")]), "Changed Delay membership")
    for name, fields in [("processing.tsv", ["Fish key", "Whole fish review", "QC status"]),
                         ("fish-catalogue.tsv", ["Fish key", "Discarded"])]:
        table = pd.read_csv(BytesIO(data[name]), sep="\t", dtype=str, keep_default_na=False)
        records = table.set_index("Fish ID").loc[audit.index, fields]
        _check(records.index.is_unique and records.equals(audit[fields]),
               f"Roster disagrees with {name}")
    _check(audit["Whole fish review"].eq(PENDING).all(),
           "Whole-fish review changed. Reconcile the author decision first")
    old = set(re.findall(r"\b\d{8}_\d+\b", data["Discarded_fish_IDs.txt"].decode("utf-8-sig")))
    later = {line.split()[0] for line in data["Fish to discard.txt"].decode("utf-8-sig").splitlines()
             if line.strip()}
    for field, names in [("list22", old), ("list25", later), ("either", old | later)]:
        _check(audit[field].eq(audit.index.isin(names)).all(), f"Unreconciled {field} flags")

    expected = audit.loc[~audit.either]
    kept = pd.read_csv(BytesIO(data["roster.csv"]), keep_default_na=False).set_index(
        "fish", verify_integrity=True)
    _check(set(kept.index) == set(expected.index)
           and kept.loc[expected.index, expected.columns].equals(expected),
           "Retained roster differs from the historical-list sensitivity")
    _check(kept.current_rule_eligible.all() and kept["mode"].eq("observation_only").all()
           and kept.schedule.eq("standard 94 CS/79 US").all()
           and kept.condition.value_counts().to_dict() == {"Delay": 19, "Control": 15},
           "Unexpected Delay protocol, processing or membership")
    _check(kept.label.is_unique and kept.label.str[0].eq(
        kept.condition.map({"Delay": "D", "Control": "U"})).all(),
        "Ambiguous local labels")
    return kept.reset_index()[IDENTITY]


def _same_rows(actual, expected, keys):
    """Match by stable keys, including duplicates, even when counts agree."""
    _check(actual.columns.is_unique and set(expected.columns) <= set(actual.columns),
           "Missing or ambiguous identity or measurement columns")
    def ordered(frame):
        return frame.set_index(keys, verify_integrity=True).sort_index()
    _check(ordered(actual[expected.columns]).equals(ordered(expected)),
           "Changed targets, labels, trial coverage or values")


class DelayInputs:
    """Return fresh tables so editing a working copy cannot change the reference."""

    def __init__(self, *, scope):
        _check(scope == "exploratory", "No approved primary Figure 3 Delay roster is bound")
        data = _evidence()
        self._roster = _selection(data)
        self._all = frozenset(self._roster.fish)
        self._controls = frozenset(self._roster.loc[self._roster.condition.eq("Control"), "fish"])
        raw = pd.read_csv(BytesIO(data["trials.csv"]))
        keys = pd.MultiIndex.from_product([self._roster.label, range(5, 95)])
        _check(raw.set_index(["label", "trial"], verify_integrity=True).index.sort_values()
               .equals(keys.sort_values()), "Missing or unknown scheduled slots")
        self._trials = raw.merge(self._roster, on="label", validate="many_to_one")
        self._verify_references(data)

    def roster(self):
        return self._roster.copy()

    def trials(self):
        return self._trials.copy()

    def require_targets(self, rows):
        """One identity row per retained fish before outcome-specific filtering."""
        _same_rows(rows, self._roster, ["fish"])

    def require_trials(self, rows):
        """Check the complete input table before subsetting or transforming it."""
        _same_rows(rows, self._trials, ["fish", "trial"])

    def require_controls(self, focal, members):
        """Use acquisition IDs, including when checking pooled fit contributors."""
        _check(focal in self._all, f"Unknown or ineligible target {focal}")
        ids = tuple(members)
        _check(len(set(ids)) == len(ids), "Duplicate control")
        _check(set(ids) <= self._controls - {focal}, "Ineligible, unknown or self control")

    def control_trials(self, focal, members=None):
        """Supply allowed controls before any matching, fitting or tuning."""
        ids = self._controls - {focal} if members is None else tuple(members)
        self.require_controls(focal, ids)
        return self._trials.loc[self._trials.fish.isin(ids)].copy()

    def _verify_references(self, data):
        ids = self._roster.set_index("label").fish.to_dict()
        peers = pd.read_csv(BytesIO(data["peers.csv"]))
        refs = pd.read_csv(BytesIO(data["references.csv"]), keep_default_na=False)
        pools = {}
        for (label, mode), group in peers.groupby(["label", "mode"]):
            self.require_controls(ids[label], [ids[p] for p in group.peer])
            pools[label, mode] = set(group.peer)
        expected = pd.MultiIndex.from_product([list(ids), ["inclusive", "other_days"], range(5, 95)])
        keys = refs.set_index(["label", "mode", "trial"], verify_integrity=True).index
        _check(keys.sort_values().equals(expected.sort_values()), "Incomplete reference coverage")
        for r in refs.itertuples():
            allowed = pools.get((r.label, r.mode), set())
            used = r.members.split("|") if r.members else []
            _check(r.pool == len(allowed) and r.n == len(used) == len(set(used))
                   and set(used) <= allowed, "Invalid reference contributors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=["exploratory", "primary"])
    args = parser.parse_args()
    try:
        roster = DelayInputs(scope=args.scope).roster()
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print("Exploratory Delay only. Whole-fish review pending. No primary cohort or learner labels.")
    print(roster.condition.value_counts().to_string())


if __name__ == "__main__":
    main()
