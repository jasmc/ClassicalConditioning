"""Verify the processing generation and reconciled QC evidence for CS profiles."""
import csv
import io
import json
from pathlib import Path

from classical_conditioning.pc_working_storage import canonical_pc_reference
from scripts.workflows.metrics.cohort_observation_review import checked


POLICY = "af2558974ac38936fc80c76232b6268d017d9a32fa99e0b794be733165852e9c"
SUPPORT = "grid700-bw40-max20-thr2-gap20-dur40-sg7-v1"


def load_lineage(catalog, ids):
    """Return recording categories and verified input digests for a pinned catalog."""
    catalog = Path(catalog)
    if catalog.is_dir():
        catalog = catalog / "acquisitions.csv"
    bindings = {}

    def read(path, digest):
        path = canonical_pc_reference(Path(path))
        data = checked(path, digest)
        if bindings.setdefault(str(path), digest) != digest:
            raise ValueError(f"Conflicting bindings for {path}")
        return data

    def document(path, digest):
        return json.loads(read(path, digest))

    def validate_clock(clock, rid):
        if (clock["recipe"] != "native-capture-clock-v1" or clock["reference_row"] <= 0
                or clock["alignment"]["status"] not in {"available", "partial"}):
            raise ValueError(f"{rid} lacks a supported post-startup clock")

    def ordinary_run(case, base, rid, index_entry):
        if index_entry and index_entry["evidence_type"] == "export from complete retained signal":
            run = document(case["run"], index_entry["pipeline_summary_sha256"])
        else:
            key, = (k for k in case["files"] if k.endswith("_pipeline_run.json"))
            run = document(base / key, case["files"][key])
        if (run["status"] != "complete" or run["active_recording_ids"] != [rid]
                or run["behavior_grid"] != "common-700hz-v1"
                or run["behavior_clock"] != "native-capture-clock-v1"
                or run["tracking_support_version"] != SUPPORT
                or run["assessment_status"]["mode"] != "observation_only"):
            raise ValueError(f"{rid} lacks a completed run with the selected clock and signal recipe")
        # The stimulus-timing stage binds the exact preprocessing summary. Its original
        # scratch path can have disappeared after compact publication.
        original, = (p for p in run["stimulus_timing"]["inputs"] if p.endswith("grid700_preprocessing_summary.json"))
        digest = run["stimulus_timing"]["inputs"][original]
        if index_entry and index_entry["evidence_type"] == "export from complete retained signal":
            path = Path(case["run"]).parent.parent / "Quality checks" / rid / Path(original).name
        else:
            candidates = [k for k, h in case["files"].items() if h == digest and k.endswith(Path(original).name)]
            path = base / candidates[0]
        validate_clock(document(path, digest)["capture_clock"], rid)
        day = run["generated_at_utc"][:10]
        if day not in {"2026-12-04", "2026-12-05", "2026-12-06"}:
            raise ValueError(f"{rid} unsupported processing date {day}")
        return f"routine {day}"

    rows = list(csv.DictReader(io.StringIO(read(catalog, catalog.parent.name).decode("utf-8-sig"))))
    by_id = {r["recording_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate acquisition in catalog")
    read(catalog.with_name("current-policy.json"), POLICY)
    shared_digest, = {r["current_rule_shared_evidence_sha256"] for r in rows}
    shared = document(catalog.with_name("current-rule-inputs.json"), shared_digest)
    for path, digest in shared.items():
        read(path, digest)
    categories = {}
    for rid in ids:
        row = by_id[rid]
        if (row["status"] != "passed and analyzed" or row["current_rule_eligible"].lower() != "true"
                or row["current_rule_signal_checks_complete"].lower() != "true"
                or row["policy_sha256"] != POLICY or row["current_rule_reasons"]):
            raise ValueError(f"{rid} lacks a passing current-policy assessment")
        evidence = json.loads(row["current_rule_evidence"])
        if (evidence[row["protocol_path"]] != row["protocol_sha256"]
                or evidence[row["receipt"]] != row["receipt_sha256"] or row["cs_bins"] not in evidence):
            raise ValueError(f"{rid} QC and figure inputs disagree")
        for path, digest in evidence.items():
            read(path, digest)
        receipt = Path(row["receipt"])
        if receipt.name == "manifest.sha256":
            raw = read(receipt, row["receipt_sha256"]).decode()
            files = {name: h for h, name in (line.split(None, 1) for line in raw.splitlines())}
            diag = document(receipt.with_name("diagnostic-summary.json"), files["diagnostic-summary.json"])
            check = document(row["routine_clock_check"], evidence[row["routine_clock_check"]])
            if (rid != "20221122_03" or check["recording_id"] != rid or check["rate_hz"] != 700
                    or check["native_clock"] != "native-capture-clock-v1" or check["reference_row"] <= 0
                    or diag["source_order_counts"]["Cycle"] != 94
                    or diag["classification"] != "diagnostic projection; production file-level alignment unavailable"):
                raise ValueError(f"{rid} incompatible clock-review evidence")
            categories[rid] = "diagnostic source-order clock"
            continue

        case = document(receipt, row["receipt_sha256"])
        base = receipt.parent
        entry = None
        if receipt.name == "verified-saved-inputs.json":
            entry, = (r for r in case["evidence_rows"] if r["recording_id"] == rid)
            manifest = document(entry["figure_inputs_manifest"], entry["figure_inputs_manifest_sha256"])
            if (manifest["recording_id"] != rid or manifest["tracking_support_version"] != SUPPORT
                    or manifest["files"][Path(row["cs_bins"]).name] != evidence[row["cs_bins"]]):
                raise ValueError(f"{rid} retained bins differ from the selected signal generation")
            receipt = Path(entry["case_receipt"])
            case = document(receipt, entry["case_receipt_sha256"])
            base = receipt.parent / "evidence-v1" if entry["evidence_type"] == "retained compact" else receipt.parent
        if case["recording_id"] != rid:
            raise ValueError(f"{rid} producer identity differs")
        if "generation_inputs" in case:
            measured = document(base / case["measurement_file"], case["files"][case["measurement_file"]])
            if (measured["generation_inputs"] != case["generation_inputs"] or measured["clock_sha256"] != case["clock_sha256"]
                    or measured["cs_bin_rows"] != 3760 or case["status"] != "verified" or case["primary_outputs"]):
                raise ValueError(f"{rid} inconsistent mapped measurement receipt")
            grid = document(base / "processed" / "Quality checks" / rid / "grid700_preprocessing_summary.json",
                            case["clock_sha256"])
            validate_clock(grid["capture_clock"], rid)
            categories[rid] = "mapped observational processing"
        else:
            categories[rid] = ordinary_run(case, base, rid, entry)
    return categories, bindings
