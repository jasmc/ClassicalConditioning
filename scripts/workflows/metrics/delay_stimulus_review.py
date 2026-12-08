"""Source-bound, observation-only stimulus and signal gates for the acquisition roster."""

import argparse
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

if __package__:
    from . import replay_stimulus_gates as gates
else:
    import replay_stimulus_gates as gates

QUEUE_SHA = "f6228bef920465f5ce302d85a540050b2b86367f9945e4e9622e9aa607a6fd63"
PHASE_SHA = "a2cfbbed54e13680b7b0bbb17cc15f1cfaafe11f53580a1fa77bdfa9486d14ae"
RETAINED_SHA = "3a75e5cefedb1e722064b5afa672783654904128682021bbca6b220f843d220d"
RETAINED_SOURCE_SHA = "76f3c374d333a627b7d0c127d797a1d8651e401eb5f656cadb222207e6c4f739"
CLOCK_CHECK_SHA = "17db7716ae7e1fb3444783b52a95f181419473e4fa0c2f3c4e7719b9fdc3aaf2"


def check_sources(row, sources):
    for kind in ("protocol", "camera", "tracking"):
        if sources[kind]["sha256"] != row[kind + "_sha256"]:
            raise ValueError(f"{row['recording_id']} {kind} source identity differs")


def window(ordinal, duration, supported, available, valid, moving):
    ms = Decimal(str(duration)) if duration not in ("", None) else None
    if ms is not None and (not ms.is_finite() or ms != ms.to_integral_value()):
        raise ValueError(f"Invalid measured US duration {duration!r}")
    return dict(ordinal=int(ordinal), duration_ms=int(ms) if ms is not None else None,
                onset=supported, available=int(available), valid=int(valid), moving=int(moving))


def normalize(p):
    w = _window_from_row(p)
    role = p.get("phase", p.get("role", p.get("kind")))
    if role:
        w["role"] = role
    return w


def _window_from_row(p):
    if "available_nodes" in p:
        return window(p.get("us", p.get("ordinal", p.get("us_ordinal"))), p["duration_ms"],
                      p.get("onset_status", p.get("onset")), p["available_nodes"], p["valid_nodes"], p["moving_nodes"])
    if "available" in p:
        onset = p.get("onset_status", "supported" if p["first_grid_id"] not in (None, "") else "unsupported")
        return window(p["ordinal"], p["duration_ms"], onset,
                      p["available"], p["valid"], p["moving"])
    valid = p["detector_valid_nodes_0_to_5s"]
    return window(p["us_ordinal"], p["logged_duration_ms"], p["alignment_status"],
                  3500 if p["window_status"] == "complete five-second tracking" else valid,
                  valid, p["moving_nodes_0_to_5s"])


def checked_product(path, expected, evidence):
    path = Path(path)
    data = gates.checked(path, expected)
    evidence[str(path)] = expected
    return data


def evidence_for(row, q, retained, retained_sources, gate_index, batch, evidence):
    """Authenticate and normalize per-US measurements and the two CS products."""
    rid = row["recording_id"]
    updates = {}
    if rid in gate_index:
        base = batch.parent / "stimulus-gate-cleared-20261205-v1/cases" / rid
        path = base / "verified.json"
        sha = gate_index[rid]
        pub = json.loads(checked_product(path, sha, evidence))
        if pub["recording_id"] != rid or pub["status"] != "verified" or (pub["cs_trial_rows"], pub["cs_bin_rows"]) != (
                94 * int(q["memberships"]), 3760):
            raise ValueError(f"{rid} invalid gate-cleared receipt")
        def member(name):
            file = base / name
            return checked_product(file, pub["files"][str(file.relative_to(base))], evidence)
        check_sources(row, json.loads(member("source-receipt.json")))
        table = "compact/stimulus-review.json"
        measurements = json.loads(member(table))
        for field, name in (("cs_results", "figure-cs-window-medians.parquet"), ("cs_bins", "figure-cs-one-second-bins.parquet")):
            key = "compact/" + name
            member(key)
            updates[field] = str(base / key)
        updates.update(receipt=str(path), receipt_sha256=sha, pulse_table=str(base / table))
        if [p["ordinal"] for p in measurements["train"]] != list(range(19, 65)) or measurements["terminal"]["ordinal"] != 79:
            raise ValueError(f"{rid} gate-cleared phase identities differ")
        extra = measurements["unsupported_cs_onsets"] + measurements["other_protocol_findings"]
        return list(map(normalize, measurements["train"] + [measurements["terminal"]])), updates, extra

    table = Path(row["pulse_table"]) if row.get("pulse_table") else None
    if table is None:
        return [], updates, []
    if rid in retained and table == Path(retained[rid][0]["pulse_table"]):
        records = retained[rid]
        if {p["protocol_sha256"] for p in records} != {q["protocol_sha256"]}:
            raise ValueError(f"{rid} retained measurements refer to a different source")
        hashes = {p["pulse_sha256"] for p in records}
        if len(hashes) != 1:
            raise ValueError(f"{rid} retained pulses refer to multiple sources")
        expected = hashes.pop()
        bound = retained_sources[rid]
        if (bound["pulse_sha256"] != expected or Path(bound["pulse_table"]) != table or
                any(bound[k + "_sha256"] != q[k + "_sha256"] for k in ("camera", "tracking", "protocol"))):
            raise ValueError(f"{rid} retained source triple differs from measured signal lineage")
        checked_product(table, expected, evidence)
        records = list(map(normalize, records))
    else:
        path = Path(row["receipt"])
        raw = checked_product(path, row["receipt_sha256"], evidence)
        if path.name == "manifest.sha256":
            entries = dict(line.split("  ", 1)[::-1] for line in raw.decode().splitlines() if line.strip())
            check_sources(row, json.loads(checked_product(path.parent / "source-receipt.json", entries["source-receipt.json"], evidence)))
            proof = json.loads(checked_product(row["routine_clock_check"], CLOCK_CHECK_SHA, evidence))
            if proof["recording_id"] != rid or proof["routine_and_resume"] != "complete" or proof["files"][str(table)] != entries[table.name]:
                raise ValueError(f"{rid} routine clock verification differs")
            data = checked_product(table, entries[table.name], evidence)
        else:
            pub = json.loads(raw)
            if (pub["recording_id"], pub["generation"], pub["status"], pub["primary_outputs"]) != (
                    rid, path.parent.parent.parent.name, "verified", False):
                raise ValueError(f"{rid} invalid publication")
            if "measurement_file" in pub:
                sources = json.loads(checked_product(path.parent / "source-receipt.json", pub["source_receipt_sha256"], evidence))
                if pub.get("acquisition_scope") == "diagnostic common ID prefix":
                    if rid not in {"20250716_05", "20250716_07"}:
                        raise ValueError(f"{rid} unrecognized diagnostic prefix")
                    lineage = json.loads(checked_product(path.parent / "prefix-lineage.json", pub["files"]["prefix-lineage.json"], evidence))
                    if lineage["recording_id"] != rid:
                        raise ValueError(f"{rid} diagnostic prefix uses different recording")
                    for kind in ("camera", "tracking"):
                        stream = lineage["streams"][kind]
                        if (stream["derived_sha256"] != sources[kind]["sha256"] or
                                stream["original_sha256"] != sources[kind]["original_sha256"]):
                            raise ValueError(f"{rid} {kind} prefix identity differs")
                    sources = {**sources, **{k: {"sha256": sources[k]["original_sha256"]} for k in ("camera", "tracking")}}
                check_sources(row, sources)
                if pub["phase_map_sha256"] != PHASE_SHA:
                    raise ValueError(f"{rid} source phase map differs")
            else:
                check_sources(row, pub["source_recovery"])
                verification = json.loads(checked_product(path.parent / pub["terminal_verification"],
                                                         pub["terminal_verification_sha256"], evidence))
                check_sources(row, verification["sources"])
                if verification["recording_id"] != rid or verification["generation"] != pub["generation"]:
                    raise ValueError(f"{rid} terminal signal belongs to a different publication")
            data = checked_product(table, pub["files"][str(table.relative_to(path.parent))], evidence)
            for field in ("cs_results", "cs_bins"):
                product = Path(row[field])
                checked_product(product, pub["files"][str(product.relative_to(path.parent))], evidence)
        records = gates.read_csv(data)
        if any(p.get("recording_id", rid) != rid for p in records):
            raise ValueError(f"{rid} cross-recording pulse rows")
        records = list(map(normalize, records))
        if path.name != "manifest.sha256" and "terminal_verification" in pub:
            pulse = next(p for p in records if p["ordinal"] == 79)
            measured = window(79, verification["duration_ms"], verification["onset_status"], verification["available_nodes"],
                              verification["valid_nodes"], verification["moving_nodes"])
            if any(measured[k] != pulse[k] for k in ("duration_ms", "onset", "valid", "moving")):
                raise ValueError(f"{rid} terminal table differs from the verified signal")
            pulse.update(measured)
    if row["cs_results"] == q["cs_trial_table"] and row["cs_results"]:
        if (row["receipt"], row["receipt_sha256"]) != (q["observational_receipt"], q["observational_receipt_sha256"]):
            raise ValueError(f"{rid} retained product receipt identity differs")
        for field, sha_field in (("cs_results", "cs_trial_table_sha256"), ("cs_bins", "cs_one_second_table_sha256")):
            checked_product(row[field], q[sha_field], evidence)
        checked_product(row["receipt"], row["receipt_sha256"], evidence)
    return records, updates, []


def describe(items):
    return ", ".join(f"{n} ({v} ms)" if v is not None else f"{n} (unknown)" for n, v in items)


def check_cs_products(row, files, events):
    """Verify each membership's trial window and the single set of 40 bins per CS."""
    rid = row["recording_id"]
    def table(key):
        path = Path(row[key])
        payload = io.BytesIO(gates.checked(path, files[str(path)]))
        return pd.read_csv(payload) if path.suffix == ".csv" else pd.read_parquet(payload)
    trials, bins = table("cs_results"), table("cs_bins")
    memberships = row["assignments"].split(" | ")
    endpoints = {"Delay": 9000, "3 s trace": 13000, "10 s trace": 20000}
    ordinals = set(events["CS"])
    unsupported = set()
    for frame in (trials, bins):
        if "recording_id" in frame and not frame.recording_id.eq(rid).all():
            raise ValueError(f"{rid} CS product contains a different acquisition")
        key = "source_ordinal" if "source_ordinal" in frame else "acquisition_cs"
        if not set(frame[key]) == ordinals:
            raise ValueError(f"{rid} CS product ordinal roster differs")
        if "onset_status" in frame:
            unsupported.update(int(i) for i in frame.loc[frame.onset_status != "supported", key])
    key = "source_ordinal" if "source_ordinal" in trials else "acquisition_cs"
    if "assay" in trials and "group" in trials:
        roles = trials.assay + " / " + trials.group
    elif len(memberships) == 1:
        roles = pd.Series(memberships[0], index=trials.index)
    else:
        raise ValueError(f"{rid} missing per-membership labels")
    if set(roles) != set(memberships):
        raise ValueError(f"{rid} product assignment differs")
    for role, part in trials.groupby(roles):
        target = endpoints[role.split(" / ")[0]]
        if len(part) != len(ordinals) or set(part[key]) != ordinals:
            raise ValueError(f"{rid} repeated or missing ordinal for {role}")
        if "response_end_ms" in part:
            if not part.response_end_ms.eq(target).all():
                raise ValueError(f"{rid} CS response window differs for {role}")
        elif rid == "20221122_03" and Path(row["receipt"]).name == "manifest.sha256":
            # The source-order diagnostic records measured duration in its coverage table.
            receipt = Path(row["receipt"])
            entries = dict(line.split("  ", 1)[::-1] for line in gates.checked(receipt, row["receipt_sha256"]).decode().splitlines())
            source = receipt.parent / "diagnostic-CS-all-US-train-and-terminal-coverage.csv"
            covered = pd.read_csv(io.BytesIO(checked_product(source, entries[source.name], files)))
            covered = covered[(covered.alignment == "CS") & (covered.metric_id == "tail_length_weighted_angular_l1")]
            if (not covered.recording_id.eq(rid).all() or len(covered) != len(ordinals) or
                    set(covered.source_ordinal) != ordinals or not covered.response_valid_duration_ms.eq(target).all()):
                raise ValueError(f"{rid} diagnostic CS window coverage differs")
        else:
            raise ValueError(f"{rid} CS product missing response window")
    bin_key = "source_ordinal" if "source_ordinal" in bins else "acquisition_cs"
    starts = bins["bin_start_ms"] if "bin_start_ms" in bins else bins["bin_start_s"] * 1000
    if (len(bins) != 40 * len(ordinals) or set(starts) != set(range(-20000, 20000, 1000)) or
            pd.DataFrame({"cs": bins[bin_key], "ms": starts}).duplicated().any()):
        raise ValueError(f"{rid} repeated or missing one-second CS cell")
    return sorted(unsupported)


def _evaluate_rows(rows, queue_folder, batch, *, delay_only):
    """Return a review dict; never mutate caller rows or write a publication."""
    folder, batch = Path(queue_folder), Path(batch)
    evidence = {}
    def load_csv(name, sha):
        return gates.read_csv(checked_product(folder / name, sha, evidence))
    roster = {x["recording_id"]: x for x in load_csv("fish-review-queue.csv", QUEUE_SHA)
              if not delay_only or x["assignments"] in {"Delay / Delay", "Delay / Control"}}
    mapped = json.loads(checked_product(folder / "phase-resolution-v1/resolved-phases.json", PHASE_SHA, evidence))["recordings"]
    retained = defaultdict(list)
    audit_path = folder.parent / "terminal-rule-audit-20261205/terminal-by-acquisition.csv"
    retained_sources = {r["recording_id"]: r for r in gates.read_csv(
        checked_product(audit_path, RETAINED_SOURCE_SHA, evidence))}
    for pulse in load_csv("retained-pulse-replay.csv", RETAINED_SHA):
        retained[pulse["recording_id"]].append(pulse)
    index_path = batch.parent / "stimulus-gate-cleared-20261205-v1/verified-index.json"
    index_data = index_path.read_bytes()
    evidence[str(index_path)] = gates.digest(index_data)
    index = json.loads(index_data)["recordings"]
    rows = list(rows.values() if isinstance(rows, dict) else rows)
    cases = {}
    for row in rows:
        rid = row["recording_id"]
        if rid not in roster:
            continue
        q = roster[rid]
        mapping = mapped.get(rid)
        if rid in cases or row["assignments"] != q["assignments"] or any(
                row[k+"_sha256"] != q[k+"_sha256"] for k in ("protocol", "camera", "tracking")):
            raise ValueError(f"{rid} duplicate or mismatched roster identity")
        files = {}
        raw = checked_product(q["protocol_path"], q["protocol_sha256"], files)
        events = gates.measurements(raw)
        uncertain = []
        for kind, by_ordinal in events.items():
            for n, edges in by_ordinal.items():
                # Epoch zero is a missing-edge sentinel in the selected logs.
                by_ordinal[n] = tuple(value if value and value > 0 else None for value in edges)
                uncertain.extend([kind, n, field] for field, value in zip(("Beg", "End"), by_ordinal[n]) if value is None)
        expected_schedule = (mapping["full_log_cs"], mapping["full_log_us"]) if mapping else (94, 79)
        if (len(events["CS"]), len(events["US"])) != expected_schedule or (mapping and mapping["protocol_sha256"] != q["protocol_sha256"]):
            raise ValueError(f"{rid} unexpected schedule or phase-map identity")
        memberships = q["assignments"].split(" | ")
        roles = {value.split(" / ")[-1] for value in memberships}
        if len(roles) != 1 or len(set(memberships)) != int(q["memberships"]) or int(row["memberships"]) != int(q["memberships"]):
            raise ValueError(f"{rid} conflicting or duplicate assignment")
        flags = gates.timing_findings(q, mapping, events)
        train = mapping["train_us"] if mapping else list(range(19, 65))
        terminal = mapping["terminal_us"] if mapping else 79
        records, updates, extra = evidence_for(row, q, retained, retained_sources, index, batch, files)
        reasons = []
        advisories = {}
        if flags.get("short_us"):
            advisories["short_us"] = flags["short_us"]
        if q["priming_edge_limitations"]:
            advisories["priming_support"] = q["priming_edge_limitations"]
        if uncertain:
            advisories["uncertain_edges"] = uncertain
        for kind, ordinal, field in uncertain:
            if not (kind == "US" and ordinal < min(train) or kind == "CS" and ordinal <= 4):
                reasons.append(f"Uncertain {kind} {ordinal} {field}")
        for key, label in (("cs", "CS duration"), ("train_us", "Training US duration"), ("terminal", "Terminal duration")):
            issues = flags.get(key, [])
            if key == "cs":
                if any(n <= 4 for n, _ in issues):
                    advisories["priming_cs"] = [p for p in issues if p[0] <= 4]
                issues = [p for p in issues if p[0] > 4]
            if key == "terminal" and terminal is None:
                reasons.append("Terminal viability pulse absent from selected log")
            elif issues:
                reasons.append(label + ": " + describe(issues))
        if flags.get("pair_gap"):
            reasons.append("Conditioned pairing gap: " + ", ".join(
                f"CS {c}/US {u} ({gap} ms; expected {target} ms)" for c, u, gap, target in flags["pair_gap"]))
        if mapping and mapping.get("historical_discard", "").endswith("standard pre-training exposure unresolved"):
            reasons.append("Conflicting pretraining exposure in corrected log: prolonged CS 5–8 and early reinforcers")
        reasons.extend(str(issue) for issue in extra)
        reasons.extend(value for value in (q["clock_issue"], q["explicit_author_hold"], q["other_edge_limitations"]) if value)
        by_us = {p["ordinal"]: p for p in records}
        expected_us = set(train) | ({terminal} if terminal is not None else set())
        if records and (len(by_us) != len(records) or set(by_us) != expected_us):
            raise ValueError(f"{rid} measured US roster differs from phase map")
        bad = []
        for n, p in by_us.items():
            if "role" in p and p["role"].lower() not in ({"terminal", "terminal check"} if n == terminal else {"train"}):
                raise ValueError(f"{rid} measured US {n} has conflicting role {p['role']}")
            beg, end = events["US"][n]
            duration = end - beg if beg is not None and end is not None and end > beg else None
            if duration != p["duration_ms"]:
                raise ValueError(f"{rid} US {n} measured and logged durations differ")
            if p["onset"] != "supported" or p["available"] != 3500 or p["valid"] != 3500 or not 0 < p["moving"] <= p["valid"]:
                bad.append(n)
        if bad:
            reasons.append("Unsupported, incomplete or quiet US windows: " + ", ".join(map(str, bad)))
        reasons = list(dict.fromkeys(reasons))
        ok_terminal = terminal in by_us and terminal not in bad and not flags.get("terminal")
        merged = row | updates
        if records and any(merged.get(k) and str(merged[k]) not in files for k in ("cs_results", "cs_bins", "receipt")):
            raise ValueError(f"{rid} product or receipt missing authenticated evidence")
        if records and merged.get("cs_results") and merged.get("cs_bins"):
            unsupported_cs = check_cs_products(merged, files, events)
            if any(n <= 4 for n in unsupported_cs):
                advisories["priming_cs_onsets"] = [n for n in unsupported_cs if n <= 4]
            if any(n > 4 for n in unsupported_cs):
                flags["unsupported_cs_onsets"] = [n for n in unsupported_cs if n > 4]
                reasons.append("Unsupported CS onsets: " + ", ".join(map(str, flags["unsupported_cs_onsets"])))
        if records:
            status = "checks complete, flagged" if reasons else "passed and analyzed" if merged["cs_results"] and merged["cs_bins"] else "awaiting CS products"
        elif row["status"] in {"clock or camera review", "processing error", "processing", "protocol review"}:
            status = row["status"]
        else:
            status = "awaiting signal checks"
        if row.get("execution_error") and not records:
            status = "processing error"
        training = (f"{len(train)} Train windows checked; {sum(n in train for n in bad)} with signal flags"
                    if records else f"{len(train)} identified Train windows; signal pending")
        terminal_label = ("terminal pulse absent from selected log" if terminal is None else
                          "terminal pass" if ok_terminal else "terminal unresolved" if records or flags.get("terminal")
                          else f"US {terminal} identified; signal pending")
        cases[rid] = dict(status=status, eligible=status == "passed and analyzed", review_reason=" | ".join(reasons),
                          training_check=training, terminal_check=terminal_label, train_duration_flags=describe(flags.get("train_us", [])),
                          flags=flags, advisories=advisories, uncertain_edges=uncertain, signal_flags=bad, evidence=files,
                          signal_checks_complete=bool(records), whole_fish_decision=row["whole_fish_decision"],
                          signal_scope=("diagnostic common ID prefix" if records and rid in {"20250716_05", "20250716_07"}
                                        else "identified US windows" if records else "awaiting measured windows"),
                          **{k: merged.get(k, "") for k in ("pulse_table", "cs_results", "cs_bins", "receipt", "receipt_sha256")})
    if len(cases) != (94 if delay_only else 361) or cases.keys() != roster.keys():
        raise ValueError("Incomplete acquisition roster")
    return dict(cases=cases, counts=dict(Counter(v["status"] for v in cases.values())), policy=asdict(gates.POLICY), evidence=evidence)


def evaluate_delay_rows(rows, queue_folder, batch):
    """Reassess the 94 unique Delay acquisitions with current rules."""
    return _evaluate_rows(rows, queue_folder, batch, delay_only=True)


def evaluate_cohort_rows(rows, queue_folder, batch):
    """Reassess all 361 unique acquisitions; shared controls retain both memberships."""
    return _evaluate_rows(rows, queue_folder, batch, delay_only=False)


def evaluate_delay_stimulus_review(snapshot, queue_folder, batch):
    snapshot = Path(snapshot)
    rows = gates.read_csv(gates.checked(snapshot / "acquisitions.csv", snapshot.name))
    return evaluate_delay_rows(rows, queue_folder, batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "queue_folder", "batch"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit = evaluate_delay_stimulus_review(args.snapshot, args.queue_folder, args.batch)
    print(json.dumps(audit["counts"], indent=2))
