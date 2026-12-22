"""Reconcile per-acquisition evidence for the December observation-only run."""

import argparse
import csv
import hashlib
import io
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from html import escape
from pathlib import Path
from uuid import uuid4

from classical_conditioning.pc_working_storage import canonical_pc_reference


QUEUE_SHA = "f6228bef920465f5ce302d85a540050b2b86367f9945e4e9622e9aa607a6fd63"
QUEUE = Path("F:/Analysis + Paper/Processed Data/behavioral-reanalysis-review-20261204/training-first-20261205")
GEN = Path("F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis")
DEFAULT_OUTPUT = GEN / "cohort-observation-review-20261205-v1"
PHASE_SHA = "a2cfbbed54e13680b7b0bbb17cc15f1cfaafe11f53580a1fa77bdfa9486d14ae"


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def checked(path, expected):
    data = canonical_pc_reference(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence identity changed: {path}")
    return data


def log_review(row, data):
    lines = [line.split() for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    header = lines.pop(0)
    if header != ["Type", "Beg", "End"]:
        raise ValueError(f"Unexpected protocol header {header}")
    pulses = []
    n_cs = 0
    for kind, beg, end in lines:
        if kind == "Reinforcer":
            pulses.append(Decimal(end) - Decimal(beg))
        elif kind == "Cycle":
            n_cs += 1
    item = dict(logged_cs=n_cs, logged_us=len(pulses), train_duration_flags="", terminal_logged_ms="")
    if row["schedule"] == "standard 94 CS/79 US":
        if (n_cs, len(pulses)) != (94, 79):
            raise ValueError("Selected source differs from expected standard schedule")
        flags = [f"{i} ({format(pulses[i-1], 'f')} ms)" for i in range(19, 65)
                 if not 90 <= pulses[i-1] <= 110]
        item.update(train_duration_flags=", ".join(flags), terminal_logged_ms=str(pulses[-1]))
    return item


def baseline():
    rows = csv_rows(checked(QUEUE / "fish-review-queue.csv", QUEUE_SHA))
    if len({r["recording_id"] for r in rows}) != len(rows) or len(rows) != 361:
        raise ValueError("Baseline acquisition inventory is incomplete")
    result = []
    for r in rows:
        rid = r["recording_id"]
        row = dict(recording_id=rid, assignments=r["assignments"], memberships=r["memberships"],
                   protocol_path=r["protocol_path"], protocol_sha256=r["protocol_sha256"],
                   camera_sha256=r["camera_sha256"], tracking_sha256=r["tracking_sha256"],
                   schedule=r["schedule"], historical_panel=r["historical_panel_status"],
                   historical_disposition=r["historical_discard"],
                   explicit_author_hold=r["explicit_author_hold"], clock_issue=r["clock_issue"],
                   logged_cs="", logged_us="", train_duration_flags="",
                   terminal_logged_ms="", whole_fish_decision=r["whole_fish_decision"],
                   training_check=r["train_response_evidence"], terminal_check=r["terminal_status"],
                   cs_results=r["cs_trial_table"], cs_bins=r["cs_one_second_table"],
                   receipt=r["observational_receipt"], receipt_sha256=r["observational_receipt_sha256"],
                   train_trace="", pulse_table="", execution_error="", phase_evidence="", source_note="",
                   routine_clock_check="",
                   terminal_trace=r["terminal_trace"], review_reason="", status="awaiting signal checks")
        reasons = []
        try:
            row.update(log_review(r, checked(Path(r["protocol_path"]), r["protocol_sha256"])))
        except (ValueError, OSError, ArithmeticError, UnicodeError) as error:
            reasons.append(f"Selected log requires review: {error}")
        if r["explicit_author_hold"]:
            reasons.append(r["explicit_author_hold"])
        if r["clock_issue"]:
            reasons.append(r["clock_issue"])
        if row["train_duration_flags"]:
            reasons.append("Training US duration: " + row["train_duration_flags"])
        if row["terminal_logged_ms"] and Decimal(row["terminal_logged_ms"]) <= 400:
            reasons.append("Terminal duration at or below 400 ms")
        if r["train_quiet_ordinals"]:
            reasons.append("No detected movement at training US " + r["train_quiet_ordinals"])
        if r["train_missing_ordinals"]:
            reasons.append("Incomplete training window at US " + r["train_missing_ordinals"])
        if r["queue"] == "review retained evidence":
            row["status"] = "checks complete, flagged"
        elif r["clean_evidence"] == "True":
            row["status"] = "passed and analyzed"
        elif r["queue"].startswith("scoped diagnostic"):
            row["status"] = "passed and analyzed, diagnostic"
            proof = DEFAULT_OUTPUT / "20221122_03-routine-check.json"
            if rid == "20221122_03" and proof.is_file():
                checked(proof, "17db7716ae7e1fb3444783b52a95f181419473e4fa0c2f3c4e7719b9fdc3aaf2")
                row.update(status="passed and analyzed", routine_clock_check=str(proof),
                           pulse_table=r["train_replay"],
                           terminal_check="terminal pass; 498 ms, 3500 valid nodes, 1190 moving")
        elif r["clock_issue"]:
            row["status"] = "clock or camera review"
        elif r["explicit_author_hold"]:
            row["status"] = "protocol review"
        elif r["schedule"] != "standard 94 CS/79 US":
            row["status"] = "phase mapping in progress"
        row["review_reason"] = " | ".join(reasons)
        result.append(row)
    lookup = {r["recording_id"]: r for r in result}
    old_pulses = checked(QUEUE / "retained-pulse-replay.csv",
                         "3a75e5cefedb1e722064b5afa672783654904128682021bbca6b220f843d220d")
    for pulse in csv_rows(old_pulses):
        row = lookup[pulse["recording_id"]]
        row["pulse_table"] = pulse["pulse_table"]
        if pulse["phase"] == "Train" and pulse["reasons"] and not row["train_trace"]:
            row["train_trace"] = pulse["trace"]
    return result


def apply_phase_maps(rows):
    source = QUEUE / "phase-resolution-v1/resolved-phases.json"
    records = json.loads(checked(source, PHASE_SHA))["recordings"]
    for row in rows:
        rid = row["recording_id"]
        if rid not in records:
            continue
        mapped = records[rid]
        if mapped["protocol_sha256"] != row["protocol_sha256"]:
            raise ValueError(f"{rid} phase map uses a different log")
        flags = set(mapped["train_duration_warning_us"])
        warnings = [f"{e['us']} ({e['duration_ms']} ms)" for e in mapped["exposures"] if e["us"] in flags]
        reasons = [row["review_reason"]] if row["review_reason"] else []
        if warnings:
            row["train_duration_flags"] = ", ".join(warnings)
            reasons.append("Training US duration: " + row["train_duration_flags"])
        if mapped["offset_only_candidates"]:
            reasons.extend(f"CS {item['cs']}, US {item['us']}: review pairing relative to onset and offset"
                           for item in mapped["offset_only_candidates"])
        row["schedule"] = mapped["family"]
        row["phase_evidence"] = str(source)
        row["source_note"] = " | ".join(mapped["source_notes"] + mapped["holds"])
        row["terminal_logged_ms"] = mapped["terminal_duration_ms"]
        if row["status"] == "phase mapping in progress":
            row["status"] = "awaiting signal checks"
        row["training_check"] = f"{len(mapped['train_us'])} identified Train onsets; signal pending"
        if mapped.get("retained_train_signal"):
            signal = mapped["retained_train_signal"]
            row["training_check"] = (f"{signal['replayed']} windows replayed; "
                                     f"{len(signal['incomplete'])} incomplete, {len(signal['clean_quiet'])} quiet")
            row["train_trace"] = signal["file"]
        if mapped["open_train_us"]:
            reasons.append("Training US onset without a valid end: " + ", ".join(map(str, mapped["open_train_us"])))
        if mapped["terminal_us"] is None:
            row["terminal_check"] = "terminal pulse absent from selected log"
        else:
            row["terminal_check"] = f"US {mapped['terminal_us']} identified; signal pending"
        row["review_reason"] = " | ".join(reasons)
    return records


def verify_standard(row, case):
    rid = row["recording_id"]
    receipt = case / "qc-receipt.json"
    raw = receipt.read_bytes()
    pub = json.loads(raw)
    if (pub["recording_id"], pub["status"], pub["primary_outputs"]) != (rid, "verified", False):
        raise ValueError(f"{rid} invalid observation receipt")
    if pub["generation"] != case.parent.parent.name:
        raise ValueError(f"{rid} publication belongs to another generation")
    terminal = case / pub["terminal_verification"]
    t = json.loads(checked(terminal, pub["terminal_verification_sha256"]))
    if t["policy"] != "terminal-logged-gt400-onset-supported-valid3500-moving-v1":
        raise ValueError(f"{rid} unrecognized terminal verifier")
    if t["recording_id"] != rid or any(t["sources"][k]["sha256"] != row[k+"_sha256"]
                                      for k in ("camera", "tracking", "protocol")):
        raise ValueError(f"{rid} terminal source differs")
    source = terminal.parent
    table = source / "pulse-review/pulse-review.csv"
    pulses = csv_rows(checked(table, pub["pulse_replay_sha256"]))
    train = [p for p in pulses if p["phase"] == "Train"]
    if sorted(int(p["us_ordinal"]) for p in train) != list(range(19, 65)):
        raise ValueError(f"{rid} incomplete standard Train evidence")
    reasons = [row["review_reason"]] if row["review_reason"] else []
    issues = []
    timing_flags = []
    flagged_trace = None
    for pulse in train:
        if pulse["recording_id"] != rid:
            raise ValueError(f"{rid} mixed recording in pulse replay")
        n = int(pulse["us_ordinal"])
        valid = int(pulse["detector_valid_nodes_0_to_5s"])
        moving = int(pulse["moving_nodes_0_to_5s"])
        if pulse["alignment_status"] != "supported" or valid != 3500 or not 0 < moving <= valid:
            issues.append(f"US {n} ({pulse['alignment_status']}, {valid} valid, {moving} moving)")
            flagged_trace = flagged_trace or pulse["image"]
        if not 90 <= int(pulse["logged_duration_ms"]) <= 110:
            flagged_trace = flagged_trace or pulse["image"]
            timing_flags.append(f"{n} ({int(pulse['logged_duration_ms'])} ms)")
    if ", ".join(timing_flags) != row["train_duration_flags"]:
        raise ValueError(f"{rid} logged and replayed training duration disagree")
    if issues:
        reasons.append("Training signal: " + ", ".join(issues))
    terminal_pass = (t["duration_ms"] > 400 and t["onset_status"] == "supported"
                     and t["available_nodes"] == t["valid_nodes"] == 3500 and 0 < t["moving_nodes"] <= 3500)
    if terminal_pass != (t["terminal_status"] == "terminal pass"):
        raise ValueError(f"{rid} terminal verifier and measured evidence disagree")
    if not terminal_pass:
        reasons.append(t["terminal_status"])
    trials = source / "compact/figure-cs-window-medians.parquet"
    bins = source / "compact/figure-cs-one-second-bins.parquet"
    for path in (trials, bins):
        checked(path, pub["files"][str(path.relative_to(case))])
    if t["figure_replay"]["trial_rows"] != 94 * int(row["memberships"]) or t["figure_replay"]["bin_rows"] != 3760:
        raise ValueError(f"{rid} incomplete standard CS products")
    return dict(training_check=f"{len(train)} Train windows checked; {len(issues)} with signal flags",
                terminal_check=t["terminal_status"], terminal_trace=str(source / t["trace"]),
                train_trace=str(table.parent / flagged_trace) if flagged_trace else "", pulse_table=str(table),
                cs_results=str(trials), cs_bins=str(bins), receipt=str(receipt),
                receipt_sha256=hashlib.sha256(raw).hexdigest(),
                review_reason=" | ".join(reasons),
                status="checks complete, flagged" if reasons else "passed and analyzed")


def verify_mapped(row, case, mapping, expected_sha):
    rid = row["recording_id"]
    receipt = case / "qc-receipt.json"
    pub = json.loads(checked(receipt, expected_sha))
    if (pub["generation"], pub["recording_id"], pub["status"], pub["primary_outputs"], pub["phase_map_sha256"]) != (
            case.parent.parent.name, rid, "verified", False, PHASE_SHA):
        raise ValueError(f"{rid} invalid mapped observation receipt")
    sources = json.loads(checked(case / "source-receipt.json", pub["source_receipt_sha256"]))
    source_key = "sha256"
    if pub.get("acquisition_scope") == "diagnostic common ID prefix":
        if rid not in {"20250716_05", "20250716_07"}:
            raise ValueError(f"{rid} unexpected acquisition prefix")
        lineage = json.loads(checked(case / "prefix-lineage.json", pub["files"]["prefix-lineage.json"]))
        for kind in ("camera", "tracking"):
            record = lineage["streams"][kind]
            if (record["derived_sha256"] != sources[kind]["sha256"] or
                    record["original_sha256"] != row[kind+"_sha256"]):
                raise ValueError(f"{rid} {kind} prefix lineage differs")
        source_key = "original_sha256"
    if any(sources[k][source_key] != row[k+"_sha256"] for k in ("camera", "tracking", "protocol")):
        raise ValueError(f"{rid} mapped observation uses different sources")
    source = (case / pub["measurement_file"]).parent
    table = source / "us-response-review.csv"
    trials = source / "cs-trial-medians.parquet"
    bins = source / "cs-one-second-bins.parquet"
    for path in (trials, bins, case / pub["measurement_file"]):
        checked(path, pub["files"][str(path.relative_to(case))])
    pulses = csv_rows(checked(table, pub["files"][str(table.relative_to(case))]))
    train = [p for p in pulses if p["role"] == "Train"]
    terminal = [p for p in pulses if p["role"] == "terminal"]
    expected_terminal = [] if mapping["terminal_us"] is None else [mapping["terminal_us"]]
    if ([int(p["us"]) for p in train] != mapping["train_us"]
            or [int(p["us"]) for p in terminal] != expected_terminal
            or any(p["recording_id"] != rid for p in pulses)):
        raise ValueError(f"{rid} measured US identities differ from the selected phase map")
    if pub["cs_trial_rows"] != int(row["logged_cs"]) * int(row["memberships"]) or pub["cs_bin_rows"] != 40 * int(row["logged_cs"]):
        raise ValueError(f"{rid} incomplete mapped CS results")
    reasons = [row["review_reason"]] if row["review_reason"] else []
    bad_signal = []
    flag_trace = None
    for p in train:
        valid = int(p["valid_nodes"])
        moving = int(p["moving_nodes"])
        if p["onset_status"] != "supported" or int(p["available_nodes"]) != 3500 or valid != 3500 or not 0 < moving <= valid:
            bad_signal.append(f"US {p['us']} ({p['onset_status']}, {valid} valid, {moving} moving)")
        if p["reasons"]:
            flag_trace = flag_trace or p["trace"]
    if bad_signal:
        reasons.append("Training signal: " + ", ".join(bad_signal))
    if terminal and terminal[0]["reasons"]:
        reasons.append("Terminal: " + terminal[0]["reasons"])
    return dict(training_check=f"{len(train)} Train windows checked; {len(bad_signal)} with signal flags",
                terminal_check=pub["terminal_status"], terminal_trace=str(source / terminal[0]["trace"]) if terminal else "",
                train_trace=str(source / flag_trace) if flag_trace else "", pulse_table=str(table),
                cs_results=str(trials), cs_bins=str(bins),
                receipt=str(receipt), receipt_sha256=expected_sha, review_reason=" | ".join(reasons),
                status="checks complete, flagged" if reasons else "passed and analyzed")


def live_rows(original, batch, cache, maps):
    rows = [r.copy() for r in original]
    status_path = batch / "progress.json"
    progress = json.loads(status_path.read_bytes()) if status_path.is_file() else {}
    other = batch.parent / "nonstandard-observation-20261205-v1"
    other_state = other / "progress.json"
    mapped_progress = json.loads(other_state.read_bytes()) if other_state.is_file() else {}
    for row in rows:
        rid = row["recording_id"]
        if rid in maps:
            evidence = mapped_progress.get("recordings", {}).get(rid, {})
            if evidence.get("status") == "verified":
                key = (rid, evidence["receipt_sha256"])
                if key not in cache:
                    cache[key] = verify_mapped(row, other / "cases" / rid, maps[rid], key[1])
                row.update(cache[key])
            elif mapped_progress.get("active") == rid:
                row["status"] = "processing"
            elif evidence.get("status") == "execution failure":
                row["status"] = "processing error"
                row["execution_error"] = evidence["failure"]
            continue
        case = batch / "cases" / rid
        receipt = case / "qc-receipt.json"
        if receipt.is_file():
            fingerprint = hashlib.sha256(receipt.read_bytes()).digest()
            if (rid, fingerprint) not in cache:
                cache[rid, fingerprint] = verify_standard(row, case)
            row.update(cache[rid, fingerprint])
        elif rid in progress.get("running", []):
            row["status"] = "processing"
        else:
            failure = progress.get("results", {}).get(rid)
            if isinstance(failure, dict):
                row["status"] = "processing error"
                row["execution_error"] = failure["receipt"]
    if mapped_progress.get("scope") == "Delay only" and (batch / "released-delay.json").exists():
        for row in rows:
            if not row["assignments"].startswith("Delay /") and row["status"] == "awaiting signal checks":
                row["status"] = "deferred, Delay-only priority"
    return rows


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def current_delay_review(rows, batch, *, all_candidates=False):
    if __package__:
        from . import delay_stimulus_review as stimulus_review
    else:
        import delay_stimulus_review as stimulus_review

    evaluate = stimulus_review.evaluate_cohort_rows if all_candidates else stimulus_review.evaluate_delay_rows
    review = evaluate(rows, QUEUE, batch)
    if all_candidates and set(review["cases"]) != {r["recording_id"] for r in rows}:
        raise ValueError("Current policy did not cover the complete acquisition roster")
    policy_sha = hashlib.sha256(canonical_json(review["policy"])).hexdigest()
    inputs_sha = hashlib.sha256(canonical_json(review["evidence"])).hexdigest()
    fields = ("status", "review_reason", "training_check", "terminal_check", "train_duration_flags",
              "pulse_table", "cs_results", "cs_bins", "receipt", "receipt_sha256")
    for row in rows:
        case = review["cases"].get(row["recording_id"])
        row.update(current_rule_eligible="false", policy_sha256="", current_rule_advisories="{}",
                   current_rule_evidence="{}", current_rule_reasons="", current_rule_flags="{}",
                   current_rule_signal_checks_complete="", current_rule_shared_evidence_sha256="",
                   previous_review=json.dumps({field: row[field] for field in fields}, ensure_ascii=False))
        if case is None:
            if row["assignments"] in {"Delay / Delay", "Delay / Control"}:
                raise ValueError(f"{row['recording_id']} is missing from the current Delay rule")
            continue
        if (case["whole_fish_decision"] != row["whole_fish_decision"]
                or not isinstance(case["eligible"], bool)
                or case["eligible"] != (case["status"] == "passed and analyzed")):
            raise ValueError(f"{row['recording_id']} has conflicting current-rule or whole-fish status")
        row.update({field: case[field] for field in fields})
        row.update(current_rule_eligible=str(case["eligible"]).lower(), policy_sha256=policy_sha,
                   current_rule_advisories=canonical_json(case["advisories"]).decode("utf-8"),
                   current_rule_evidence=canonical_json(case["evidence"]).decode("utf-8"),
                   current_rule_reasons=case["review_reason"],
                   current_rule_flags=canonical_json(case["flags"]).decode("utf-8"),
                   current_rule_signal_checks_complete=str(case["signal_checks_complete"]).lower(),
                   current_rule_shared_evidence_sha256=inputs_sha)
    return review


def csv_bytes(rows, fieldnames=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames if fieldnames is not None else list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def publish(path, data):
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    pending.write_bytes(data)
    os.replace(pending, path)


def retain_snapshot_file(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing snapshot file differs: {path}")
        return
    publish(path, payload)


def write_report(rows, output, current):
    table = csv_bytes(rows)
    version = hashlib.sha256(table).hexdigest()
    folder = output / "snapshots" / version
    folder.mkdir(parents=True, exist_ok=True)
    retain_snapshot_file(folder / "acquisitions.csv", table)
    review = [r for r in rows if r["review_reason"]]
    retain_snapshot_file(folder / "flagged.csv", csv_bytes(review, list(rows[0])))
    counts = dict(sorted(Counter(r["status"] for r in rows).items()))
    policy_data = canonical_json(current["policy"])
    inputs_data = canonical_json(current["evidence"])
    retain_snapshot_file(folder / "current-policy.json", policy_data)
    retain_snapshot_file(folder / "current-rule-inputs.json", inputs_data)
    summary = dict(acquisitions=len(rows), memberships=sum(int(r["memberships"]) for r in rows),
                   flagged=len(review), by_status=counts, acquisitions_sha256=version,
                   current_rule_acquisitions=len(current["cases"]), current_rule_by_status=current["counts"],
                   current_rule_eligible=sum(r["current_rule_eligible"] == "true" for r in rows),
                   delay_current_rule_by_status=dict(Counter(r["status"] for r in rows if r["assignments"].startswith("Delay /"))),
                   delay_current_rule_eligible=sum(r["current_rule_eligible"] == "true" and r["assignments"].startswith("Delay /") for r in rows),
                   policy_sha256=hashlib.sha256(policy_data).hexdigest(),
                   current_rule_inputs_sha256=hashlib.sha256(inputs_data).hexdigest())
    retain_snapshot_file(folder / "summary.json", json.dumps(summary, indent=2).encode())
    prefix = "snapshots/" + version
    counts_html = "".join(f"<li>{escape(k)} &ensp;<b>{v}</b></li>" for k, v in counts.items())
    items = []
    for r in review:
        evidence = []
        for field, label in (("protocol_path", "Stimulus log"), ("train_trace", "Flagged training trace"),
                             ("pulse_table", "All measured pulses"),
                             ("terminal_trace", "Terminal trace"),
                             ("receipt", "Receipt")):
            path = Path(r[field])
            if r[field] and path.is_absolute():
                evidence.append(f'<a href="{escape(canonical_pc_reference(path).as_uri(), quote=True)}">{label}</a>')
        measured = "yes" if r["status"] == "checks complete, flagged" else "no"
        items.append(f'<details data-measured="{measured}"><summary>{escape(r["recording_id"])} · {escape(r["assignments"])}</summary>'
                     f'<p>{escape(r["review_reason"])}</p><p>{escape(r["status"])}. '
                     + " · ".join(evidence) + "</p></details>")
    page = f"""<!doctype html><meta charset="utf-8"><title>Fish for review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{max-width:62rem;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#172d32}}
details{{border-top:1px solid #ccd8d8;padding:.5rem 0}}summary{{cursor:pointer}}a{{color:#065e64}}</style>
<h1>Behavioral analysis and deferred fish review</h1>
<p>{len(rows)} acquisitions across {summary["memberships"]} assay memberships.
Whole-fish inclusion remains pending.</p><ul>{counts_html}</ul>
<p><a href="{prefix}/acquisitions.csv">All acquisitions</a> ·
<a href="{prefix}/flagged.csv">Flagged fish</a> ·
<a href="{prefix}/current-policy.json">Current stimulus policy</a> ·
<a href="../delay-pooled-observations-20261205-v1/index.html">Pooled Delay results</a></p>
<p>{summary["current_rule_eligible"]} of {summary["current_rule_acquisitions"]} reviewed acquisitions
pass the current observational rule, including {summary["delay_current_rule_eligible"]} Delay acquisitions.
Nominal 100 ms training pulses use 75–125 ms inclusive, the terminal pulse must exceed 475 ms, and the signal checks
measure movement and detector coverage in the five seconds after logged onset. CS duration and paired
timing are checked separately. Short-US and priming advisories are recorded in the catalog.
Each recording appears once. Shared controls retain both Trace assay memberships.</p><h2>{len(review)} fish with a review reason</h2>
<p><label for="filter">Find a fish, assay or review reason</label><br>
<input type="search" id="filter" style="width:min(100%,30rem);font:inherit;padding:.35rem"></p>
<label for="stage">Show</label> <select id="stage"><option value="">All flagged fish</option>
<option value="yes">Completed signal review</option><option value="no">Signal review outstanding</option></select>
<div id="fish">{''.join(items)}</div><script>
function filterFish(){{
  const search=document.getElementById('filter').value.trim().toLowerCase();
  const stage=document.getElementById('stage').value;
  for(const fish of document.querySelectorAll('#fish details')){{
    fish.hidden=(stage && fish.dataset.measured!==stage) || !fish.textContent.toLowerCase().includes(search);
  }}
}}
document.getElementById('filter').addEventListener('input',filterFish);
document.getElementById('stage').addEventListener('change',filterFish);
</script>"""
    publish(output / "index.html", page.encode())
    return summary


@contextmanager
def watch_lock(output):
    import msvcrt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "catalog-watcher.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def watch_reports(args):
    starting = baseline()
    phase_maps = apply_phase_maps(starting)
    verified = {}
    last = None
    while True:
        rows = live_rows(starting, args.batch, verified, phase_maps)
        current = current_delay_review(rows, args.batch, all_candidates=args.all_candidates)
        digest = hashlib.sha256(csv_bytes(rows)).digest()
        if last != digest:
            print(json.dumps(write_report(rows, args.output, current)), flush=True)
            last = digest
        if not args.watch:
            return
        state = json.loads((args.batch / "progress.json").read_bytes())
        delay_release = args.batch / "released-delay.json"
        if args.all_candidates:
            if all(row["status"] in {"passed and analyzed", "checks complete, flagged","clock or camera review",
                                     "protocol review","source review"} for row in rows):
                return
        elif delay_release.exists():
            pointer = json.loads(delay_release.read_bytes())
            expected = json.loads(checked(args.batch / "releases" / pointer["release"], pointer["sha256"]))["entries"]
            if not state["running"] and all(
                (args.batch / "cases" / rid / "qc-receipt.json").is_file()
                or (isinstance(state["results"].get(rid), dict) and state["results"][rid].get("status") == "needs attention")
                for rid in expected
            ):
                return
        else:
            full = args.batch / "released-full.json"
            count = json.loads(full.read_bytes())["count"] if full.exists() else state["release"]["count"]
            if (not state["running"] and len(state["results"]) == count and
                    not any(r["status"] in {"processing", "awaiting signal checks"} for r in rows)):
                return
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch", type=Path, default=GEN / "standard-observation-20261205-v1")
    parser.add_argument("--all-candidates",action="store_true",help="Apply authenticated gates to the full 361-fish roster.")
    parser.add_argument("--watch", action="store_true", help="Refresh as case receipts arrive until the batch drains.")
    args = parser.parse_args()
    with watch_lock(args.output):
        watch_reports(args)


if __name__ == "__main__":
    main()
