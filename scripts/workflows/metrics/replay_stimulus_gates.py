"""Reassess the December observation queue against the current stimulus gates."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from classical_conditioning.config.protocols import SESSION, VERIFICATION_POLICY as POLICY


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Evidence identity changed: {path}")
    return data


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def measurements(raw):
    lines = [line.split() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if lines.pop(0) != ["Type", "Beg", "End"]:
        raise ValueError("Unexpected stimulus log header")
    events = defaultdict(dict)
    for kind, begin, end in lines:
        by_kind = events[{"Cycle": "CS", "Reinforcer": "US"}[kind]]
        first, last = Decimal(begin), Decimal(end)
        # A rounded epoch in scientific notation cannot be used as a millisecond edge.
        by_kind[len(by_kind) + 1] = tuple(
            int(value) if value.is_finite() and value.as_tuple().exponent <= 0
            and value == value.to_integral_value() else None
            for value in (first, last)
        )
    return events


def timing_findings(queue, mapped, events):
    cs, us = events["CS"], events["US"]
    start = SESSION.first_training_us
    train = mapped["train_us"] if mapped else range(start, start + SESSION.paired_count)
    terminal = mapped["terminal_us"] if mapped else SESSION.complete_us_count
    flags = defaultdict(list)

    def duration(kind, ordinal, limits, group):
        begin, end = events[kind][ordinal]
        value = end - begin if begin is not None and end is not None and end > begin else None
        low, high = limits
        if value is None or value < low or (high is not None and value > high):
            flags[group].append([ordinal, value])

    cue = int(SESSION.cs_duration_s * 1000)
    tolerance = POLICY.timing_tolerance_ms
    pulse_tolerance = POLICY.pulse_duration_tolerance_ms
    train_nominal = SESSION.phases[2].us_duration_ms
    short_nominal = SESSION.phases[0].us_duration_ms
    for ordinal in cs:
        duration("CS", ordinal, (cue - tolerance, cue + tolerance), "cs")
    for ordinal in us:
        if ordinal == terminal:
            duration("US", ordinal, (POLICY.terminal_min_exclusive_ms + 1, None), "terminal")
        elif ordinal in train:
            duration("US", ordinal, (train_nominal - pulse_tolerance, train_nominal + pulse_tolerance), "train_us")
        else:
            duration("US", ordinal, (short_nominal - pulse_tolerance, short_nominal + pulse_tolerance), "short_us")
    if terminal is None or terminal not in us:
        flags["terminal"].append([terminal, None])

    assignment = queue["assignments"].split(" | ")[0].split(" / ")[-1]
    target_gap = {"Delay": -1000, "3 s trace": 3000, "10 s trace": 10000}.get(assignment)
    if target_gap is not None:
        if mapped:
            pairs = {int(c): u for c, u in mapped["paired_train"].items()}
            for item in mapped["offset_only_candidates"]:
                c, u = item["cs"], item["us"]
                if c in pairs or u in pairs.values():
                    raise ValueError(f"Offset-only pair conflicts with an existing pair: {queue['recording_id']}")
                pairs[c] = u
        else:
            first = sum(phase.cs_count for phase in SESSION.phases[:2]) + 1
            cues = (c for c in range(first, first + SESSION.phases[2].cs_count) if c not in SESSION.training_catch_cs)
            pairs = dict(zip(cues, train, strict=True))
        for c, u in pairs.items():
            end, begin = cs[c][1], us[u][0]
            gap = begin - end if end is not None and begin is not None else None
            if gap is None or abs(gap - target_gap) > tolerance:
                flags["pair_gap"].append([c, u, gap, target_gap])
    return dict(flags)


def assessment(queue, row, flags):
    reasons = [
        reason for reason in row["review_reason"].split(" | ") if reason
        and not reason.startswith(("Training US duration: ", "Terminal duration at or below 400 ms"))
        and not reason.endswith("review pairing relative to onset and offset")
    ]
    for key in ("cs", "train_us", "terminal", "pair_gap", "source"):
        if flags.get(key):
            reasons.append(key)
    if queue["explicit_author_hold"] or queue["clock_issue"]:
        reasons.extend(value for value in (queue["explicit_author_hold"], queue["clock_issue"]) if value)
    if reasons:
        return "review still needed", list(dict.fromkeys(reasons))
    if not row["terminal_check"].startswith("terminal pass") or not (
        row["status"] == "passed and analyzed"
        or row["training_check"].startswith("all 46 Train windows supported, complete and moving")
        or "; 0 with signal flags" in row["training_check"]
        or "0 incomplete, 0 quiet" in row["training_check"]
    ):
        return "timing cleared; signal checks outstanding", []
    if row["cs_results"] and row["cs_bins"]:
        return "timing and signal cleared; reuse completed analysis", []
    return "timing and signal cleared; CS products can run", []


def replay(queue_folder, snapshot, batch):
    queue_meta = json.loads((queue_folder / "summary.json").read_bytes())
    queue = read_csv(checked(queue_folder / "fish-review-queue.csv", queue_meta["files"]["fish-review-queue.csv"]))
    phase_path = queue_folder / "phase-resolution-v1/resolved-phases.json"
    phase_release = json.loads((batch.parent / "nonstandard-observation-20261205-v1/release.json").read_bytes())
    phase_data = checked(phase_path, phase_release["phase_map_sha256"])
    maps = json.loads(phase_data)["recordings"]
    rows = {r["recording_id"]: r for r in read_csv(checked(snapshot / "acquisitions.csv", snapshot.name))}
    assert len(queue) == len(rows) == 361 and {r["recording_id"] for r in queue} == rows.keys()
    release = json.loads((batch / "released-delay.json").read_bytes())
    admitted = json.loads(checked(batch / "releases" / release["release"], release["sha256"]))["entries"]
    retained = {}
    cases = {}
    for item in queue:
        rid = item["recording_id"]
        row, mapped = rows[rid], maps.get(rid)
        if row["protocol_sha256"] != item["protocol_sha256"] or (
            mapped and mapped["protocol_sha256"] != item["protocol_sha256"]
        ):
            raise ValueError(f"{rid} selected source differs")
        try:
            events = measurements(checked(Path(item["protocol_path"]), item["protocol_sha256"]))
            if mapped:
                assert (len(events["CS"]), len(events["US"])) == (mapped["full_log_cs"], mapped["full_log_us"])
            elif (len(events["CS"]), len(events["US"])) != (SESSION.cs_count, SESSION.complete_us_count):
                raise ValueError("Incomplete standard schedule without a phase map")
            flags = timing_findings(item, mapped, events)
        except (OSError, ValueError, KeyError) as error:
            flags = {"source": [str(error)]}
        status, reasons = assessment(item, row, flags)
        cases[rid] = dict(status=status, reasons=reasons, flags=flags, current_status=row["status"],
                          old_duration_flags=row["train_duration_flags"], historical_execution=item["historical_execution"],
                          admitted_in_delay_release=rid in admitted, cs_results=row["cs_results"],
                          cs_bins=row["cs_bins"], pulse_evidence=row["pulse_table"])
        if item["queue"] == "review retained evidence":
            retained[rid] = status
    return dict(snapshot=snapshot.name, queue_sha256=queue_meta["files"]["fish-review-queue.csv"],
                phase_map_sha256=digest(phase_data), delay_release_sha256=release["sha256"],
                policy=asdict(POLICY),
                counts=dict(Counter(case["status"] for case in cases.values())),
                retained_counts=dict(Counter(retained.values())), retained=retained, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("queue_folder", "snapshot", "batch", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    evidence = replay(args.queue_folder, args.snapshot, args.batch)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: evidence[key] for key in ("snapshot", "counts", "retained_counts")}, indent=2))
