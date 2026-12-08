"""Screen CS-relative windows for overlapping logged shock pulses."""
from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from classical_conditioning.config.protocols import SESSION


def logged_stimuli(row):
    """Return acquisition-ordered cue intervals and conservative pulse bounds in ms."""
    path = Path(row["protocol_path"])
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["protocol_sha256"]:
        raise ValueError(f"Selected stimulus log hash mismatch: {path}")
    lines = data.decode("utf-8-sig").splitlines()
    if not lines or lines[0].split() != ["Type", "Beg", "End"]:
        raise ValueError(f"Invalid stimulus header in {path}")
    events = {"Cycle": [], "Reinforcer": []}
    for line in lines[1:]:
        if not line.strip():
            continue
        kind, begin, end = line.split()
        if kind in events:
            begin_ms, end_ms = Decimal(begin), Decimal(end)
            if not all(t.is_finite() and t == t.to_integral_value() for t in (begin_ms, end_ms)):
                raise ValueError(f"Invalid event time in {path}: {line}")
            # Some priming edges have coarse scientific-notation timestamps.
            # Keep their source identities; use surrounding exact pulse edges
            # to bound possible overlap, without treating rounded times as exact.
            begin_ms = int(begin_ms) if begin_ms.as_tuple().exponent <= 0 else None
            end_ms = int(end_ms) if end_ms.as_tuple().exponent <= 0 else None
            if begin_ms is not None and end_ms is not None and end_ms < begin_ms:
                raise ValueError(f"Negative stimulus duration in {path}: {line}")
            events[kind].append((begin_ms, end_ms))
    cues = events["Cycle"]
    pulses = events["Reinforcer"]
    if len(cues) != int(row["logged_cs"]) or len(pulses) != int(row["logged_us"]):
        raise ValueError(f"Inventory stimulus counts disagree with {path}")
    known_onsets = [begin for begin, _ in cues if begin is not None]
    if any(b <= a for a, b in zip(known_onsets, known_onsets[1:])):
        raise ValueError(f"Ambiguous acquisition CS ordering in {path}")
    known_edges = [edge for pulse in pulses for edge in pulse if edge is not None]
    if any(b < a for a, b in zip(known_edges, known_edges[1:])):
        raise ValueError(f"Ambiguous acquisition US ordering in {path}")
    bounds = []
    for i, (begin, end) in enumerate(pulses):
        if begin is None:
            begin = next((t for p in reversed(pulses[:i]) for t in reversed(p)
                          if t is not None), float("-inf"))
        if end is None:
            end = next((t for p in pulses[i+1:] for t in p
                        if t is not None), float("inf"))
        bounds.append((begin, end))
    return cues, bounds


def catch_shock_overlap(row, catch_ids=SESSION.analysis_catch_cs, window_s=(-20, 20)):
    """Map one-based acquisition CS IDs to any logged US overlap in [start,end)."""
    cues, bounds = logged_stimuli(row)
    start_s, end_s = window_s
    if not start_s < end_s:
        raise ValueError(f"Empty or reversed observation window: {window_s}")
    result = {}
    for index in catch_ids:
        if not 1 <= index <= len(cues):
            raise ValueError(f"Invalid acquisition CS ordinal {index}")
        cs_ms = cues[index - 1][0]
        if cs_ms is None:
            raise ValueError(f"Unsupported catch onset in {row['protocol_path']}: CS {index}")
        start_ms = cs_ms + start_s * 1000
        end_ms = cs_ms + end_s * 1000
        result[index] = any(
            begin_ms < end_ms and (pulse_end_ms > start_ms or begin_ms == start_ms)
            for begin_ms, pulse_end_ms in bounds
        )
    return result
