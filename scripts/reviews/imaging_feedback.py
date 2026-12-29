"""Read-only helpers for exploratory review of LabVIEW imaging clocks.

These functions implement no behavior recipe, plane assignment or acceptance
policy. The caller must choose a session and justify its page mapping.
"""

from datetime import datetime
import hashlib

import numpy as np


def read_returns(path, *, flank=3, amplitude=0.5, chunk_bytes=64 << 20):
    """Read strong rising crossings and actual timestamps, preserving restarts.

    The first channel in the tab-delimited LabVIEW export is the galvo.
    The timestamp is local wall time. Use the leading sign to find candidates
    quickly, then decode the voltages and time at each return. Never replace
    timestamps by a single nominal rate across a clock discontinuity.
    """
    if (not isinstance(flank, int) or flank < 1 or not np.isfinite(amplitude)
            or amplitude < 0 or not isinstance(chunk_bytes, int) or chunk_bytes < 1):
        raise ValueError("Invalid flank, amplitude or chunk size")
    digest = hashlib.sha256()
    origin = None
    samples = 0
    tail = b""
    crossings, times, voltage, checkpoints = [], [], [], []
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            chunk += stream.readline()
            digest.update(chunk)
            block = tail + chunk
            buf = np.frombuffer(block, dtype=np.uint8)
            starts = np.r_[0, np.flatnonzero(buf == 10) + 1]
            if starts[-1] != len(block):
                starts = np.r_[starts, len(block)]
            widths = np.diff(starts)
            blank = widths < 5
            if np.any(blank):
                if any(block[i:i+w].strip() for i, w in zip(starts[:-1][blank], widths[blank])):
                    raise ValueError("Unexpected short feedback line")
            start = starts[:-1][~blank]
            if not len(start):
                continue
            if np.any(widths[~blank] < 30) or np.any(buf[start + 27] != 9):
                raise ValueError("Expected 27-byte local timestamp and tab-separated channels")

            def stamp(i):
                a = start[i]
                return datetime.strptime(block[a:a+27].decode().replace(".", ","),
                                         "%d/%m/%Y %H:%M:%S,%f")

            def value(i):
                a = start[i] + 28
                b = block.index(b"\t", a, a + 24)
                return float(block[a:b].replace(b",", b"."))

            if origin is None:
                origin = stamp(0)
            first = buf[start + 28]
            if not np.all(((first >= 48) & (first <= 57)) | (first == 45) | (first == 43)):
                raise ValueError("Expected unpadded signed or unsigned first channel")
            neg = first == ord("-")
            js = np.flatnonzero(neg[:-1] & ~neg[1:]) + 1
            keep = js[(js >= flank) & (js + flank < len(start))]
            # Time at each candidate plus first and last samples and periodic checks.
            probes = np.unique(np.r_[0, len(start)-1, keep, np.arange(0, len(start), 10000)])
            clock = {int(i): round((stamp(i) - origin).total_seconds() * 1e6) for i in probes}
            checkpoints.extend((samples+i, t) for i, t in clock.items())
            for j in keep:
                if value(j - flank) < -amplitude and value(j + flank) > amplitude:
                    crossings.append(samples + j)
                    times.append(clock[int(j)] / 1000)
                    voltage.append((value(j-1), value(j)))
            # The next block begins with the unchecked last flank and its context.
            skip = max(0, len(start) - 2*flank)
            tail = block[start[skip]:]
            samples += skip
            total = samples + len(start) - skip
    if origin is None:
        raise ValueError("No feedback data")
    checks = np.unique(np.array(checkpoints, dtype=np.int64), axis=0)
    return dict(origin=origin, sha256=digest.hexdigest(), count=total,
                sample=np.asarray(crossings, dtype=np.int64), ms=np.asarray(times, dtype=float),
                voltage=np.asarray(voltage).reshape(-1, 2), clock_us=checks)


def regular_blocks(returns_ms, interval_ms, *, tolerance_ms=3):
    """Partition, without sorting or discarding short scan sequences."""
    r = np.asarray(returns_ms, dtype=float)
    if (r.ndim != 1 or not np.isfinite([interval_ms, tolerance_ms]).all()
            or interval_ms <= 0 or tolerance_ms < 0 or not np.isfinite(r).all()
            or np.any(np.diff(r) <= 0)):
        raise ValueError("Invalid feedback timing")
    cuts = np.flatnonzero(np.abs(np.diff(r) - interval_ms) > tolerance_ms) + 1
    return [s for s in np.split(np.arange(len(r)), cuts) if len(s)]
