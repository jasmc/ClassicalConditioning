"""Exploratory whole-cue imaging support. No behavior changes or accepted links."""

from hashlib import sha256
from struct import pack_into, unpack_from

import numpy as np


def read_row_maxima(path, first_bytes, width, height, count, windows):
    """Scan the fixed-layout LabVIEW movie and verify v1 source windows.

    This reader is only for the surveyed 154-byte page header layout. Use
    physical file positions even when 32-bit TIFF addresses roll over. Abort
    the review on a malformed page rather than count it as a dark interval.
    """
    header = first_bytes[8:162]
    stride = 154 + 2 * width * height
    if (first_bytes[:10] != b"MM\x00*\x00\x00\x00\x08\x00\x0b"
            or len(header) != 154 or path.stat().st_size != 8 + count * stride):
        raise ValueError("Unexpected TIFF layout or length")
    entries = [unpack_from(">HHII", header, 2 + i * 12) for i in range(11)]
    if (entries[0:2] != [(256, 4, 1, width), (257, 4, 1, height)]
            or entries[2:4] != [(258, 3, 1, 16 << 16), (259, 3, 1, 1 << 16)]
            or entries[5] != (273, 4, 1, 162)
            or entries[7] != (279, 4, 1, stride - 154)):
        raise ValueError("Unexpected size, pixel format or strip tags")
    # Verify full historical windows while streaming, including across chunks.
    checks = [(w["start"] - 1, w["last"], w["sha256"], sha256()) for w in windows]
    maxima = np.empty((count, height), dtype=np.uint16)
    digest = sha256()
    with path.open("rb") as stream:
        signature = stream.read(8)
        if signature != first_bytes[:8]:
            raise ValueError("TIFF signature changed")
        digest.update(signature)
        for start in range(0, count, 64):
            end = min(start + 64, count)
            data = memoryview(stream.read((end - start) * stride))
            if len(data) != (end - start) * stride:
                raise ValueError("Short read")
            digest.update(data)
            for left, right, _, sub in checks:
                if left < end and start < right:
                    sub.update(data[(max(left, start)-start)*stride:(min(right, end)-start)*stride])
            for i in range(start, end):
                expected = bytearray(header)
                for pos in (70, 106, 118, 134):
                    address = unpack_from(">I", header, pos)[0] + i * stride
                    pack_into(">I", expected, pos, address % (2**32))
                offset = (i - start) * stride
                if data[offset:offset+154] != expected:
                    raise ValueError(f"Bad header on one-based page {i+1}")
            chunk = np.frombuffer(data, ">u2").reshape(end - start, stride // 2)
            maxima[start:end] = chunk[:, 77:].reshape(-1, height, width).max(axis=2)
        if stream.read(1):
            raise ValueError("Movie changed during scan")
    if any(h.hexdigest() != expected for _, _, expected, h in checks):
        raise ValueError("Movie differs from one or more archived windows")
    return maxima, digest.hexdigest()


def page_intervals(returns_ms, first, n_pages, anchor_ms, slope_ms_h):
    """Return log-relative [start, stop) for 1-based stored pages under one origin.

    Only invert the measured relative drift around the first logged US.
    The exploratory constant epoch convention remains unchanged. Neither
    missing timestamps nor the duration after the last return are invented.
    """
    raw = np.asarray(returns_ms, dtype=float)
    scale = 1 + slope_ms_h / 3_600_000
    if (raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all()
            or np.any(np.diff(raw) <= 0) or not 1 <= first <= n_pages
            or not np.isfinite([anchor_ms, scale]).all() or scale <= 0):
        raise ValueError("Invalid clock segment or origin")
    edges = np.full(n_pages + 1, np.nan)
    n = min(len(raw), len(edges) - first + 1)
    edges[first-1:first-1+n] = anchor_ms + (raw[:n] - anchor_ms) / scale
    return edges[:-1], edges[1:]


def gate_mask(n_pages, intervals):
    """Flag any overlap with a detected dark run, including incomplete runs."""
    page = np.arange(1, n_pages + 1)
    masked = np.zeros(n_pages, dtype=bool)
    for begin, end, _ in intervals:
        if not 1 <= begin < end <= n_pages + 1:
            raise ValueError("Invalid fractional page range")
        masked |= (page < end) & (page + 1 > begin)
    return masked


def cue_support(clocks, cue, coverage, masked):
    """Report one-based page IDs without accepting any candidate clock."""
    left, right = max(cue[0], coverage[0]), min(cue[1], coverage[1])
    if not clocks or not np.isfinite([*cue, *coverage]).all() or cue[1] <= cue[0]:
        raise ValueError("Missing or invalid cue/clock")
    memberships = []
    for start, end in clocks:
        if start.shape != masked.shape or end.shape != masked.shape:
            raise ValueError("Page axes differ")
        memberships.append((start >= left) & (end <= right) & (start < end))
    common = np.logical_and.reduce(memberships)
    union = np.logical_or.reduce(memberships)

    def ids(values):
        return (np.flatnonzero(values) + 1).tolist()

    return dict(by_clock=[ids(m) for m in memberships], common=ids(common),
                boundary=ids(union & ~common), dark=ids(common & masked),
                clear=ids(common & ~masked), support_ms=max(0, right - left))
