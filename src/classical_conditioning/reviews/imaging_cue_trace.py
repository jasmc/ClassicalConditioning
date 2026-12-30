"""Event, raster and historical image checks for the imaging migration.

Times in ms, one-based TIFF pages and event IDs, zero-based archive positions.
No response metric, exclusion, inferred motion or fitted behavior clock here.
"""
import numpy as np
from scipy.ndimage import median_filter


def selected_pairs(cues, pulses, archived_ids):
    """Match by overlap in chronological order, preserving the original file rows."""
    def ordered(events):
        if not events or any(b <= a for a,b in events):
            raise ValueError("Invalid event bounds")
        if any(s[1] > t[0] for s,t in zip(events,events[1:])):
            raise ValueError("Overlapping or unordered events of the same kind")
    ordered(cues)
    ordered(pulses)
    if len(set(archived_ids)) != len(archived_ids) or not set(archived_ids) <= set(range(1,len(cues)+1)):
        raise ValueError("Duplicate or unknown archived cue")
    pairs = []
    for i,(a,b) in enumerate(cues,1):
        hits = [j for j,(lo,hi) in enumerate(pulses,1) if lo < b and hi > a]
        if len(hits)>1:
            raise ValueError("Multiple pulses require explicit review")
        if hits:
            pairs.append((i,hits[0]))
    if len(set(u for _,u in pairs)) != len(pairs):
        raise ValueError("A reinforcement overlaps multiple cues")
    return pairs, [(i,u) for i,u in pairs if i in archived_ids]


def archived_pages(times, replay):
    """Require a unique match to a continuous slice of the old peak clock."""
    t = np.asarray(times)
    replay = np.asarray(replay)
    if (t.ndim!=1 or replay.ndim!=1 or not t.size or not np.isfinite(t).all()
            or not np.isfinite(replay).all() or np.any(np.diff(replay)<=0)):
        raise ValueError("Invalid historical clock")
    pos = np.searchsorted(replay,t[0])
    if not np.array_equal(replay[pos:pos+len(t)],t):
        raise ValueError("Historical clock is not the expected contiguous sequence")
    return np.arange(pos+1,pos+1+len(t))


def page_time(fraction, start, stop):
    """Linear row approximation inside the measured interval of one physical page."""
    i = int(np.floor(fraction))-1
    if i < 0 or i >= len(start) or not np.isfinite([start[i],stop[i]]).all() or stop[i]<=start[i]:
        raise ValueError("Unmeasured page")
    return float(start[i]+(fraction-i-1)*(stop[i]-start[i]))


def span(ids, start, stop):
    """A single continuous span. Never count dark holes as observed time."""
    idx = np.array(ids,dtype=int)-1
    if not idx.size or idx[0]<0 or idx[-1]>=len(start) or not (np.diff(idx)==1).all():
        raise ValueError("Need contiguous physical pages")
    if not np.array_equal(start[idx[1:]],stop[idx[:-1]]) or not (stop[idx]>start[idx]).all():
        raise ValueError("Unknown or discontinuous page times")
    return [float(start[idx[0]]),float(stop[idx[-1]])]


def legacy_filter(images, fraction=.01):
    """I14 spatial median followed by I15 frame-wise background subtraction."""
    x = np.asarray(images,dtype=float)
    if x.ndim!=3 or not 0<=fraction<1:
        raise ValueError("Expected page, row and column")
    filtered = median_filter(x,size=(1,3,3))
    low = np.quantile(filtered,fraction,axis=(1,2))
    return np.maximum(filtered-low[:,None,None],0)


def decode(block, width, height, offset=162):
    """Block starts at a page header after the 8-byte TIFF prefix.

    Byte 156 is a historical control only. Keep the true 154-byte stride header.
    """
    stride = 154+2*width*height
    if offset not in (156,162) or width<=0 or height<=0 or not block or len(block)%stride:
        raise ValueError("Invalid LabVIEW block")
    i = (offset-8)//2
    raw = np.frombuffer(block,">u2").reshape(-1,stride//2)
    return raw[:,i:i+width*height].reshape(-1,height,width).astype(np.uint16)
