"""Shared types of checks for whole-scan and historical timing. Times are ms."""
import numpy as np


def historical_start(times, edges, nominal_ms=9000):
    """I20/I21/I22 strict start window, with a nominal boundary only for cue-only trials."""
    times, edges = np.asarray(times), np.asarray(edges)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or edges.shape not in ((2,), (4,))
            or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
        raise ValueError("Invalid archive or unordered events")
    end = edges[1] if len(edges) == 4 else edges[0] + nominal_ms
    if not edges[0] < end < edges[-1]:
        raise ValueError("Missing or out-of-cue boundary")
    return (times > edges[0]) & (times < end), float(end)


def contained(ids, intervals, bounds):
    """One physical subset wholly inside a shared time range under every clock."""
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or min(ids) < 1
            or np.any(np.diff(ids.astype(int)) <= 0) or not len(intervals)
            or not np.isfinite(bounds).all() or not bounds[1] > bounds[0]):
        raise ValueError("Missing or ambiguous support")
    keep = np.ones(len(ids), dtype=bool)
    for left, right in intervals:
        a, b = np.asarray(left), np.asarray(right)
        if (a.shape != ids.shape or b.shape != ids.shape or not np.isfinite([a, b]).all()
                or not (b > a).all() or (a[1:] < b[:-1]).any()):
            raise ValueError("Invalid or overlapping scans")
        keep &= (a >= bounds[0]) & (b <= bounds[1])
    return ids[keep].tolist()


def dark_rows(pages, gates, height=398):
    """Count rows in the detector's merged intervals, including short bridged gaps."""
    ids = np.asarray(pages)
    rows = np.zeros(len(ids), dtype=int)
    last = -np.inf
    for start, stop, _ in gates:
        if not (last <= start < stop):
            raise ValueError("Unordered or overlapping gates")
        frac = np.maximum(0, np.minimum(ids + 1, stop) - np.maximum(ids, start))
        rows += np.rint(height * frac).astype(int)
        last = stop
    return rows


def history_arrays(source, group, dll, n_edges, count):
    """Read only fixed-size, numeric HDF5 datasets with the history review's DLL."""
    if count <= 0 or n_edges not in (2, 4):
        raise ValueError("Invalid historical window")
    import ctypes as c
    lib = c.CDLL(str(dll))
    ID, INT, PTR = c.c_int64, c.c_int, c.c_void_p

    def bind(name, result, *args):
        f = getattr(lib,name)
        f.argtypes, f.restype = args,result
        def call(*values):
            out = f(*values)
            if out < 0:
                raise ValueError(name)
            return out
        return call

    bind("H5open",INT)()
    native = ID.in_dll(lib,"H5T_NATIVE_DOUBLE_g").value
    file = bind("H5Fopen",ID,c.c_char_p,c.c_uint,ID)(str(source).encode(),0,0)

    def array(key, shape):
        ds = bind("H5Dopen2",ID,ID,c.c_char_p,ID)(file,(group+"/"+key).encode(),0)
        space = bind("H5Dget_space",ID,ID)(ds)
        try:
            rank = bind("H5Sget_simple_extent_ndims",INT,ID)(space)
            size = (c.c_ulonglong*rank)()
            bind("H5Sget_simple_extent_dims",INT,ID,PTR,PTR)(space,size,None)
            if tuple(size)!=shape:
                raise ValueError((key,tuple(size),shape))
            values = np.empty(shape,dtype=np.float64)
            bind("H5Dread",INT,ID,ID,ID,ID,ID,PTR)(ds,native,0,0,0,c.c_void_p(values.ctypes.data))
            return values
        finally:
            bind("H5Sclose",INT,ID)(space)
            bind("H5Dclose",INT,ID)(ds)
    try:
        cols = ("Time (ms)","index","mask good frames","shift correction in X","shift correction in Y")
        coords = {col:array("images/coords/"+col,(count,)) for col in cols}
        return coords,array("protocol/values",(n_edges,5)),array("images/data",(count,398,625))
    finally:
        bind("H5Fclose",INT,ID)(file)
