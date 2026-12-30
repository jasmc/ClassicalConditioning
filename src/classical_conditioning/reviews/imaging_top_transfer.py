"""Recording-independent comparisons of planned positions and image evidence."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def pair_by_offset(reference, current):
    """Match the within-protocol coordinate, never a nominal slot or anatomical point."""
    cols = ["slot","planned_um","z_first","z_second","best_1","best_2","transfer","before"]
    for frame in (reference,current):
        if (frame.empty or frame[cols].isna().any().any() or frame.slot.duplicated().any()
                or frame.planned_um.duplicated().any()):
            raise ValueError("Missing or repeated slot or nominal Z")
    if set(reference.planned_um)!=set(current.planned_um):
        raise ValueError("Different protocols need explicit coverage handling")
    out = reference[cols].merge(current[cols],on="planned_um",validate="1:1",suffixes=("_02","_03"))
    for name in ("02","03"):
        out["change_"+name] = out["z_second_"+name]-out["z_first_"+name]
        mapping = dict(zip(out["slot_"+name],out.planned_um,strict=True))
        for repeat in ("1","2"):
            best = out[f"best_{repeat}_{name}"].map(mapping)
            if best.isna().any():
                raise ValueError("Unknown winner")
            out[f"winner_minus_planned_{repeat}_{name}"] = best-out.planned_um
    return out.sort_values("planned_um").reset_index(drop=True)


def alternatives(scores, offsets):
    """Keep local maxima separate from a forced one-to-one assignment."""
    z = np.asarray(offsets)
    mat = np.asarray(scores)
    if (z.ndim!=1 or z.size<2 or np.unique(z).size!=z.size or mat.shape!=(z.size,z.size)
            or not np.isfinite(mat).all() or not np.isfinite(z).all()):
        raise ValueError("Incomplete candidates")
    row,col = linear_sum_assignment(mat,maximize=True)
    total = col[np.argsort(row)]
    local = mat.argmax(axis=1)
    return dict(local=local+1, joint=total+1, local_change=z[local]-z, joint_change=z[total]-z,
                intended_rank=1+(mat>mat.diagonal()[:,None]).sum(axis=1),
                intended=mat.diagonal(),best=mat.max(axis=1),joint_score=mat[np.arange(len(z)),total])


def compare_masks(frame):
    """Archive brightness screens on processed images. No original XY vectors are available."""
    median = frame.groupby("CS").stored_mean.transform("median")
    brightness = frame.stored_mean.div(median.where(median>0))
    return pd.DataFrame(dict(defined=brightness.notna(),change=brightness-1,
                             drop_only=(1-brightness)<.1,absolute=(brightness-1).abs()<.1),
                        index=frame.index)


def check_scenarios(edges, cues, joined):
    if not joined.CS.notna().all():
        raise ValueError("Unmatched edge")
    pd.testing.assert_frame_equal(joined[edges.columns],edges,check_exact=True)
    by_cs = edges.loc[edges.type.eq("Cycle")].pivot(index="event",columns="edge",values="grid_id")
    np.testing.assert_array_equal(by_cs.end-by_cs.onset,cues.sort_values("CS").grid_n)
    return int((by_cs.end-by_cs.onset).sum())
