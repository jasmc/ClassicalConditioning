"""Leave out whole detected bouts from the 100-ms Pre and early-Test vigor windows."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_score_inputs import physical_samples
from scripts.paper.figure_03.classify_delay_vigor import digest, read_inputs
from scripts.paper.figure_03.delay_test_comparison import REPLAY_SHA, SHARD


def bout_summary(logs, bouts):
    unique, counts = np.unique(bouts, return_counts=True)
    center = np.median(logs) if len(logs) else np.nan
    alternatives = np.array([np.median(logs[bouts != b]) for b in unique]) if len(unique) > 1 else []
    return dict(positive_nodes=len(logs), contributing_bouts=len(unique), log_median=center,
                largest_bout_fraction=counts.max()/counts.sum() if len(counts) else np.nan,
                delete_bout_lo=min(alternatives) if len(alternatives) else np.nan,
                delete_bout_hi=max(alternatives) if len(alternatives) else np.nan,
                max_abs_delete_bout_change=max(np.abs(alternatives-center)) if len(alternatives) else np.nan)


def load_fish(record, provenance):
    bindings = {}
    samples, exposures, epoch = physical_samples(record, bindings)
    if bindings != provenance["sample_sources"][record["fish"]]:
        raise ValueError(f"{record['fish']}: December sample/bout bindings differ")
    positive = samples[1] > 0
    ids, logs = samples[0][positive], np.log(samples[1][positive])
    bounds = exposures[1]
    starts = bounds.first_grid_id.to_numpy()
    ends = bounds.last_grid_id.to_numpy()
    bout = np.searchsorted(starts, ids, side="right")-1
    if np.any(bout < 0) or np.any(ids > ends[bout]) or np.any(starts[1:] <= ends[:-1]):
        raise ValueError(f"{record['fish']}: overlapping bouts or unassigned positive-vigor sample")
    return ids, logs, bout, epoch


def windows_for_fish(record, g, provenance):
    ids, logs, bout, epoch = load_fish(record, provenance)
    rows = []
    for r in g.itertuples():
        limits = event_windows(r.cue_ms, r.cue_ms+r.endpoint_relative_ms, 100)
        pair = []
        for side, window in zip(("baseline","response"), limits, strict=True):
            a,b = grid_edges(epoch, window)
            lo,hi = np.searchsorted(ids, (a,b))
            summary = bout_summary(logs[lo:hi], bout[lo:hi])
            if summary["positive_nodes"] != getattr(r, side+"_positive_vigor_nodes_100ms"):
                raise ValueError("Positive node count differs from replayed shard")
            np.testing.assert_allclose(summary["log_median"],
                                       getattr(r,side+"_vigor_log_median_100ms"), atol=1e-12,rtol=0,
                                       equal_nan=True)
            valid = getattr(r,side+"_valid_nodes_100ms")
            moving = getattr(r,side+"_moving_nodes_100ms")
            fraction = moving/valid if valid else np.nan
            row = dict(fish=record["fish"],condition=record["condition"],trial=r.trial,
                       phase="Pre" if r.trial<15 else "Test 1-5", window=side,
                       shock_overlap=bool(r.shock_overlap_100ms),tracking_fraction=valid/(b-a),
                       moving_fraction=fraction, **summary)
            row["floor_band"] = ("no positive vigor" if not summary["positive_nodes"] else
                                 "below 10%" if fraction < .1 else "at least 10%")
            pair.append(row)
        both_tracked = all(row["tracking_fraction"]>=.90 for row in pair)
        pair_observed = both_tracked and not r.shock_overlap_100ms and all(row["positive_nodes"] for row in pair)
        rescued = pair_observed and any(row["moving_fraction"] < .1 for row in pair)
        for row in pair:
            row.update(both_tracked=both_tracked, pair_observed=bool(pair_observed),
                       pair_below_movement_floor=bool(rescued))
            rows.append(row)
    return rows


def run(data, output):
    shard = data / SHARD
    replay = data / (SHARD+"-replay.json")
    if digest(replay) != REPLAY_SHA:
        raise ValueError("Unrecognized Delay shard replay")
    roster, trials = read_inputs(shard)
    prov = json.loads((shard/"input-provenance.json").read_text())
    core = trials.loc[trials.trial.between(5,14) | trials.trial.between(65,69)]
    inv = roster.set_index("fish",drop=False)
    rows = []
    for fish, g in core.groupby("fish"):
        rows.extend(windows_for_fish(inv.loc[fish].to_dict(), g, prov))
    result = pd.DataFrame(rows)
    subset = result.loc[result.pair_observed]
    counts = (subset.groupby(["phase","floor_band","window"]).agg(
        windows=("fish","size"), fish=("fish","nunique"), median_bouts=("contributing_bouts","median"),
        single_bout=("contributing_bouts", lambda x:(x==1).sum()),
        delete_bout_defined=("max_abs_delete_bout_change","count"),
        median_max_abs_change=("max_abs_delete_bout_change","median"),
        p90_max_abs_change=("max_abs_delete_bout_change", lambda x:x.quantile(.9)),
        median_largest_bout_fraction=("largest_bout_fraction","median")).reset_index())
    output.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        result.to_csv(stage/"precision-windows.csv",index=False)
        counts.to_csv(stage/"precision-summary.csv",index=False)
        shutil.copyfile(__file__, stage/"precision-producer.py")
        # The shard pins every per-fish file reauthenticated by physical_samples.
        inputs = [shard/"input-provenance.json",replay,shard/"trials.parquet",shard/"inventory.csv",
                  Path(__file__).with_name("delay_score_inputs.py"),Path(__file__).with_name("delay_test_comparison.py"),
                  Path(__file__).with_name("classify_delay_vigor.py"),Path(__file__).resolve().parents[3]/"uv.lock"]
        manifest = dict(status="retrospective bout-deletion precision diagnostic",command=sys.orig_argv,
                        interpreter=sys.executable, windows="All baseline and response windows of scheduled Pre 5–14 and Test 65–69 at 100 ms. Summary restricts to >=90% tracked both windows, shock-free, both have positive speed.",
                        precision="For each window recompute median ln positive speed deleting all eligible nodes of one contributing detector bout in turn. Use maximum absolute change from complete median in log units. Undefined for fewer than two contributing bouts. Distinct bouts on one trial can be dependent. No confidence interval or estimate of behavior while stationary.",
                        verification="All contributing sample files bound to authenticated shard sample_sources; all window log medians and exact positive node counts compared to replayed shard.",
                        inputs={str(p.resolve()):digest(p) for p in inputs},files={p.name:digest(p) for p in stage.iterdir()})
        marker=stage/"precision-manifest.json"
        marker.write_text(json.dumps(manifest,indent=2,ensure_ascii=True))
        ordered=sorted(stage.iterdir(),key=lambda p:p==marker)
        for p in ordered:
            if (output/p.name).exists():raise FileExistsError(output/p.name)
        for p in ordered:p.rename(output/p.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.output)
