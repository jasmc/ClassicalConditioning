"""Scheduled Delay Test contrasts and baseline- versus cue-anchored transition latency."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import counts_in_runs, event_windows, grid_edges
from scripts.paper.figure_03.classify_delay_vigor import digest, read_inputs
from scripts.paper.figure_03.delay_score_inputs import physical_samples
from scripts.paper.figure_03.delay_test_comparison import REPLAY_SHA, SHARD


WINDOWS = {"pre": (5, 14), "late_pre": (10, 14), "train": (40, 64),
           "test1": (65, 65), "test2to5": (66, 69), "test1to5": (65, 69),
           "test6to10": (70, 74), "final5": (90, 94)}
CONTRASTS = (("test1","test2to5"), ("test1to5","test6to10"), ("test1to5","final5"))
HORIZON = 5.


def load_runs(record, sources):
    """Prefer exactly bound compact intervals; retained full grids supply the other cases."""
    paths = {Path(p).name: (Path(p), h) for p,h in sources.items()}
    names = ("detector-valid-runs.parquet","whole-recording-bouts.parquet","figure-inputs.json")
    if all(name in paths for name in names):
        for name in names:
            p,h = paths[name]
            if digest(p) != h:
                raise ValueError(f"{record['fish']}: compact input changed")
        runs = [pd.read_parquet(paths[n][0], columns=["first_grid_id","last_grid_id"]) for n in names[:2]]
        epoch = json.loads(paths[names[2]][0].read_text())["capture_epoch_ms"]
        return runs, int(epoch)
    bindings = {}
    _, runs, epoch = physical_samples(record, bindings)
    if bindings != sources:
        raise ValueError("Full-grid sources differ from the bound December execution")
    return runs, epoch


def latency(anchor, epoch, valid, moving):
    """First opposite-state grid node, restricted to five seconds and contiguous valid tracking."""
    a,b = grid_edges(epoch,(anchor,anchor+int(HORIZON*1000)))
    starts, ends = valid
    j = np.searchsorted(starts,a-1,side="right")-1
    if j<0 or ends[j]<a:
        return dict(state="unknown", outcome="tracking unavailable at anchor", lower=np.nan,upper=np.nan)
    bs,be = moving
    i = np.searchsorted(bs,a-1,side="right")-1
    active = i>=0 and be[i]>=a-1
    if active:
        event = be[i]+1
    else:
        next_bout=np.searchsorted(bs,a)
        event=bs[next_bout] if next_bout<len(bs) else np.inf
    state="moving" if active else "still"
    # Relative integer arithmetic avoids cancellation against absolute millisecond timestamps.
    def seconds(node):
        return max(0., ((epoch-anchor)*7 + int(node)*10)/7000)
    if event<b and event<=ends[j]:
        value=seconds(event)
        return dict(state=state,outcome="observed transition",lower=value,upper=value)
    if ends[j]>=b-1:
        return dict(state=state,outcome="no transition by 5 s",lower=HORIZON,upper=HORIZON)
    return dict(state=state,outcome="tracking censored",lower=seconds(ends[j]),upper=HORIZON)


def make_trials(inv, trials, provenance):
    transitions, effects = [], []
    for fish, g in trials.groupby("fish"):
        row=inv.loc[fish].to_dict()|{"fish":fish}
        runs, epoch=load_runs(row,provenance["sample_sources"][fish])
        masks=[(r.first_grid_id.to_numpy(),r.last_grid_id.to_numpy()) for r in runs]
        for t in g.itertuples():
            halves=event_windows(t.cue_ms,t.cue_ms+t.endpoint_relative_ms,100)
            tracked, sufficient_movement = [], []
            for side,w in zip(("baseline","response"),halves,strict=True):
                a,b=grid_edges(epoch,w)
                n=getattr(t,side+"_valid_nodes_100ms")
                m=getattr(t,side+"_moving_nodes_100ms")
                if counts_in_runs(runs[0],w,epoch)!=n or counts_in_runs(runs[1],w,epoch)!=m:
                    raise ValueError(f"{fish}/{t.trial} timing or detector runs differ")
                tracked.append(n>=.9*(b-a))
                sufficient_movement.append(n>0 and m>=.1*n)
            clean=all(tracked) and not t.shock_overlap_100ms
            effects.append(dict(fish=fish,trial=t.trial,
                                vigor=t.log_difference_100ms if clean and all(sufficient_movement) else np.nan,
                                movement_pp=t.movement_difference_100ms if clean else np.nan))
            for side,offset in (("baseline",-10000),("cue",0)):
                # Check the larger untrimmed source windows for unrelated pulses, including cue onset itself.
                r=latency(int(t.cue_ms)+offset,epoch,*masks) if not t.shock_overlap_0ms else dict(
                    state="unknown",outcome="unrelated shock in reference windows",lower=np.nan,upper=np.nan)
                transitions.append(dict(fish=fish,condition=t.condition,trial=t.trial,side=side,**r))
    return pd.DataFrame(effects),pd.DataFrame(transitions)


def block_table(df, fields):
    grouped={}
    for name,(start,end) in WINDOWS.items():
        rows=df[df.trial.between(start,end)].groupby("fish")[fields]
        grouped[name]=rows.median().where(rows.count().ge(np.ceil(.6*(end-start+1))))
    return grouped


def summaries(effects, transitions, inv):
    groups=block_table(effects,["vigor","movement_pp"])
    rows=[]
    def add(name, values, units, **extra):
        t=inv[["condition"]].copy()
        t["score"]=values
        t["assessable"]=t.score.notna()
        t["flag"]=np.nan
        for key,value in extra.items():t[key]=value
        t["method"],t["units"]=name,units
        rows.append(t.reset_index())
    for metric,units in (("vigor","ln positive in-bout speed"),("movement_pp","percentage points")):
        for first,second in CONTRASTS:
            add(metric+"_"+first+"_to_"+second,groups[second][metric]-groups[first][metric],units,
                first=groups[first][metric],second=groups[second][metric])
        for phase in ("test1","test2to5","test1to5","test6to10","final5"):
            add(metric+"_pre_to_"+phase,groups["late_pre"][metric]-groups[phase][metric],units,
                first=groups["late_pre"][metric],second=groups[phase][metric])
    for state,event in (("still","initiation"),("moving","termination")):
        focus=transitions[transitions.state.eq(state)]
        for side in ("cue","baseline"):
            side_rows=focus[focus.side.eq(side)]
            for phase in ("pre","test1to5","test6to10","final5"):
                lo,hi=WINDOWS[phase]
                opportunities=side_rows[side_rows.trial.between(lo,hi)].groupby("fish")
                counts=opportunities.size()
                # At least 3 distinct opportunities. Quantile bounds retain tracking-censored rows.
                bounds=opportunities[["lower","upper"]].median().where(counts>=3)
                score=bounds.lower.where(bounds.upper.sub(bounds.lower).abs().lt(1e-12))
                add(event+"_"+side+"_"+phase,score,"restricted seconds",lower=bounds.lower,upper=bounds.upper,
                    opportunities=counts,events=opportunities.outcome.apply(lambda x:x.eq("observed transition").sum()))
        left=focus[focus.side.eq("baseline")].set_index(["fish","trial"])
        right=focus[focus.side.eq("cue")].set_index(["fish","trial"])
        comparable=left.join(right,how="inner",lsuffix="_b",rsuffix="_c")
        comparable["lower"]=comparable.lower_c-comparable.upper_b
        comparable["upper"]=comparable.upper_c-comparable.lower_b
        # State at both anchors defines eligibility. Keep counts apart from the full fish denominator.
        compare=comparable.reset_index()
        for phase in ("train","test1to5"):
            est=[]
            for label in ("pre",phase):
                lo,hi=WINDOWS[label]
                z=compare[compare.trial.between(lo,hi)].groupby("fish")
                n=z.size()
                est.append((z[["lower","upper"]].median().where(n>=3),n))
            (pre,np_), (post,nq)=est
            lo,hi=post.lower-pre.upper,post.upper-pre.lower
            add(event+"_cue_vs_baseline_"+phase,lo.where((hi-lo).abs()<1e-12),"change in restricted seconds",
                lower=lo,upper=hi,n_pre=np_,n_phase=nq)
    return pd.concat(rows,ignore_index=True)


def run(data, output):
    if output.exists():raise FileExistsError(output)
    shard=data/SHARD
    replay=data/(SHARD+"-replay.json")
    if digest(replay)!=REPLAY_SHA:raise ValueError("Unexpected replay")
    roster,raw=read_inputs(shard)
    inv=roster.set_index("fish")
    src=shard/"input-provenance.json"
    prov=json.loads(src.read_text())
    effects,transitions=make_trials(inv,raw[raw.trial.between(5,14)|raw.trial.between(40,94)],prov)
    rows=summaries(effects,transitions,inv)
    if rows.duplicated(["method","fish"]).any():raise ValueError("Duplicate method and fish")
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/"temporal-details"
        stage.mkdir()
        for n,t in (("fish",rows),("trial-effects",effects),("trial-latencies",transitions)):
            t.to_csv(stage/(n+".csv"),index=False)
        shutil.copyfile(__file__,stage/"producer.py")
        manifest=dict(command=sys.orig_argv,python=sys.version,inputs={str(p):digest(p) for p in
            (src,replay,shard/"inventory.csv",shard/"trials.parquet",Path(__file__).with_name("delay_score_inputs.py"),
             Path(__file__).resolve().parents[3]/"uv.lock")},files={p.name:digest(p) for p in stage.iterdir()},
            test_contrasts="Positive contrast between two Test blocks = later minus earlier cue-minus-baseline response, consistent with waning suppression. Pre-relative scores use median late Pre minus Test. Require >=60% available per block (Test 1 requires its sole observation). 100-ms event windows, 90% tracking, 10% moving for conditional vigor only. No causal extinction or confidence label.",
            latency="Immediately pre-anchor state is read from the previous valid 700-Hz node; the onset node also requires tracking. For still fish, measure time until next bout starts. For moving fish, time until current bout ends. Anchors are logged CS and CS minus 10 seconds, with identical 5-second horizon. Retain the first 100 ms to observe immediate switches. Exclude unrelated shocks in either untrimmed measurement window. Stop at first invalid frame. Track loss gives elapsed time through last valid node and 5 seconds as bounds on restricted event time. No transition by 5 s is censored for the actual event time and exactly 5 s for the restricted outcome. Cue-only and baseline-only medians require at least three eligible opportunities; paired cue minus baseline differences require the appropriate state at both anchors. Median bounds propagate tracking censoring; score only given when bounds meet. Positive phase score = phase minus Pre change in cue-minus-baseline restricted latency. Durations and accumulated counts are descriptive, unclassified.",
            scope="Whole 94-fish inventory; 81 observational fish. Pre 5–14, late Train 40–64, Test 65–94.")
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2))
        stage.rename(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","output"):parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.output)
