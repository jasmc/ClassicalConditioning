"""Reproduce the Delay direct scores and characterize event-aligned bout behavior."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.pc_working_storage import canonical_pc_reference
from classical_conditioning.external_artifacts import pc_read_path, resolve_artifact
from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03 import delay_pilot_comparison as pilots
from scripts.paper.figure_03.classify_delay_vigor import digest, read_inputs
from scripts.paper.figure_03.delay_score_inputs import physical_samples
from scripts.paper.figure_03.delay_test_comparison import SHARD
from scripts.paper.figure_03 import delay_test_comparison as early


OLD = "figure3-learner-exploration-g-style-20261015"
MAIN = "figure3-main-paper-draft-20261016"
DRAFTS = ("figure3-delay-expression-20261205", "figure3-delay-expression-cs-us-20261207-v1")
METRICS = {
    "swimming_fraction": "fraction of valid nodes moving",
    "initiation_rate": "still-to-moving transitions per at-risk second",
    "termination_rate": "moving-to-still transitions per at-risk second",
    "complete_bout_duration": "median complete bout duration, seconds",
    "complete_pause_duration": "median complete inter-bout pause, seconds",
    "immobility": "indicator of zero moving nodes among valid observations",
    "signed_angle": "median signed detector-valid tail angle in camera coordinates, radians",
    "first_bout_signed_excursion": "signed largest excursion from first angle of first complete bout, radians",
    "first_bout_excursion_sign": "sign of signed largest excursion of first complete bout",
}


def verified(p, expected):
    if digest(p) != expected:
        raise ValueError(f"Digest mismatch: {p}")
    return p


def frames_for_fish(fish, prov):
    records = prov["sample_sources"][fish] | prov["upstream_grids"][fish]
    candidates = [(path, h) for k, h in records.items()
                  if k.endswith("frame_activity_candidates-grid700.parquet")
                  and (path := canonical_pc_reference(k)).is_file()]
    if not candidates:
        return None, None, "bound full frame grid unavailable"
    if len(candidates) != 1:
        raise ValueError("Ambiguous signed grid " + fish)
    path, checksum = candidates[0]
    frame = pd.read_parquet(verified(path, checksum), columns=["FrameID","raw_tail_angle_rad"])
    ids = frame.FrameID.to_numpy()
    if np.any(np.diff(ids) <= 0):
        raise ValueError("Signed grid ordering differs")
    return ids, frame.raw_tail_angle_rad.to_numpy(), str(path)


def state_at(ids, starts, ends):
    idx = np.searchsorted(starts, ids, side="right")-1
    return (idx >= 0) & (ids <= ends[np.maximum(idx,0)]) if len(starts) else np.zeros(len(ids),bool)


def describe_window(a, b, runs, bouts, signed_ids, angles):
    vs, ve = runs
    bs, be = bouts
    ids = np.arange(a-1,b+1)
    valid = state_at(ids, vs, ve)
    moving = state_at(ids, bs, be)
    pair = valid[:-2] & valid[1:-1]
    start_risk = pair & ~moving[:-2]
    stop_risk = pair & moving[:-2]
    starts = start_risk & moving[1:-1]
    stops = stop_risk & ~moving[1:-1]
    n_valid = valid[1:-1].sum()
    n_moving = moving[1:-1].sum()
    # A complete bout needs both directly observed transitions strictly inside the window.
    inner = (bs > a) & (be+1 < b)
    begins, ends = bs[inner], be[inner]
    complete = state_at(begins-1, vs,ve) & state_at(ends+1, vs,ve)
    begins, ends = begins[complete], ends[complete]
    # A complete pause runs from the first observed still frame through the last;
    # detector-valid exposure must be continuous between the two transitions.
    gap_start, gap_end = be[:-1]+1, bs[1:]
    candidate = (gap_start > a) & (gap_end < b)
    x,y = gap_start[candidate],gap_end[candidate]
    run = np.searchsorted(vs,x-1,side="right")-1
    complete = (run>=0) & (y<=ve[np.maximum(run,0)]) if len(vs) else np.zeros(len(x),bool)
    pauses=(y-x)[complete]
    out = dict(valid_nodes=n_valid,moving_nodes=n_moving,coverage=n_valid/(b-a),
               start_risk_nodes=start_risk.sum(), stop_risk_nodes=stop_risk.sum(),
               starts=starts.sum(), stops=stops.sum(), complete_bouts=len(begins),complete_pauses=len(pauses),
               swimming_fraction=n_moving/n_valid if n_valid else np.nan,
               initiation_rate=700*starts.sum()/start_risk.sum() if start_risk.any() else np.nan,
               termination_rate=700*stops.sum()/stop_risk.sum() if stop_risk.any() else np.nan,
               complete_bout_duration=np.median(ends-begins+1)/700 if len(begins) else np.nan,
               complete_pause_duration=np.median(pauses)/700 if len(pauses) else np.nan,
               immobility=float(n_moving==0) if n_valid else np.nan,
               signed_angle=np.nan,first_bout_signed_excursion=np.nan,first_bout_excursion_sign=np.nan)
    if signed_ids is not None:
        i,j=np.searchsorted(signed_ids,(a,b))
        keep=valid[signed_ids[i:j]-a+1]&np.isfinite(angles[i:j])
        if keep.sum()>=.9*(b-a):
            out["signed_angle"]=np.median(angles[i:j][keep])
        if len(begins):
            i,j=np.searchsorted(signed_ids,(begins[0],ends[0]+1))
            if j-i==ends[0]-begins[0]+1 and np.isfinite(angles[i:j]).all():
                signed=angles[i:j]-angles[i]
                excursion=signed[np.argmax(abs(signed))]
                out.update(first_bout_signed_excursion=excursion,first_bout_excursion_sign=np.sign(excursion))
    return out


def movement_trials(inv, trials, prov):
    windows, sources = [], []
    for k,(fish,g) in enumerate(trials.groupby("fish"),1):
        record=inv.loc[fish].to_dict()|{"fish":fish}
        bindings={}
        _, exposures, epoch=physical_samples(record, bindings)
        if bindings!=prov["sample_sources"][fish]:
            raise ValueError(f"{fish}: sample and bout lineage mismatch")
        signed_ids, angles, status=frames_for_fish(fish,prov)
        sources.append(dict(fish=fish,signed_grid=status,available=signed_ids is not None))
        runs,bouts=[(x.first_grid_id.to_numpy(),x.last_grid_id.to_numpy()) for x in exposures]
        for r in g.itertuples():
            halves=event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,100)
            for side,w in zip(("baseline","response"),halves,strict=True):
                stats=describe_window(*grid_edges(epoch,w),runs,bouts,signed_ids,angles)
                if stats["valid_nodes"]!=getattr(r,side+"_valid_nodes_100ms") or stats["moving_nodes"]!=getattr(r,side+"_moving_nodes_100ms"):
                    raise ValueError(f"{fish}/{r.trial}/{side}: December support mismatch")
                windows.append(dict(fish=fish,condition=r.condition,trial=r.trial,side=side,
                                    overlap=r.shock_overlap_100ms,**stats))
        if k%10==0:print(f"Verified behavior windows for {k} recordings",flush=True)
    return pd.DataFrame(windows),pd.DataFrame(sources)


def direct_scores(table, column, phase, pre_first=5, coverage=0.6):
    bounds=(40,64) if phase=="train" else (65,69)
    a=table[table.trial.between(pre_first,14)].groupby("fish")[column]
    b=table[table.trial.between(*bounds)].groupby("fish")[column]
    out=pd.concat([a.count().rename("n_pre"),b.count().rename("n_phase"),
                   a.median().rename("pre"),b.median().rename("phase_median")],axis=1)
    ok=out.n_pre.ge(max(1,np.ceil((15-pre_first)*coverage))) & out.n_phase.ge(max(1,np.ceil((bounds[1]-bounds[0]+1)*coverage)))
    out["score"]=(out.pre-out.phase_median).where(ok)
    return out


def historical(versions, trials, inv, binds):
    bundles=[]
    parent=versions/OLD
    main=versions/MAIN
    manifest_path=main/"artifact-manifest.json"
    evidence=Path(__file__).resolve().parents[3]/"records/figure-reviews/figure-03/main-paper-draft-2026-10-16.json"
    binding=json.loads(evidence.read_text())["verification"]["artifact_manifest"]
    checksum=binding["sha256"]
    # The October package was archived separately from the other versions.
    # Never replace an existing, incomplete or changed local copy.
    if not main.exists():
        manifest_path=resolve_artifact(binding["path"], expected_sha256=checksum)
        main=manifest_path.parent
    record=json.loads(verified(manifest_path,checksum).read_text())
    old_inputs=main/"build-inputs.json"
    inputs=json.loads(verified(old_inputs,record["artifacts"]["build-inputs.json"]).read_text())
    gpath=parent/"g-logmedian-outcomes.csv"
    binds[str(manifest_path)]=checksum
    binds[str(gpath)]=next(h for path,h in inputs.items() if path.endswith("/g-logmedian-outcomes.csv"))
    g=pd.read_csv(verified(gpath,binds[str(gpath)]))
    old=g.rename(columns={"fish_id":"fish","trial_number":"trial","response_minus_baseline_logmedian":"vigor"})
    old["condition"]=old.condition_id.str.capitalize()
    np.testing.assert_allclose(old.response_logmedian-old.baseline_logmedian,old.vigor,atol=1e-12,equal_nan=True)
    fish_path=main/"acquisition-scores.csv"
    binds[str(fish_path)]=record["artifacts"]["acquisition-scores.csv"]
    stored=pd.read_csv(verified(fish_path,binds[str(fish_path)])).set_index("fish_id").acquisition_score
    bundles.append(("october",old[["fish","trial","condition","vigor"]],stored))
    for idx,dirname in enumerate(DRAFTS):
        d=versions/dirname
        meta=d/"preview.json"
        preview=json.loads(meta.read_text())
        binds[str(meta)]=digest(meta)
        files={f["path"]:f["sha256"] for f in preview["artifacts"]}
        for name in ("trials.parquet","fish.csv"):
            binds[str(d/name)]=files[name]
            verified(d/name,files[name])
        df=pd.read_parquet(d/"trials.parquet")
        t=df[["fish","trial","condition","primary_outcome"]].rename(columns={"primary_outcome":"vigor"})
        bundles.append((("dec05","dec07")[idx],t,pd.read_csv(d/"fish.csv").set_index("fish").score))
    native=[]
    for name,t,saved in bundles:
        for phase in ("train","test"):
            direct=direct_scores(t,"vigor",phase,coverage=0)
            if phase=="train":
                np.testing.assert_allclose(direct.score.reindex(saved.index),saved,atol=1e-12,equal_nan=True)
            native.append(direct.join(t.groupby("fish").condition.first()).assign(method=name+"_"+phase,
                                                                                 cohort="native").reset_index())
    for pair in (("october","dec07"),("dec05","dec07")):
        # Form a separate pairwise intersection; December-only fish must remain in the December comparison.
        left=next(t for name,t,_ in bundles if name==pair[0])
        right=bundles[-1][1]
        matched=left.merge(right,on=["fish","trial"],suffixes=("_a","_b"),validate="one_to_one")
        matched=matched.dropna(subset=["vigor_a","vigor_b"]).rename(columns={"condition_b":"condition"})
        for name,c in zip(pair,("vigor_a","vigor_b"),strict=True):
            for phase in ("train","test"):
                native.append(direct_scores(matched,c,phase,coverage=0).join(matched.groupby("fish").condition.first())
                              .assign(method=name+"_"+phase,cohort="common_"+"_".join(pair)).reset_index())
    return pd.concat(native,ignore_index=True)


def operational_ablation(raw, roster):
    base=early.trials_at_margin(raw,100)
    scale=early.blinded_pre(base).set_index("fish").pre_mad
    no_floor=base.copy()
    valid=no_floor.baseline_tracking.ge(.9)&no_floor.response_tracking.ge(.9)&no_floor.reason.ne("unrelated shock")
    no_floor["vigor"]=no_floor.raw_contrast.where(valid)
    recipes=[
        ("primary_repeat",base,10,"day","pre_mad","repeat"),
        ("median_instead_of_repeat",base,10,"day","pre_mad","median"),
        ("fixed_20pct_instead_of_mad",base,10,"day","20pct","repeat"),
        ("all_pre_instead_of_late_pre",base,5,"day","pre_mad","repeat"),
        ("hold_out_fish_instead_of_day",base,10,"fish","pre_mad","repeat"),
        ("relax_moving_floor",no_floor,10,"day","pre_mad","repeat"),
        ("zero_timing_margin",early.trials_at_margin(raw,0),10,"day","pre_mad","repeat"),
    ]
    sets=[]
    for name,t,first,holdout,margin,method in recipes:
        profiles=early.build_profiles(roster,t,first)
        # Keep the blinded 100-ms Pre noise scale fixed as the previously specified one-factor comparator.
        score=early.classify(profiles,scale,holdout=holdout,margin_kind=margin)
        part=score[["fish","condition","n_pre","n_test","n_reference","margin_log"]].copy()
        part["method"]="ablation_"+name
        part["assessable"]=score[method+"_assessable"]
        part["flag"]=score[method+"_flag"].where(part.assessable)
        part["score"]=score["median_shift" if method=="median" else "repeat_score"]
        part["tail"]=score[method+"_tail"]
        part["reason"]=score[method+"_reason"]
        sets.append(part)
    return pd.concat(sets,ignore_index=True)


def aggregate_movement(w, inv):
    index=["fish","trial"]
    base=w[w.side.eq("baseline")].set_index(index)
    cue=w[w.side.eq("response")].set_index(index)
    valid=base.coverage.ge(.9)&cue.coverage.ge(.9)&~cue.overlap
    if not base.index.equals(cue.index):
        raise ValueError("Window keys differ")
    trial_scores=(cue[list(METRICS)]-base[list(METRICS)]).where(valid,axis=0)
    # Separate stopping from already immobile fish and use the directly recorded cue.
    trial_scores["swimming_to_immobility"]=cue.immobility.where(valid & base.moving_nodes.gt(0))
    rates=[]
    for name in trial_scores:
        for phase in ("train","test"):
            part=direct_scores(trial_scores.reset_index(),name,phase)
            part=inv[["condition"]].join(part)
            part["method"]="behavior_"+name+"_"+phase
            part["assessable"]=part.score.notna()
            part["flag"]=np.nan
            part["score_direction"]="Pre minus phase cue effect"
            rates.append(part.reset_index())
    return pd.concat(rates,ignore_index=True),trial_scores.reset_index()


def run(data, versions, output):
    if output.exists():
        raise FileExistsError(output)
    roster,raw=read_inputs(data/SHARD)
    inv=roster.set_index("fish",verify_integrity=True)
    prov=json.loads((data/SHARD/"input-provenance.json").read_text())
    binds,_=pilots.authenticate(data)
    historical_scores=historical(versions,raw,inv,binds)
    legacy_orig=pilots.decisions(data,inv)
    prior=data/"delay-expression-comparison-20261207-v1"
    pilot_record=json.loads((prior/"pilot-manifest.json").read_text())
    pilot_path=prior/"pilot-fish.csv"
    published=pd.read_csv(verified(pilot_path,pilot_record["members"]["pilot-fish.csv"]))
    fields=["method","fish","condition","assessable","positive","score"]
    key=["method","fish"]
    a,b=[t[fields].sort_values(key).reset_index(drop=True) for t in (published,legacy_orig)]
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1e-12)
    binds[str(pilot_path)]=digest(pilot_path)
    original=a.rename(columns={"positive":"flag"})
    original["method"]="saved_"+original.method
    original["flag"]=original.flag.where(original.assessable)
    ablations=operational_ablation(raw,roster)
    primary=ablations.query("method=='ablation_primary_repeat'").set_index("fish")
    earlier=prior/"test-fish.csv"
    expected=json.loads((prior/"test-manifest.json").read_text())["files"][earlier.name]
    bound=pd.read_csv(verified(earlier,expected)).set_index("fish").reindex(primary.index)
    assert (primary.assessable==bound.repeat_assessable).all()
    assert (primary.flag.eq(True)==bound.repeat_flag).all()
    binds[str(earlier)]=expected
    print("Replayed historical and pilot scores. Starting frame checks.",flush=True)
    core=raw[raw.trial.between(5,14)|raw.trial.between(40,69)]
    w,src=movement_trials(inv,core,prov)
    move,trial_scores=aggregate_movement(w,inv)
    direct=historical_scores[historical_scores.cohort.eq("native")].copy()
    direct["assessable"]=direct.score.notna()
    direct["flag"]=np.nan
    result=pd.concat([original,ablations,move,direct],ignore_index=True)
    if result.duplicated(key).any():
        raise ValueError("Duplicate method and fish")
    outtables={"fish.csv":result,"history-common.csv":historical_scores,"behavior-windows.parquet":w,
               "behavior-trials.csv":trial_scores,"signed-source.csv":src}
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/"direct"
        stage.mkdir()
        for name,table in outtables.items():
            path=stage/name
            if name.endswith(".parquet"):
                table.to_parquet(path,index=False)
            else:
                table.to_csv(path,index=False)
        shutil.copyfile(__file__,stage/"producer.py")
        for p in (Path(__file__).with_name("delay_pilot_comparison.py"),Path(early.__file__),
                  Path(__file__).with_name("delay_score_inputs.py"),Path(__file__).with_name("classify_delay_vigor.py"),
                  Path(__file__).resolve().parents[3]/"uv.lock"):
            binds[str(p)]=digest(p)
        record=dict(command=sys.orig_argv,python=sys.version,inputs=binds,
            methods=METRICS|{"swimming_to_immobility":"cue immobile on observed valid nodes with pre-cue swimming"},
            direct_design="Native October and December reproduced with minimum one finite trial per epoch; early Test here always CS65-69. Matched comparisons use identical fish/trial keys and finite values in both dated versions. Between-generation comparisons can conflate changes in detector, cohorts and input production. Historic October data remain historical.",
            movement_design="Pre CS5-14, late Train CS40-64, early Test CS65-69, prespecified >=60% within-epoch eligible trials. Per-trial delta = response minus baseline, or cue immobility given baseline motion for the transition endpoint. Overall score = median Pre delta minus median Train or Test delta; sign is descriptive. Censor invalid and boundary-contacting intervals for lengths. Starts and ends per second among consecutive valid at-risk nodes. Retain all fish; >=90% tracking per window and unrelated shock screen.",
            signed_limit="Raw signed distal angle on authenticated full frame grids only. Sign is in camera coordinates. Anatomical left/right and intended swim direction cannot be inferred. First-bout excursion is the signed extremum over the first fully observed bout relative to its own start and is not necessarily the first bend.",
            ablation="One change at a time from the repeated early-Test rule. Calibrate scoring and references on each resulting eligibility set. Compare intersection of assessable fish as well as native flags. Blinded Pre noise margins always use the authenticated original 100-ms 10%-floor scale.",
            files={p.name:digest(p) for p in stage.iterdir()})
        (stage/"manifest.json").write_text(json.dumps(record,indent=2))
        stage.rename(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","versions","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    run(canonical_pc_reference(args.data), pc_read_path(args.versions), canonical_pc_reference(args.output))
