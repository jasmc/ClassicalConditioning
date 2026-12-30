"""Apply the 02 full-recording comparison to 03 without importing its page numbers."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy

from classical_conditioning.reviews.imaging_cue_pair import before, shared_interval, binned, bin3, capped
from classical_conditioning.reviews.imaging_cue_slot import contained, dark_rows
from classical_conditioning.reviews.imaging_cue_trace import selected_pairs, decode, span
from classical_conditioning.reviews.imaging_startup import batches
from classical_conditioning.reviews.imaging_recording import schedule, pulse_span, rank_profile, slot_keys
from classical_conditioning.reviews.imaging_top_transfer import (
    alternatives, check_scenarios, pair_by_offset, compare_masks,
)
from scripts.reviews.imaging_top_inputs import (
    REC, STEM, PRIOR, TOP, BASE, HISTORY, ROOT, DATA, DEST, ORIGINS, PINS,
    digest, save, verify, read, dump, clean, now,
)
from scripts.reviews.imaging_dense_trials import ARCH
from scripts.reviews.imaging_cue_trace import dark_intervals, cue_support, page_intervals, gate_mask, save_arrays
from scripts.reviews.imaging_cue_pair import anatomy
from scripts.reviews.imaging_recording import controller, listing
from scripts.reviews.imaging_cue_coverage import read_row_maxima
from scripts.reviews.imaging_visit_comparison import Search, band, corr, crop, MARGIN
from scripts.reviews.imaging_visits import match_depth

TEMPLATE = "2a5cd2090325282074e1499cb0a2bfa73d4791c1482fedfd3935425c113b124e"
LIB = ROOT/"src/classical_conditioning/reviews/imaging_top_transfer.py"


def records(folder, name):
    frame=pd.read_csv(folder/(name+".csv"))
    return frame.loc[frame.recording.eq(REC)].reset_index(drop=True)


def protocol(stim, out):
    raw=pd.concat(batches(stim,"protocol"),ignore_index=True)
    raw["line"]=raw.index+2
    cs,us=[raw[raw.Type.eq(t)].sort_values("Beg",kind="stable").reset_index(drop=True)
           for t in ("Cycle","Reinforcer")]
    events=pd.read_csv(out/"edges.csv")
    before=pd.read_csv(PRIOR/"behavior-edges.csv")
    pd.testing.assert_frame_equal(events,before[events.columns],check_dtype=False,rtol=0,atol=1e-6)
    assert len(events)==2*len(raw) and not events.duplicated(["type","event","edge"]).any()
    for e in events.itertuples():
        row=(cs if e.type=="Cycle" else us).iloc[e.event-1]
        assert row.line==e.source_line and row["Beg" if e.edge=="onset" else "End"]==e.logged_event_absolute_ms
        assert e.grid_status==e.tracking_clock_status=="supported"
    joins=pd.read_csv(HISTORY/"join-comparison.csv")
    trial=pd.read_csv(ARCH/"windows.csv").rename(columns={"CS":"target_CS","local":"local_trial"})
    trial["plane"]=trial.slot-1
    pairs,_=selected_pairs(list(zip(cs.Beg,cs.End)),list(zip(us.Beg,us.End)),trial.target_CS.tolist())
    assert all(dict(pairs).get(r.target_CS,0)==r.US for r in trial.itertuples())
    return cs,us,trial,joins,events,dict(pairs)


def timing_checks(cs, us, pairs, raw):
    active = [(c.Beg, i, pairs.get(i, 0), 1 if i in pairs else 0)
              for i, c in enumerate(cs.itertuples(), 1)]
    active += [(u.Beg, 0, i, 2) for i, u in enumerate(us.itertuples(), 1) if i not in pairs.values()]
    plans = records(TOP, "planned-commands")
    assert set(plans.template) == {10, 172}
    for path in plans.path.unique():
        assert raw[Path(path)] == TEMPLATE
        commands = pd.DataFrame(schedule(Path(path).read_text(encoding="utf-8-sig").splitlines()))
        log = pd.DataFrame(sorted(active), columns=["onset_ms","CS","US","observed"])
        np.testing.assert_array_equal(commands.kind, log.observed)
        merged = pd.concat([log,commands],axis=1)
        for t in (10,172):
            plan = plans.loc[plans.template.eq(t)].sort_values("CS")
            stim = merged.loc[merged.CS.gt(0)]
            np.testing.assert_array_equal(stim[["CS","template_line","planned_um"]],
                                          plan[["CS","CS_template_line","at_CS_um"]])
    step = np.diff(merged.kind.eq(2).astype(int))
    delta = np.diff(merged.onset_ms)-np.diff(merged.nominal_elapsed_ms)
    waits = {}
    for w in (0,350,500):
        residual = delta-step*w
        merged[f"to_next_error_{w}_ms"] = np.r_[residual, np.nan]
        waits[w] = np.mean(abs(residual))
    return merged, waits


def clocks_and_gates(info, maxima, us, pairs, zero, n):
    landmarks = records(TOP, "clock-landmarks")
    anchor = float(landmarks.start_rel_ms.iloc[0])
    rate = float(records(TOP,"clock-summary").rate_ms_h.iloc[0])
    limits = (anchor, float(landmarks.end_rel_ms.iloc[-1]))
    fits = read(DEST/"inputs.json")["fits"]
    with np.load(TOP/(REC+"-returns.npz")) as data:
        returns = data["ms"]
    np.testing.assert_array_equal(returns, pd.read_csv(PRIOR/"returns-and-peaks.csv").return_ms)
    assert abs(rate-fits[str(ORIGINS[0])]["slope_ms_h"]) < 1e-6
    gates = dark_intervals(maxima,1,info["period_for_gate_detection_ms"])
    observed = pd.read_csv(DEST/"dark-intervals.csv")
    np.testing.assert_allclose(np.asarray(gates,float),observed.to_numpy(float),atol=1e-8,rtol=0)
    assert len(gates)==len(us)+1 and not gates[-1][2] and all(g[2] for g in gates[:-1])
    assert landmarks.matched.all() and landmarks.US.tolist()==list(range(1,len(us)+1))
    clocks = {a:page_intervals(returns,a,n,anchor,rate) for a in ORIGINS}
    alternatives = {}
    for a in ORIGINS:
        p = pd.read_csv(DEST/"pmt.csv").query("first_return_page==@a")
        slope = np.polyfit(p.hours[:33],p.mid_ms[:33],1)[0]
        alternatives[a] = {k:page_intervals(returns,a,n,anchor,r) for k,r in
                           (("constant",0),("refit",fits[str(a)]["slope_ms_h"]),("early",slope))}
    paired = {v:k for k,v in pairs.items()}
    pulses = []
    for i, u in enumerate(us.itertuples(),1):
        g = gates[i-1]
        beg,end = zero(u.Beg), zero(u.End)
        old = landmarks.iloc[i-1]
        np.testing.assert_allclose([beg,end,*g[:2]],[old.start_rel_ms,old.end_rel_ms,
                                   old.start_page,old.stop_page_exclusive],atol=1e-6,rtol=0)
        row = dict(US=i, CS=paired.get(i,0), line=u.line, onset=u.Beg, duration_ms=u.End-u.Beg,
                   first_row_page=g[0], stop_page=g[1])
        for a,(start,stop) in clocks.items():
            value = pulse_span(start,stop,g,beg,end)
            row.update({f"{k}_{a}":v for k,v in value.items()})
        pulses.append(row)
    result = dict(rate_ms_h=rate, fits={str(a):fits[str(a)] for a in ORIGINS},
                  anchor_ms=anchor, last_ms=limits[1], terminal=gates[-1], returns=len(returns))
    return clocks, alternatives, limits, gates, pd.DataFrame(pulses), result


def reconcile(out, raw, movie, info, maxima):
    stim, = [p for p in raw if p.name.endswith("stim control.txt") and p.name.startswith(REC)]
    cs,us,trials,joins,events,pairs = protocol(stim,out)
    assert (len(cs),len(us),len(pairs))==(74,66,40)
    slots = slot_keys(trials)
    assert sorted(slots)==list(range(1,16))
    for j in joins.itertuples():
        assert listing(slots[j.plane+1])==j.selected_CS
    commands,waits = timing_checks(cs,us,pairs,raw)
    visits,plans = records(TOP,"visits"),commands.loc[commands.CS.gt(0)].set_index("CS")
    archive = pd.read_csv(ARCH/"archive.csv",float_precision="round_trip")
    windows = pd.read_csv(ARCH/"windows.csv").set_index("CS")
    ledger = pd.read_csv(out/"pages.csv",float_precision="round_trip")
    base = pd.Timestamp(read(TOP/(REC+"-feedback.json"))["origin"]).value//1000-3600000000
    def zero(ms):
        return (ms*1000-base)/1000
    clocks,alt,limits,gates,pulses,summary = clocks_and_gates(info,maxima,us,pairs,zero,len(ledger))
    zeros = zero(cs.Beg.to_numpy())
    lengths = (cs.End-cs.Beg).to_numpy()
    logs = controller(movie,clocks,zeros,lengths)
    mask = gate_mask(len(ledger),gates)
    archive["good"] = ~archive.bad
    archive["gate"] = mask[archive.page.to_numpy()-1]
    grid = pd.read_csv(PRIOR/"cue-grid-support.csv").set_index("CS")
    expected = pd.read_csv(PRIOR/"cue-coverage.csv").set_index("CS")
    delays = {c:int(us.iloc[u-1].Beg-cs.iloc[c-1].Beg) for c,u in pairs.items()}
    cutoff = min(delays.values())
    summary.update(cutoff=cutoff, wait_mae_ms=waits, grid_rows=grid.grid_rows.sum(), slots=slots)
    allpages,models,rows = [],[],[]
    for cue,c in enumerate(cs.itertuples(),1):
        vis,ref = visits.iloc[cue-1], expected.loc[cue]
        pulse = pairs.get(cue,0)
        duration = lengths[cue-1]
        beg = zeros[cue-1]
        interval = (beg,beg+duration)
        keep = cue_support(list(clocks.values()),interval,limits,mask)
        assert c.line==vis.source_line==ref.source_line==grid.at[cue,"line"]
        assert vis.CS==cue and int(vis.planned_relative_um)==plans.at[cue,"planned_um"]
        assert listing(keep["clear"])==ref.clear_pages
        assert abs(duration-keep["support_ms"]-ref.clipped_ms)<.001
        for k in ("common","dark","clear","boundary"):
            assert len(keep[k])==ref[k]
        e = events[events.source_line.eq(c.line)].sort_values("relative_ms")
        assert len(e)==2 and e.grid_id.iloc[0]==grid.at[cue,"first_grid_id"]
        assert grid.at[cue,"expected_rows"]==grid.at[cue,"grid_rows"]==e.grid_id.diff().iloc[1]
        assert grid.at[cue,"weak"]==grid.at[cue,"breaks"]==0
        slot = 0 if pd.isna(vis.slot) else int(vis.slot)
        assert (cue in windows.index)==bool(slot)
        if slot:
            assert windows.at[cue,"slot"]==slot and slots[slot][windows.at[cue,"local"]]==cue
        record = dict(CS=cue, US=pulse, line=c.line, block=int(vis.block), slot=slot,
                      planned_um=int(vis.planned_relative_um), archived=bool(slot), onset=c.Beg,
                      duration_ms=duration, pulse_latency_ms=delays.get(cue,np.nan),
                      grid_first=e.grid_id.iloc[0],grid_n=grid.at[cue,"grid_rows"],
                      capture_first=e.capture_first_id.iloc[0], beyond_ms=duration-keep["support_ms"],
                      shared=len(keep["common"]), gated=len(keep["dark"]), clear=len(keep["clear"]),
                      survey=int(vis.estimated_stack_index), survey_wide=int(vis.wide_stack_index))
        context = np.arange(min(keep["common"])-4,max(keep["common"])+6)
        idx = context-1
        table = pd.DataFrame(dict(CS=cue,page=context,gate=mask[idx],dark_rows=dark_rows(context,gates),
                                   legacy_ms=ledger.legacy_ms.to_numpy()[idx]-beg,
                                   shared_clear=np.isin(context,keep["clear"])))
        assert np.array_equal(table.dark_rows.gt(0),table.gate)
        spans = []
        for (a,(start,stop)),full in zip(clocks.items(),keep["by_clock"],strict=True):
            left,right = start-beg,stop-beg
            unclipped = np.flatnonzero((left>=0)&(right<=duration)&(left<right))+1
            clear = [p for p in full if not mask[p-1]]
            pre = before(clear,left,right,cutoff)
            assert all(p in context for p in unclipped)
            table[f"begin_{a}"],table[f"end_{a}"] = left[idx],right[idx]
            table[f"unclipped_{a}"] = table.page.isin(unclipped)
            table[f"full_{a}"],table[f"early_{a}"] = table.page.isin(full),table.page.isin(pre)
            spans.append(span(keep["clear"],left,right))
            row = dict(**record,origin=a,first=full[0],last=full[-1],unclipped=len(unclipped),
                       full=len(full),clear_model=len(clear),early=len(pre),early_ids=listing(pre),
                       clear_start=spans[-1][0],clear_stop=spans[-1][1])
            for label,t in (("base",8994),("pilot",8996),("nominal",9000),("actual_or_nominal",delays.get(cue,9000))):
                selected = before(clear,left,right,t)
                row[label] = len(selected)
                row[label+"_delta"] = len(set(selected)^set(pre))
            for k,clock in alt[a].items():
                other = cue_support([clock],interval,limits,mask)
                row[k+"_changed"] = len(set(full)^set(other["common"]))
                row[k+"_clear_changed"] = len(set(clear)^set(other["clear"]))
            models.append(row)
        table["both"] = table.early_2 & table.early_3
        stable = table.page[table.both].tolist()
        assert (np.diff(stable)==1).all() and set(stable)<=set(keep["clear"])
        t0,t1 = shared_interval(spans)
        record.update(early=len(stable),first=stable[0],last=stable[-1],start_ms=t0,stop_ms=t1)
        if slot:
            old = archive[archive.CS==cue]
            good = old[old.strict_start & old.good]
            assert set(stable)<=set(old.page)
            record.update(legacy=old.strict_start.sum(),good=len(good),good_gate=good.gate.sum(),
                          good_both=good.page.isin(stable).sum(),archived_index=windows.at[cue,"depth"],
                          literal=" ".join(str(int(r.plane)+1) for r in joins.itertuples()
                                           if str(cue) in r.absolute_lookup_CS.split()) or "absent")
        rows.append(record)
        allpages.append(table)
    cues = pd.DataFrame(rows)
    scenarios = pd.DataFrame(models)
    pages = pd.concat(allpages,ignore_index=True)
    lo,hi = cues.start_ms.max(),cues.stop_ms.min()
    summary["intersection_ms"] = [lo,hi]
    pages["inside"] = False
    for cue,g in pages.loc[pages.shared_clear].groupby("CS"):
        selected = contained(g.page,[(g[f"begin_{a}"],g[f"end_{a}"]) for a in ORIGINS],(lo,hi))
        pages.loc[g.index,"inside"] = g.page.isin(selected)
    archive = archive.merge(pages[["CS","page","both","early_2","early_3","inside"]],
                            on=["CS","page"],how="left",validate="1:1")
    for k in ("both","early_2","early_3","inside"):
        archive[k] = archive[k].eq(True)
    archive["session_start"] = archive.in_cue & archive.legacy_relative_ms.lt(cutoff)
    archive["actual_or_nominal"] = archive.in_cue & archive.legacy_relative_ms.lt(archive.CS.map(delays).fillna(9000))
    assert archive.both.sum()==cues.loc[cues.archived,"early"].sum()
    assert not archive.loc[archive.both,"gate"].any()
    # Each logged edge survives an imaging join, including the 26 US without a cue.
    mapping = pd.concat([cues[["CS","slot"]].assign(type="Cycle",event=cues.CS),
                         pulses[["CS","US"]].rename(columns={"US":"event"}).assign(type="Reinforcer")])
    mapping["slot"] = mapping.CS.map(cues.set_index("CS").slot).fillna(0).astype(int)
    joined = events.merge(mapping,on=["type","event"],how="left",validate="m:1")
    assert joined.CS.notna().all()
    pd.testing.assert_frame_equal(joined[events.columns],pd.read_csv(out/"edges.csv"),check_exact=True)
    assert check_scenarios(events,cues,joined)==summary["grid_rows"]
    zeros=hashlib.sha256(bytes(398*625*8)).hexdigest()
    archive["all_zero"]=archive.stored_hash.eq(zeros)
    assert archive.loc[archive.all_zero,"stored_mean"].eq(0).all()
    flags=compare_masks(archive)
    archive["screen_defined"]=flags.defined
    archive["abs_screen"]=flags.absolute.where(flags.defined)
    archive["drop_screen"]=flags.drop_only.where(flags.defined)
    cues["archive_zero"]=cues.CS.map(archive.groupby("CS").all_zero.sum())
    cues["archive_n"]=cues.CS.map(windows.entries)
    return dict(cues=cues,scenarios=scenarios,scans=pages,commands=commands,pulses=pulses,
                controller=logs,membership=archive,joined=joined),summary

def spatial(t, result, movie, info, maxima, sampled):
    stack = anatomy(Path(sampled["anatomy"]).read_bytes())
    with np.load(TOP/(REC+"-samples.npz")) as data:
        np.testing.assert_array_equal(bin3(stack).astype("f4"),data["stack"])
        survey,ref = data["images"],data["stack"]
    assert len(stack)==50
    native = [band(im) for im in stack]
    count = int(t["cues"].early.min())
    assert count>=6
    result["matched_n"] = count
    pages = t["scans"]
    groups = {c:g for c,g in pages.groupby("CS")}
    checks = {v["id"]:v for v in sampled["windows"] if v["kind"]=="CS"}
    n = info["stride"]
    assert set(checks)==set(groups)
    def analyze(c):
        g = groups[c]
        first = int(g.page.iloc[0])
        with movie.open("rb") as f:
            f.seek(8+(first-1)*n)
            block = f.read(len(g)*n)
        images = decode(block,625,398,162)
        np.testing.assert_array_equal(images.max(axis=2),maxima[g.page.to_numpy()-1])
        v = checks[c]
        piece = block[(v["start"]-first)*n:(v["last"]-first+1)*n]
        assert hashlib.sha256(piece).hexdigest()==v["sha256"]
        np.testing.assert_array_equal(binned(decode(piece,625,398,162)),survey[v["image"]])
        profiles,peaks,motion = [],[],[]
        def profile(key,scores,shifts,radius):
            best = rank_profile(scores,shifts,radius)
            peaks.append(dict(CS=c,series=key,**best))
            for z,(value,(dy,dx)) in enumerate(zip(scores,shifts,strict=True)):
                profiles.append(dict(CS=c,series=key,index0=z,score=value,dy=dy,dx=dx,radius=radius))
        def pick(col,limit=None):
            selected = g.page[g[col]].to_numpy()[:limit]
            assert selected.size and not g.gate[g.page.isin(selected)].any()
            return images[selected-first]
        chosen = pick("both",count)
        for label,subset in (("matched",chosen),("origin2",pick("early_2")),("origin3",pick("early_3")),
                             ("inside",pick("inside"))):
            query = Search(band(subset.mean(0)))
            peaks_z = [query.peak(im) for im in native]
            scores,y,x = zip(*peaks_z)
            profile(label,scores,list(zip(y,x)),MARGIN)
        for label,radius in (("bounded",12),("wide",30)):
            scores,shifts = match_depth(capped(bin3(chosen.mean(0))[None]),capped(ref),
                                        radius=radius,fine=1.1,coarse=5)
            profile(label,scores[0],shifts[0],radius)
        total = chosen.sum(axis=0,dtype=float)
        for p,image in zip(g.page[g.both].tolist()[:count],chosen,strict=True):
            score,dy,dx = Search(band(image)).peak(band((total-image)/(count-1)))
            motion.append(dict(CS=c,page=p,score=score,dy=dy,dx=dx,boundary=max(abs(dx),abs(dy))==MARGIN))
        return c, {k:pick(col,lim).mean(0) for k,col,lim in (
            ('matched','both',count),('inside','inside',None),('origin2','early_2',None),
            ('origin3','early_3',None))}, profiles, peaks, motion, hashlib.sha256(block).hexdigest()

    profiles, peaks, motion, means, hashes = [],[],[],[],[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for c,part,p,k,m,h in pool.map(analyze,sorted(groups)):
            assert c==len(means)+1
            profiles.extend(p)
            peaks.extend(k)
            motion.extend(m)
            means.append(part)
            hashes.append(h)
            if c%10==0 or c==74:
                print(now(),"through CS",c,flush=True)
    t["profiles"],t["peaks"],t["motion"] = map(pd.DataFrame,(profiles,peaks,motion))
    z = t["peaks"].pivot(index="CS",columns="series",values="z")
    for key in z.columns:
        t["cues"][key] = t["cues"].CS.map(z[key])
    t["cues"]["context_sha256"] = hashes
    t["cues"]["inside_n"] = t["cues"].CS.map(pages.groupby("CS").inside.sum())
    t["scenarios"]["native_z"] = np.where(t["scenarios"].origin==2,
        t["scenarios"].CS.map(z.origin2),t["scenarios"].CS.map(z.origin3))
    t["scans"]["matched"] = pages.both & pages.both.groupby(pages.CS).cumsum().le(count)
    return {k:np.stack([v[k] for v in means]) for k in means[0]}


def positions(t, result, means):
    slots = result["slots"]
    cues = t["cues"].set_index("CS")
    filtered = {c:band(means[c-1]) for c in cues.index}
    searches = {c:Search(f) for c,f in filtered.items()}
    def fit(i,j):
        score,y,x = searches[j].peak(filtered[i])
        return dict(ref_CS=i,test_CS=j,dy=y,dx=x,boundary=max(abs(y),abs(x))==MARGIN,
                    unshifted=corr(crop(filtered[i]),crop(filtered[j])),shifted=score)
    fits,ranking,summary = [],[],[]
    for slot,cs in slots.items():
        a,b,c,d = cs
        assert cues.loc[list(cs),"planned_um"].nunique()==1
        comparisons = {(i,j):fit(i,j) for i,j in combinations(cs,2)}
        fits.extend(dict(slot=slot,**v) for v in comparisons.values())
        fixed = comparisons[a,c]
        rows = cues.loc[list(cs)]
        desc = dict(slot=slot,planned_um=rows.planned_um.iloc[0],CS=listing(cs),
                    early=rows.early.sum(),good_both=rows.good_both.sum(),
                    within_1=comparisons[a,b]["shifted"],within_2=comparisons[c,d]["shifted"],
                    across_1=fixed["shifted"],across_2=comparisons[b,d]["shifted"],
                    dy=fixed["dy"],dx=fixed["dx"],dy2=comparisons[b,d]["dy"],dx2=comparisons[b,d]["dx"],
                    transfer=corr(crop(filtered[b]),crop(filtered[d],fixed["dy"],fixed["dx"])),
                    before=comparisons[b,d]["unshifted"], z_first=rows.matched.iloc[:2].mean(),
                    z_second=rows.matched.iloc[2:].mean())
        for key in ("matched","origin2","origin3","inside","bounded","wide","survey","survey_wide"):
            desc[key] = listing(rows[key])
        # Every target gets its own best XY translation, including competing slots.
        for k in (0,1):
            values = [dict(slot=slot,target=m,repeat=k+1,**fit(cs[k],group[k+2])) for m,group in slots.items()]
            ordered = sorted(values,key=lambda r:-r["shifted"])
            for index,entry in enumerate(ordered,1):
                ranking.append(dict(rank=index,**entry))
            desc[f"best_{k+1}"] = ordered[0]["target"]
            desc[f"margin_{k+1}"] = comparisons[cs[k],cs[k+2]]["shifted"]-max(
                e["shifted"] for e in values if e["target"]!=slot)
        summary.append(desc)
    t["translation"],t["ranking"],t["planes"] = map(pd.DataFrame,(fits,ranking,summary))


def competition(t, images, slots, series):
    """No Z prior in the image comparisons. Reuse first-pair displacements for each candidate."""
    filtered={c:band(images[c-1]) for cs in slots.values() for c in cs}
    searches={k:Search(v) for k,v in filtered.items()}
    offsets=t["planes"].sort_values("slot").planned_um.to_numpy()
    keys=sorted(slots)
    assert keys==list(range(1,16))
    results=[]
    def pair(src,dst):
        a,b=slots[src][:2]
        c,d=slots[dst][2:]
        first,y,x=searches[c].peak(filtered[a])
        fixed=corr(crop(filtered[b]),crop(filtered[d],y,x))
        second=searches[d].peak(filtered[b])[0]
        return first,second,fixed
    scores=np.array([[pair(i,j) for j in keys] for i in keys])
    if series=="matched":
        for i in (0,1):
            mat=t["ranking"].query("repeat==@i+1").pivot(index="slot",columns="target",values="shifted")
            np.testing.assert_allclose(scores[:,:,i],mat,rtol=0,atol=1.e-6)
        np.testing.assert_allclose(scores[:,:,2].diagonal(),t["planes"].transfer,rtol=0,atol=1.e-6)
    for i,repeat in enumerate(("first","second","fixed")):
        matrix=scores[:,:,i]
        metrics=alternatives(matrix,offsets)
        for k,pos in enumerate(offsets):
            results.append(dict(series=series,repeat=repeat,slot=k+1,planned_um=pos,
                **{name:v[k] for name,v in metrics.items()}))
    return pd.DataFrame(results)


def compare_fish(t,means,result):
    slots=result["slots"]
    positions(t,result,means["matched"])
    ref={name:pd.read_csv(BASE/(name+".csv")) for name in ("ranking","planes","cues","scans")}
    refslots={int(r.slot):tuple(map(int,r.CS.split())) for r in ref["planes"].itertuples()}
    with np.load(BASE/"means.npz",allow_pickle=False) as f:
        baseline=competition(ref,f["means"],refslots,"matched")
    baseline.insert(0,"recording","20240910_02")
    checks=[competition(t,images,slots,key) for key,images in means.items()]
    combined=pd.concat(checks,ignore_index=True)
    combined.insert(0,"recording",REC)
    t["alternatives"]=pd.concat([baseline,combined],ignore_index=True)
    t["comparison"]=pair_by_offset(ref["planes"],t["planes"])
    lag=[]
    for name,data,models in (("20240910_02",ref,(4,5)),(REC,t,ORIGINS)):
        y=data["scans"]
        for a in models:
            x=y[y.matched]
            def mids(c):
                g=x[x.CS==c]
                return (g[f"begin_{a}"]+g[f"end_{a}"]).to_numpy()/2
            for c in range(5,35):
                diff=mids(c+40)-mids(c)
                lag.append(dict(recording=name,origin=a,first_CS=c,later_CS=c+40,
                                min_ms=diff.min(),max_ms=diff.max()))
    t["lag"]=pd.DataFrame(lag)
    for name,data in (("20240910_02",ref),(REC,t)):
        assert data["cues"].query("block==1").US.eq(0).all()
        assert data["cues"].query("block==2").US.gt(0).all()
    # Independently preserve the prior bounded six-page comparison, with its own denominator.
    survey=pd.read_csv(TOP/"bounded-repeats.csv")
    t["survey"]=survey[survey.recording.isin(["20240910_02",REC])].reset_index(drop=True)

def run(out, clock_pin, archive_pin):
    start=now()
    assert __debug__ and Path.cwd().resolve()==ROOT and out==DEST.resolve()
    assert digest(out/"inputs.json")==clock_pin
    stage=read(out/"inputs.json")
    assert set(p.name for p in out.iterdir())==set(stage["files"])|{"inputs.json"}
    assert all(digest(out/k)==v for k,v in stage["files"].items())
    assert stage["recording"]==REC
    inputs={str(k):v for k,v in PINS.items()}
    for p,pin in PINS.items():
        verify(p,pin)
    hist=verify(ARCH,archive_pin)
    assert hist["execution"]["readback"]=="passed" and hist["inputs"]==stage["inputs"]==inputs
    inputs[str(ARCH)]=archive_pin
    code={**stage["code"],**hist["code"]}
    for p in (LIB,Path(__file__),ROOT/"tests/test_imaging_top_transfer.py"):
        code[p.relative_to(ROOT).as_posix()]=digest(p)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    raw={Path(p):h for p,h in {**stage["raw"],**hist["raw"]}.items()}
    movie,=[p for p in raw if p.name==STEM+"_green.tif"]
    assert raw[movie]==stage["movie"]["raw_sha256"]
    sampled=read(TOP/(REC+"-windows.json"))
    raw[Path(sampled["anatomy"])]=sampled["anatomy_hash"]
    for p in records(TOP,"planned-commands").path.unique():
        raw[Path(p)]=TEMPLATE
    stats={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    for p,h in raw.items():
        if p!=movie and p.suffix!=".h5" and (str(p) not in stage["raw"] or p.parent==movie.parent and p.suffix==".txt"):
            assert digest(p)==h
    info=dict(**stage["movie"],period_for_gate_detection_ms=stage["feedback"]["period_ms"])
    with np.load(PRIOR/"row-maxima.npz",allow_pickle=False) as data:
        maxima=data["maxima"]
    tables,result=reconcile(out,raw,movie,info,maxima)
    windows=pd.read_csv(ARCH/"windows.csv")
    blocks=[dict(start=r.first,last=r.last,sha256=r.window_sha256) for r in windows.itertuples()]
    assert len(blocks)==60
    def scan():
        with movie.open("rb") as stream:
            header=stream.read(162)
        actual,sha=read_row_maxima(movie,header,625,398,info["pages"],blocks+sampled["windows"])
        np.testing.assert_array_equal(actual,maxima)
        assert info["first_pixel"]==162 and info["raw_sha256"]==raw[movie]==sha
        return sha
    print(now(),"Timing passed, scanning full movie and stack",flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(scan)
        means=spatial(tables,result,movie,info,maxima,sampled)
        compare_fish(tables,means,result)
        result["movie_sha256"]=future.result()
    member=tables["membership"]
    member["raw_zero_rows"]=(maxima[member.page.to_numpy()-1]==0).sum(axis=1)
    member["raw_max"]=maxima[member.page.to_numpy()-1].max(axis=1)
    # CS 34 is a post hoc check of the archive discrepancy, never an exclusion.
    row=windows.loc[windows.CS.eq(34)].iloc[0]
    with movie.open("rb") as stream:
        stream.seek(8+(int(row["first"])-1)*info["stride"])
        block=stream.read(int(row.entries)*info["stride"])
    assert hashlib.sha256(block).hexdigest()==row.window_sha256
    cs34=decode(block,625,398,162)
    issue=member.loc[member.CS.eq(34)].copy()
    issue["raw_min"]=cs34.min(axis=(1,2))
    issue["raw_range"]=issue.raw_max-issue.raw_min
    tables["cs34"]=issue
    result.update(pages=info["pages"],recording=REC,stem=STEM,
                  verified_archive_windows=len(blocks),archive=read(ARCH/"result.json"),
                  rows={name:len(df) for name,df in tables.items()})
    print(now(),result["rows"],flush=True)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert all(digest(Path(k)/"manifest.json")==h for k,h in inputs.items())
    assert stats=={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    from io import StringIO
    for name,df in tables.items():
        df=df.reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(df.to_csv(index=False))),df,
                                      check_dtype=False,atol=1e-7,rtol=0,obj=name)
    for name,df in tables.items():
        save(out/(name+".csv"),df.reset_index(drop=True))
    save_arrays(out,"means.npz",means=means["matched"].astype("f4"),CS=tables["cues"].CS.to_numpy())
    dump(out/"result.json",clean(result))
    for src,name in ((Path(__file__),"producer"),(LIB,"methods"),(Path(__file__).with_name("imaging_top_inputs.py"),"clock")):
        with (out/(name+".py.txt")).open("xb") as file:
            file.write(src.read_bytes())
        assert digest(out/(name+".py.txt"))==digest(src)
    manifest=dict(run=out.name,recording=REC,chat=os.getenv("CODEX_THREAD_ID"),code=code,
        inputs=inputs,raw={str(p):h for p,h in raw.items()},
        selection="All CS and US, nominal slots, both end-relative origins. Compare signed offsets across fish.",
        status="Exploratory acquisition review. Inferred archive page IDs. No exclusions, relabeling or response decisions.",
        execution=dict(start=stage["start"],comparison_start=start,finish=now(),readback="passed",python=sys.version,
            numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            commands=[stage["command"],[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_top_transfer",
                "--destination",str(out),"--clock-pin",clock_pin,"--archive-pin",archive_pin]]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin=digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    cli.add_argument("--archive-pin",required=True)
    cli.add_argument("--clock-pin",required=True)
    args=cli.parse_args()
    run(args.destination.resolve(),args.clock_pin,args.archive_pin)
