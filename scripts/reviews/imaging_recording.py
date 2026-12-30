"""Reconcile a complete top recording. Run after imaging_trial_replay and imaging_recording_inputs."""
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
from classical_conditioning.reviews.imaging_cue_trace import (
    decode, span,
)
from scripts.reviews.imaging_cue_trace import (
    checks, records, START, TOP, COVERAGE, PRIOR, TEMPLATE, ROOT, DATA, REC, STEM,
    digest, save, read, dump, verify, now, save_arrays, clean,
    dark_intervals, cue_support, page_intervals, gate_mask,
)
from scripts.reviews.imaging_visit_comparison import Search, band, corr, crop, MARGIN
from scripts.reviews.imaging_visits import match_depth

from scripts.reviews.imaging_cue_pair import protocol, anatomy
from classical_conditioning.reviews.imaging_cue_slot import contained, dark_rows
from concurrent.futures import ThreadPoolExecutor

from classical_conditioning.reviews.imaging_recording import schedule, pulse_span, rank_profile, slot_keys
from scripts.reviews.imaging_trial_replay import SLOT, PIN, DEST as ARCH, sources
from scripts.reviews.imaging_recording_inputs import DEST
from scripts.reviews.imaging_cue_coverage import read_row_maxima

ARCHIVE_PIN = "69f75a3a161287a331643f1768470cbfc588c2dd66c9b9175263cee43979b567"
ORIGINS = (4, 5)
LIB = ROOT/"src/classical_conditioning/reviews/imaging_recording.py"


def listing(ids):
    return " ".join(map(str, ids))


def timing_checks(cs, us, pairs, raw):
    active = [(c.Beg, i, pairs.get(i, 0), 1 if i in pairs else 0)
              for i, c in enumerate(cs.itertuples(), 1)]
    active += [(u.Beg, 0, i, 2) for i, u in enumerate(us.itertuples(), 1) if i not in pairs.values()]
    plans = records(TOP, "planned-commands")
    assert set(plans.template) == {9, 171}
    for path in plans.path.unique():
        assert raw[Path(path)] == TEMPLATE
        commands = pd.DataFrame(schedule(Path(path).read_text(encoding="utf-8-sig").splitlines()))
        log = pd.DataFrame(sorted(active), columns=["onset_ms","CS","US","observed"])
        np.testing.assert_array_equal(commands.kind, log.observed)
        merged = pd.concat([log,commands],axis=1)
        for t in (9,171):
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
    fits = read(START/"compare.json")["results"]["alternatives"]
    with np.load(TOP/(REC+"-returns.npz")) as data:
        returns = data["ms"]
    np.testing.assert_array_equal(returns, pd.read_csv(PRIOR/"returns-and-peaks.csv").return_ms)
    assert abs(rate-fits["4"]["slope_ms_h"]) < 1e-6
    gates = dark_intervals(maxima,1,info["period_for_gate_detection_ms"])
    observed = pd.read_csv(START/"dark-intervals.csv")
    np.testing.assert_allclose(np.asarray(gates,float),observed.to_numpy(float),atol=1e-8,rtol=0)
    assert len(gates)==len(us)+1 and not gates[-1][2] and all(g[2] for g in gates[:-1])
    assert landmarks.matched.all() and landmarks.US.tolist()==list(range(1,len(us)+1))
    clocks = {a:page_intervals(returns,a,n,anchor,rate) for a in ORIGINS}
    alternatives = {}
    for a in ORIGINS:
        p = pd.read_csv(START/"pmt.csv").query("first_return_page==@a")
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


def controller(movie, clocks, zeros, lengths):
    rows = []
    for name in ("Where is the plane.txt","Drift correction log.txt"):
        lines = (movie.parent/name).read_text(encoding="utf-8-sig").splitlines()
        for line,s in enumerate(lines[1:],2):
            cols = s.strip().split(maxsplit=2)
            if len(cols)<3:
                assert not cols or cols==["0"]
                continue
            p,z,value = cols
            j = int(p)-1
            r = dict(file=name,line=line,page=j+1,stack_log=int(z),value=value)
            for a,(start,stop) in clocks.items():
                lo,hi = start[j]-zeros, stop[j]-zeros
                overlap = np.flatnonzero((lo<lengths)&(hi>0))
                assert len(overlap)<=1
                k = overlap[0] if len(overlap) else np.argmin(abs(lo))
                r.update({f"overlap_CS_{a}":k+1 if len(overlap) else 0, f"nearest_CS_{a}":k+1,
                          f"start_{a}_ms":lo[k],f"end_{a}_ms":hi[k]})
            rows.append(r)
    log = pd.DataFrame(rows)
    assert (log.groupby(["page","stack_log"]).file.nunique()==2).all()
    return log


def reconcile(out, raw, movie, info, maxima):
    stim, = [p for p in raw if p.name.endswith("stim control.txt") and p.name.startswith(REC)]
    cs,us,trials,joins,events,pairs = protocol(stim)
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
    archive["gate"] = mask[archive.page.to_numpy()-1]
    measured = pd.read_csv(COVERAGE/"pages.csv")
    grid = pd.read_csv(PRIOR/"cue-grid-support.csv").set_index("CS")
    expected = records(COVERAGE,"cue-coverage").set_index("CS")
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
        assert (pd.isna(ref.overlapping_logged_US) if not pulse else ref.overlapping_logged_US==pulse)
        for k in ("common","dark","clear","boundary"):
            field = ref[k+"_pages"]
            assert keep[k]==([] if pd.isna(field) else list(map(int,field.split())))
        e = events[events.source_line.eq(c.line)].sort_values("relative_ms")
        assert len(e)==2 and e.grid_id.iloc[0]==grid.at[cue,"first_grid_id"]
        assert grid.at[cue,"expected_rows"]==grid.at[cue,"grid_rows"]==e.grid_id.diff().iloc[1]
        assert grid.at[cue,"weak"]==grid.at[cue,"breaks"]==0
        slot = 0 if pd.isna(vis.slot) else int(vis.slot)
        assert (cue in windows.index)==bool(slot)
        if slot:
            assert windows.at[cue,"slot"]==slot and slots[slot][windows.at[cue,"trial"]]==cue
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
            assert listing(full)==ref[f"pages_origin{a}"]
            np.testing.assert_allclose(start[idx],measured[f"origin{a}_start_rel_ms"].to_numpy()[idx],
                                       rtol=0,atol=.00001)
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
            for label,t in (("pilot",8996),("nominal",9000),("actual_or_nominal",delays.get(cue,9000))):
                selected = before(clear,left,right,t)
                row[label] = len(selected)
                row[label+"_delta"] = len(set(selected)^set(pre))
            for k,clock in alt[a].items():
                other = cue_support([clock],interval,limits,mask)
                row[k+"_changed"] = len(set(full)^set(other["common"]))
                row[k+"_clear_changed"] = len(set(clear)^set(other["clear"]))
            models.append(row)
        table["both"] = table.early_4 & table.early_5
        stable = table.page[table.both].tolist()
        assert (np.diff(stable)==1).all() and set(stable)<=set(keep["clear"])
        t0,t1 = shared_interval(spans)
        record.update(early=len(stable),first=stable[0],last=stable[-1],start_ms=t0,stop_ms=t1)
        if slot:
            old = archive[archive.CS==cue]
            good = old[old.strict_start & old.good]
            assert set(stable)<=set(old.page[old.strict_start])
            record.update(legacy=old.strict_start.sum(),good=len(good),good_gate=good.gate.sum(),
                          good_both=good.page.isin(stable).sum(),literal=windows.at[cue,"literal_slots"])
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
    archive = archive.merge(pages[["CS","page","both","early_4","early_5","inside"]],
                            on=["CS","page"],how="left",validate="1:1")
    for k in ("both","early_4","early_5","inside"):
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
        for label,subset in (("matched",chosen),("origin4",pick("early_4")),("origin5",pick("early_5")),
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
        return c, chosen, profiles, peaks, motion, hashlib.sha256(block).hexdigest()

    profiles, peaks, motion, means, hashes = [],[],[],[],[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for c,part,p,k,m,h in pool.map(analyze,sorted(groups)):
            assert c==len(means)+1
            profiles.extend(p)
            peaks.extend(k)
            motion.extend(m)
            means.append(part.mean(0))
            hashes.append(h)
            if c%10==0 or c==74:
                print(now(),"through CS",c,flush=True)
    t["profiles"],t["peaks"],t["motion"] = map(pd.DataFrame,(profiles,peaks,motion))
    z = t["peaks"].pivot(index="CS",columns="series",values="z")
    for key in z.columns:
        t["cues"][key] = t["cues"].CS.map(z[key])
    t["cues"]["context_sha256"] = hashes
    t["cues"]["inside_n"] = t["cues"].CS.map(pages.groupby("CS").inside.sum())
    t["scenarios"]["native_z"] = np.where(t["scenarios"].origin==4,
        t["scenarios"].CS.map(z.origin4),t["scenarios"].CS.map(z.origin5))
    t["scans"]["matched"] = pages.both & pages.both.groupby(pages.CS).cumsum().le(count)
    # Verify the original slot without requiring its longer, slot-specific time intersection.
    old = pd.read_csv(SLOT/"depth.csv").query("series=='matched' and method=='native'")
    curr = t["profiles"].query("series=='matched' and CS in [5,6,45,46]")
    np.testing.assert_allclose(curr[["CS","index0","score","dy","dx"]],
                               old[["CS","index0","score","dy","dx"]],rtol=0,atol=1e-7)
    return np.array(means)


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
        for key in ("matched","origin4","origin5","inside","bounded","wide","survey","survey_wide"):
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
    prior = pd.read_csv(SLOT/"translation.csv").query("series=='matched'")
    cols = ["ref_CS","test_CS","dy","dx","unshifted","shifted"]
    np.testing.assert_allclose(t["translation"].iloc[:6][cols],prior[cols],atol=1e-7,rtol=0)
    assert abs(summary[0]["transfer"]-read(SLOT/"result.json")["transfer_5_45_to_6_46"])<1e-7

def run(out):
    start=now()
    assert __debug__ and Path.cwd().resolve()==ROOT and out==DEST.resolve()
    assert digest(out/"inputs.json")=="65acfcdc6156a2fbada87c4e784753e6855d6447fbcf6d35835baa519b4a188b"
    stage=read(out/"inputs.json")
    assert set(p.name for p in out.iterdir())==set(stage["files"])|{"inputs.json"}
    assert all(digest(out/k)==v for k,v in stage["files"].items())
    checks()
    m=sources()
    hist=verify(ARCH,ARCHIVE_PIN)
    assert hist["execution"]["readback"]=="passed" and hist["inputs"][str(SLOT)]==PIN
    inputs={**m["inputs"],str(ARCH):ARCHIVE_PIN,str(SLOT):PIN}
    code={**m["code"],**stage["code"],**hist["code"]}
    for p in (LIB,Path(__file__),ROOT/"tests/test_imaging_recording.py"):
        code[p.relative_to(ROOT).as_posix()]=digest(p)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    raw={Path(p):h for p,h in {**stage["raw"],**m["raw"]}.items()}
    assert all(raw[Path(p)]==h for p,h in hist["raw"].items())
    movie, = [p for p in raw if p.name==STEM+"_green.tif"]
    stats={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    for p,h in raw.items():
        if p!=movie and str(p) not in stage["raw"] and p.suffix not in (".h5",".dll"):
            assert digest(p)==h
    info=read(START/"movie.json")["results"]
    sampled=read(TOP/(REC+"-windows.json"))
    assert digest(Path(sampled["anatomy"]))==sampled["anatomy_hash"]
    with np.load(COVERAGE/"row-maxima.npz",allow_pickle=False) as data:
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
        positions(tables,result,means)
        result["movie_sha256"]=future.result()
    result.update(pages=info["pages"],recording=REC,stem=STEM,
                  verified_archive_windows=len(blocks),archive=read(ARCH/"result.json"),
                  rows={name:len(df) for name,df in tables.items()})
    print(now(),result["rows"],flush=True)
    assert all(digest(ROOT/k)==h for k,h in code.items())
    assert all(digest(Path(k)/"manifest.json")==h for k,h in inputs.items())
    assert stats=={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw}
    # Check every CSV can round-trip before writing the immutable package.
    from io import StringIO
    for name,df in tables.items():
        df=df.reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(df.to_csv(index=False))),df,
                                      check_dtype=False,atol=1e-7,rtol=0,obj=name)
    for name,df in tables.items():
        save(out/(name+".csv"),df.reset_index(drop=True))
    save_arrays(out,"means.npz",means=means.astype("f4"),CS=tables["cues"].CS.to_numpy())
    dump(out/"result.json",clean(result))
    for src,name in ((Path(__file__),"producer"),(LIB,"methods"),(Path(__file__).with_name("imaging_recording_inputs.py"),"clock")):
        with (out/(name+".py.txt")).open("xb") as file:
            file.write(src.read_bytes())
        assert digest(out/(name+".py.txt"))==digest(src)
    manifest=dict(run=out.name,recording=REC,chat=os.getenv("CODEX_THREAD_ID"),code=code,
        inputs=inputs,raw={str(p):h for p,h in raw.items()},
        selection="All CS, US and repeated slots. Common slope, both origins. Sensitivity to support, waiting time, masks and search.",
        status="Exploratory acquisition review. No phase, exclusions, neuron identities, regional or behavioral responses adopted.",
        execution=dict(start=stage["start"],comparison_start=start,finish=now(),readback="passed",python=sys.version,
            numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            commands=[stage["command"],[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_recording","--destination",str(out)]]),
        files={p.name:digest(p) for p in out.iterdir()})
    dump(out/"manifest.json",manifest)
    pin=digest(out/"manifest.json")
    print(pin,verify(out,pin)["status"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination",type=Path,required=True)
    run(cli.parse_args().destination.resolve())

