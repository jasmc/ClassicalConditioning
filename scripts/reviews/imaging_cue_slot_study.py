"""Show the first slot across two passes in the shared recording atlas."""
from pathlib import Path
import io
import json
import os
import re
import sys
import subprocess

import numpy as np
import pandas as pd

from scripts.reviews.imaging_recording_atlas import style, display, href, STUDY, mpl, plt, Image
from scripts.reviews.imaging_startup import DATA, ROOT, ph, verify, read, dump, now, REC

FISH = "top/"+REC+".md"
IMAGES = "top/images/"
from scripts.reviews.imaging_visit_comparison import crop

PREV = STUDY/"recording-atlas-20261230-v01"
PARENT = "14333ba874d891dbe8c2f3f1c6933a9ff60038f4a88674228bdbf887952ca505"
CAT = DATA/"fish-experiment-memberships-20261230-v01"
CAT_SHA = "9179eb21aec362a691b0d27c5795e3955bc02501240c9552784f857edca25e33"
OUT = DATA/"imaging-top-slot-20240910-02-20261230-v01"
RUN = "44461046d0c42df83d4616418e1b73189bf920557fff133ff43e765c27980e15"
DEST = STUDY/"recording-atlas-20261230-v02"
FIGS = ("cs6-46-clock","slot1-fields","slot1-time","slot1-blanking")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    result = read(OUT/"result.json")
    data = pd.read_csv(OUT/"pages.csv")
    chosen = pd.read_csv(OUT/"selected.csv")
    fits = pd.read_csv(OUT/"translation.csv")
    with np.load(OUT/"images.npz",allow_pickle=False) as f:
        frames = {int(p):im for k in ("5","6","45","46") for p,im in zip(f["ids"+k],f["frames"+k],strict=True)}
        anatomy = f["stack25_26"]
    np.testing.assert_array_equal(sorted(frames),data.page)
    width, height = 560, dict(zip(FIGS,(485,535,303,226)))[mode]
    teal, rust, ink, grey = "#007772","#b34d23","#222a35","#596674"
    mpl.rcParams.update({"savefig.bbox":None, "font.family":"Arial","figure.constrained_layout.use":False,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.55})
    fig = plt.figure(figsize=(width/72,height/72),facecolor="white")

    def label(x,y,s,size=7,align="left",bold=False,color=ink):
        fig.text(x/width,1-y/height,s,fontsize=size,ha=align,va="center",
                 weight="bold" if bold else "normal",color=color)

    def axes(x,y,w,h):
        ax = fig.add_axes((x/width,1-(y+h)/height,w/width,h/height))
        ax.tick_params(labelsize=7,length=2.5,width=.55,pad=3)
        return ax


    def image(x,y,w,h,arr):
        ax = axes(x,y,w,h)
        a = display(arr.astype(float)) if arr.ndim==2 else arr
        ax.imshow(a,cmap="gray",vmin=0,vmax=1,interpolation="antialiased")
        ax.set_axis_off()

    cues = result["cues"]
    if mode==FIGS[0]:
        label(12,11,"a    CS 6 and CS 46 at the same cue times",8,bold=True)
        label(548,11,"20240910_02    /    physical TIFF pages",align="right",color=grey)
        for i,k in enumerate((4,5)):
            x = 12+272*i
            label(x+132,30,f"First regular return on page {k}",8,"center",True,teal)
            for j,c in enumerate((6,46)):
                left = x+j*134
                label(left+65,43,"CS 6   /   no pulse" if j==0 else "CS 46   /   paired",7,"center",True)
                for z,t in enumerate((4000,8250,8999,9750)):
                    y = 52+z*102
                    r, = chosen[(chosen.origin==k)&(chosen.CS==c)&(chosen.elapsed_ms==t)].itertuples()
                    image(left,y,130,83,frames[r.page])
                    status = "   gate" if r.gate_contact else ""
                    label(left+65,y+90,f"{t/1000:g} s    ·    {r.page:,}"+status,7,"center",
                          r.gate_contact,rust if r.gate_contact else ink)
        label(12,463,"Times are measured from each logged cue onset. Each tile shows the entire scan containing that time.")
        label(12,475,"Gate marks any overlap with PMT blanking. The pulse begins at 8.999 s in CS 46 only.",color=grey)
    elif mode==FIGS[1]:
        label(12,11,"c    The first two cues of each visit",8,bold=True)
        label(548,11,"20240910_02    /    15 scans per mean",align="right",color=grey)
        means = {}
        for j,c in enumerate(("5","6","45","46")):
            ids = cues[c]["matched"]
            assert len(ids)==15
            means[c] = np.mean([frames[k] for k in ids],axis=0)
            x,y = 12+(j%2)*272,37+(j//2)*190
            label(x+132,y-10,f"Pass {1+j//2}    /    CS {c}    /    pages {ids[0]:,}–{ids[-1]:,}",7,"center",True)
            image(x,y,264,168,means[c])
        label(12,411,"d    Correspondence between passes",8,bold=True)
        label(548,411,"Anatomical stack indices start at zero",align="right",color=grey)
        fixed, = fits[(fits.ref_CS==5)&(fits.test_CS==45)&(fits.series=="matched")].itertuples()
        for i,(c,d) in enumerate((("5","45"),("6","46"))):
            ref = display(crop(means[c]))
            test = display(crop(means[d],fixed.dy,fixed.dx))
            label(77+135*i,427,f"CS {c}   /   CS {d}",7,"center",True)
            image(12+135*i,435,130,83,np.stack([test,ref,test],axis=-1))
            label(347+135*i,427,f"Stack index {25+i}",7,"center",True)
            image(282+135*i,435,130,83,anatomy[i])
        label(12,527,"Both overlays use the shift from CS 5 to 45. Green shows pass 1, magenta pass 2. Shared features appear grey or white.",color=grey)
    elif mode==FIGS[2]:
        label(12,11,"b    Complete scans under both timing models",8,bold=True)
        label(548,11,"20240910_02    /    seconds from cue onset",align="right",color=grey)
        ax = axes(102,40,440,185)
        ax.set(xlim=(-.28,10.32),ylim=(-.6,8.35),yticks=[],xticks=range(11))
        ax.spines["left"].set_visible(False)
        for z,(k,c) in enumerate([(k,c) for k in (4,5) for c in cues]):
            y = 7.7-z-(.6 if z>=4 else 0)
            ax.text(-.4,y,f"Page {k}     /     CS {c}",va="center",ha="right",fontsize=7)
            part = data[data.CS.eq(int(c))]
            for _,p in part.iterrows():
                lo,hi = p[f"start_{k}_ms"]/1000,p[f"stop_{k}_ms"]/1000
                if not p[f"full_{k}"]:
                    continue
                color = grey if p.masked else teal if p.page in cues[c]["matched"] else "#b1d9d4"
                ax.barh(y,hi-lo,left=lo,height=.56,color=color,edgecolor="white",lw=.6)
            m = cues[c]["models"][str(k)]
            if m["blank_ms"]:
                left,right = np.array(m["blank_ms"])/1000
                ax.plot([left,right],[y-.36]*2,color=rust,lw=1.6,solid_capstyle="butt")
        lo,hi = np.array(result["intersection_ms"])/1000
        ax.axvspan(lo,hi,color=teal,alpha=.065)
        ax.axvline(8.996,ls="--",color=rust,lw=.8)
        ax.text(8.996,8.31,"8.996 s",ha="center",va="bottom",fontsize=7,color=rust)
        label(12,254,"Dark teal marks the 15 scans per cue used for structure. Other complete scans outside blanking are light teal.")
        label(12,268,"Grey scans touch blanking. Orange lines mark the detected intervals. The dashed line marks the earlier pulse latency.")
        label(12,282,"The pale band spans common clear time under all eight mappings. Only whole scans inside the cue are drawn.",color=grey)
    else:
        label(12,11,"e    A scan marked good during PMT blanking",8,bold=True)
        label(548,11,"20240910_02    /    CS 46",align="right",color=grey)
        for i,p in enumerate((13754,13755,13756)):
            row, = data[data.page==p].itertuples()
            label(99+181*i,31,f"{p:,}    /    "+("kept" if row.good else "rejected"),7,"center",True)
            image(12+181*i,40,174,111,frames[p])
            ax = axes(12+181*i,155,174,12)
            maxima = frames[p].max(1)
            assert (maxima<200).sum()==row.rows_below_200
            ax.imshow((maxima[None,:]<200),cmap=mpl.colors.ListedColormap([teal,rust]),
                      vmin=0,vmax=1,aspect="auto",interpolation="nearest")
            ax.set_axis_off()
            label(99+181*i,178,f"{row.rows_below_200} dark rows    /    {row.gate_rows} gated",7,"center")
        label(12,197,"The archive kept page 13,755. Its filtered mean equals the trial median, although the lower part of the scan is already dark.")
        label(12,211,"Each strip reads top to bottom from left to right. Orange marks row maxima below 200. The detector bridges short gaps.",color=grey)
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)


def mask_sensitivity(archive):
    """Post hoc diagnostic only. Unknown writer and unknown trial offsets."""
    checks = []
    for c,trial in archive.groupby("CS",sort=False):
        xy = trial[["shift_X","shift_Y"]].to_numpy()
        center = np.median(xy,axis=0)
        brightness = trial.drop_only.to_numpy()
        actual = trial.good.to_numpy()
        distance = np.linalg.norm(xy-center,axis=1)
        entries = []
        for threshold in (4.5,4.9,5.0,5.1):
            keep = brightness & (distance<=threshold)
            entries.append(trial.page[keep!=actual].tolist())
        shifted = brightness & (np.linalg.norm(xy-center-.1,axis=1)<=5)
        checks.append(dict(cue=c,median=center.tolist(),errors=entries,offset_errors=trial.page[shifted!=actual].tolist(),
                           min_bad=float(distance[brightness & ~actual].min()) if np.any(brightness & ~actual) else None,
                           max_good=float(distance[actual].max())))
    return checks


def interpretation():
    r = read(OUT/"result.json")
    archive = pd.read_csv(OUT/"archive.csv")
    pages = pd.read_csv(OUT/"pages.csv")
    fits = pd.read_csv(OUT/"translation.csv")
    assert len(archive)==642 and r["unique_pages"]==619 and r["flag_conflicts"]==[3832]
    assert archive.unequal_pixels_156.eq(0).all() and archive.unequal_pixels_162.gt(0).all()
    assert pages.loc[pages.masked & pages.good,"page"].tolist()==[13755]
    assert archive.loc[archive.strict_start!=archive.matched_start,"page"].tolist()==[3908]
    assert archive.loc[archive.drop_only!=archive.good,"page"].tolist()==[13759,13761]
    assert all(not x["errors"][2] for x in mask_sensitivity(archive))
    assert abs(r["transfer_5_45_to_6_46"]-.683156)<.000001
    fit_rows = "\n".join(f"| {x.ref_CS} and {x.test_CS} | {x.unshifted:.3f} | {x.dy:+d}, {x.dx:+d} | {x.shifted:.3f} |"
                        for x in fits[fits.series.eq("matched")].itertuples())
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Sources and execution","manifest.json"),("Event IDs","edges.csv"),("Historical records","archive.csv"),
        ("Page timings","pages.csv"),("Displayed scans","selected.csv"),("Planned Z","plans.csv"),
        ("Translations","translation.csv"),("Stack scores","depth.csv"),("Per-scan shifts","motion.csv"),
        ("Repeated pages","overlap.csv"),("Summary","result.json")])
    return f"""## Four trials in slot 1

**Did the microscope return to the same field?** The shift estimated on CS 5 and 45 also aligns CS 6 and 46. Within each pass the two fields look more alike than any comparison across passes. Both visits show overlapping tissue near stack indices 25 and 26. Exact depth and individual cell identity remain open.

{evidence} · [Method and code versions](../methods.md#four-trial-method) · [Earlier pair](#cs-5-and-cs-45)

### 1. Recover both passes

Each row is one cue in one fish. The historical positional join groups all four in plane_0, the first nominal slot. It agrees with the HDF trial IDs. Reading those positions as literal cue IDs would put the cues in four separate zero-based slots, 2, 3, 7 and 8.

| Pass | Cue | Trial | Stimulus line | Duration | Reinforcement within cue | Supported grid rows |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CS 5 | 0 | 21 | 9.999 s | None | 6,999 |
| 1 | CS 6 | 1 | 22 | 9.995 s | None | 6,997 |
| 2 | CS 45 | 2 | 83 | 9.996 s | US 37, 8.996–9.094 s | 6,998 |
| 2 | CS 46 | 3 | 85 | 9.999 s | US 38, 8.999–9.101 s | 6,999 |

The stimulus log writes US 38 on line 84 before CS 46 on line 85. Order by onset within each event type and pair by overlap. Keep the original behavior acquisition, supported 700 Hz grid and event IDs. CS 5 to 6 spans 68.551 s between onsets. CS 45 to 46 spans 117.419 s.

### 2. Compare the same elapsed times

![CS 6 and CS 46 under both origins](images/cs6-46-clock.png)

The leading model puts the first regular return on page 4 and the alternative puts it on page 5. All tiles are whole scans containing the indicated time. The gate label means any contact during the scan. Each row of pixels has its own acquisition time.

- At **4 s**, both cues are visible under both models.
- At **8.25 s**, the leading model selects CS 46 page 13,755. Blanking starts later in this scan. Page 5 selects 13,756, a wholly dark scan. CS 6 stays visible.
- At **8.999 s**, US 38 begins on 13,756 or 13,757. Both scans are fully dark. The same latency in CS 6 is for comparison only.
- At **9.75 s**, the leading model gives 13,758 during blanking. The alternative gives 13,759 after estimated recovery, with the first rows still affected. Both CS 6 tiles at this time cross cue end. Neither reinforced cue supplies a complete clear post-pulse scan inside the cue.

| CS | First regular return | Estimated blank interval | Lead before US | Lag after US |
| --- | --- | --- | --- | --- |
| 45 | 4 | 8.539–10.114 s | 457 ms | 1,020 ms |
| 45 | 5 | 8.040–9.615 s | 956 ms | 521 ms |
| 46 | 4 | 8.540–10.117 s | 459 ms | 1,016 ms |
| 46 | 5 | 8.042–9.618 s | 957 ms | 517 ms |

Both pulse examples favor page 4 relative to the recalled approximate 500 ms lead and 1,000 ms lag. The same rate estimate includes both pulses. Absolute phase remains uncalibrated. Retain both assignments.

### 3. Count scans before comparing images

![Full scans for each cue and timing assumption](images/slot1-time.png)

Every model has 19 whole scans in each cue. The table counts only scans outside detected PMT blanking. The two origin columns use the earlier of the two pulse latencies, 8.996 s. The last column requires full containment in the common time range under both models.

| Cue | Clear in whole cue under both | Before 8.996 s on 4 | Before 8.996 s on 5 | Before 8.996 s under both | Inside shared time |
| --- | --- | --- | --- | --- | --- |
| CS 5 | 18 | 17 | 17 | 16 | 11 |
| CS 6 | 18 | 17 | 17 | 16 | 12 |
| CS 45 | 15 | 16 | 15 | 15 | 12 |
| CS 46 | 15 | 16 | 15 | 15 | 12 |

For **CS 6 and 46 alone**, the common clear spans overlap at 0.630–7.613 s. Twelve and thirteen scans fit entirely under both clocks. Using their pair boundary of 8.999 s gives the same pre-boundary counts as 8.996 s. A nominal 9 s changes CS 6 from 17 to 18 complete scans on each model. The extra scan ends at about 8,999.299 ms. The model's decimal precision exceeds our absolute timing knowledge.

For **all four cues**, the eight spans intersect at 0.843–7.613 s. The fully contained sets are pages 3,774–3,784, 3,911–3,922, 13,506–13,517 and 13,742–13,753. Absolute exposure times can still differ between visits.

### 4. Compare tissue within and across passes

![Four unregistered means, translated overlays and stack indices 25 and 26](images/slot1-fields.png)

For equal image counts, take the first 15 complete clear scans before 8.996 s under both assignments. These correspond by scan order. The CS 46 scan centers are 109–110 ms later relative to cue onset than CS 6. The mean images assess spatial structure only. In each overlay, sample the second pass at the first-pass coordinate plus the stated row and column offsets.

| CS pair | Unshifted r | Offset in pixels, row and column | Aligned r |
| --- | --- | --- | --- |
{fit_rows}

**Test on the other pair.** Apply the earlier CS 5 to 45 shift of −4 rows and +11 columns to CS 6 and 46 without fitting again. Correlation rises from 0.184 to 0.683, the same maximum found by a fresh search. Fitting on alternating scans and evaluating the others gives 0.579 and 0.603 in the two directions of the split. Using only scans inside the common time span gives 0.660 and the same translation. These are filtered spatial correlations within one fish.

**Motion and depth.** Of 60 scans compared to the other 14 in their own cue, 59 favored zero shift. CS 6 page 3,921 favored one column left. This check can miss local, transient or axial movement. Both protocol copies plan −10 µm. The logs skip the first two cues between reported pages 3,315 and 11,286 and end at 12,747 before the last two. They cannot establish achieved Z.

| Stack search | CS 5 | CS 6 | CS 45 | CS 46 |
| --- | --- | --- | --- | --- |
| Narrow, binned | 26 | 26 | 26 | 26 |
| Wide, binned | 26 | 26 | 25 | 25 |
| Native, all 50 indices | 26 | 26 | 25 | 25 |

The native pattern persists for the first seven, last seven, all shared clear scans and the stricter time subset. The wide search for CS 46 nearly ties at indices 25 and 26 (0.6915 and 0.6892). Widening the search also changes the edge taper. Preserve both visits separately and keep signed Z. Time in session, pass, reinforcement and possible depth changes vary together.

### 5. Find the cases that break the earlier assumptions

![Archived good flag on an image containing PMT blanking](images/slot1-blanking.png)

- **CS 6 page 3,908.** Its historical time label is 0.169 ms after logged onset and 1.124 ms before the archived onset. The historical strict start rule excludes it. Counting old starts against the log instead gives 19 before the comparison latency versus 18 in the archive. Under the candidate scan models it fits wholly inside the cue only on page 4.
- **Page 3,832.** The 80 s CS 5 and CS 6 archive windows overlap by 23 physical scans. This image, outside both cues, has identical pixels in both archives. Its mean is 6.46% below one window median and 13.04% below the other. The archive keeps it in CS 5 and rejects it in CS 6. The trial reference matters.
- **CS 46 page 13,755.** Its filtered mean equals the archived window median. The archive keeps it despite 50 of 398 raw rows below threshold. The detector covers 56 rows after bridging gaps. Carry the PMT flag separately. Blanking is missing fluorescence.

| Historical check | CS 5 | CS 6 | CS 45 | CS 46 |
| --- | --- | --- | --- | --- |
| Archived images | 160 | 161 | 160 | 161 |
| Strict pre-pulse or nominal starts | 18 | 18 | 18 | 18 |
| Stored good among those starts | 18 | 18 | 16 | 17 |
| Absolute 10% check alone among those starts | 9 | 18 | 16 | 17 |
| Drop-only disagreements in entire window | 0 | 0 | 0 | 2 |

The four trials contain 642 entries from 619 unique physical pages. The filtered byte-156 read reproduces all 642 entries exactly. The same filtering after the physical byte-162 read reproduces none exactly. The new images use byte 162.

**Migration decision still open.** Keep event and page identities, the archived mask, measured PMT contact and estimated movement separate. Extend the checks across every cue in this fish before scoring responses. No origin, motion threshold, exclusion, region or cell identity was adopted."""


METHOD = """## Four trial method

[All four trials](top/20240910_02.md#four-trials-in-slot-1) extend the [paired comparison](#paired-cue-method) with local trials 1 and 3. Retain the same provisional one-hour convention, common US 1 anchor, measured −43.938 ms/h slope, return-to-return bounds, detector and display. Recheck the older pair’s archived labels, pixel arrays and spatial results. The behavior evidence checks the existing boundaries and support. Full behavior-only output equivalence remains a separate task.

**Historical and current membership.** Read the HDF shape against the replayed −45 s to +35 s window. Store trial and physical page keys together. In archive.csv, in_cue uses logged boundaries on the old time axis, saved_cue uses archived boundaries and strict_start requires a start strictly between the saved CS onset and US onset or its nominal substitute. matched_start uses [0, 8996) ms, pair_start uses the corresponding pair latency and nominal_start uses [0, 9000) ms. In pages.csv, pre_4 and pre_5 require a complete scan outside the detected gate by 8,996 ms. The two post-US definitions in I20/I22 and I21 disagree on page 13,757, a rejected image with an old start at +9,027 ms. The precise historical writer remains unresolved.

**Depth and displacement.** [I15 lines 655–669](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/2.%20Motion_correction%20BEFORE%20Suite2p.py#L655-L669) initializes depth bounds on trial 0, updates them for trial 2 from the median of 0 and 1 and carries bounds over to trials 1 and 3. The independent search tests all 50 stored slices. Reuse the paired spatial filters, crop, translation limits and alternating-page controls. For each scan, search against the mean of the other 14. Compare all six cue pairs, repeat on common time support and apply the fixed CS 5 to 45 shift to CS 6 and 46. These checks use the same recording and shared reference.

**Exploratory mask sensitivity.** [I80](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_parameters.py#L108-L124) specifies a 5 px within-trial motion threshold. I15 can add a constant across-trial correction after computing flags. Try subtracting each trial’s coordinate-wise median stored shift, then combine Euclidean distance at most 5 px with a drop-only 10% screen. This post hoc test matches every flag, including the two drop-only disagreements on 13,759 and 13,761. A 4.9 px limit also matches. At 5.1 px or after adding 0.1 px to both median coordinates at 5 px, page 13,761 changes status. The written I15 brightness call uses an absolute change. Agreement cannot identify the original correction or justify an acceptance rule. The study producer repeats this sensitivity check from the saved coordinates."""


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    m=verify(OUT,RUN)
    assert m["execution"]["readback"]=="passed" and m["recording"]==REC
    assert all(ph(ROOT/k)==h for k,h in m["code"].items())
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}

    def change(path, old, new):
        s=retained[path].decode()
        assert s.count(old)==1,old
        retained[path]=s.replace(old,new).encode()

    def insert(path,target,section):
        change(path,target,section+"\n\n"+target)

    change(FISH,"[Compare CS 5 and 45]", "[All four trials](#four-trials-in-slot-1) · [Compare CS 5 and 45]")
    insert(FISH,"## CS 5 and CS 45",interpretation())
    change(FISH,"The next comparison should check the other two cues in this slot against the same rules before extending to every cue.",
           "The [four-trial comparison](#four-trials-in-slot-1) tests this result on CS 6 and 46.")
    for path in (FISH,"top/study.md"):
        change(path,"Check CS 6 and 46 in the same slot, then extend the event and page comparison across the recording. Keep anatomy provisional.",
               "Reconcile every recorded cue with both clocks, PMT contact and archive status. Retain the original behavior events and compare behavior-only outputs.")
    for path,prefix in (("study.md","top/"),("top/study.md","")):
        insert(path,"## Paired visits in 20240910_02","## Four trials in 20240910_02\n\n"
               f"[CS 5, 6, 45 and 46]({prefix}20240910_02.md#four-trials-in-slot-1) · The same translation works on both pairs. "
               "The two passes overlap near stack indices 25 and 26. The archived mask keeps a partially blanked CS 46 image. "
               "Preserve the two clocks and check PMT contact independently.")
    insert("methods.md","## Paired cue method",METHOD)
    retained["source.py.txt"]=Path(__file__).read_bytes()
    figs={}
    for mode in FIGS:
        retained[IMAGES+mode+".png"],figs[mode]=plate(mode)
    return retained,figs,parent


def check(files):
    seen=set()
    todo=["study.md"]
    targets=set()
    while todo:
        rel=todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        if not rel.endswith(".md"):
            continue
        for match in re.finditer(r"\]\((?:<([^>\n]+)>|([^)\n]+))\)",files[rel].decode()):
            path,_,anchor=(match[1] or match[2]).partition("#")
            if Path(path).is_absolute() or "://" in path:
                continue
            p=Path(os.path.normpath((DEST/rel).parent/path)) if path else DEST/rel
            if p.is_relative_to(DEST):
                k=p.relative_to(DEST).as_posix()
                assert k in files,k
                if anchor:
                    assert anchor in [s.lstrip("# ").lower().replace(" ","-") for s in files[k].decode().splitlines() if s.startswith("#")],(rel,k,anchor)
                todo.append(k)
            else:
                targets.add(p)
    assert seen=={k for k in files if k.endswith((".md",".png"))}
    assert all(p.is_file() for p in targets)
    assert all(r["path"] in seen for r in json.loads(files["directory.json"]))
    return dict(reachable=len(seen),external_project_files=len(targets))


def run():
    assert not DEST.exists() and __debug__
    start=now()
    files,figs,parent=build()
    checks=check(files)
    DEST.mkdir()
    for k,data in files.items():
        p=DEST/k
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
        assert p.read_bytes()==data
    assert check({k:(DEST/k).read_bytes() for k in files})==checks
    pins={k:ph(DEST/k) for k in sorted(files)}
    changed={k for k,v in parent["files"].items() if pins[k]!=v}
    assert changed=={FISH,"study.md","top/study.md","methods.md","source.py.txt"}
    data=dict(run=DEST.name,chat=os.getenv("CODEX_THREAD_ID"),status="Exploratory. Timing and tissue diagnostics only. No adopted phase, exclusions or event assignments.",
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" The four-trial plates use 560 pt width, native orientation and the same transform as startup.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            slot=1, cues=[5,6,45,46], sensitivity=mask_sensitivity(pd.read_csv(OUT/"archive.csv")), archived_entries=642, unique_physical_pages=619,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_cue_slot_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
