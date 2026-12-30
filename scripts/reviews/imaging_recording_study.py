"""Show the complete top recording in the shared recording atlas."""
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
from scipy.optimize import linear_sum_assignment
from scripts.reviews.imaging_visit_comparison import band, corr, crop
from scripts.reviews.imaging_startup import DATA, ROOT, ph, verify, read, dump, now, REC

FISH = "top/"+REC+".md"
IMAGES = "top/images/"

PREV = STUDY/"recording-atlas-20261230-v02"
PARENT = "ee429c5175711c6d3d0fe57f454fbffc1e863b27013fde9b14c1e4a7edc017be"
CAT = DATA/"fish-experiment-memberships-20261230-v02"
CAT_SHA = "699354887aa1b3accee11eb77b3392788cf49b287bd4a878c7e18ad27fa20776"
OUT = DATA/"imaging-top-recording-20240910-02-20261230-v01"
RUN = "612d6cf4c3b0b15f0413045daddafbd409a7490219e66c0d056f4f93bab75a9b"
DEST = STUDY/"recording-atlas-20261230-v03"
ARCH = DATA/"imaging-top-archive-20240910-02-20261230-v01"
A_PIN = "69f75a3a161287a331643f1768470cbfc588c2dd66c9b9175263cee43979b567"
FIGS = ("session-coverage","session-fields","session-depth","session-ranking")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    cues,scenarios,planes,ranking = [pd.read_csv(OUT/(k+".csv")) for k in ("cues","scenarios","planes","ranking")]
    width,height = 560,dict(zip(FIGS,(334,1070,365,286)))[mode]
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


    if mode==FIGS[0]:
        label(12,13,"Complete scans during each cue",9,bold=True)
        label(548,13,"20240910_02    /    74 cues",align="right",color=grey)
        label(12,30,"First regular return",color=grey)
        label(104,30,"Page 4",color=teal,bold=True)
        label(153,30,"Page 5",color=rust,bold=True)
        label(203,30,"Black diamonds count physical pages shared by both assignments.",color=ink)
        for k,title in enumerate(("Outside PMT blanking, through the supported end of each cue",
                                  "Outside blanking and entirely before 8.994 s")):
            top=67+k*130
            label(50,top-18,title,8,bold=True)
            ax=axes(50,top,489,83)
            for x1,x2,txt in ((4.5,34.5,"First pass"),(44.5,74.5,"Second pass")):
                ax.axvspan(x1,x2,color="#eef4f3",zorder=-1)
                ax.text((x1+x2)/2,19.65,txt,fontsize=7,color=grey,ha="center")
            ax.axvline(34.5,color=grey,lw=.6,ls="--")
            for x0,a,color,marker in ((-.23,4,teal,"o"),(.23,5,rust,"s")):
                part=scenarios[scenarios.origin==a]
                ax.scatter(part.CS+x0,part["early" if k else "clear_model"],s=4,color=color,marker=marker)
            ax.scatter(cues.CS,cues["early" if k else "clear"],s=3,marker="D",color=ink)
            ax.set(ylim=(14.5,20.2),yticks=[15,16,17,18,19],xlim=(0,75),
                   xticks=[1,5,10,15,20,25,30,34,40,45,50,55,60,65,70,74])
            ax.set_ylabel("Pages",fontsize=7)
            if k:
                ax.set_xlabel("CS number",fontsize=7)
        label(12,321,"Shading marks the two 15-slot passes. Reinforcement within a cue begins at CS 35. CS 74 ends beyond the last landmark.",color=grey)
    elif mode==FIGS[1]:
        label(12,13,"The two visits to each planned field",9,bold=True)
        label(548,13,"20240910_02    /    15 nominal slots",align="right",color=grey)
        label(12,29,"Mean of 15 clear TIFF pages per cue, shared by both origins. Each field is shown in its original position.",color=grey)
        for i,col in enumerate(("Pass 1   ·   first","Pass 1   ·   second","Pass 2   ·   first","Pass 2   ·   second")):
            label(124+i*120,47,col,8,"center",True,teal if i<2 else rust)
        label(12,47,"Slot  /  Z",bold=True)
        with np.load(OUT/"means.npz",allow_pickle=False) as data:
            arr=data["means"]
            np.testing.assert_array_equal(data["CS"],np.arange(1,75))
        for row in planes.itertuples():
            y=57+(row.slot-1)*66
            label(13,y+20,f"{row.slot:02}",9,bold=True)
            label(13,y+34,f"{row.planned_um:+d} µm",color=grey)
            for i,c in enumerate(map(int,row.CS.split())):
                x=65+i*120
                image(x,y,91,58,arr[c-1])
                label(x+94,y+21,f"CS {c}",6.5,color=teal if i<2 else rust)
                label(x+94,y+34,f"z {cues.matched.iloc[c-1]}",6.5)
        label(12,1055,"Z is the signed protocol offset. Lowercase z gives the strongest native stack match, indexed from zero. Contrast is scaled per image.",color=grey)
    elif mode==FIGS[2]:
        label(12,13,"The anatomical sequence under both clocks",9,bold=True)
        label(548,13,"20240910_02    /    stack indices 0–49",align="right",color=grey)
        label(12,31,"Native-resolution matches of individual cue means. Smaller indices lie earlier in the saved stack.",color=grey)
        for i,key in enumerate(("origin4","origin5","matched")):
            y=62+i*96
            label(12,y-13,("First return on page 4","First return on page 5","First 15 shared pages")[i],7,bold=True)
            ax=axes(52,y,485,67)
            ax.axvspan(.5,4.5,color="#f1f2f4")
            ax.axvspan(34.5,44.5,color="#f1f2f4")
            for k,color in enumerate((grey,teal,rust)):
                d=cues.loc[cues.block==k]
                ax.scatter(d.CS,d[key],s=9,color=color,lw=0)
            ax.set(xlim=(0,75),ylim=(49,0),yticks=[0,10,20,30,40,49],xticks=[1,5,10,15,20,25,30,34,40,45,50,55,60,65,70,74])
            ax.set_ylabel("Index",fontsize=7)
            if i==2:
                ax.set_xlabel("CS number",fontsize=7)
        label(12,353,"Grey points lie outside the two passes. The first two panels use all clear whole pages before 8.994 s under that assignment.",color=grey)
    else:
        label(12,13,"Which return visit gives the best match?",9,bold=True)
        label(548,13,"20240910_02    /    across passes",align="right",color=grey)
        label(12,30,"Each row compares one cue with the corresponding cue in all 15 later slots. An outline marks the highest correlation.",color=grey)
        for i in range(2):
            x=55+243*i
            ax=axes(x,58,179,179)
            d=ranking[ranking.repeat==i+1]
            mat=d.pivot(index="slot",columns="target",values="shifted").to_numpy()
            im=ax.imshow(mat,origin="upper",vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
            best=d.loc[d["rank"]==1]
            ax.scatter(best.target-1,best.slot-1,s=103,facecolors="none",edgecolor="white",lw=.8,marker="s")
            ticks=np.array([1,3,5,7,9,11,13,15])
            ax.set(xticks=ticks-1,yticks=ticks-1,xticklabels=ticks,yticklabels=ticks)
            ax.set_ylabel("Pass 1 slot",fontsize=7)
            ax.set_xlabel("Pass 2 slot",fontsize=7)
            label(x+89.5,47,("First cue of each visit","Second cue of each visit")[i],8,"center",True)
        cb=fig.colorbar(im,cax=axes(505,61,7,173))
        cb.ax.set_title("r",fontsize=7)
        cb.ax.tick_params(labelsize=7)
        label(12,277,"Every comparison uses its own best XY translation. The diagonal is the intended pairing. Correlation measures spatial similarity.",color=grey)
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)



def crosscheck():
    """Summarize global versus unconstrained choices and fixed shifts from stored means."""
    ranks = pd.read_csv(OUT/"ranking.csv")
    planes = pd.read_csv(OUT/"planes.csv")
    scans = pd.read_csv(OUT/"scans.csv")
    with np.load(OUT/"means.npz",allow_pickle=False) as data:
        images = {int(i):band(im) for i,im in zip(data["CS"],data["means"],strict=True)}
    def assignment(mat):
        i,j = linear_sum_assignment(mat,maximize=True)
        return (j[np.argsort(i)]+1).tolist()
    report = {}
    for rep in (1,2):
        table = ranks[ranks.repeat==rep]
        mat = table.pivot(index="slot",columns="target",values="shifted").to_numpy()
        report["repeat"+str(rep)] = dict(local=(mat.argmax(1)+1).tolist(),permutation=assignment(mat))
    held = np.empty((15,15))
    for row in ranks.loc[ranks.repeat==1].itertuples():
        a,b = images[row.ref_CS+1],images[row.test_CS+1]
        held[row.slot-1,row.target-1] = corr(crop(a),crop(b,row.dy,row.dx))
    np.testing.assert_allclose(held.diagonal(),planes.transfer,rtol=0,atol=1e-6)
    report["transfer"] = dict(local=(held.argmax(1)+1).tolist(),permutation=assignment(held),
        slot12=held[11,[11,13]].tolist(),slot13=held[12,[12,8]].tolist())
    for k in ("repeat1","repeat2","transfer"):
        assert report[k]["permutation"]==list(range(1,16))
        assert report[k]["local"]==[1,2,3,4,5,6,7,8,9,10,11,14,9,14,15]
    for a in (4,5):
        d = scans[scans.matched].copy()
        d["mid"] = (d[f"begin_{a}"]+d[f"end_{a}"])/2
        differences = np.array([d.mid[d.CS==c+40].to_numpy()-d.mid[d.CS==c].to_numpy() for c in range(5,35)])
        report[f"matched_lag_ms_{a}"] = [float(differences.min()),float(differences.max())]

    # A reviewer identified a near-tie. Compare just the nominated alternatives
    # under the tighter common time restriction, using verified context bytes.
    from classical_conditioning.reviews.imaging_cue_trace import decode
    from scripts.reviews.imaging_visit_comparison import Search
    from hashlib import sha256
    stem=read(OUT/"result.json")["stem"]
    movie, = [Path(p) for p in read(OUT/"manifest.json")["raw"] if Path(p).name==stem+"_green.tif"]
    keys=pd.read_csv(OUT/"cues.csv").set_index("CS")
    pairs=[(27,67,71),(28,68,72),(29,69,61),(30,70,62)]
    report["restricted_pairs"]=[]
    for x,y,z in pairs:
        subset={}
        for c in (x,y,z):
            tab=scans[scans.CS==c]
            with movie.open("rb") as stream:
                stream.seek(8+(int(tab.page.min())-1)*497654)
                block=stream.read(len(tab)*497654)
            assert sha256(block).hexdigest()==keys.at[c,"context_sha256"]
            frames=decode(block,625,398,162)
            subset[c]=band(frames[tab.inside.to_numpy()].mean(0))
        report["restricted_pairs"].append(dict(CS=x,intended=y,alternative=z,
            correlations=[Search(subset[c]).peak(subset[x])[0] for c in (y,z)]))
    return report


METHOD = """## Full recording method

**Scope.** This is a within-recording comparison for 20240910_02. Eligibility, exclusions and activity measures remain open. The raw movie and files identify this fish. Settings.xml names 20240910_03. Calendar dates do not identify deployed software.

1. Refit the native camera clock, verify every tracking ID and the 700 Hz grid, then align the raw stimulus log. Check its event rows against the saved behavior and startup runs. The maintained first-capture lookup searches actual timestamps to avoid rounding up an exact boundary. Replaying all five startup tables gives identical bytes. Link CS and US by their own event identities, source lines and interval overlap. The type-dependent wait comparison uses differences between adjacent active onsets minus accumulated protocol intervals, including negative-trial commands. Apply 0, 350 or 500 ms times the change in the US-only indicator. It never replaces a logged time.
2. Count the regular galvo returns. As in the pilot, conditionally treat a return as scan start. A terminal return with no measured successor cannot define a full scan. Invert only the relative rate around the first logged US, keeping the historical epoch convention fixed. For sensitivity, also test the slope fitted under each origin, the first 33 pulses alone and zero rate correction. Estimate PMT edges by row position within each scan. They identify loss of observable signal, without calibrating absolute exposure. Count rows inside a merged detector interval even if it bridges a short gap.
3. For each CS keep full candidate scans, then require containment within the logged US landmark span. Retain every original event. The scenarios table gives first and last supported pages, model-specific clear counts and early IDs. Its clear start and stop times span the common clear IDs in each model. In cues.csv, first and last refer to shared early IDs. Start and stop times instead intersect the whole-cue clear spans. Early requires a clear whole scan by 8,994 ms, the shortest of the 40 logged CS-to-US latencies. Compare the old 8,996 ms pilot rule, 9 s nominal and actual US onset where available. In scans.csv the extra neighboring pages are context. In membership.csv the early and inside flags are false outside cue support. Keep the pair of CS and page as the archive key.
4. [I14 selection](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L106-L112) and [positional retrieval](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L467-L507) agree with all stored groups. [The alternative lookup](https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L374-L421) treats offsets as absolute cue numbers. Replay each −45 to +35 s window, protocol matrix, time vector and filtered image. Historical filtering uses a spatial median, background subtraction and clipping. Compare byte 156 with TIFF strip byte 162. Both are measured from the first file byte with page stride applied. Validate the entire physical stream including address rollovers, row maxima and 60 window hashes. The historical match identifies the decoder. Keep TIFF strip addressing for the current anatomical checks.
5. [I20](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.%20Analysis_of_imaging_data_pixels_Suite2p.py#L332-L362), [I21](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.%20Analysis_of_imaging_data_pixels_Suite2p_new.py#L138-L167) and [I22](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.1.%20Analysis_of_imaging_data_pixels.py#L250-L277) use strict start labels between saved CS and US or its nominal substitute. I20 and I22 start their subsequent window after US onset. I21 waits until offset. I22 aligns images before averaging, while I20 leaves that call commented out. Archive log_start retains the four-trial 8,996 ms sensitivity. The replay summary groups diff_membership with other differences, but that count reflects timing. [I15](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/2.%20Motion_correction%20BEFORE%20Suite2p.py#L577-L635) combines motion with [absolute brightness change](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_functions_imaging.py#L1951-L1990) and can add a later translation. Compare drop-only and absolute 10% screens with 5 px distance from each window’s median stored shift. This post hoc proxy cannot identify the original shifts or writer.
6. Read all 50 stack slices independently. Use the same capped band-pass filtering and normalized correlation as the four-trial review. Search ±60 native pixels in XY without wrapping. Compare full early sets for each model, the first 15 common early scans, and the stricter whole-session time intersection. Repeat the common mean with 3×3 binning and ±12 or ±30 binned pixels. Store all scores, runner-up, peak gap and boundary flags. The older survey used six pages. [I15](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/2.%20Motion_correction%20BEFORE%20Suite2p.py#L655-L669) carries bounds across consecutive trials, recenters for trial 2 and clips the upper slice bound to 47 exclusive. [I77](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_functions_imaging.py#L1622-L1630) selects the strongest slice but takes XY maxima separately on two rows. Use a joint XY maximum here.
7. For each first-pass field compare all 15 later fields, separately for the first and second cues at each slot. Sample the later image at reference pixel plus the estimated row and column displacement. Compare unshifted, optimized and held-fixed correlation on the common central crop. Each candidate gets its own translation, with no anatomical assignment imposed. As a sensitivity check, maximize the sum of correlations while requiring a permutation. The latter presupposes one return per slot. For the four uncertain comparisons only, reread the hashed raw contexts and compare the two candidate fields inside the stricter time window. The study manifest records those paired scores, alternative winners, fixed-shift check and lag bounds. These repeated images are dependent observations from one fish."""


def interpretation():
    details = []
    cues,scenarios,planes = [pd.read_csv(OUT/(k+".csv")) for k in ("cues","scenarios","planes")]
    assert len(cues)==74 and len(planes)==15 and len(scenarios)==148
    assert (cues.origin4==cues.origin5).all() and (cues.matched==cues.inside).all()
    for c in cues.itertuples():
        models = scenarios[scenarios.CS.eq(c.CS)].sort_values("origin")
        per = [f"{t.first}–{t.last} ({t.clear_model}/{t.early})" for t in models.itertuples()]
        old = f"{int(c.good)}/{int(c.legacy)}" if c.archived else "Absent"
        position = f"{c.block}.{c.slot}" if c.archived else "Outside"
        details.append(f"| {c.CS} | {c.line} | {c.US or '—'} | {position} | {c.planned_um:+} | {per[0]} | {per[1]} | "
                       f"{c.clear}/{c.early} | {old} | {c.origin4}/{c.origin5} |")
    table = "\n".join(details)
    assignments = "\n".join(f"| {x.slot} | {x.planned_um:+} | {x.CS} | {x.matched} | {x.dy:+}, {x.dx:+} | "
                            f"{x.before:.3f} → {x.transfer:.3f} | {x.best_1} / {x.best_2} |" for x in planes.itertuples())
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Execution and inputs","manifest.json"),("Behavior replay","inputs.json"),("All edges","joined.csv"),
        ("Page clocks","pages.csv"),("All cue scans","scans.csv"),("Both origins","scenarios.csv"),
        ("Pulses","pulses.csv"),("PMT gates","dark-intervals.csv"),("Scheduling","commands.csv"),
        ("Controller","controller.csv"),("Cue summary","cues.csv"),("Historical comparisons","membership.csv"),
        ("Stack scores","profiles.csv"),("Depth peaks","peaks.csv"),("Motion","motion.csv"),
        ("Within and across passes","translation.csv"),("Slots","planes.csv"),("All XY alternatives","ranking.csv")])
    history = " · ".join(href(label,ARCH/file,DEST/"top") for label,file in [
        ("Archive execution","manifest.json"),("HDF groups and hashes","windows.csv"),("Repeated pages","overlap.csv")])
    return f"""## Full recording

**The planned order is credible. Two return fields need extra care.** We can link the behavior events to candidate exposures for all 74 cues. The best native stack slice agrees between clocks for every cue. Spatial similarity alone favors a neighboring field for slots 12 and 13 in both repeats. Keep their nominal identities and both timing assignments for regional analysis. Cell identity and response measures remain open.

[All 15 slots](#all-15-slots) · [Every cue](#every-cue) · [Reconstruction method](../methods.md#full-recording-method) · [Saved evidence](#full-recording-evidence)

### 1. Start from behavior

The camera and tracking files have 7,285,428 rows each. Refit the native 702.553 Hz clock and check the 700 Hz analysis grid. All 280 event edges reproduce the earlier file byte for byte and survive the imaging join. The 74 cues cover 517,927 grid samples. This verifies event alignment and support. Behavioral response scores were outside this run.

There are 34 CS without reinforcement, 40 CS with reinforcement and 26 US outside a cue. All 100 active protocol entries agree with the chronological sequence of event types. Both protocol copies agree. Including a 500 ms wait for an isolated US reduces the mean absolute interval discrepancy from 158.1 to 3.4 ms over 99 transitions. The two conspicuous residuals surround CS 22 (+63 and −59 ms). Its 9,938 ms duration is unusually short. Retain the actual log. The pattern does not establish a firmware version.

### 2. Compare the two assignments

The 20,873-page TIFF contains three more pages than the 20,870 regular galvo returns. The first regular crossing occurs at 1,903 ms. If the last return was saved, the first belongs to page 4. Page 5 remains possible if the final return was unsaved. The provisional page 1 transient and the unsolved startup interval are described [below](#behavior-clock-and-first-image). Treating a return as scan start is a working assumption.

All 66 logged US fall inside complete PMT blanking intervals under both assignments. Sixteen straddle a page boundary. An incomplete dark run at the end has no paired pulse. The independently fitted midpoint drifts are −43.94 and −43.89 ms per hour. Fitting the first 33 US predicts the other 33 with about 3.3 ms mean absolute error versus about 67.5 ms for a constant offset. The rate is measurable even while the absolute phase is uncertain.

| First regular return | Median lead before US | Median lag after US | Whole scans | Clear | Clear by 8.994 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Page 4 | 460 ms | 1,017 ms | 1,405 | 1,293 | 1,225 |
| Page 5 | 959 ms | 518 ms | 1,405 | 1,253 | 1,185 |
| Same physical scans in both | — | — | 1,331 | 1,219 | 1,151 |

These rows overlap. Page 4 better fits the roughly 0.5 s lead and 1 s lag. Both rows use the same relative correction to isolate the one-page difference. Fitting separate slopes changes no full-page IDs. Dropping the correction changes 32 membership decisions per origin. Fitting only the first 33 pulses changes one gated scan per origin and no clear scans.

![Whole and early coverage for every cue](images/session-coverage.png)

The 1,219 clear pages include 18 in each CS without a US. Among the 40 paired cues, 33 have 15 and seven have 16. The 112 other shared pages touch a gate and represent missing fluorescence. CS 74 extends 908 ms beyond the last landmark. The two clocks each give 19 complete scans for that cue before clipping and 17 within the supported interval.

### 3. Reconcile the historical windows

The old grouping selects CS 5–34 and 45–74. Taking four positions from that ordered list per slot reproduces all 60 HDF groups. Treating the positions as cue numbers retains 45 and places none of those 45 in its archived slot. CS 1–4 and 35–44 are present in the raw log and TIFF. Keep these 14 zero-offset cues outside the two passes, separate from slot 13.

**Example from slot 2.** CS 7 and 8 have no US. CS 47 on line 87 starts 9.001 s before US 39 on line 86. Page 4 timing places that pulse across pages 14,006–14,007 and page 5 timing across 14,007–14,008. The common early pages are 13,990–14,005. CS 48 includes US 40. Event IDs and times resolve these pairs despite reversed source lines.

- **Pixels.** Across 9,628 archived entries the filtered byte-156 replay matches every image exactly. Byte 162 matches no entire archived image. Use the actual TIFF strip at byte 162 for current image work. The 60 windows contain 9,417 physical pages. Of 211 repeated pages, 12 have opposing quality flags despite identical pixels. Trial-specific medians matter.
- **Timing.** The old pre-US rule tests a page start against the stored event boundaries, substituting 9 s in unpaired trials. It selects 1,083 entries, 1,024 marked good. Replacing those boundaries with raw times adds CS 6 page 3,908. Of the 1,083 entries, 65 touch a PMT gate, including 12 stored good. This is separate from brightness or motion.
- **Whole scans.** The 60 archived cues have 934 common clear scans by 8.994 s. All lie among the 1,083 historical starts, and 929 carry a good flag. The other five are CS 7 pages 4,292, 4,293 and 4,296 and CS 34 pages 10,765 and 10,771. Preserve both observations. Using 8.996 s gives the same clear sets. Substituting 9 s for unpaired cues adds CS 6 page 3,925.
- **Mask replay.** Of stored-good images, 401 fail the absolute 10% brightness check, including 73 before US or its nominal substitute. A drop-only screen plus median-centered motion misses 13 of 9,628 flags, all outside that window. The perfect match in slot 1 does not generalize. Keep the archived flags without treating the approximation as recovered code.

### All 15 slots

The negative-trial commands are relative Z increments. Summing them gives the same signed sequence twice. Neither controller log supplies an in-cue position for any repeated slot. Count 12,503 falls in CS 41. Count 12,747 straddles CS 42 onset under page 4 only. Both report index 23 and zero correction. A page count is only a proximity check.

![All 60 cue means by signed slot and pass](images/session-fields.png)

For each slot, CS numbers and zero-based stack indices follow first pass cue 1, cue 2, then second pass cue 1, cue 2. Fit row and column displacement in native pixels on the first pair and reuse it on the second. The last column gives the highest scoring later slot for each cue searched independently.

| Slot | Planned µm | CS | Stack indices | Δ row, col | Second pair r before → fixed | Best slots |
| ---: | ---: | --- | --- | --- | --- | --- |
{assignments}

![Two comparisons across all possible later slots](images/session-ranking.png)

- The fixed shift improves the second pair in all 15 slots. Both cue comparisons independently prefer the planned return in 13 slots. In the other two, the intended field ranks second both times.
- **Slot 12 (+30 µm).** Slot 14 wins 0.555 vs 0.554 and 0.563 vs 0.508. With the earlier shift fixed for each alternative, the second comparison is 0.539 vs 0.501. The first comparison is effectively tied. On the tighter time interval CS 27 slightly favors the intended CS 67 (0.519 vs 0.518). The other three competitors retain their advantage. All four slot 12 means peak at index 12. The earlier six-page bounded estimate was 14 for CS 67–68 and the wider search gave 12.
- **Slot 13 (0 µm).** Slot 9 wins 0.678 vs 0.630 and 0.694 vs 0.561. With fixed shifts it wins 0.689 vs 0.549. Slot 13 first-pass and slot 9 second-pass images both peak at index 21.
- Both alternatives already match their own fields. If each later field must be used exactly once, the highest total correlation recovers the planned pairing in both comparisons and the fixed-shift check. This constraint favors the overall sequence without proving either uncertain match. No labels were swapped.

![Native stack peaks for all 74 cues](images/session-depth.png)

In each pass, larger signed Z corresponds to smaller mean stack index across the 15 slots. Anatomical direction is unknown. All 74 native peaks also agree when restricting scans to the common continuous time range, about 0.984–7.520 s. Nearby peaks can be almost tied. CS 60 gives 0.544 at index 47 and 0.541 at 46. The old search cannot reach 47. The wide binned search on the same 15 pages differs from the native estimate at CS 1, 3, 40 and 49.

**Implication for regional signals.** The shared first 15 pages give comparable image counts. Their cue-relative midpoints can still differ by −445 to +324 ms between corresponding passes. Compare common time support using exposure intervals and retain both clocks. Avoid pairing responses by image ordinal. These means show structure and cannot establish learning.

### Every cue

Positions use pass.slot. Outside means no archived target. Each timing column gives the inclusive range of supported whole pages, followed by clear count / early clear count. Shared counts require the same physical page under both assignments. Historical good / total uses strict pre-US starts. The last column gives native stack peaks from each model’s early scans.

| CS | Log line | US | Position | µm | Page 4 | Page 5 | Shared | Historical | z 4/5 |
| ---: | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- |
{table}

### Full recording evidence

{evidence}

{history}"""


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

    verify(ARCH,A_PIN)
    change(FISH,"[All four trials]", "[Full recording](#full-recording) · [All four trials]")
    change(FISH,"**Sampled anatomical review**","**Full acquisition review**")
    change(FISH,"Extend the checks across every cue in this fish before scoring responses.",
           "The [recording-wide replay](#full-recording) checks this result across every cue.")
    insert(FISH,"## Four trials in slot 1",interpretation())
    for path in (FISH,"top/study.md"):
        change(path,"Reconcile every recorded cue with both clocks, PMT contact and archive status. Retain the original behavior events and compare behavior-only outputs.",
               "Check the same mapping on 20240910_03. Keep both origins, test the ambiguous fields independently and verify downstream behavior scores before comparing activity.")
    for path,prefix in (("study.md","top/"),("top/study.md","")):
        insert(path,"## Four trials in 20240910_02","## Full recording in 20240910_02\n\n"
               f"[All 74 cues and 15 slots]({prefix}20240910_02.md#full-recording) · The same native stack peaks occur with either clock. "
               f"[Fields and alternatives]({prefix}20240910_02.md#all-15-slots) · Slots 12 and 13 have close competitors. "
               "The position-based legacy join accounts for 60 trials. All 14 other cues retain raw evidence. No eligibility or response decisions.")
    insert("methods.md","## Four trial method",METHOD)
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
    report=crosscheck()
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
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN,str(ARCH):A_PIN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" The full-session plates use 560 pt width, native orientation and the same transform as startup.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            slots=15, cues=74, pulses=66, sensitivity=report, archived_entries=9628, unique_physical_pages=9417,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_recording_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()

