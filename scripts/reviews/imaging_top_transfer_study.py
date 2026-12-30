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
from scripts.reviews.imaging_startup import DATA, ROOT, ph, verify, read, dump, now
from scripts.reviews.imaging_top_inputs import REC, BASE, PRIOR, TOP, HISTORY
from scripts.reviews.imaging_dense_trials import dense
from classical_conditioning.reviews.imaging_cue_trace import decode
from hashlib import sha256

FISH = "top/"+REC+".md"
IMAGES = "top/images/"

PREV = STUDY/"recording-atlas-20261230-v03"
PARENT = "92ac9e65e32e9f0c3ae77ec29dd0f21ffe83357b6ea993a8cb66d20d2d6f3df6"
CAT = DATA/"fish-experiment-memberships-20261230-v03"
CAT_SHA = "0ab08231fa0a1cc347edae860afd0e9b65c2989cdf72fa12b6f57018a3341dad"
BASE_PIN = "612d6cf4c3b0b15f0413045daddafbd409a7490219e66c0d056f4f93bab75a9b"
OUT = DATA/"imaging-top-recording-20240910-03-20261230-v01"
RUN = "b77e9e8fbf91fdd3dca4afce8a50a5518685ee10eda57a27a6e5d11d9579072b"
DEST = STUDY/"recording-atlas-20261230-v04"
ARCH = DATA/"imaging-top-archive-20240910-03-20261230-v01"
A_PIN = "a65f00b7a5c582d7ba7013d674af42477fed72db4d0fcec0489a53ae3e3b9e2d"
FIGS = ("03-coverage","03-fields","03-depth","03-return-fields","03-archive-34")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    cues,scenarios,planes,ranking = [pd.read_csv(OUT/(k+".csv")) for k in ("cues","scenarios","planes","ranking")]
    width,height = 560,dict(zip(FIGS,(334,1070,365,455,275)))[mode]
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
        label(548,13,"20240910_03    /    74 cues",align="right",color=grey)
        label(12,30,"First regular return",color=grey)
        label(104,30,"Page 2",color=teal,bold=True)
        label(153,30,"Page 3",color=rust,bold=True)
        label(203,30,"Black diamonds count physical pages shared by both assignments.",color=ink)
        for k,title in enumerate(("Outside PMT blanking, through the supported end of each cue",
                                  "Outside blanking and entirely before 8.995 s")):
            top=67+k*130
            label(50,top-18,title,8,bold=True)
            ax=axes(50,top,489,83)
            for x1,x2,txt in ((4.5,34.5,"First pass"),(44.5,74.5,"Second pass")):
                ax.axvspan(x1,x2,color="#eef4f3",zorder=-1)
                ax.text((x1+x2)/2,19.65,txt,fontsize=7,color=grey,ha="center")
            ax.axvline(34.5,color=grey,lw=.6,ls="--")
            for x0,a,color,marker in ((-.23,2,teal,"o"),(.23,3,rust,"s")):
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
        label(548,13,"20240910_03    /    15 nominal slots",align="right",color=grey)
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
        label(548,13,"20240910_03    /    stack indices 0–49",align="right",color=grey)
        label(12,31,"Native-resolution matches of individual cue means. Smaller indices lie earlier in the saved stack.",color=grey)
        for i,key in enumerate(("origin2","origin3","matched")):
            y=62+i*96
            label(12,y-13,("First return on page 2","First return on page 3","First 15 shared pages")[i],7,bold=True)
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
        label(12,353,"Grey points lie outside the two passes. The first two panels use all clear whole pages before 8.995 s under that assignment.",color=grey)
    elif mode==FIGS[3]:
        label(12,13,"Which field looks most similar on the second pass?",9,bold=True)
        label(548,13,"Signed protocol offsets in µm",align="right",color=grey)
        label(12,29,"Each row is one first-pass field. A white ring marks its strongest match. The diagonal pairs equal planned offsets.",color=grey)
        for j,folder in enumerate((BASE,OUT)):
            plan=pd.read_csv(folder/"planes.csv").set_index("slot").planned_um
            rank=pd.read_csv(folder/"ranking.csv")
            x=57+235*j
            label(x+84,46,"20240910_0"+str(j+2),8,"center",True,teal if j==0 else rust)
            for i in range(2):
                y=60+183*i
                ax=axes(x,y,158,158)
                part=rank[rank.repeat==i+1].copy()
                part["ref"]=part.slot.map(plan)
                part["later"]=part.target.map(plan)
                scores=part.pivot(index="ref",columns="later",values="shifted")
                assert list(scores.index)==list(scores.columns)==list(range(-80,61,10))
                m=scores.to_numpy()
                im=ax.imshow(m,cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
                ax.plot([-.4,14.4],[-.4,14.4],color="white",lw=.4,alpha=.7,ls="--")
                ax.scatter(m.argmax(axis=1),range(15),facecolor="none",edgecolor="white",lw=.9,s=37)
                ticks=np.arange(0,15,2)
                ax.set(xticks=ticks,yticks=ticks,xticklabels=scores.columns[ticks],yticklabels=scores.index[ticks])
                if i==1:
                    ax.set_xlabel("Second pass (µm)",fontsize=7)
                ax.set_ylabel("First pass (µm)",fontsize=7)
        for i in range(2):
            fig.text(10/width,1-(139+183*i)/height,("First cue","Second cue")[i],
                     fontsize=7,rotation=90,color=grey,ha="center",va="center",weight="bold")
        cb=fig.colorbar(im,cax=axes(486,158,8,147))
        cb.ax.set_title("r",fontsize=7)
        cb.ax.tick_params(labelsize=7)
        label(12,441,"All candidates use their own best XY translation. The two fish have different visit orders. Matches are within each fish.",color=grey)
    else:
        label(12,13,"CS 34    /    Signal in the TIFF and the older processed archive",9,bold=True)
        label(548,13,"20240910_03",align="right",color=grey)
        label(12,30,"Predicted physical page numbers follow the older peak clock. Only the raw TIFF has an explicit physical page address.",color=grey)
        win=pd.read_csv(ARCH/"windows.csv").query("CS==34").iloc[0]
        hist=read(HISTORY/"manifest.json")
        hdf=Path(hist["source_files"]["previous_depths"]["path"])
        dll=Path(hist["hdf5"]["path"])
        assert ph(dll)==hist["hdf5"]["sha256"]
        _,bad,saved,_,_=dense(hdf,win.group,dll)
        table=pd.read_csv(OUT/"cs34.csv").set_index("index0")
        with Path(read(PRIOR/"scan.json")["movie"]).open("rb") as stream:
            stream.seek(8+(int(win["first"])-1)*497654)
            block=stream.read(int(win.entries)*497654)
        assert sha256(block).hexdigest()==win.window_sha256
        frames=decode(block,625,398,162)
        label(12,92,"TIFF",7,bold=True)
        label(12,181,"Archive",7,bold=True)
        for j,k in enumerate([90,95,101,120]):
            p=table.loc[k]
            assert sha256(saved[k].tobytes()).hexdigest()==p.stored_hash
            assert bool(bad[k])==p.bad and bool(np.all(saved[k]==0))==p.all_zero
            x=54+125*j
            label(x+59,49,f"Index {k}   ·   page {p.page:,}",7,"center",True)
            image(x,55,118,76,frames[k])
            if p.all_zero:
                ax=axes(x,144,118,76)
                ax.imshow(np.zeros_like(saved[k]),vmin=0,vmax=1,cmap="gray")
                ax.set_axis_off()
                label(x+59,182,"All pixels zero",7,"center",color="white")
            else:
                image(x,144,118,76,saved[k])
            label(x+59,232,"Flagged" if p.bad else "Unflagged",7,"center",True,rust if p.bad else teal)
        label(12,252,"Indices start at zero within the saved trial. Index 120 is outside the cue. Flagged means the stored bad-frame mask is true.",color=grey)
        label(12,265,"Nonzero images use individual contrast scaling. An empty processed array gives no measure of activity.",color=grey)
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)




METHOD = """## Full transfer method

Use the [full recording method](#full-recording-method) from 20240910_02. This transfer changes recording-specific file locations and data readers. It retains the page-selection rule, whole-scan support, motion diagnostic, native and binned searches, and trial pairing. All calculations are descriptive checks within two fish. Leave the behavior fits, original event identifiers, anatomical direction, eligibility and response measures unchanged.

**Origins and time.** Determine the first regular return by end alignment, then test one page later. This maps 02 to pages 4 and 5, and 03 to pages 2 and 3. Count observed crossings separately from the legacy peak list. Keep the weak 03 marker at +3,432 ms as provisional for page 1 on the leading clock. Estimate drift from the PMT midpoints. Apply the leading slope about the first US in both models. Fit both origins separately and test a fit on the first 33 US alone, plus a constant-offset comparator. Model-specific clear scans through the supported cue end and the common early set are distinct. Use the earliest logged paired latency for each fish, 8,994 and 8,995 ms respectively. Check the same fixed cutoffs and per-event times as sensitivities. In cues.csv first and last are shared early page numbers. In scenarios.csv first and last span the whole supported cue. Page IDs start at 1 and archive indices start at 0.

**Historical window mapping.** The [positional selection](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L467-L507) operates on CS 5–34 followed by 45–74. Compare the [literal lookup](https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L374-L421). The original nine-file survey had no corresponding activity-map file for 03. The separate older HDF previously used to check stack depths has dense three-column protocol samples. Verify each stored CS, US, trial number, position, image shape and mask length. Use the first sampled CS time to select labels from −45 to +35 s inclusive and verify the corresponding TIFF blocks against the full scan. Apply the strict start comparison to the first positive US sample or nominal +9 s for unpaired cues. This is a replay of a rule on sampled timestamps. No image timestamps or original XY vectors are asserted. The [older export](https://github.com/jasmc/analysis_learning/blob/a97a79e8dc93ff69cd584cea2825bd9afa8ab304/Sync%20matrix.py#L878-L890) uses the bad-frame convention. Here unflagged means mask_bad_frames is false. The schema alone cannot identify the writer or the cause of empty images.

**Digital image checks.** Independently replay the exact 02 median and low-percentile filters using both offsets. Test whether local image texture favors the predicted physical page over pages −2, −1, +1 and +2. This additional check was introduced after seeing the processed arrays. On the byte-156 view, take rows 110–281 and columns 200–429 (zero-based), subtract a Gaussian smooth at σ 1.3 pixels and search translations up to 24 pixels in either direction by normalized correlation. Only a strictly positive margin supports the predicted page. A blank comparison or a search boundary limits interpretation. A shift can absorb the three-pixel difference between offsets. Texture does not identify a decoder, actual exposure time or an unobservable image. Flag exactly empty arrays separately from brightness screens and masks. Skip brightness ratios for windows with nonpositive median.

**Anatomy.** Use the physical strip at byte 162 for every new raw comparison. Search all 50 slices of the saved binned and filtered stack at native XY sampling. Keep the older HDF index in its own units. [The archived revisit plot](https://github.com/jasmc/analysis_learning/blob/dff4603a3595ccc57927ecc4d1d4950af1de5336/Sync%20matrix.py#L763-L818) subtracts later indices from earlier ones. Here change means later minus earlier. Keep the six-page survey separate. For the new main comparison use the first 15 clear shared early images for each cue. Compare the same set of candidates with the common continuous time restriction and each model's early images. Fit first and second pairs separately and transfer first-pair displacements to the second pair. Compare a local winner with a forced one-to-one assignment that maximizes total correlation. Disagreements are diagnostics. They never reassign a cue. Compare the two fish by signed planned offset and pass. No between-fish pixel matching or absolute anatomical calibration is implied."""



def interpretation():
    details = []
    cues,scenarios,planes = [pd.read_csv(OUT/(k+".csv")) for k in ("cues","scenarios","planes")]
    assert len(cues)==74 and len(planes)==15 and len(scenarios)==148
    for c in cues.itertuples():
        models = scenarios[scenarios.CS.eq(c.CS)].sort_values("origin")
        per = [f"{t.first}–{t.last} ({t.clear_model}/{t.early})" for t in models.itertuples()]
        old = f"{int(c.good)}/{int(c.legacy)}" if c.archived else "Absent"
        position = f"{c.block}.{c.slot}" if c.archived else "Outside"
        details.append(f"| {c.CS} | {c.line} | {c.US or '—'} | {position} | {c.planned_um:+} | {per[0]} | {per[1]} | "
                       f"{c.clear}/{c.early} | {old} | {c.origin2}/{c.origin3} | {c.matched} |")
    table = "\n".join(details)
    assignments = "\n".join(f"| {x.slot} | {x.planned_um:+} | {x.CS} | {x.matched} | {x.dy:+}, {x.dx:+} | "
                            f"{x.before:.3f} → {x.transfer:.3f} | {x.best_1} / {x.best_2} |" for x in planes.itertuples())
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Execution and inputs","manifest.json"),("Behavior replay","inputs.json"),("All edges","joined.csv"),
        ("Page clocks","pages.csv"),("All cue scans","scans.csv"),("Both origins","scenarios.csv"),
        ("Pulses","pulses.csv"),("PMT gates","dark-intervals.csv"),("Scheduling","commands.csv"),
        ("Controller","controller.csv"),("Cue summary","cues.csv"),("Historical comparisons","membership.csv"),
        ("Stack scores","profiles.csv"),("Depth peaks","peaks.csv"),("Motion","motion.csv"),
        ("Within and across passes","translation.csv"),("Slots","planes.csv"),("By signed Z","comparison.csv"),("Other assignments","alternatives.csv"),("Timing differences","lag.csv"),("CS 34","cs34.csv"),("Earlier six-page test","survey.csv"),("All XY alternatives","ranking.csv")])
    history = " · ".join(href(label,ARCH/file,DEST/"top") for label,file in [
        ("Archive execution","manifest.json"),("HDF groups and hashes","windows.csv"),("All archived entries","archive.csv")])
    return f"""## Full recording

[Every cue](#every-cue) · [Comparing the two fish](#comparing-the-two-fish) · [Archive and CS 34](#archive-and-cs-34) · [Transfer method](../methods.md#full-transfer-method) · [20240910_02](20240910_02.md#full-recording)

**Question.** Can we align behavior and imaging in a second fish, and can a repeated Z request identify the same tissue? The coverage check transfers. The return to the same field is much less certain. Keep both origins for now. This is an exploratory acquisition check for regional analysis. It defines no response, exclusion, brain region or neuron identity.

1. **Recover behavior.** Use the existing native camera clock and tracking record. Each has 7,186,553 source rows. Keep 7,145,139 grid rows. Match stimulus types by logged time and retain original source lines. All 280 boundaries for 74 cues and 66 reinforcements retain their behavior identifiers through the imaging join. The cues span 517,952 grid rows. This checks events and grid continuity. Behavior outcome scores remain a separate check.
2. **Rebuild the galvo clock.** The TIFF has 23,133 physical pages. There is a weak marker at +3,432 ms and the first regular return at +3,930 ms relative to feedback start. The strict historical peak list starts at +5,427 ms. The equality test on absolute timestamps takes +6,425 ms as page 7 and reconstructs six earlier labels. Integer differences choose +5,427 ms as page 5. Both project the first label to +3,431 ms. They yield 23,132 time labels, one short of the physical movie. A label count cannot locate a missing image.
3. **Keep the same alternatives as in 02.** If the final regular return begins a saved image, the first regular return belongs to page 2. If the last return is outside the saved sequence, use page 3. In 02 those same two hypotheses put the first regular return on pages 4 and 5. Both depend on continuous scanning with the return as a proposed image start. There are only 79 ms of feedback after the last regular return in 03.
4. **Test drift.** All 66 logged reinforcements fall within detector blanking in both models, including 26 outside cues. Over 2.806 h the PMT midpoint moves earlier relative to the behavior log. The slopes are −43.36 and −43.40 ms/h. Fitting the first half gives mean absolute errors of 2.11 and 2.10 ms on the second half, versus 65.13 and 65.21 ms for a constant offset. The median blanking lead and lag are 460 and 1,016 ms on page 2, or 959 and 518 ms on page 3. The intercept can absorb a whole page. The fit alone cannot choose the first image.
5. **Keep the whole cue record.** The positional join covers CS 5–34 and 45–74. CS 1–4 and 35–44 remain visible at nominal zero outside the two passes. Both template copies agree on the sequence. Between commands a 500 ms wait after isolated reinforcements fits the timing better than either 350 ms or zero. This does not identify a firmware version.
6. **Count physical scans.** Require the whole scan to lie within the supported part of the cue in both models. Of 1,332 shared scans, 113 touch a blanking interval, leaving 1,219 clear scans. Restricting the end to 8,995 ms, the earliest logged paired US latency, leaves 1,151. Only CS 74 extends beyond support, by 902 ms. Keep its supported part. A fixed number of scans can cover slightly different times after onset.

![Coverage across every cue](images/03-coverage.png)

### Every cue

The line number is from the stimulus log. The position gives pass and slot. The two origin columns give the full range of supported whole pages, including possible blanking, followed by clear and early counts. Shared counts require identical physical pages in both models. Old counts give unflagged images over strict historical starts. The last two columns give stack indices under the separate clocks and the first 15 shared early pages. See the complete scan ledger below for individual pages.

| CS | Line | US | Position | Z (µm) | Page 2 | Page 3 | Shared | Old | z 2/3 | z shared |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{table}

![Stack sequence](images/03-depth.png)

### Comparing the two fish

Compare by signed request because the two visit orders differ. For example, slot 1 is −10 µm in 02 and +50 µm in 03. The +50 µm position is slot 11 in 02. Similarity scores compare images within a fish. Stack indices also belong to that fish.

| Measurement | 20240910_02 | 20240910_03 |
| --- | --- | --- |
| First regular return on TIFF page | 4 or 5 | 2 or 3 |
| Relative clock slopes (ms/h) | −43.94 / −43.89 | −43.36 / −43.40 |
| Second-half mean absolute errors (ms) | 3.27 / 3.26 | 2.11 / 2.10 |
| Pulses spanning two pages, either origin | 16 | 8 |
| Shared scans / touching detector blanking | 1,331 / 112 | 1,332 / 113 |
| Clear / early pages shared by both origins | 1,219 / 1,151 | 1,219 / 1,151 |
| Early pages at the 60 historical targets | 934 | 935 |
| Intended request wins on return, both repeats | 13 of 15 | 2 of 15 |
| Later minus first stack index, median of 15 two-cue means | +1 | +2 |

**Which images were compared?** Assigning the return to page 2 yields 1,406 supported scans, 1,293 clear and 1,225 early. Page 3 gives 1,406, 1,253 and 1,185. Using 8,994, 8,996 or 9,000 ms or each logged paired latency gives the same early membership here. CS 5 has shared early pages 3,779–3,794 and CS 45 has 13,388–13,403. Use the first 15 per cue to compare fields on equal counts. The resulting page centers across visits can still differ by −349 to +385 ms relative to cue onset. Requiring all scans to fit within the shared time interval (about 995 to 7,560 ms) retains 11 or 12 per cue.

**Does the stack agree?** The native XY search gives the same strongest stack index for all 74 cues under both origins, the common 15 pages and the narrower time restriction. The two-cue means order all 15 signed requests in both passes. Larger requests correspond to smaller saved indices. At equal requests all 15 later means are 1 to 3 indices higher. A search restricted to indices 3 through 46 would lose the strongest matches for CS 25, 26, 69 and 70. Binning XY and widening the search changes the winner for CS 32 and 46. Some adjacent matches are close. Use indices as estimates, with no anatomical direction assigned.

**Does the same tissue return?** In 03 the +50 and +60 µm fields favor their planned return, but +60 has no higher candidate. Each other field favors the next request, +10 µm above its intended return. Both repeats give this pattern, even when reusing the first XY shift for the second cue. This holds under both clocks and the narrower time restriction. In 02 only slots 12 and 13 favor a neighbor. The earlier six-page, binned test gave 8 of 30 intended returns in 03 and 26 of 30 in 02. Its candidate comparison and image sampling differ. Do not combine counts from the tests.

![Local matches by signed offset in both fish](images/03-return-fields.png)

Forcing one-to-one matches sends the +40 µm first-pass field to −80 µm in 03 (first-cue r = 0.055 versus 0.465 for +50). A forced assignment can create a very poor match. Preserve the original order, all candidates and the uncertainty. The +10 µm describes the competing request. It does not measure a tissue displacement.

**Controller evidence.** The two files have 19 paired entries in 03. None of their counts intersects a cue under either clock. Between passes the first two requests are recorded as −0.003 at counts 11,294 and 11,537, followed by four zeros. Comparable requests in 02 are zero. The logs do not establish achieved motion. Check the zero-offset fields and these corrections before interpreting the between-pass difference. Both passes confound reinforcement with order. First-pass cues are unpaired and all second-pass cues are reinforced. A difference between them cannot isolate conditioning.

The XY column gives the row and column displacement in pixels fitted on the first cue pair for the planned slot. The next column shows correlation before and after transfer to the second pair. All 15 improve, even where an alternative wins. Last are the most similar second-pass slot numbers for each repeat.

| Slot | Z (µm) | Cues | Stack in cue order | XY | Second pair r | Best slots |
| --- | --- | --- | --- | --- | --- | --- |
{assignments}

![Four cue means at each of the 15 positions](images/03-fields.png)

### Archive and CS 34

1. **Check the trial identity.** The historical positional grouping reproduces all 60 sampled trial identities. Looking up the positions as absolute CS identifiers instead leaves 15 of those targets absent. For example, the positional assignment puts CS 5 in slot 1. The literal variant places it in slot 3. Match trial labels before assigning a plane.
2. **Check the window.** The older file holds sampled stimulus arrays, processed images and bad-frame flags. Its predicted page numbers come from the historical peak clock. All 60 window lengths agree. There are 9,624 entries on 9,440 predicted physical pages. Of 184 repeated page IDs, 155 have different processed pixel hashes across windows and ten have different flags. All ten flag conflicts lie outside the cues on predicted pages 10,671–10,680 shared by CS 33 and 34. On page 10,674 both images have recognizable texture but opposite masks. Keep the cue and image identifiers together.
3. **Check the pixels.** The exact 02 replay fails for all 03 entries at either byte offset. Each of 9,404 nonempty arrays favors the inferred page over its four closest alternatives in the texture comparison. All 220 remaining arrays are zero. Their image identity cannot be checked this way. Texture agreement does not identify the historical byte offset or time of exposure.
4. **Compare flags.** The historical start rule applied to the sampled protocol gives 1,082 entries, 1,003 unflagged. None of these unflagged starts touches PMT blanking, compared with 12 in the different 02 export. Of 935 shared early pages within the archived cues in 03, 919 are unflagged. All 16 others belong to CS 34 and 14 of those arrays are empty. An archive flag, detector blanking and raw motion are different checks.
5. **Keep the raw cue.** In plane 14, trial 1 (zero-based), 146 of 160 images are completely empty, including all 44 left unflagged. The stored mask flags all 18 images in the strict start window. All 160 corresponding raw pages have signal. The smallest within-image range is 1,786 detector counts. The processed arrays cannot establish silence or loss of the original acquisition. The cause is unresolved.

![CS 34 raw and processed pages](images/03-archive-34.png)

### Evidence for this transfer

{evidence}

{history} · {href("Reference run for 02",BASE/"manifest.json",DEST/"top")} · {href("Prior depth comparison",HISTORY/"depth-comparison.csv",DEST/"top")}

The earlier per-cue tables below document the original survey. Use the full comparison above for native XY results and retain the earlier checks for provenance."""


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
    verify(BASE,BASE_PIN)
    obj=read(OUT/"result.json")
    assert obj["cutoff"]==8995 and obj["matched_n"]==15
    change(FISH,"**Sampled anatomical review**","**Full acquisition review**")
    change(FISH,"Weak startup peak. Threshold affects page choice.",
           "Weak startup peak. [Full transfer comparison](#full-recording) · [Every cue](#every-cue) · [Archive check](#archive-and-cs-34).")
    change(FISH,"This file supplies depth estimates only.",
           "The earlier read extracted depths only. The [full archive check](#archive-and-cs-34) also recovers images, sampled event labels and flags.")
    change(FISH,"The two page candidates agree. Neither establishes absolute exposure time.",
           "Both end-alignment summaries favor page 2. Page 3 remains possible. Neither method establishes absolute exposure time.")
    change(FISH,"## Image recurrence","## Earlier six-page recurrence")
    change(FISH,"Compare supported visits against their wider-search matches before linking repeated anatomy.",
           "Investigate the relative change in stack position between passes. Keep both origins, nominal visits and the CS 34 archive warning.")
    insert(FISH,"## Acquisition and clock",interpretation())
    for path in ("top/20240910_02.md","top/study.md"):
        change(path,"Check the same mapping on 20240910_03. Keep both origins, test the ambiguous fields independently and verify downstream behavior scores before comparing activity.",
               "See the [transfer to 20240910_03](20240910_03.md#full-recording). Investigate differences in achieved fields between passes before pooling regions. Verify downstream behavior scores separately.")
    change("top/20240910_02.md","are described [below](#behavior-clock-and-first-image)",
           "are described in the [startup review](#behavior-clock-and-first-image)")
    for path,prefix in (("study.md","top/"),("top/study.md","")):
        insert(path,"## Full recording in 20240910_02","## Transfer to 20240910_03\n\n"
               f"[All 74 cues and both passes]({prefix}20240910_03.md#full-recording) · "
               f"[Fields by signed Z]({prefix}20240910_03.md#comparing-the-two-fish) · "
               f"[CS 34 archive discrepancy]({prefix}20240910_03.md#archive-and-cs-34). "
               "The two clocks support comparable coverage. The achieved fields differ across visits. Keep the requested offsets and competing matches separately.")
    insert("methods.md","## Full recording method",METHOD)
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
    assert changed=={FISH,"top/20240910_02.md","study.md","top/study.md","methods.md","source.py.txt"}
    data=dict(run=DEST.name,chat=os.getenv("CODEX_THREAD_ID"),status="Exploratory. Timing and tissue diagnostics only. No adopted phase, exclusions or event assignments.",
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN,str(ARCH):A_PIN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" The full-session plates use 560 pt width, native orientation and the same transform as startup.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            slots=15, cues=74, pulses=66, archived_entries=read(ARCH/"result.json")["entries"],
            unique_physical_pages=read(ARCH/"result.json")["pages"],
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_top_transfer_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()