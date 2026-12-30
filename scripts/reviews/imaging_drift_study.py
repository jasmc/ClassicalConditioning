"""Compare inter-pass drift correction in the shared recording atlas."""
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
from scripts.reviews.imaging_drift_inputs import OUT, SESSIONS

PREV=STUDY/"recording-atlas-20261230-v04"
PARENT="d1424bcbcc0543c5917355b129e5c24a4504a2f0a0222892c8b99660d30cdd9e"
CAT=DATA/"fish-experiment-memberships-20261230-v04"
CAT_SHA="acf2f7aa627125259c7e353314552c2047db9bc126fae6a2f869a15927c0c067"
DEST=STUDY/"recording-atlas-20261230-v05"
RUN="9e79e4f6030fa04ec21bbcd3b8143c7245a97a909ca82616ebcc96fcf6609365"
FISH=("top/20240910_02.md","top/20240910_03.md")
IMAGES="top/images/"
FIGS=("drift-steps","drift-cues","drift-traces","drift-controls","drift-return","drift-detail")
REC2,REC3=SESSIONS


def plate(mode, preview=False):
    ref,_=style()
    req,win,events,trace,fields=[pd.read_csv(OUT/(k+".csv")) for k in ("requests","windows","calibration","trace","fields")]
    width,height=560,dict(zip(FIGS,(380,550,425,390,370,392)))[mode]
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


    images=np.load(OUT/"images.npz",allow_pickle=False)
    def field(rec,key):
        return images[rec+"_"+key]
    def pick(rec,key):
        v=win[(win.recording==rec)&(win.name==key)]
        assert len(v)==1
        return v.iloc[0]
    def subtitle(a,b):
        label(12,13,a,9,bold=True)
        label(12,29,b,7,color=grey)
    if mode==FIGS[0]:
        subtitle("20240910_03    /    Two requests to move by −3 µm",
                 "Mean images in the original TIFF coordinates. The fine index below each field is its best anatomical match.")
        for i,k in enumerate(("Replayed selection","Before count","After count","Later")):
            label(76+136*i,46,k,7.6,"center",True,(grey,teal,rust,rust)[i])
        for j,r in enumerate(req[req.um.ne(0)].itertuples()):
            y=59+j*145
            label(12,y,f"TIFF count {r.count:,}",7,bold=True)
            label(548,y,"Timing relative to that count",align="right",color=grey)
            for i,key in enumerate(("selection","before","after","late")):
                name=f"N{r.count}_{key}"
                w=pick(REC3,name)
                x=12+136*i
                image(x,y+9,128,82,field(REC3,name))
                label(x+64,y+100,f"Pages {w['first']:,}–{w['last']:,}",7,"center")
                label(x+64,y+112,f"Fine index {w.z}    ·    r = {w.r:.3f}",7,"center",True)
                a,b=(w['first']-r.count)*.498745,(w['last']-r.count)*.498745
                label(x+64,y+124,f"{a:+.1f} to {b:+.1f} s",7,"center",color=grey)
        label(12,352,"The left column uses the 40 inferred physical pages. Each other column uses 16 complete pages outside detector blanking.",color=grey)
        label(12,365,"Times use the measured mean scan period. The log records the file length before computation. Motor arrival time is unknown.",color=grey)
    elif mode==FIGS[1]:
        subtitle("CS 35–44    /    Images at nominal zero in each fish",
                 "Each image averages the first 15 clear early pages shared by both clocks. Labels give the cue and fine stack index.")
        for k,rec in enumerate((REC3,REC2)):
            y=52+244*k
            label(12,y,rec,8,bold=True,color=(teal,rust)[k])
            label(548,y,("Two nonzero requests","All requests zero")[k],align="right",color=grey)
            for cs in range(35,45):
                row,col=divmod(cs-35,5)
                left=12+108*col
                top=y+11+92*row
                key="CS"+str(cs)
                image(left,top,104,67,field(rec,key))
                label(left+52,top+77,f"CS {cs}    ·    z {pick(rec,key).z}",7.4,"center",True)
            label(12,y+204,("The two nonzero log entries fall between CS 36 and 37, then between CS 37 and 38.",
                            "Compare the early part of each cue here with the separate post-reinforcement images.")[k],color=grey)
        label(12,532,"Indices belong to the individual stack. Both rows use the same intensity transform, native image orientation and scale.",color=grey)
    elif mode==FIGS[2]:
        subtitle("Changes in the image near a logged request",
                 "Each point is a single clear TIFF image matched to the three-slice stack. Dashed lines mark counts before computation.")
        for i,v in enumerate(req[req.um.ne(0)].itertuples()):
            left=44+i*270
            label(left,49,f"03    /    count {v.count:,}",7.6,bold=True)
            ax=axes(left,65,219,92)
            p=trace[trace.recording.eq(REC3)&trace.page.between(v.count-20,v.count+39)]
            ax.axvline(0,color=grey,lw=.6,ls="--")
            ax.scatter(p.page-v.count,p.pos,c=np.where(p.page<v.first_new,teal,rust),s=5,lw=0)
            ax.axvline(v.lag,color=rust,lw=.6)
            ax.set(ylim=(21.3,23.6),xlim=(-21,40),yticks=[21.5,22,22.5,23,23.5],xticks=[-20,-10,0,10,20,30,40])
            if not i:
                ax.set_ylabel("Stack index",fontsize=7)
            ax.set_xlabel("Pages from count",fontsize=7)
            label(left+215,49,f"Split at +{v.lag} pages",7,"right",True,rust)
        label(12,204,"Earlier counts in both recordings    /    timing check",8,bold=True)
        label(12,220,"Nonzero requests are grouped by direction. The two inter-pass measurements in 03 are shown separately.",color=grey)
        ax=axes(50,238,320,124)
        for i,(category,color) in enumerate([("Positive",teal),("Zero",grey),("Negative",rust),("03 inter-pass",ink)]):
            group=events[events.active&events.um.ne(0)] if i==3 else events[(~events.active)&np.sign(events.um).eq([1,0,-1][i])]
            a=[]
            for e in group.itertuples():
                raw=trace[trace.recording.eq(e.recording)].set_index("page").pos
                y=raw.reindex(e.count+np.arange(-12,34)).to_numpy()
                y=y-y[:12].mean()
                ax.plot(np.arange(-12,34),y,lw=.45,alpha=.16,color=color)
                a.append(y)
            ax.plot(np.arange(-12,34),np.nanmedian(a,axis=0),color=color,lw=1.25)
            label(386,249+i*21,category+f"   (n = {len(a)})",7,bold=True,color=color)
        ax.axvline(0,lw=.6,color=grey,ls="--")
        ax.set(xlim=(-12,33),xticks=[-10,0,10,20,30])
        ax.set_ylabel("Change in index",fontsize=7)
        ax.set_xlabel("Pages from count",fontsize=7)
        label(386,337,"Thin lines show individual checks.",6.7,color=grey)
        label(386,349,"Heavy lines show the median.",6.7,color=grey)
        label(12,405,"Each trace uses its own 12-page pre-count average. The timing check was added after the two changes were seen.",color=grey)
        label(12,416,"Decimal indices interpolate the correlation peak. They are descriptive and have no calibrated distance scale.",color=grey)
    elif mode==FIGS[3]:
        subtitle("Transient changes after detector blanking",
                 "CS 41 in both fish. Numbers are fine stack indices. Clear pages are counted from the last page touched by blanking.")
        titles=("During the cue","Clear pages 1–8","Clear pages 33–40","Clear pages 70–85")
        for i,k in enumerate(titles):
            label(105+i*126,45,k,7.2,"center",True)
        for j,rec in enumerate((REC3,REC2)):
            y=56+j*98
            label(12,y+37,rec[-2:],9,bold=True,color=(teal,rust)[j])
            for i,key in enumerate(("CS41","US41_1","US41_33","US41_70")):
                image(45+i*126,y,120,77,field(rec,key))
                label(105+i*126,y+85,f"z {pick(rec,key).z}",7,"center")
        for j,rec in enumerate((REC3,REC2)):
            ax=axes(45+j*270,275,225,65)
            label(45+j*270,261,rec+"    /    ten cues",7,bold=True)
            for cs in range(35,45):
                scores=[pick(rec,key).z for key in ["CS"+str(cs)]+[f"US{cs}_{i}" for i in (1,25,33,41,70)]]
                ax.plot(range(6),scores,lw=.6,c=(teal,rust)[j],alpha=.5,marker="o",ms=2)
            ax.set(ylim=(62,79),yticks=[63,67,71,75,79],xticks=range(6),
                   xticklabels=["Cue","1–8","25–32","33–40","41–48","70–85"])
            if not j:
                ax.set_ylabel("Fine index",fontsize=7)
        label(12,369,"The ten trajectories use the same event-relative windows. Coincident points overlap. Time gaps between windows vary.",color=grey)
        label(12,381,"A change in appearance can reflect movement or activity. Clear of blanking does not guarantee spatial stability.",color=grey)
    elif mode==FIGS[4]:
        subtitle("Which field does the zero-offset interval resemble?",
                 "Compare each cue directly with the zero-offset images in pass 1 and pass 2. Each pair gets its own best XY translation.")
        for k,rec in enumerate((REC3,REC2)):
            subset=fields[fields.recording==rec]
            left=36+k*268
            label(left,50,rec,8,bold=True)
            for j in (1,2):
                h=subset[subset.block==j]
                c=int(h.target.min())
                key=f"CS{c}"
                x=left+119*(j-1)
                image(x,61,111,71,field(rec,key))
                label(x+55,144,f"Pass {j}    /    CS {c}",7,"center",True,(teal,rust)[j-1])
            ax=axes(left,172,226,122)
            ax.set(ylim=(.25,.84),xlim=(34.5,44.5),xticks=np.arange(35,45),yticks=[.3,.4,.5,.6,.7,.8])
            for j in (1,2):
                h=subset[subset.block==j]
                y=h.groupby("CS").r.mean()
                ax.plot(y.index,y.values,c=(teal,rust)[j-1],lw=1,marker=("o","s")[j-1],ms=3)
                for target,g in h.groupby("target"):
                    ax.scatter(g.CS,g.r,s=4,color=(teal,rust)[j-1],alpha=.45,lw=0)
            ax.set_xlabel("CS number",fontsize=7)
            if not k:
                ax.set_ylabel("Image correlation",fontsize=7)
        label(12,335,"Pass 1",bold=True,color=teal)
        label(55,335,"Pass 2",bold=True,color=rust)
        label(100,335,"Lines average both reference cues. Small dots show each reference. Images show the first cue at zero.",color=grey)
        label(12,354,"The comparison uses raw cue means without a stack-depth constraint. Similarity does not establish a shared region or cell identity.",color=grey)
    else:
        subtitle("20240910_03    /    A closer look at the same part of the field",
                 "Fixed crop in stack coordinates. Each movie mean is shifted by its fitted whole-field XY translation.")
        for i,k in enumerate(("Before","Later","Stack for before","Stack for later")):
            label(76+136*i,46,k,7.6,"center",True,(teal,rust,grey,grey)[i])
        for j,r in enumerate(req[req.um.ne(0)].itertuples()):
            y=59+j*148
            label(12,y,f"TIFF count {r.count:,}",7,bold=True)
            for i,key in enumerate(("before","late")):
                name=f"N{r.count}_{key}"
                w=pick(REC3,name)
                a,b=int(w.dy),int(w.dx)
                for k,arr in enumerate((field(REC3,name)[167+a:287+a,263+b:423+b],
                                        field(REC3,"stack"+str(w.z))[167:287,263:423])):
                    x=12+136*(i+k*2)
                    image(x,y+9,128,96,arr)
                    desc=f"Pages {w['first']:,}–{w['last']:,}" if k==0 else f"Index {w.z}"
                    label(x+64,y+116,desc,7,"center",True)
                    note=f"Row {a:+}    column {b:+}" if k==0 else f"Peak gap {w.gap:.4f}"
                    label(x+64,y+128,note,7,"center",color=grey)
        label(12,361,"Each mean uses 16 clear pages. The later window starts 41 pages after the count. The peak gap compares the top two scores.",color=grey)
        label(12,376,"The same crop and display settings apply throughout. Individual cells have not been identified.",color=grey)
    images.close()
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)



METHOD="""## Interpass drift method

**Scope.** Investigate CS 35–44, all inter-pass controller checks in the two 20240910 recordings and the earlier counts as a post hoc timing control. This is a within-recording diagnostic. Pages repeat within events, multiple estimates use the same anatomical stack and the two fish do not provide a population test. The question is whether the image changes resemble a delayed response to a request, a slow drift, or a common post-reinforcement change. Evidence for an abrupt response is stronger if the change is clearer than a straight trend, follows the count at a consistent delay, reverses with request sign and persists. A simultaneous gate, poor stack support, a transient change or disagreement across metrics weakens the interpretation.

**Controller.** On negative protocol trials, the outer C# file at StimControl.xaml.cs lines 337–383 and the nested file at 339–385 advance the command counter by 1,000 and overwrite the step file with the signed increment in mm. Both set feedback on at LR −1. The outer copy explicitly clears it only at LR −2. The nested copy clears it on every other negative row. On ordinary trials C# sends stimulus commands to the Arduino. On the two matching templates row 80 returns to nominal zero, row 81 enables and row 90 has LR 0. Infer the active bracket from recorded cue onsets and the template waits. It is not a recorded hardware status signal. Command issue and motor arrival have no timestamps in these two logs.

**Image selection.** Python/Image several planes.py lines 317–349 and 376–432 read the flag and step number, use a 120 s timer, read the TIFF byte count and log both the estimate and the proposed move. The 120 setting is a number of images in the helper and a separate number of seconds in the timer. Python/my_functions.py lines 71–97 and 190–201 read pages N−1 through N−119, newest first, from byte 156 in a stride of 497,654. The actual first strip is byte 162. Lines 100–139 compare whole-image brightness to the mean of the history (absolute deviation below 6%), then changes in four edge strips and the whole field (threshold 10). The final derivative expression takes an absolute value of a Boolean. Preserve this asymmetric test in replay. Suppress the outer three frames at each end. Reverse the mask and take the first run of 40. An empty run should trigger a retry, so failed candidates remain visible.

**Matching and variants.** Apply a 3 × 3 median to the mean converted to float32. Crop 19 rows and 31 columns per side. Evaluate the normalized, mean-centered correlation over valid translations within ten indices of the prior recorded estimate. Compute the mathematical coefficient in float64 using FFT and summed areas. This is a numerical reproduction, not a byte-identical OpenCV execution. The code at lines 240–256 selects depth by maximum score but logs the two maximizing columns in score rows zero and one as XY. Report the joint maximum separately. Compare the unconstrained search, a symmetric derivative, physical strip decoding, the 2% and 3-unit thresholds from 5379db8, and the 24591ed Python subdirectory rule (79 input images, no derivative, first stable 42 trimmed to 40, ±5 bins). Use the logged prior for each alternative. These are local replays, with no simulation of later feedback on a changed movie.

**Reference.** The 24591ed root script sets the reference by geometry. With 50 bins it gives 50 − round(8 × 10 / 3) = 23. The Python subdirectory at the same revision differs. The later script at lines 237–259 measures the reference from early images. Test each count from 121 allowing at least 120 s until the first log under both clocks, even ignoring the final 20 s sleep. Compare reference 23 with the first logged bin. The 3 µm per bin, ±5 µm per request and cumulative limit of +0.150 mm come from the inspected settings. The cumulative check is one-sided. The loop writes a step only for nonzero requests and logs zero checks as well. The deployed checkout, reader polling, buffer lag and delivered movement remain unknown.

In windows.csv the number following US in an image key is the parent CS number, followed by the first offset after the gate. Use the cs column for the cue and the session ledger for the corresponding US identifier. In requests.csv a split is fitted even for zero requests. The split page is a candidate boundary and may be inside a PMT gap. Interpret the lag only with direct evidence of a change.

**Independent image checks.** Recalculate all 50 cached planes exactly from the 153-plane saved fine stack in each fish. Bin b averages fine slices 3b through 3b+2, then applies the median filter. Retain zero-based file indices and signed requests. No anatomical direction is assumed. The fine check searches indices 51–87 with the previous native bandpass filter and 60-pixel XY margin. Compare the 15 common early pages per cue, the 40 pages selected by the helper, and offsets −20…−5, +6…+21, +12…+27, +41…+56 and +60…+75 from each count. Remove any page touched by a PMT gate for these spatial checks. Keep individual page lists and counts. Use a second comparison of each inter-pass cue against both zero-offset cue means in each pass with XY optimized separately, without the anatomical stack.

**Timing sensitivity.** For speed and to check sensitivity, average 3 × 3 XY pixels after cropping to 396 × 624. Use log(1 + intensity), subtract Gaussian smooths at 0.72 and 3.8 downsampled pixels, and match the saved binned stack at indices 15–34 with XY margin 18. Interpolate each internal maximum with a parabola through three scores. These values describe image appearance. They do not measure fractional physical displacement. Test the first image after a possible change at each lag −4…+18 within pages −20…+39 and −12…+33 from the count. Compare root mean square residuals for a constant, linear trend and two fitted means split at the best candidate. This is a descriptive search with an extra fitted breakpoint. A best split always exists, including for no movement. For closer scrutiny, compare the short interval with all earlier checks from these recordings and compare fixed delays from the last gate page at all ten reinforced zero-offset cues. Those checks were added after seeing apparent changes. Exclude no recording or trial by this procedure.

**Reading the images.** Mean images use physical strip bytes, native orientation and a common display transform from the earlier atlas (Gaussian σ 1 px, subtract 90, clip to 0–460 and scale with the inverse hyperbolic sine). Whole fields are displayed without registration. The detail plate shows the same 160 × 120 crop (columns 263–422, rows 167–286, indexed from zero) with the reported integer XY translation for the movie. Scores use the separate matching procedures above. The intensity display is unsuitable for quantitative response measurements."""


def review(rec):
    other="20240910_02" if rec==REC3 else "20240910_03"
    def select(file):
        t=pd.read_csv(OUT/(file+".csv"))
        return t[t.recording.eq(rec)]
    requests=select("requests")
    windows=select("windows")
    fields=select("fields")
    scores=fields.groupby(["CS","block"]).r.mean().unstack()
    assert len(requests)==(6 if rec==REC3 else 7)
    assert requests.matches.all() and requests.um.eq(requests.projected_um).all()
    assert len(scores)==10 and len(fields)==40
    cues=[]
    for i in range(35,45):
        def win(name):
            r=windows.loc[windows.name==name]
            assert len(r)==1
            return r.iloc[0]
        a=win("CS"+str(i))
        b=win("US"+str(i)+"_1")
        c=win("US"+str(i)+"_70")
        cues.append(f"| {i} | {i-8} | {a['first']:,}–{a['last']:,} | {int(a.prior_z)} | {a.z} | "
                    f"{a.gap:.4f} | {b.z} | {c.z} | {scores.at[i,1]:.3f} | {scores.at[i,2]:.3f} |")
    cue_table="\n".join(cues)
    control_table="\n".join(f"| {e.count:,} | {e.main_nearest_CS} | {e.main_relative_s:+.2f} / {e.alt_relative_s:+.2f} | "
                   f"{e.first:,}–{e.last:,} | {e.logged} | {e.um:+} | {e.logged_xy} | {e.joint_row}, {e.joint_col} | "
                   f"{e.before_z} / {e.after_z} / {e.late_z} |" for e in requests.itertuples())
    evidence=" · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Execution","manifest.json"),("File and source hashes","inputs.json"),("Protocol brackets","schedule.csv"),
        ("Controller and timing","requests.csv"),("Code alternatives","variants.csv"),("Reference tests","startup.csv"),
        ("Window membership","windows.csv"),("Fine stack scores","profiles.csv"),("Per-image matches","trace.csv"),
        ("Earlier controls","calibration.csv"),("Direct field checks","fields.csv")])
    intro=("Six checks were logged. The two −3 µm requests were followed by two step-like changes toward the "
           "reference field. Both persisted. The later field resembles the second pass at nominal zero. "
           "Check spatial coverage before pairing any regions." if rec==REC3 else
           "All seven checks requested zero movement. Every early cue mean at nominal zero favors fine index 68. "
           "Transient changes after reinforcement are large. The first-pass reference already differs by CS 35, "
           "so feedback during this interval cannot explain every difference between passes.")
    first="2 and 3" if rec==REC3 else "4 and 5"
    detail=("Counts 11,294 and 11,537 fall outside the cues. Their inferred input images are approximately 58 to 38 s older. "
            "At 12,267 the earlier measurement window touches CS 40 in six pages under A and five under B. "
            "At 12,510 the earliest block fails and the selection moves forward to pages 12,428–12,467." if rec==REC3 else
            "Count 12,503 intersects CS 41 under both assignments. Count 12,747 straddles the onset of CS 42 only "
            "under A. None of the selected 40-page input windows touches a cue. The timing of the logged count "
            "and the time sampled for feedback must be tracked separately.")
    return f"""## Interpass drift

[Other recording]({other}.md#interpass-drift) · [Methods and code variants](../methods.md#interpass-drift-method) · [Image changes](#images-around-each-request) · [Every cue](#cue-by-cue-at-zero) · [Use in regional analysis](#regional-coverage)

**{rec}.** {intro}

### Reconstructing the control loop

1. **C# schedules the return.** The template returns from the last signed request to zero at line 80, by +70 µm in 03 or +30 µm in 02. Line 81 enables feedback five seconds before CS 35. Line 90, ten seconds after CS 42, is the next negative trial with LR 0. The nested C# copy switches off there. The outer one would leave feedback on. The absence of checks after that point and through the second pass fits the nested logic more closely. Neither file identifies the deployed executable.
2. **Python measures an older field.** The logged number is the estimated TIFF length before the matching work. Python reads 119 earlier pages, screens brightness, and takes the oldest qualifying run of 40. For the first correction in 03, the reconstructed window is 11,178–11,217. The log gives 11,294. At about two images per second the field has time to change before the request.
3. **Python selects a stack position.** Replaying the historical read at byte 156 reproduces all 13 logged Z values and all 13 peculiar XY pairs. For 03 at 11,294 the log gives (20, 20). Its joint peak is actually at row 17 and column 20 on the score surface. For 02 at 11,286 the same logged pair has a joint peak at row 23 and column 17. Keep these coordinates separate. Byte 162 reproduces all Z results but none of the historical XY pairs. Use the physical strip at byte 162 to examine tissue.
4. **Infer the target.** Only reference bin 23 explains every logged request in both recordings under the legacy movement rule. The geometry-based implementation predicts 23. The early-image reference implemented in another copy is difficult to reconcile with these files. Even ignoring the final 20 s delay, all admissible counts in the startup comparison favor another bin over 23. This assumes a continuous file and comparable write timing. The ±10 search and a full-stack search both reproduce the inter-pass results. The historical 80-image setting yields ten estimates and five matching XY pairs. Stricter 2% brightness and 3-unit derivative limits yield none.
5. **Convert the error to a request.** For bin 22 the signed calculation is (22 − 23) × 3 = −3 µm, within the ±5 µm limit. The two nonzero log entries in 03 therefore sum to a requested −6 µm. A zero entry records a check without a nonzero step. The log cannot establish whether the reader consumed the file or the stage completed that distance.

The two time columns are seconds from the nearest cue onset to the start of the numbered scan under A and B. These use first regular return pages {first}. All indices begin at zero except the one-based raw TIFF pages and CS numbers. Last are fine stack matches at offsets −20…−5, +12…+27 and +41…+56 from the count. The joint location is given as row then column. The reconstructed selection is inferred from the source and log agreement.

| Count | Near CS | Seconds A / B | Input pages | Bin | Requested µm | Logged XY | Joint | Before / after / later |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{control_table}

{detail}

### Images around each request

![Controller selection and images on either side of the two requests in 03](images/drift-steps.png)

![A fixed detail and the corresponding stack sections](images/drift-detail.png)

The early post-count mean for 11,294 favors fine index 69 by only 0.0006 in correlation over its runner-up. The later window still favors 69. The immediate pre-count window of the second request favors 68. Treat adjacent winners as uncertain. The cached controller bins and the finer indices are different measurements. For example, bin 23 averages fine slices 69, 70 and 71 before filtering.

![Timing of the two changes and earlier checks in the same fish](images/drift-traces.png)

In 03 the best two-level fits put the first changed images at pages 11,301 and 11,546. These are 7 and 9 pages after the two counts, about 3.49 and 4.49 s from the start of each numbered scan. The fitted errors are 0.166 and 0.145 bins compared with 0.239 and 0.211 for straight lines. Both choices of local time window give the same split pages. The delay includes any remaining scan time, computation and communication. It cannot be interpreted as measured motor latency.

**Alternative explanations.** Both nonzero counts in this interval fall 31 page numbers after the last page touched by a PMT gate. A stimulus-related shift could therefore mimic the result. In an exploratory control, all 13 earlier nonzero checks across both fish show the expected direction and a best change 7–9 pages after the count, at varied delays from blanking. The 13 earlier zero checks change by less than 0.19 bins in absolute value. During CS 35–44, some zero checks in 02 also show large transient differences. A best split alone cannot demonstrate movement. In particular a candidate boundary at 12,506 in 02 lies inside the blanking gap. The consistent timing, direction and persistence together favor a correction effect in 03.

### Cue by cue at zero

![All early cue fields at the same nominal offset](images/drift-cues.png)

The bin is the original three-slice stack match. Fine is the strongest match to the unbinned saved stack, with the correlation gap to the second candidate. The next columns use the first eight clear scans after detector blanking and the later window 70–85 pages past the last gated page. The final two scores are direct correlations to the two images at zero in each pass, averaged over that pair. The comparison uses the early cue means throughout.

| CS | US | Early pages | Bin | Fine | Gap | After US | Later | Pass 1 r | Pass 2 r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{cue_table}

![Response after blanking in each fish](images/drift-controls.png)

In 02 all ten early cues favor 68. The first eight clear scans after blanking favor 72 or 74. At 70–85 pages after the gate all ten favor 68 again. These changes could include motion or activity-related contrast. Neither a PMT flag nor a stack match alone isolates the cause. Keep the early and post-US questions separate.

### Regional coverage

![Direct matches to both zero-offset reference pairs](images/drift-return.png)

The early 03 fields in CS 35–37 resemble the first-pass zero request (CS 21 and 22) more strongly. From CS 38 to 44 they resemble the second-pass zero request (CS 61 and 62). In 02 all ten already favor the later pair (CS 69 and 70) over the earlier pair (CS 29 and 30). Thus the feedback in 03 can help explain part of its inter-pass difference. It cannot explain every change in the two recordings or demonstrate that all 15 positions moved equally.

**Disposition.** Hold same-field pooling across passes. Retain the timing evidence and the original labels. Test whether the same anatomical regions have usable, stable coverage at both visits before comparing conditioning responses. Mark a visit or region unusable if that support is absent. If the required regions cannot be compared in a recording, flag the whole recording for an author decision on that analysis. No exclusion, anatomical orientation, correction magnitude or neural effect is adopted here.

{evidence}"""


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    m=verify(OUT,RUN)
    assert m["execution"]["readback"]=="passed" and m["summary"]["joint_log_matches"]==13
    assert all(ph(ROOT/k)==h for k,h in m["code"].items())
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}

    def change(path, old, new):
        s=retained[path].decode()
        assert s.count(old)==1,old
        retained[path]=s.replace(old,new).encode()

    def insert(path,target,section):
        change(path,target,section+"\n\n"+target)

    for rec,(path,pin) in SESSIONS.items():
        assert m["inputs"][str(path)]==pin
    for fish,rec in zip(FISH,SESSIONS):
        insert(fish,"## Full recording\n",review(rec))
        start=retained[fish].decode().split("## Next check\n\n")[1].split("\n\n",1)[0].strip()
        assert 1<len(start)<410
        change(fish,"## Next check\n\n"+start,("## Next check\n\nCompare the spatial coverage of regions across passes and check post-US stability. "
                "Keep both clock hypotheses. " + ("Investigate the CS 34 archive separately." if rec==REC3 else
                "Verify downstream behavior scores before comparing activity.")))
    for path,prefix in (("study.md","top/"),("top/study.md","")):
        insert(path,"## Transfer to 20240910_03","## Drift correction during CS 35 to 44\n\n"
               f"[Two requests in 03]({prefix}20240910_03.md#interpass-drift) · "
               f"[Zero requests in 02]({prefix}20240910_02.md#interpass-drift). "
               "Both nominally revisit zero. The images support a change after the nonzero requests in 03. "
               "Check regional coverage in both fish before combining passes.")
    insert("methods.md","## Full transfer method",METHOD)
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
    assert changed=={*FISH,"study.md","top/study.md","methods.md","source.py.txt"}
    data=dict(run=DEST.name,chat=os.getenv("CODEX_THREAD_ID"),status="Exploratory. Timing and tissue diagnostics only. No adopted phase, exclusions or event assignments.",
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" The drift plates use 560 pt width, native orientation and the same transform as startup.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            interpass_cues=20, interpass_checks=13, previous_checks=26,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_drift_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()