"""Publish the clock and first-image comparison in the existing recording atlas."""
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
PREV = STUDY/"recording-atlas-20261229-v05"
PARENT = "6537229b19de9f3ff3ad81213ab054d59ce3eb61b6a1a6e16df2319a8d72926d"
CAT = DATA/"fish-experiment-memberships-20261229-v07"
CAT_SHA = "487fc1642a09c7a2d7f5c15dbd3f0665cadf2e838ac672e424d5252f670062d7"
OUT = DATA/"imaging-top-startup-20240910-02-20261229-v1"
RUN = "adde19b19462c446ff9cadcca788a36d5a32c83a83dbdbbe549ddde54170c479"
DEST = STUDY/"recording-atlas-20261229-v06"
FIGS = ("startup","clock")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    fit = read(OUT/"clock.json")["results"]
    result = read(OUT/"compare.json")["results"]
    data = pd.read_csv(OUT/"startup.csv")
    pages = pd.read_csv(OUT/"pages.csv")
    width, height = 560, 390 if mode=="startup" else 267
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

    def trace(ax, lo, hi, limits, ticks):
        keep = data.ms.between(lo,hi)
        ax.plot(data.ms[keep],data.voltage[keep],lw=.8,color=ink)
        ax.set(xlim=(lo,hi),ylim=limits,xticks=ticks)

    if mode=="startup":
        label(12,11,"a    Galvo feedback at startup",8,bold=True)
        label(545,11,"20240910_02    /    ms from the first LabVIEW sample",align="right",color=grey)
        ax = axes(43,32,492,65)
        trace(ax,0,3200,(-4.6,11.3),[0,500,1000,1500,2000,2500,3000])
        ax.set_ylabel("Voltage (V)",fontsize=7)
        for t,txt,y,x,color in [(407,"407",6,202,rust),(462,"462",10,650,grey),(947,"947",6,1070,grey),
                             (1903,"1,903   first return",9,1820,teal),(2402,"2,402   first strict peak",6,2640,rust)]:
            v = data.voltage.iloc[t]
            ax.annotate(txt,xy=(t,v),xytext=(x,y),ha="center",fontsize=7,color=color,
                        arrowprops=dict(arrowstyle="-",lw=.6,color=color,shrinkB=1))
            ax.scatter(t,v,s=10,c=color,zorder=3)
        label(12,127,"b    The first qualifying peak",8,bold=True)
        label(287,127,"c    The first regular crossing and its maxima",8,bold=True)
        for x,lo,hi,xs,ts,color in [(43,397,420,[400,407,410,415,420],[407],rust),
                                     (315,1895,1925,[1895,1903,1913,1925],[1903],teal)]:
            ax = axes(x,143,220,51)
            trace(ax,lo,hi,(-4.4,1.9) if lo<500 else (-1.5,1.8),xs)
            ax.scatter(ts,data.voltage.iloc[ts],s=19,c=color,zorder=4)
            ax.set_ylabel("V",fontsize=7,rotation=0,labelpad=8)
        ax.scatter([1913,1915],data.voltage.iloc[[1913,1915]],marker="s",s=13,
                   edgecolors=rust,facecolors="white",linewidth=.9,zorder=4)
        label(12,222,"d    First six saved pages",8,bold=True)
        label(545,222,"Same scale and rotation    /    candidate times below",align="right",color=grey)
        with np.load(OUT/"early-pages.npz") as f:
            frames = f["pages"]
        for i,page in enumerate(frames[:6]):
            x = 10+91*i
            ax = axes(x,246,85,85*625/398-13)
            ax.imshow(np.rot90(display(page.astype(float))),vmin=0,vmax=1,cmap="gray",interpolation="nearest")
            ax.set_axis_off()
            label(x+42,237,f"Page {i+1}",align="center",bold=True)
            t = pages.feedback_ms.iloc[i]
            label(x+42,378,f"+{int(t):,} ms" if np.isfinite(t) else "Unresolved",align="center",
                  color=rust if i==0 else teal if i>2 else grey,bold=True)
    else:
        label(12,11,"a    The camera is already sending frames before the fitted clock starts",8,bold=True)
        ax = axes(45,28,477,43)
        ax.set(xlim=(-1,25),ylim=(0,1),yticks=[],xticks=[0,5,10,15,20,25])
        ax.spines["left"].set_visible(False)
        t = (fit["epoch_ms"]-fit["first_receipt_ms"])/1000
        marker = result["after_first_receipt_ms"]/1000
        ax.axvspan(t,25,color="#d4ede8")
        for sec,color in [(0,ink),(marker,rust),(t,teal)]:
            ax.axvline(sec,color=color,lw=1)
        for x,s,c in [(.4,"First receipt",ink),(marker+.4,"Candidate for page 1",rust),(t+.35,"Fit begins",teal)]:
            ax.text(x,.66,s,color=c,fontsize=7)
        ax.text((t+marker)/2,.18,f"{t-marker:.3f} s before support",ha="center",fontsize=7,color=grey)
        ax.set_xlabel("Seconds from first camera receipt",fontsize=7,labelpad=3)
        label(12,116,"b    PMT blanking relative to logged reinforcement",8,bold=True)
        label(545,116,"66 complete intervals per assignment",align="right",color=grey)
        pmts = pd.read_csv(OUT/"pmt.csv")
        for x,k,c in [(46,4,teal),(318,5,rust)]:
            ax = axes(x,147,214,78)
            z = pmts[pmts.first_return_page==k]
            fit = result["alternatives"][str(k)]
            label(x+107,134,f"First return on page {k}     {fit['slope_ms_h']:.2f} ms/h".replace("-","−"),
                  align="center",bold=True,color=c)
            ax.scatter(z.hours,z.mid_ms,s=6,facecolors="none",edgecolors=c,linewidths=.65)
            ax.plot(z.hours,fit["slope_ms_h"]*z.hours+fit["intercept_ms"],color=ink,lw=.75)
            ax.set(xlim=(-.05,3),xticks=[0,1,2,3])
            mid = round(z.mid_ms.mean()/10)*10
            ax.set_ylim(mid-90,mid+90)
            ax.set_ylabel("Offset (ms)",fontsize=7,labelpad=2)
            ax.set_xlabel("Hours since first reinforcement",fontsize=7,labelpad=3)
        label(278,260,"Offset = estimated blank midpoint minus logged pulse midpoint",align="center",color=grey)
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)

METHOD = """## Startup method

Use [20240910_02](top/20240910_02.md#behavior-clock-and-first-image) as a single-recording test. Preserve the original behavior fit. Read every nonempty LabVIEW row, check a 1 ms timestamp increment and retain both channels. The comparison uses the first voltage channel. Treat local time minus one hour as a replay convention. The file alone cannot prove the epoch conversion.

**Legacy branches.** I77 accepts ID or FrameID, drops the last row and uses near-median camera intervals. I78 expects FrameID where this camera names the column ID. The joins also expect Frame number. Their inclusive interpolation can add an interval over the full span. I13, I45 and the [earlier](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L184-L297) and [later](https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L232-L309) I14 versions share the basic galvo recipe. The exact executable in use is unknown.

1. Remove adjacent equal voltages for the legacy replay. The first local peak with height ≥0.5 V and prominence ≥0.05 V is sample 407, retained index 236. The pilot searches the initial 10,000 retained values for this first hit.
2. Skip 1,000 retained points to sample 2,114. The strict detector uses 0.5–5 V height and prominence, width ≥20 and distance ≥100 retained points. Its 20,869 peaks begin at +2,402 ms. The first regular crossing is earlier and falls in the skipped interval.
3. Pick the peak before the first difference exactly equal to the 499 ms median. With floating absolute milliseconds the first difference is 498.999755859375 ms. The chosen anchor is +4,896 ms at page 10 and nine synthetic times begin at +405 ms. Integer sample arithmetic selects +2,402 ms at page 5 and four synthetic times begin at +406 ms. Neither reconstruction observes the first scan directly.
4. For the comparison keep the undeduplicated train. Use a negative to nonnegative crossing with samples three positions away below −0.5 V and above +0.5 V. Peak, crossing, backfill and projected start are separate fields or diagnostics. The working start-of-image assumption cannot establish exposure phase.

**Image and pulse check.** The TIFF has an 8-byte prefix, 154 header bytes per page and 398 × 625 big-endian unsigned 16-bit samples. The first pixel is at byte 162 from zero. A legacy start at 156 reads three samples early. Verify physical strides through 32-bit pointer wraps at pages 8,632 and 17,262. For display, smooth by one pixel, subtract 90, clip to 0–460 and take the inverse hyperbolic sine after division by 46. Scale by asinh(10). The separate structure check uses Pearson correlation of flattened images, with no display clipping.

Page coordinates use uniform row timing. The existing detector identifies rows with maximum below 200, bridges gaps up to 50 ms and retains intervals of at least 800 ms. Pair complete intervals in order with reinforcements, using logged onset as the time axis. Plot estimated blank midpoint minus pulse midpoint. Equal counts and containment support this comparison under these settings. A linear trend need not be entirely due to clock drift. The two candidate phases share the same data.

**Reproduction.** The run retains the exact CLI and library. The maintained library now searches the native offset array directly to protect exact frame boundaries. The atlas build repeats this lookup for every page and compares every value, including missing IDs, with the recorded output."""



def interpretation():
    fit = read(OUT/"clock.json")["results"]
    report = read(OUT/"compare.json")["results"]
    compare = report["alternatives"]
    a,b = compare["4"],compare["5"]
    p = pd.read_csv(OUT/"pages.csv")
    assert report["first_by_count"] == 4 and report["first_return_ms"] == 1903
    assert a["bracketed"] == b["bracketed"] == fit["us_count"] == 66
    assert np.isnan(p.conditional_first_native_id[:6]).all()

    def val(t):
        return "—" if pd.isna(t) else f"+{int(t):,}"

    table = "\n".join(f"| {r.page} | {val(r.legacy_ms)} | {val(r.feedback_ms)} | "
                      f"{val(r.alternative_feedback_ms)} | {r.support} | — |" for r in p.iloc[:6].itertuples())
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Sources and execution","manifest.json"),("Behavior boundaries","edges.csv"),
        ("Raw startup","startup.csv"),("All pages","pages.csv"),("PMT offsets","pmt.csv")])
    return f"""## Behavior clock and first image

**Review decision pending.** Keep the observed transient at +407 ms as the candidate for page 1. Put the first regular return at page 4 for the leading comparison and test page 5 alongside it. Leave pages 2 and 3 untimed. Keep the original behavior records. Nothing here assigns a first pixel, a neuron or an accepted cue window.

{evidence} · [Method and code versions](../methods.md#startup-method)

### 1. Establish camera support

The camera, tracking and stimulus names agree with the green movie's full stem and the feedback file in its folder. The local Settings.xml points to **20240910_03** anatomy. It cannot date the frames of this movie.

The {fit['camera_rows']:,} camera and tracking IDs match in order. The first receipt is ID {fit['first_id']:,}. The existing fit drops 13,999 rows for startup and selects a stable reference a further 1,427 rows in. The first supported ID is {fit['first_native']:,} and the last is {fit['last_native']:,}. The camera estimate is {fit['fps']:.6f} Hz. Its allowed tail leaves {fit['trailing_unsupported']} final IDs unsupported. All {fit['edge_count']} boundaries of {fit['cs_count']} cues and {fit['us_count']} reinforcements agree with the earlier pilot in both the native and 700 Hz alignments. This comparison checks timing only.

### 2. Compare startup signals and physical pages

![Full startup trace, two details and first six TIFF pages](images/startup.png)

**Reading the panels.** Time is in ms from {report['local_start']} on the LabVIEW wall clock. Panel a shows the recorded voltage. The larger transient at +462 ms occurs after the first qualifying peak in b. Panel c marks the strong upward crossing at +1,903 ms and equal maxima at +1,913 and +1,915 ms. Panel d shows the original pages, rotated together by 90° counterclockwise, using the same display transform. The labels apply only to the page 4 hypothesis.

| TIFF page | Legacy backfill (ms) | Return on 4 (ms) | Return on 5 (ms) | Fit support under 4 | Behavior ID |
| --- | --- | --- | --- | --- | --- |
{table}

The page 1 entry is a transient. Later entries use crossings. A dash means no assignment. “Before” means earlier than supported behavior under the historical one-hour subtraction. The earliest peak follows the first receipt by {report['after_first_receipt_ms']/1000:.3f} s and precedes the fitted reference by {-report['conditional_capture_ms']/1000:.3f} s. Page {report['first_page_with_conditional_id']} is the first candidate inside that range under this convention. The page table records conditional IDs for inspection only.

### 3. Test the one-page difference

- **Spacing and storage.** {report['return_count']:,} strong returns, {len(p):,} physical TIFF pages and a {report['mean_period_ms']:.3f} ms mean period put the first regular return on page 4 if the last return is saved. Projecting backwards gives {a['projected_page1_ms']:.1f} ms versus {b['projected_page1_ms']:.1f} ms on page 5. The latter requires an unsaved final return. Only {report['tail_ms']} ms of feedback follows the last crossing. Final exposure completeness is unknown.
- **Independent image check.** Page 2 brightens after row 33 or 34 for adjacent windows of 3, 5, 10 or 20 rows. A single-row comparison gives 56. Uniform scanning would place the broad change at about 947–948 ms for page 4, near the voltage jump at +947 ms, versus 448–449 ms for page 5. This supports the ordering without assigning a page 2 start.
- **Image structure.** Against the mean of pages 10–30, correlations after Gaussian smoothing (σ = 2 px) are 0.027, 0.083, −0.013, 0.771 and 0.788 for pages 1–5. Spatial structure becomes repeatable on page 4. The timing of the first pixel remains open.

### 4. Check relative timing across the session

![Behavior support and alternative PMT midpoint slopes](images/clock.png)

Blanking surrounds all 66 logged reinforcements in both assignments before correction. One dark run is clipped at the end and remains unpaired. The two panels have separate vertical origins. Shifting the assignment moves the offset by about a page, with little effect on slope. For page 4 the midpoint offset falls {abs(a['slope_ms_h']):.2f} ms/h, or about {abs(a['slope_ms_h']*a['span_h']):.0f} ms across {a['span_h']:.3f} h. A line fitted on the first 33 predicts the remaining 33 with {a['prediction_mae_ms']:.2f} ms mean absolute error versus {a['constant_mae_ms']:.2f} ms using a fixed earlier mean. This measures a relative trend against the logged pulses. Hardware cause, actual light onset and scan phase remain unresolved.

The older whole-cue and anatomy summaries below are separate exploratory records. This review stops at startup."""


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    m=verify(OUT,RUN)
    assert m["execution"]["readback"]=="passed"
    for name in ("library","cli"):
        assert m["files"]["reviews-"+name+".py.txt"] in m["code"].values()
    from classical_conditioning.reviews.imaging_startup import supported_id
    pages = pd.read_csv(OUT/"pages.csv")
    ids = supported_id(pages.conditional_capture_ms,read(OUT/"clock.json")["results"])
    np.testing.assert_array_equal(ids, pages.conditional_first_native_id.to_numpy())
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}

    def change(path, old, new):
        s=retained[path].decode()
        assert s.count(old)==1,old
        retained[path]=s.replace(old,new).encode()

    def insert(path,target,section):
        change(path,target,section+"\n\n"+target)

    change(FISH,"No additional conflict recorded in this inventory. Absolute exposure timing remains provisional.",
           "Settings.xml names fish 03. [Review the behavior clock and first image](#behavior-clock-and-first-image).")
    change(FISH,"The two page candidates agree.", "Both historical point estimates report page 4. Page 5 also brackets all pulses.")
    change(FISH,"[Startup evidence]","[Earlier cross-recording startup comparison]")
    insert(FISH,"## Acquisition and clock",interpretation())
    change("top/study.md","Full US match | -43.94 | — |","Full US match | -43.94 | XML names fish 03. Candidate precedes capture support. |")
    for path in (FISH,"top/study.md"):
        change(path,"Compare supported visits against their wider-search matches before linking repeated anatomy.",
               "Review startup for 20240910_02 before tracing one whole cue. Keep wider anatomical comparisons separate.")
    intro = ("The first regular crossing is consistent with page 4. Page 5 remains possible. "
             "Keep the early pages without behavior IDs. This recording does not set a rule for other fish.")
    insert("top/study.md","## Legacy comparison","## First image in 20240910_02\n\n"
           "[Clock, trace and first six pages](20240910_02.md#behavior-clock-and-first-image) · "+intro)
    insert("study.md","## Candidate B through depth","## First image in 20240910_02\n\n"
           "[15 planes, top](top/20240910_02.md#behavior-clock-and-first-image) · "+intro)
    insert("methods.md","## Candidate B method",METHOD)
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
    data=dict(run=DEST.name,chat=os.getenv("CODEX_THREAD_ID"),status="Exploratory. Timing diagnostics only. No adopted phase, exclusions or event assignments.",
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" Startup and clock panels use 560 pt width and the common microscopy display.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            native_ids_rechecked=True,lookup_source=ph(ROOT/"src/classical_conditioning/reviews/imaging_startup.py"),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_startup_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
