"""Publish the whole cue and historical pixel comparison in the existing recording atlas."""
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
PREV = STUDY/"recording-atlas-20261229-v06"
PARENT = "e7dc7f346b62d262576da586c90ac0cdb12f32788610ea7d976da7d68c6f1d8a"
CAT = DATA/"fish-experiment-memberships-20261229-v09"
CAT_SHA = "95af680840117c5a67735328f98b54c1fa832c496895500479f7aa4dc5f9d9ff"
OUT = DATA/"imaging-top-cue-20240910-02-20261229-v01"
RUN = "55212b4677a6138eeab115474b5cb9773445b3d3aa3568d6723be233aefef72e"
DEST = STUDY/"recording-atlas-20261229-v07"
FIGS = ("cs45","cs45-pages")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    result = read(OUT/"result.json")
    data = pd.read_csv(OUT/"pages.csv")
    with np.load(OUT/"images.npz",allow_pickle=False) as f:
        ids = f["ids"]
        frames = f["frames"]
        maxima = f["maxima"]
    np.testing.assert_array_equal(ids,data.page)
    width, height = 560, 365 if mode=="cs45" else 449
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


    def image(x,y,w,h,i):
        ax = axes(x,y,w,h)
        ax.imshow(display(frames[i].astype(float)),cmap="gray",vmin=0,vmax=1,interpolation="antialiased")
        ax.set_axis_off()

    if mode=="cs45":
        label(12,11,"a    CS 45 and reinforcement 37",8,bold=True)
        label(545,11,"20240910_02    /    seconds from logged cue onset",align="right",color=grey)
        ax = axes(79,35,464,67)
        ax.set(xlim=(-.6,10.6),ylim=(-.5,2.7),yticks=[],xticks=[0,2,4,6,8,10])
        ax.spines["left"].set_visible(False)
        end = result["duration_ms"]/1000
        us = np.array(result["pulse_ms"])/1000
        ax.barh(2,end,height=.32,left=0,color=ink)
        for t in (0,end):
            ax.axvline(t,ls="--",color=grey,lw=.6)
        for y,key in [(1,"4"),(0,"5")]:
            model = result["models"][key]
            t = np.array(model["blank_ms"])/1000
            ax.barh(y,t[1]-t[0],left=t[0],height=.53,color="#b4bec7")
            for row in data[data.common_clear].to_dict("records"):
                off = row[f"start_{key}_ms"]/1000
                ax.barh(y,row[f"stop_{key}_ms"]/1000-off,left=off,height=.53,
                        color=teal,edgecolor="white",linewidth=.45)
            ax.text(-.89,y,"Return on "+key,va="center",ha="right",fontsize=7,color=ink)
        ax.text(-.89,2,"Logged CS",va="center",ha="right",fontsize=7,color=ink)
        ax.axvspan(*us,color=rust,zorder=6)
        for x,s,c in [(84,"15 common pages outside blanking",teal),(248,"Estimated blanking",grey),
                      (363,"Logged reinforcement",rust)]:
            label(x,26,s,color=c,bold=True)

        label(12,129,"b    Which page contains the logged pulse?",8,bold=True)
        label(545,129,"Page numbers below use the last two digits",align="right",color=grey)
        ax = axes(79,145,464,58)
        ax.set(xlim=(7.4,10.6),ylim=(-.58,1.58),yticks=[],xticks=[7.5,8,8.5,9,9.5,10,10.5])
        ax.spines["left"].set_visible(False)
        for y,k in [(1,"4"),(0,"5")]:
            for r in data.to_dict("records"):
                a,b = r[f"start_{k}_ms"]/1000,r[f"stop_{k}_ms"]/1000
                col = "#e3e8ec" if r["masked"] else "#d2ebe8"
                ax.barh(y,b-a,left=a,height=.72,color=col,edgecolor="white",lw=.8)
                if 7.5 < (a+b)/2 < 10.51:
                    ax.text((a+b)/2,y,str(r["page"]%100),va="center",ha="center",fontsize=7,
                            weight="bold",color=ink,zorder=5)
            ax.text(7.32,y,"Return on "+k,va="center",ha="right",fontsize=7,color=ink)
            a,b = np.array(result["models"][k]["blank_ms"])/1000
            ax.plot([a,b],[y-.32,y-.32],lw=2.2,color=grey,solid_capstyle="butt")
        ax.axvline(end,color=ink,lw=.7,ls="--")
        ax.axvspan(*us,color=rust,alpha=.55)
        label(12,231,"c    Raw green channel around blanking",8,bold=True)
        label(545,231,"Grey line below each image marks rows inside the detected interval",align="right",color=grey)
        for n,i in enumerate(range(17,23)):
            p = ids[i]
            x = 10+90*n
            label(x+42,246,f"{p:,}",bold=True,align="center")
            image(x,255,84,54,i)
            ax = axes(x,316,84,4)
            ax.set(xlim=(0,398),ylim=(0,1))
            ax.axis("off")
            ax.axhspan(.15,.85,color="#e9edef")
            left,right = result["gate_fraction"]
            if left < p+1 and right > p:
                ax.axvspan(max(0,left-p)*398,min(1,right-p)*398,color=grey)
            count = data.dark_rows.iloc[i]
            label(x+42,331,f"{count} / 398 rows",align="center",color=grey)
            label(x+42,343,"Masked" if count else "Outside gate",align="center",
                  color=grey if count else teal,bold=True)
        label(280,358,"Both assignments use the same physical pages. The estimated times differ by one page.",align="center")
    else:
        label(10,11,"CS 45    /    Every page touching the cue under either assignment",8,bold=True)
        label(548,11,"20240910_02",align="right",color=grey)
        label(10,26,"Page ID above each image, followed by its start in seconds under the page 4 and page 5 models.",color=grey)
        for i,p in enumerate(ids):
            row = data.iloc[i]
            x,y = 9+91*(i%6),44+97*(i//6)
            label(x+42,y,f"{p:,}",align="center",bold=True)
            label(x+42,y+10,f"{row.start_4_ms/1000:+.3f}   /   {row.start_5_ms/1000:+.3f}",align="center",color=grey)
            image(x,y+17,84,53.5,i)
            status = ("Gate overlap" if row.masked else "Common" if row.common_clear else
                      "Full on 4 only" if row.full_4 else "Boundary" if
                      max(row.overlap_4_ms,row.overlap_5_ms)>0 else "Context")
            label(x+42,y+80,status,align="center",bold=True,
                  color=teal if row.common_clear else rust if row.masked else grey)
        label(280,434,"All pages use the same display scale. The two outer context pages show the neighboring signal.",
              align="center",color=grey)
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size = list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)


def interpretation():
    r = read(OUT/"result.json")
    events = pd.read_csv(OUT/"edges.csv")
    pages = pd.read_csv(OUT/"pages.csv")
    with np.load(OUT/"images.npz",allow_pickle=False) as data:
        raw_low = (data["maxima"]<200).sum(axis=1)
    assert r["cs"]==45 and r["us"]==37 and r["n_exact_156"]==160
    assert pages.loc[pages.masked,"page"].tolist()==[13520,13521,13522,13523]
    assert pages.dark_rows.sum()==1257 and raw_low[pages.masked.to_numpy()].sum()==1252
    assert r["light_disagreement"]==[13524,13525,13527] and not r["drop_disagreement"]
    e = "\n".join(f"| {x.type} {x.event} {x.edge} | {x.source_line} | {x.relative_to_CS_ms:,} | "
                  f"{x.capture_first_id:,} | {x.grid_id:,} | {x.legacy_minus_log_ms:+.3f} |" for x in events.itertuples())
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Sources and execution","manifest.json"),("Event IDs","edges.csv"),("Historical trial","archive.csv"),
        ("Page timings","pages.csv"),("Planned commands","plans.csv"),("Results","result.json")])
    return f"""## Conditioning cue 45

**Which images could we later compare with behavior?** Pages 13,505–13,519 are fully contained in CS 45 and outside the detected blank interval under both assignments. The same 15 pages move about half a second along the behavior clock. No complete common page outside blanking reaches the reinforcement. Preserve that missing time.

{evidence} · [Method and code versions](../methods.md#whole-cue-method) · [All pages](images/cs45-pages.png)

### 1. Find the event before looking at the movie

The first reinforced cue overall is CS 35 with US 27. The legacy imaging selection skips CS 35–44. Of {r['eligible_archived_pairs']} reinforced targets with a saved trial, CS 45 with US 37 comes first. The stimulus file records the US on line 82 before the cue on line 83. Order each event type by onset while retaining source lines. The pulse begins 1,000 ms before the cue ends and lasts 98 ms. The logged durations and gap meet the nominal 10 s cue, 100 ms pulse and Delay timing checks.

| Event | Log line | From CS (ms) | First native ID at or after | Grid ID | Archive minus log (ms) |
| --- | --- | --- | --- | --- | --- |
{e}

The cue spans {r['grid_rows']:,} supported 700 Hz samples. Use the end ID as an exclusive bound. All 280 session boundaries still agree with the original timing ledger. The earlier I14 join selected first and last active camera samples. Their small offsets from the log are distinct from the one-page timing ambiguity. This is a timing comparison only.

### 2. Recover the actual historical trial

I13 and the earlier I14 use zero-based positions 0, 1, 30 and 31 in the selected cue list. They give CS 5, 6, 45 and 46. The archived HDF5 stores 45 in **plane_0/trials/trial_2**, the first nominal slot and third local trial, during pass 2. Treating the positions as cue IDs, as in the other I14, gives 30 and 31 in that slot and puts 45 in slot 7. The archive supports the positional interpretation here. The stored index is a row of the old merged timeline, distinct from the physical page number.

The archive holds 160 image times from −44.624 to +34.677 s around the logged onset. All match the earlier peak replay for pages 13,414–13,573. Twenty starts fall inside the cue, on pages 13,504–13,523. Sixteen have the stored good-frame flag. Start membership differs from a whole exposure fitting inside the cue.

A separate pixel comparison reproduces **all 160 stored images exactly** with the historical byte-156 read and spatial filtering. It confirms the three-sample error in these data. Read from byte 162 in new work. The original software attached the saved labels to those pages. That finding cannot establish when acquisition of the first pixel actually began.

### 3. Put the same pulse into both candidate timelines

![Cue, both candidate timelines, physical pages and blanking](images/cs45.png)

**Reading the panels.** In a, green blocks show the same 15 complete pages, grey shows the estimated dark interval and orange marks the logged US. In b, 21 means page 13,521. Pale grey blocks touch blanking and the darker line marks its estimated extent. The dashed line marks CS end. In c, the common display transform leaves the raw scan orientation unchanged. Each narrow strip below an image reads from first to last row, left to right. Grey includes short bridged gaps.

| Quantity | First return on 4 | First return on 5 |
| --- | --- | --- |
| Complete physical pages | 13,504–13,522 (19) | 13,505–13,523 (19) |
| Complete pages outside blanking | 13,504–13,519 (16) | 13,505–13,519 (15) |
| Span of the common 15 (s) | 0.843–8.325 | 0.345–7.826 |
| Estimated blank interval (s) | 8.539–10.114 | 8.040–9.615 |
| Lead before US onset / lag after US end | 457 / 1,020 ms | 956 / 521 ms |
| Page containing the full logged pulse | 13,521 | 13,522 |

Blanking touches 13,520–13,523. Only three of those four pages are wholly inside the cue in both assignments. The detector covers 1,257 rows, of which 1,252 have a maximum below 200. It bridges five others. The archived mask agrees here, but the mask by itself cannot tell us why each frame failed.

Using the historical one-hour subtraction and the same measured rate under both assignments, the page 4 assignment agrees more closely with the recalled approximate 500 ms lead and 1,000 ms lag. Keep page 5 as the sensitivity case. Both place the entire pulse inside blanking. At cue end the page 4 model still has about 118 ms of blanking left. In the page 5 model the detector appears to recover about 381 ms before cue end, but no complete post-pulse page fits. The shared drift estimate includes this pulse and absolute phase is uncalibrated. The 6.983 s intersection of the two spans for the same 15 page IDs is a time range only. It does not pair identical samples in time.

### 4. Separate the plan from observed movement

Two byte-identical candidate templates specify −10 µm, 60 s before this cue. The next movement command is +70 µm about 182 s after onset. Both controller logs stop at reported page 12,747, before this example. Hence the planned position, stillness and actual imaged tissue require separate evidence. On the earlier six-page sample 13,509–13,514 the estimated binned stack index changed from 26 to 25 with search width. Do not assign a brain region from this check.

![All cue pages under the two hypotheses and surrounding context](images/cs45-pages.png)

**Contact sheet.** Common means complete and outside blanking under both clocks. Gate overlap takes display priority. Boundary pages intersect the cue but never fit fully. Page 13,504 fits only under the leading clock. No page was deleted or filled with zero."""


METHOD = """## Whole cue method

[CS 45 and US 37](top/20240910_02.md#conditioning-cue-45) extend the startup test with the first reinforced target in the archived positional blocks. Compare timings, pixel provenance and masks separately. This check is scoped to this Delay recording.

- **Identity.** Check the raw Cycle and Reinforcer rows by time and original line. Compare each boundary with the saved native fit and 700 Hz grid using the first sample at or after each edge. Timing thresholds are the December 5 nominal-duration and Delay rules. Preserve the existing behavior acquisition. No bout, response or cell selection is involved.
- **Legacy.** [I14 positional join](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/1.%20Join_all_data_new.py#L467-L530) uses an inclusive −45 to +35 s trial around the first active CS sample and builds four protocol edge columns. [I14 literal lookup](https://github.com/jasmc/analysis_learning/blob/7810c9bbd87e87ebc5db07fc4f8eb7381d3571fc/1.%20Join_all_data_new.py#L377-L420) changes the grouping and passes a mixed slice. I39 also differs in ending at +15 s. The historical HDF5 labels match the longer window. The merged index is distinct from a TIFF page ID. Commit dates cannot identify the executable.
- **Pixels.** Use contiguous historical peak timestamps to find the stored trial, then reread every physical page with the true stride. For the historical control only, start six bytes early on every page. Apply the 3 × 3 spatial median separately to each image, [subtract the first spatial percentile and clip at zero](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/2.%20Motion_correction%20BEFORE%20Suite2p.py#L401-L409). Compare against the stored arrays at every pixel. Of 4,975,000 values for the 20 in-cue starts, 3,681,471 differ using the corrected offset. This comparison tests provenance. It does not measure activity.
- **Stored mask.** On the preserved 160 images, the [absolute brightness rule](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_functions_imaging.py#L1951-L1964) disagrees on three bright post-cue pages, 13,524, 13,525 and 13,527. The [drop-only rule](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_functions_imaging.py#L1983-L1990) agrees with all 160 flags at 10%. I15 combines brightness with within-trial motion before adding possible cross-trial shifts. The final shift coordinates cannot reconstruct that threshold. I16 and I17 use correlation-based alternatives. Agreement does not identify the historical routine.
- **Timing.** Preserve the provisional one-hour subtraction. Apply the same −43.937596563 ms/h rate in both models, dividing elapsed time since the first reinforcement by 1 + rate / 3,600,000. Do not refit the intercept. Each page spans one measured crossing to the next. Interpolate the detector boundaries by row under the uniform-row assumption. Use half-open logged intervals inside the span of reinforcement landmarks. Both models reproduce the prior coverage audit. The pulse timing comparison includes this pulse in the fit.
- **Coverage.** A complete page must fit inside the entire logged CS interval. Any intersection with the detected dark interval flags it. Keep partial pages in the ledger. The top-level page table field dark_rows is the number of rows within the inferred gate, including bridged gaps. Display uses the startup intensity transform without rotation, with no change to raw pixels. Absence of detected blanking still requires motion, fluorescence and anatomy checks."""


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

    change(FISH,"**Review decision pending.**","**Working comparison agreed.**")
    change(FISH,"This review stops at startup.","The following check traces one whole cue.")
    change(FISH,"Settings.xml names fish 03.","Settings.xml names fish 03. [Open CS 45](#conditioning-cue-45).")
    insert(FISH,"## Acquisition and clock",interpretation())
    for path in (FISH,"top/study.md"):
        change(path,"Review startup for 20240910_02 before tracing one whole cue. Keep wider anatomical comparisons separate.",
               "Check CS 5 in the first pass under both assignments before comparing coverage across visits. Keep anatomy provisional.")
    summary = ("Fifteen common pages fall wholly inside the cue and outside detected blanking. "
               "The two clocks place them about half a second apart. The archival read started three samples early.")
    insert("top/study.md","## First image in 20240910_02","## One reinforced cue\n\n"
           "[CS 45 in 20240910_02](20240910_02.md#conditioning-cue-45) · "+summary)
    insert("study.md","## First image in 20240910_02","## One reinforced cue\n\n"
           "[CS 45 in 20240910_02](top/20240910_02.md#conditioning-cue-45) · "+summary)
    insert("methods.md","## Startup method",METHOD)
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
        style=parent["style"]+" CS 45 uses 560 pt width, native scan orientation and the startup display transform.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            whole_cue=45, archived_window_images=160,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_cue_trace_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()