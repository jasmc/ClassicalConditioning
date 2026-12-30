"""Show the paired acquisition check in the shared recording atlas."""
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

PREV = STUDY/"recording-atlas-20261229-v07"
PARENT = "c3583ff5ba3488b1a6058a37fa73befa4c6fa5a616328dc752211cf27fe2fbf6"
CAT = DATA/"fish-experiment-memberships-20261229-v10"
CAT_SHA = "732215836c1227a666f06fb241a4113ebfd7300bc36291a77f1ea31f92357dd0"
OUT = DATA/"imaging-top-pair-20240910-02-20261230-v01"
RUN = "d4bd842a25b983613419aafb81d25fe6840ef6b4cfdd4f2b903a3edff937e3f1"
DEST = STUDY/"recording-atlas-20261230-v01"
FIGS = ("cs5-45-clock","cs5-45-field","cs5-45-coverage")


def plate(mode, preview=False):
    ref,_ = style()
    verify(OUT,RUN)
    result = read(OUT/"result.json")
    data = pd.read_csv(OUT/"pages.csv")
    chosen = pd.read_csv(OUT/"selected.csv")
    fits = pd.read_csv(OUT/"translation.csv").set_index("comparison")
    with np.load(OUT/"images.npz",allow_pickle=False) as f:
        frames = {int(p):im for k in ("5","45") for p,im in zip(f["ids"+k],f["frames"+k],strict=True)}
        anatomy = f["stack25_26"]
    np.testing.assert_array_equal(sorted(frames),data.page)
    width, height = 560, dict(zip(FIGS,(485,409,277)))[mode]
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
        label(12,11,"a    What the microscope recorded at each cue time",8,bold=True)
        label(548,11,"20240910_02    /    physical TIFF pages",align="right",color=grey)
        for i,k in enumerate((4,5)):
            x = 12+272*i
            label(x+132,30,f"First regular return on page {k}",8,"center",True,teal)
            for j,c in enumerate((5,45)):
                left = x+j*134
                label(left+65,43,"CS 5   /   no pulse" if j==0 else "CS 45   /   paired",7,"center",True)
                for z,t in enumerate((4000,8250,8996,9750)):
                    y = 52+z*102
                    r, = chosen[(chosen.origin==k)&(chosen.CS==c)&(chosen.elapsed_ms==t)].itertuples()
                    image(left,y,130,83,frames[r.page])
                    status = "   gate" if r.gate_contact else ""
                    label(left+65,y+90,f"{t/1000:g} s    ·    {r.page:,}"+status,7,"center",
                          r.gate_contact,rust if r.gate_contact else ink)
        label(12,463,"Times are measured from each logged cue onset. Each tile shows the entire scan containing that time.")
        label(12,475,"Gate marks any overlap with PMT blanking. The pulse begins at 8.996 s in CS 45 only.",color=grey)
    elif mode==FIGS[1]:
        label(12,11,"c    Same physical pages under both clocks",8,bold=True)
        label(548,11,"20240910_02    /    native scan orientation",align="right",color=grey)
        means = []
        for i,c in enumerate(("5","45")):
            ids = cues[c]["matched"]
            mean = np.mean([frames[k] for k in ids],axis=0)
            means.append(mean)
            label(144+272*i,29,f"CS {c}    /    mean of pages {ids[0]:,}–{ids[-1]:,}",7,"center",True)
            image(12+272*i,39,264,168,mean)
        label(12,223,"d    Field correspondence and depth",8,bold=True)
        label(548,223,"Saved stack indices start at zero",align="right",color=grey)
        shift = fits.loc["across"]
        x = display(crop(means[0]))
        y = display(crop(means[1],int(shift.dy),int(shift.dx)))
        image(12,250,172,111,np.stack([y,x,y],axis=-1))
        label(98,240,"XY overlap after translation",7,"center",True)
        for i,arr in enumerate(anatomy):
            label(280+182*i,240,f"Stack index {25+i}",7,"center",True)
            image(194+182*i,250,172,111,arr)
        label(12,375,"Overlay shows the central crop. CS 5 is green, CS 45 is magenta and shared features appear grey or white.")
        label(12,388,"Stack images retain their own orientation and full field. The independent best matches differ by one saved index.")
        label(12,400,"Intensity is for inspection only. Overlap supports a similar field, with depth and cell identity unresolved.",color=grey)
    else:
        label(12,11,"b    Which scans can be compared?",8,bold=True)
        label(548,11,"20240910_02    /    seconds from cue onset",align="right",color=grey)
        ax = axes(102,40,440,161)
        ax.set(xlim=(-.28,10.32),ylim=(-.6,4.35),yticks=[],xticks=range(11))
        ax.spines["left"].set_visible(False)
        for z,(k,c) in enumerate([(4,"5"),(4,"45"),(5,"5"),(5,"45")]):
            y = [3.7,2.7,1.1,.1][z]
            ax.text(-.4,y,f"Page {k}     /     CS {c}",va="center",ha="right",fontsize=7)
            part = data[data.CS.eq(int(c))]
            for _,p in part.iterrows():
                lo,hi = p[f"start_{k}_ms"]/1000,p[f"stop_{k}_ms"]/1000
                if not p[f"full_{k}"]:
                    continue
                color = grey if p.masked else teal if p.page in cues[c]["matched"] else "#b1d9d4"
                ax.barh(y,hi-lo,left=lo,height=.49,color=color,edgecolor="white",lw=.6)
            m = cues[c]["models"][str(k)]
            if m["blank_ms"]:
                a,b = np.array(m["blank_ms"])/1000
                ax.plot([a,b],[y-.33]*2,color=rust,lw=2,solid_capstyle="butt")
        lo,hi = np.array(result["intersection_ms"])/1000
        ax.axvspan(lo,hi,color=teal,alpha=.065)
        ax.axvline(8.996,ls="--",color=rust,lw=.8)
        ax.text(8.996,4.31,"8.996 s",ha="center",va="bottom",fontsize=7,color=rust)
        label(12,230,"Dark teal marks the 15 pages per cue used for structure. Light teal marks other complete scans outside blanking.")
        label(12,244,"Grey scans touch blanking. The orange bars mark the estimated blank intervals. The dashed line marks US 37 onset.")
        label(12,258,"The pale band spans the common clear time under all four mappings. Individual scan boundaries differ.",color=grey)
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
    edges = pd.read_csv(OUT/"edges.csv")
    df = pd.read_csv(OUT/"archive.csv")
    z = pd.read_csv(OUT/"depth.csv")
    assert len(df)==320 and df.unequal_pixels_156.eq(0).all() and df.unequal_pixels_162.gt(0).all()
    assert df.good.eq(df.drop_only).all()
    for c,n,m,peaks in ((5,18,9,[26,26,26]),(45,16,16,[26,25,25])):
        x = df[df.CS.eq(c)]
        e = edges.loc[edges.CS.eq(c),"legacy_relative_ms"].to_numpy()
        end = e[0]+9000 if c==5 else e[1]
        old = x.legacy_relative_ms.between(e[0],end,inclusive="neither")
        assert old.equals(x.matched_start) and old.sum()==18
        assert (x.good[old].sum(),x.light_only[old].sum())==(n,m)
        for method,peak in zip(("bounded","wide","native"),peaks,strict=True):
            group = z[z.CS.eq(c)&z.method.eq(method)&z.series.eq("matched")]
            assert group.loc[group.score.idxmax(),"index0"]==peak
    evidence = " · ".join(href(label,OUT/file,DEST/"top") for label,file in [
        ("Sources and execution","manifest.json"),("Event IDs","edges.csv"),("Historical records","archive.csv"),
        ("Page timings","pages.csv"),("Displayed scans","selected.csv"),("Planned Z","plans.csv"),
        ("Translations","translation.csv"),("Stack scores","depth.csv"),("Summary","result.json")])
    return f"""## CS 5 and CS 45

**Can we compare the first and second visits to this field?** They show overlapping tissue and share a period of observable fluorescence before reinforcement. The exact depth, scan phase and identity of individual neurons remain open. The observed difference in brightness cannot establish a learning effect.

{evidence} · [Method and code versions](../methods.md#paired-cue-method)

### 1. Follow the behavior events

The two cue onsets are 4,854.244 s apart. The current behavior clock stays fixed. Times below are measured from each logged onset, with an exclusive upper bound on grid IDs.

| Cue | Stimulus line | Duration | Reinforcement | Grid IDs at 700 Hz |
| --- | --- | --- | --- | --- |
| CS 5 | 21 | 9.999 s | None logged in cue | 1,307,080 to 1,314,079 |
| CS 45 | 83 | 9.996 s | US 37 on line 82, 8.996–9.094 s | 4,705,050 to 4,712,048 |

The original trial join used cue-list positions. Nominal slot 1 (plane_0) contains CS 5, 6, 45 and 46. Local trials 0 and 2 give this pair. The alternative literal lookup would place these cues in different zero-based slots, 2 and 7. The positional join agrees with the archive. This is a label check. We test tissue separately below.

### 2. Compare the same elapsed times

![Side-by-side raw pages at four elapsed times for both first returns](images/cs5-45-clock.png)

The leading model assigns the first regular return to TIFF page 4. The alternative assigns it to 5. We retain the same one-hour convention and relative rate correction for both. Read across each row. Each tile shows the entire scan containing that instant. Its rows were acquired sequentially.

- **4.000 s.** Both visits have a clear page under either model. The two columns of each visit differ by one physical page across the models.
- **8.250 s.** CS 45 still has a clear image on the first model. Page 13,520 already includes blanking on the second.
- **8.996 s.** US 37 begins during page 13,521 or 13,522. Both are fully dark. CS 5 remains visible at this latency. The dark images represent missing fluorescence.
- **9.750 s.** The leading model places this time inside blanking. The alternative places it after recovery on a partly blanked page. Neither supplies a whole clear post-pulse scan inside CS 45. The two CS 5 examples here cross cue end.

### 3. Count available scans

![Whole-page coverage and matched subsets](images/cs5-45-coverage.png)

| CS | First return on | Whole pages | Clear in cue | Clear and complete before 8.996 s | Time of the 15 pictured pages |
| --- | --- | --- | --- | --- | --- |
| 5 | 4 | 19 | 19 | 3,771–3,787 (17) | 0.743–8.224 s |
| 5 | 5 | 19 | 19 | 3,772–3,788 (17) | 0.244–7.725 s |
| 45 | 4 | 19 | 16 | 13,504–13,519 (16) | 0.843–8.325 s |
| 45 | 5 | 19 | 15 | 13,505–13,519 (15) | 0.345–7.826 s |

Over the entire cue, both origins agree on 18 clear pages for CS 5 and 15 for CS 45. Their four spans share **0.843–7.826 s**. Only 12 CS 5 pages (3,774–3,785) and 13 CS 45 pages (13,506–13,518) lie wholly inside that span under both origins. The shared span describes time coverage.

For the field check below, require completion before the same 8.996 s latency in both models. This leaves 16 and 15 physical pages. Use the first 15 of each for an equal number of scans, keeping 3,787 in the ledger. These are paired by order. CS 45 centers fall 99.75–100.25 ms later relative to cue onset. The mean images assess structure only.

### 4. Inspect the tissue

![Two unregistered field means, translated central overlay and adjacent stack images](images/cs5-45-field.png)

Two byte-identical copies of the schedule specify −10 µm for both cues. The controller and correction logs jump from page 3,315 to 11,286 across CS 5 and end at 12,747 before CS 45. None documents the actual position during either cue.

The first and last seven-page means favor zero translation within each cue. Transient or local motion could remain. For the cross-visit overlay sample CS 45 four rows above and eleven columns right of each CS 5 coordinate. Spatial correlation of filtered images rises from 0.206 to 0.672. Fitting on alternating pages and checking the others yields 0.175 to 0.573 and 0.178 to 0.592 in reverse. This supports substantial overlap.

The narrow binned search favors index 26 for both. The wider binned and native searches favor 26 for CS 5 and 25 for CS 45. Keep both nearby depths in play. These are zero-based indices along the stored stack. Preserve the two visits independently.

### 5. Audit the frame selection before measuring activity

All 320 archived images across the two 160-page windows reproduce exactly with the old byte-156 read and spatial filtering. None reproduces exactly with the corrected byte-162 read and the same filtering. The panels use the corrected physical samples.

The legacy pixel analysis inserted a nominal 9 s boundary for unreinforced Delay cues. Applying the strict historical time windows gives the same starts here as applying the logged 8.996 s latency to both. The distinction matters in other trials.

| Historical selection before the boundary | CS 5 | CS 45 |
| --- | --- | --- |
| Image starts | 18 | 18 |
| Stored good flag | 18 | 16 |
| Absolute 10% brightness check alone | 9 | 16 |
| Drop-only 10% check alone | 18 | 16 |

The absolute check would remove nine bright CS 5 images that the archive retained. Across the two full windows it disagrees on 16 and 3 images. The drop-only check matches all flags. Agreement cannot identify which program produced them. Use separate fields for the archived flag, PMT contact and motion. The next comparison should check the other two cues in this slot against the same rules before extending to every cue."""


METHOD = """## Paired cue method

[20240910_02, CS 5 and CS 45](top/20240910_02.md#cs-5-and-cs-45) is an exploratory migration check. The author nominated the pair. Keep the behavioral acquisition intact. Check all event boundaries against the prior clock and compare both logged intervals with the grid and the observed pulse. The drift estimate includes US 37. Absolute phase remains uncalibrated.

- **Join and decode.** Reuse the [whole cue procedure](#whole-cue-method) for both archived windows. Read the replay CSV with round-trip precision and require exact time equality. Preserve merged indices separately from page numbers. Keep the 154-byte stride header, 8-byte prefix and physical first sample at 162. Reproduce the historical 156 read only for auditing. The 3 × 3 spatial median precedes subtraction of each image’s first percentile and clipping at zero.
- **Windows.** [I22](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.1.%20Analysis_of_imaging_data_pixels.py#L199-L277) and [I20](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.%20Analysis_of_imaging_data_pixels_Suite2p.py#L332-L362) count post-US from onset. [I21](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/3.%20Analysis_of_imaging_data_pixels_Suite2p_new.py#L129-L167) uses the end. On a missing Delay pulse, +9.0 to +9.1 s are analytical defaults only. Test starts strictly between the saved CS edge and the saved or default US onset. Upper edges relative to the logged onset are 9,000.865 and 8,996.801 ms here. Compare to the separate [0, 8,996) ms rule on the archived starts. New coverage requires the entire return-to-return scan to fit. PMT contact excludes even a partially blanked scan from the clear set.
- **Motion risk.** [I15](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/2.%20Motion_correction%20BEFORE%20Suite2p.py#L532-L669) combines the within-trial motion and absolute brightness checks before optional between-trial shifts. The final coordinates cannot recover the original motion gate. Line 532 indexes both frames and shifts. Line 584 passes masked images with the full shift vector to [I77](https://github.com/jasmc/analysis_learning/blob/c2e1f2c745914bdf83907461e2232166ebb71721/my_functions_imaging.py#L2130-L2145), risking incorrect pairing after a rejected image. The later depth search uses earlier trials. These are source risks. The exact writer of the saved archive remains unknown.
- **Spatial evidence.** Verify the original six-page windows and the entire binned stack. Repeat the 3 × 3 binned survey with per-image 99.5th percentile clipping, Gaussian scales 1.1 and 5 bins and translation radii 12 and 30 bins. Radius also changes the edge taper. Compare all 50 slices independently at stored resolution using the same intensity cap, Gaussian scales 2 and 14 px, a fixed central crop with 60 px margins and valid translations up to 60 px. Fit each of the two alternating page subsets separately and evaluate its translation on the other. The split checks sensitivity within this recording. It supplies no independent biological replicate.
- **Display.** Use the startup transform on every native panel, with Gaussian smoothing at 1 px, subtraction of 90, clipping to 0–460 and the same inverse hyperbolic sine scaling. Only the overlay translates a field. No intensity normalization by trial or inference from relative brightness. The four clock rows and three registration comparisons are diagnostics. No origin, timing tolerance, region or cell identity was adopted."""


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

    change(FISH,"[Open CS 45]", "[Compare CS 5 and 45](#cs-5-and-cs-45) · [Open CS 45]")
    insert(FISH,"## Conditioning cue 45",interpretation())
    for path in (FISH,"top/study.md"):
        change(path,"Check CS 5 in the first pass under both assignments before comparing coverage across visits. Keep anatomy provisional.",
               "Check CS 6 and 46 in the same slot, then extend the event and page comparison across the recording. Keep anatomy provisional.")
    for path,prefix in (("study.md","top/"),("top/study.md","")):
        insert(path,"## One reinforced cue","## Paired visits in 20240910_02\n\n"
               f"[CS 5 and CS 45 side by side]({prefix}20240910_02.md#cs-5-and-cs-45) · The same nominal slot shows "
               "overlapping tissue near stack indices 25 and 26. Only CS 45 has reinforcement. "
               "Frame selection differs by brightness rule. Both page assignments remain open.")
    insert("methods.md","## Whole cue method",METHOD)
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
        style=parent["style"]+" CS 5 and 45 use 560 pt width, native orientation and the same transform as startup.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            pair=[5,45], archived_window_images=320,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_cue_pair_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
