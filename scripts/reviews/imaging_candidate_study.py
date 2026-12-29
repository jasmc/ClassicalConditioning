"""Publish the candidate A microscopy evidence as a revision of the recording atlas."""
from pathlib import Path
import io
import json
import os
import re
import sys
import subprocess

from scripts.reviews.imaging_recording_atlas import style, fmt, grid, href, STUDY, mpl, plt, Image
from scripts.reviews.imaging_candidate_a import (
    np, ndi, OUT, ROOT, DATA, PRIOR, PIN, PILOT, ph, verify, rows, read, dump, now,
    CUES, DEPTH, CENTER, STRIPS, H, W, WINDOW,
)
from scripts.reviews.imaging_landmark_study import DEST as PREV, FISH, IMAGES

PARENT="04b296620cfde63de7bf66e46fea549f97713a08fc23dbad1f70ed467711f21a"
RUN="f8e6dc78001c10a378958ba864ae830f4dc9852bd70a1b900036a6b1eb916934"
CAT=DATA/"fish-experiment-memberships-20261229-v05"
CAT_SHA="77019bde3a903b5fc5804868638feb40ef7b86d512c244f4a839bcbcd966b8ee"
DEST=STUDY/"recording-atlas-20261229-v04"
FIGS=("a-sections","a-depth","a-prediction","a-all")


def table(name):
    return rows(OUT/(name+".csv"))


def stretch(x):
    return np.arcsinh(np.clip(x-90,0,1100)/80)/np.arcsinh(1100/80)


def plate(mode,preview=False):
    ref,theme=style()
    verify(OUT,RUN)
    profile=table("profile")
    with np.load(OUT/"display.npz") as f:
        images={k:f[k] for k in f.files}
    stack=images["stack"]
    shown=stretch(ndi.gaussian_filter(stack,(0,1,1)))
    width=560
    height={"a-sections":532,"a-depth":521,"a-prediction":303,"a-all":506}[mode]
    mpl.rcParams.update({"savefig.bbox":None, "font.family":"Arial","figure.constrained_layout.use":False})
    fig=plt.figure(figsize=(width/72,height/72),facecolor="white")
    def label(x,y,s,size=7,align="center",bold=False,color="#242b34"):
        fig.text(x/width,1-y/height,s,fontsize=size,ha=align,va="center",weight="bold" if bold else "normal",color=color)
    def axes(x,y,w,h):
        return fig.add_axes((x/width,1-(y+h)/height,w/width,h/height))
    def panel(x,y,w,h,data):
        ax=axes(x,y,w,h)
        ax.imshow(data,cmap="gray",interpolation="nearest",vmin=0,vmax=1,aspect="auto")
        ax.set_axis_off()
        return ax
    cyan="#69e6f4"
    blue="#116184"
    if mode in ("a-all","a-sections"):
        entire=mode=="a-all"
        n=11 if entire else 5
        w=46 if entire else 94
        gap=3 if entire else 5
        margin=(width-n*w-(n-1)*gap)/2
        label(margin,10,"Candidate A    /    "+("All 88 saved sections" if entire else "Same location through 25 consecutive anatomical sections"),8,"left",True)
        label(width-margin,10,"Visit 1    ·    20241015_01",7,"right")
        for i,z in enumerate(range(88) if entire else WINDOW):
            x=margin+(w+gap)*(i%n)
            y=21+(w+gap)*(i//n)
            if entire:
                y=21+58*(i//n)
            # Fixed 91 px square without per-slice registration or re-centering.
            tile=np.rot90(shown[z,15:106,15:106])
            ax=panel(x,y,w,w,tile)
            if entire:
                label(x+w/2,y+w+4,str(z),6.4,bold=z in DEPTH,color=blue if z in DEPTH else "#333333")
            else:
                ax.text(.052,.95,str(z),ha="left",va="top",transform=ax.transAxes,
                        size=8,weight="bold",color=cyan if z in DEPTH else "white",
                        bbox=dict(boxstyle="square,pad=.12",fc="#080909",ec="none",alpha=.85))
            for xx,yy in (([0,6],[45,45]),([84,90],[45,45]),([45,45],[0,6]),([45,45],[84,90])):
                ax.plot(xx,yy,color=cyan,lw=.8 if not entire else .5)
        label(280,height-9,"Cyan ticks point to the fixed center.   Saved slices start at zero.   91 × 91 pixels per field.   One contrast scale throughout.",6.9)
    elif mode=="a-depth":
        label(12,10,"Candidate A    /    Two cuts through the same column",8,"left",True)
        label(548,10,"Saved slices 44–68",7,"right")
        # Orthogonal sections are 5-pixel slab means. No filtering across Z.
        for j,(slab,title) in enumerate(((stack[44:69,:,58:63].mean(2),"Along the image width"),
                                       (stack[44:69,58:63,:].mean(1)[:,::-1],"Along the image height"))):
            left=34+j*270
            label(left+119,24,title,7.3,bold=True)
            ax=axes(left,33,236,96)
            ax.imshow(stretch(ndi.gaussian_filter(slab,(0,1))),cmap="gray",vmin=0,vmax=1,interpolation="nearest",aspect="auto",extent=(-60.5,60.5,68.5,43.5))
            ax.set_yticks([44,51,56,61,68])
            ax.set_xticks([-60,-30,0,30,60])
            ax.tick_params(labelsize=6.5,length=2.2,pad=2)
            ax.set_xlabel("Distance from center (pixels)",fontsize=7,labelpad=2)
            ax.set_ylabel("Slice",fontsize=7,labelpad=2)
            for x in (-7,7):
                ax.axvline(x,color=cyan,lw=.65,alpha=.87)
            for z in [51,56,61]:
                ax.plot([-60,-55],[z,z],color=cyan,lw=.9)
        label(280,164,"The vertical axis shows slice order. Its scale is expanded for visibility. Cyan lines flank the center.",6.7)
        label(12,184,"Fluorescence at the fixed center across all 88 sections",8,"left",True)
        ax=axes(46,209,496,100)
        z=np.arange(len(profile))
        for key,color,title in (("center_mean","#717983","Center mean"),("ring_median","#c46b26","Surround median"),("contrast",blue,"Center minus surround")):
            vals=np.array([float(r[key]) for r in profile])
            ax.plot(z,vals,c=color,lw=1.25 if key=="contrast" else .85,label=title)
        ax.axhline(0,color="#adb5ba",lw=.55,zorder=0)
        ax.axvspan(59.5,63.5,color="#cbeaed",alpha=.55,zorder=-1)
        for k in (51,56,61):
            ax.scatter([k],[vals[k]],color=blue,s=9,zorder=4)
            ax.text(k,vals[k]+48,str(k),ha="center",size=6.5,weight="bold",color=blue,bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=.5))
        ax.set_ylim(-155,max(800,max(float(q["center_mean"]) for q in profile)+35))
        ax.set_xlim(0,87)
        ax.set_xticks([0,10,20,30,40,50,60,70,80,87])
        ax.tick_params(labelsize=6.5,pad=2,length=2)
        ax.set_ylabel("Camera counts",size=7)
        ax.set_xlabel("Saved anatomical slice",size=7,labelpad=2)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),frameon=False,ncol=3,fontsize=6.8,borderaxespad=0)
        label(280,342,"The blue band marks slices 60–63.   Center radius 6 px.   Surround 15–23 px.   Each section averages five raw images.",6.7)
        label(12,366,"How well do the neighbors match each anatomical slice when A is hidden?",8,"left",True)
        ax=axes(46,390,496,87)
        data=[r for r in table("slice_scores") if r["mode"]=="all"]
        for key,c,title in [("first",blue,"Pass 1   ·   CS 5 and 6"),("second","#c15427","Pass 2   ·   CS 45 and 46")]:
            vals=np.array([float(r[key]) for r in data])
            ax.plot(z,vals,color=c,lw=1.1,label=title)
            ax.scatter(vals.argmax(),vals.max(),color=c,s=14)
        ax.axvspan(59.5,63.5,color="#cbeaed",alpha=.6,zorder=-1)
        ax.set_ylim(0,1)
        ax.set_xlim(0,87)
        ax.set_xticks([0,10,20,30,40,50,60,70,80,87])
        ax.tick_params(labelsize=6.5,pad=2,length=2)
        ax.set_ylabel("Mean correlation",size=7)
        ax.set_xlabel("Saved anatomical slice",size=7,labelpad=2)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),frameon=False,ncol=2,fontsize=6.8,borderaxespad=0)
        label(280,510,"Dots mark the best two-cue average for each pass. The four individual cues have different best matches.",6.7)
    else:
        label(12,10,"Can surrounding tissue predict where A will appear?",8,"left",True)
        label(548,10,"Visit 1    ·    20241015_01",7,"right")
        # Illustrate the actual exclusion on the training half. The held half is never used for fitting.
        for j,k in enumerate((5,45)):
            left=12+j*274
            train=images[f"cs{k}"]*len_pages(k)-images[f"held{k}"]*(len_pages(k)//2)
            train/=((len_pages(k)+1)//2)
            img=stretch(ndi.gaussian_filter(train,1))
            field=np.rot90(img[:345,70:256])
            ax=panel(left,34,261,261*186/345,field)
            ax.axvspan(135.5,207.5,color="#254452",alpha=1,lw=0)
            ax.text(171.5,93,"A hidden",ha="center",va="center",color="white",weight="bold",fontsize=7)
            label(left+130.5,25,f"Pass {j+1}   ·   CS {k}   ·   fitting pages",7.5,bold=True)
        for j,k in enumerate(CUES):
            row,=[r for r in table("predictions") if r["mode"]=="odd_even" and int(r["saved"])==60 and int(r["cs"])==k]
            y,x=int(row["pred_row"]),int(row["pred_col"])
            v=stretch(ndi.gaussian_filter(images[f"held{k}"],1))
            tile=v[y-32:y+33,x-32:x+33]
            left=37+j*137
            ax=panel(left,195,77,77,np.rot90(tile))
            ax.add_patch(plt.Circle((32,32),12,fill=False,color=cyan,lw=.8))
            for xx,yy in (([0,10],[32,32]),([54,64],[32,32]),([32,32],[0,10]),([32,32],[54,64])):
                ax.plot(xx,yy,color=cyan,lw=.75)
            label(left+38.5,186,f"CS {k}   ·   test pages",7,bold=True)
            label(left+38.5,280,f'Miss   {float(row["fixed_miss"]):.2f} px',7)
        label(280,295,"Each circle centers on the predicted location from slice 60. The peak in the test pages was measured after prediction.",6.8)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size=list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)


def len_pages(k):
    return len(next(r for r in table("windows") if int(r["cs"])==k)["clear"].split())

def interpretation():
    def refs(*names):
        return " · ".join(href(k,OUT/k,DEST/"ca8") for k in names)
    p=table("profile")
    scores=table("slice_scores")
    pred=table("predictions")
    full=[r for r in scores if r["mode"]=="all"]
    assert len(p)==len(full)==88
    assert [int(max(p,key=lambda r:float(r[k]))["saved"]) for k in
            ("center_mean","contrast","radius4","radius9","ring13_19")]==[51,61,61,61,61]
    best=[]
    for cs in CUES:
        cells=[r for r in pred if r["mode"]=="all" and int(r["cs"])==cs]
        winner,next_best=sorted(cells,key=lambda r:-float(r["r"]))[:2]
        assert winner["boundary"]=="False"
        best.append((cs,winner["saved"],fmt(winner["r"],3),next_best["saved"],fmt(next_best["r"],3)))
    controls=[]
    for mode in ("all","odd_even","even_odd","early_late","late_early","unfiltered","upper","lower"):
        cells=[r for r in pred if r["mode"]==mode and int(r["saved"]) in DEPTH]
        assert len(cells)==16 and all(r["anatomical_peaks"]=="1" for r in cells)
        a,b=[r for r in table("across") if r["mode"]==mode]
        controls.append((mode,fmt(a["miss"]),fmt(b["miss"]),
                         fmt(max(float(r["fixed_miss"]) for r in cells)),
                         fmt(max(float(r["observed_miss"]) for r in cells))))
    return "\n\n".join([
        "## Candidate A through the anatomical stack",
        "**29 December 2026 · exploratory.** A is an isolated, recurring fluorescent spot near saved slice 61. Nearby tissue predicts its lateral position across both passes even when A is hidden. Multiple structures at approximately the same XY position make the exact depth and neuron identity uncertain. Keep the four cue measurements separate.",
        "[All 88 sections](images/a-all.png) · [Depth profile](images/a-depth.png) · [Position prediction](images/a-prediction.png) · [Earlier selection of A](#visit-1-across-both-passes) · [Methods and code](../methods.md#candidate-a-method)",
        "### 1. Follow the center across depth",
        "![Twenty-five consecutive sections at a fixed position](images/a-sections.png)",
        "Read from left to right, then down. The cyan edge marks always point at the same location, raw row 180 and column 169. The earlier analysis picked this point at saved slice 60. Each square covers 91 × 91 pixels. The center never follows the brightest pixel. The four slices highlighted in cyan were the original interval of interest.",
        "- **44–48.** Several structures enter the center of the field.\n- **49–53.** The center becomes bright in a crowded group. At 51 the previous peak detector finds five peaks within 25 pixels.\n- **54–57.** A second bright region appears at almost the same lateral position. Some neighboring peaks fade.\n- **58–65.** The detector finds a single peak within 25 pixels on each section. The isolated spot reaches its strongest local contrast at 61 and fades through 65.\n- **66–68.** No peak within 25 pixels clears the same threshold. Residual fluorescence remains.",
        "### 2. Compare the alternatives",
        "![Orthogonal sections, fluorescence and surrounding anatomy scores](images/a-depth.png)",
        "The top two views cut through the same point in perpendicular directions. Slice number increases downward. The five-pixel slab averages do not establish physical shape or diameter. The blue curve compares the center to a surrounding ring. The bottom panel asks which depth best matches the tissue outside A. Correlations are optimized on the same images and cannot be interpreted as probabilities.",
        grid(["Slice","Center","Ring","Difference","Peaks ≤25 px","Pass 1 r","Pass 2 r","Search limit hit"],
             [(z,fmt(p[z]["center_mean"],1),fmt(p[z]["ring_median"],1),fmt(p[z]["contrast"],1),p[z]["peaks25"],
               fmt(full[z]["first"],3),fmt(full[z]["second"],3),full[z]["any_boundary"])
               for z in (50,51,56,59,60,61,62,63,64,65,66)]),
        "The uncorrected center mean peaks at 51. After subtracting the ring median the strongest contrast is at 61, including the alternate radii and ring. Considering only slices 58–65, four of the five repeat positions peak at 61 and one at 60. Looking across all 88 sections instead gives 51, 50, 50, 49 and 61 in repeat order. The primary calculation averages the images first. A median taken after averaging can differ from the average of separate medians. These five repeats per level are not independent fish.",
        "Within 44–68, the three-dimensional peak search finds local maxima near 51, 56 and 61. Stronger smoothing shifts the first and last to 50 and 60. There are also signals at other depths outside this interval. Bright lobes could come from neighboring cells, processes or different parts of a single source. The projection alone cannot separate them.",
        refs("profile.csv","axial_lobes.csv","slice_scores.csv"),
        "### 3. Hide A before fitting",
        "![Independent pages showing the predicted position of A](images/a-prediction.png)",
        "The upper panels illustrate the hidden band for CS 5 and 45. Registration uses the tissue on both sides. The bottom panels are the held-out even positions of the four clear-page lists. The circles stay centered on the positions predicted from the fixed slice-60 coordinate using the odd positions. Each miss is the distance from that prediction to the strongest detected peak in the withheld band. Circles are visual guides. They do not set a pass criterion.",
        "The full-data alignment between functional images misses by 1.41 px for CS 5 to 45 and 1.00 px for CS 6 to 46. When training and testing on different pages, both split directions keep these misses at or below 2.24 px. The scores below come from a different comparison, matching neighboring tissue against all 88 anatomical slices.",
        grid(["CS","Best slice","r","Runner-up","r"],best),
        "Averaging the two cue scores per pass favors slices 60 and 61. Individual cues favor 59, 62, 61 and 61. The previous full-field match including A gave 60 and 63 for the two passes. These are different estimators. Several scores are close, and some competing sections including 51 reach the ±40-pixel search limit. The earlier region cannot be ruled out absolutely.",
        "### 4. Check how much the result depends on alignment",
        grid(["Variant","5 to 45","6 to 46","Max fixed miss","Max peak miss"],controls),
        "All distances are in native pixels. The first two columns compare cues directly. The last two take the largest miss over four cues and four sections (60–63). Fixed uses the same coordinate on every slice. Peak uses the nearby anatomical maximum detected separately on each slice. The two main splits with disjoint test images have a maximum fixed miss of 2.83 px and a maximum peak miss of 3.61 px. Using one side alone can raise these errors. The earlier full-field alignment and masking checks remain relevant.",
        "Odd and even refer to list positions. Early and late are positions 1–6 and 7–12 within the clear pages. The early-window comparison avoids the UV period in CS 45 and 46. All windows and candidate A had already contributed to the earlier discovery analysis, so these checks assess repeatability within this recording.",
        refs("windows.csv","screen.csv","predictions.csv","across.csv","manifest.json"),
        "**Interpretation.** Record A as a recurring feature consistent with one neuron. Do not assign a common cell ID or infer a calibrated depth change. Apply the same exclusion test around B before considering a rule for other candidates."
    ])


def technical():
    return "\n\n".join([
        "## Candidate A method",
        "[20241015_01 · fixed stack views and tests](ca8/20241015_01.md#candidate-a-through-the-anatomical-stack) · "+href("Analysis producer",ROOT/"scripts/reviews/imaging_candidate_a.py",DEST)+" · "+href("Run and inputs",OUT/"manifest.json",DEST),
        "The raw files live in this fish’s Anatomical stack 1 folder. We verified all 88 retained slice means against five raw images each and the earlier hashes. Saved slice z corresponds to raw index z + 3. The settings specify a nominal 0.001 step. The controller parameters identify mm, consistent with nominal 1 µm increments. The XML also contains the no-scan setting. Use the actual files and their order. Stage travel, anatomical direction, absolute depth and lateral calibration remain unverified.",
        "The 4cefa24 acquisition helper Image several planes.py lines 55–77 averages repeats, saves the full trimmed stack, then bins and filters triples. The projection at line 62 sums across depth despite a maximum-projection label. The full saved stack is the input here. Online bin 20 combines 60–62 and bin 21 contains 63–65.",
        "For each slice take the mean within a radius of six native pixels at raw (row, column) = (180, 169) and subtract the median in the 15–23 pixel ring. Recheck radii 4 and 9 and the 13–19 ring. Count nearby peaks with the previous detector. In the 101 × 101 pixel column, smooth at σ=(0.75 slice, 2 px, 2 px), search 5 × 9 × 9 neighborhoods for maxima >200 counts within 15 px, and compare σ=(1,3,3) and (1.5,2,2). All threshold choices are exploratory. Use the original images for measurements.",
        "For translation, remove raw rows 136–207 from both inputs before filtering. Keep rows 0–135 and 208–344, all columns. Subtract the Gaussian-smoothed image at σ 8 px from the one at σ 2 px within each strip. Pool the two strip interiors for one Pearson correlation. Search integer displacements ±40 px and check the winner with a direct dot product. The earlier registration masked after filtering and used a wider field. This check also changes spatial support and filter settings, so it cannot isolate one cause of the earlier disagreement.",
        "Measure the strongest detected functional peak among rows 136–207 using the prior detector. Separately find a unique anatomical peak within 10 px of the fixed point in that band. If ambiguous leave peak error blank. Odd/even checks split the functional pages and anatomical repeats in both directions. The first twelve page check splits only the functional images. Upper and lower mean the first and second raw row strips used alone. They convey no anatomical direction.",
        "The montage uses native XY crops rotated 90° counterclockwise, Gaussian σ 1 px in-plane, then an asinh display from 90 to 1,190 counts with scale 80. The orthogonal views average five central rows or columns and smooth laterally only. Slice spacing is enlarged for display. The numerical curves use untransformed counts. The masked view is an illustration of the cropped fitting field. Test images below it are 65 × 65 pixels. The circles have radius 12 pixels.",
        href("Acquisition stack mapping",PILOT/"anatomy.csv",DEST)+" · "+href("Controller hashes",PILOT/"extraction.json",DEST)+" · "+href("Previous landmark check",PRIOR/"manifest.json",DEST)
    ])


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    assert verify(OUT,RUN)["execution"]["readback"]=="passed"
    assert ph(ROOT/"scripts/reviews/imaging_candidate_a.py")==ph(OUT/"producer.py.txt")
    assert verify(PRIOR,PIN)["execution"]["readback"]=="passed"
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}
    def insert(path,target,section):
        s=retained[path].decode()
        assert s.count(target)==1
        retained[path]=s.replace(target,section+"\n\n"+target).encode()
    insert(FISH,"## Visit 1 across both passes",interpretation())
    insert(FISH,"[Visit 1 landmarks](#visit-1-across-both-passes)","[Candidate A through the stack](#candidate-a-through-the-anatomical-stack) · [All 88 images](images/a-all.png)")
    retained[FISH]=retained[FISH].replace(b"**Next test.** Before joining signals across visits, predict each candidate from surrounding landmarks with that candidate omitted, compare neighboring possible cells in three dimensions and check on independent frames. Preserve A and B as candidates in the meantime.",b"**Follow-up.** The [candidate A comparison](#candidate-a-through-the-anatomical-stack) tests this prediction using the surrounding tissue and separate images. B remains open.")
    insert("study.md","## Visit 1 in 20241015_01","## Candidate A through depth\n\n[20241015_01 · 25 sections, side views and position test](ca8/20241015_01.md#candidate-a-through-the-anatomical-stack) · [All 88 sections](ca8/images/a-all.png)\n\nThe surrounding tissue predicts the position of a recurring isolated feature near saved slice 61. Retain the uncertainty in exact depth and individual neuron identity.")
    insert("ca8/study.md","## Legacy comparison","[Candidate A through the anatomical stack](20241015_01.md#candidate-a-through-the-anatomical-stack) · [Full profile](images/a-depth.png)")
    insert("methods.md","## Evidence and limits",technical())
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
    assert changed=={FISH,"study.md","ca8/study.md","methods.md","source.py.txt"}
    data=dict(run=DEST.name,chat=os.getenv("CODEX_THREAD_ID"),status="Exploratory. No adopted neuron labels or eligibility changes.",
        inputs={**parent["inputs"],str(PREV):PARENT,str(CAT):CAT_SHA,str(OUT):RUN},logs=parent["logs"],
        counts=parent["counts"],figures={**parent["figures"],**figs},
        style=parent["style"]+" Candidate A uses the same 560 pt profile and contrast. The raster depth plate adds numeric axes, 6.5 pt ticks, 7 pt labels, linked colors and a 60–63 band. Microscopy fields have no equivalent frozen artwork.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_candidate_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
