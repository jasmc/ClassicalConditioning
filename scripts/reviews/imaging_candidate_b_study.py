"""Publish the candidate B microscopy evidence as a revision of the recording atlas."""
from pathlib import Path
import io
import json
import os
import re
import sys
import subprocess

from scripts.reviews.imaging_recording_atlas import style, fmt, grid, href, STUDY, mpl, plt, Image
from scripts.reviews.imaging_candidate_a import (
    np, ndi, ROOT, DATA, PRIOR, PIN, PILOT, ph, verify, rows, dump, now, peaks,
    CUES, DEPTH, WINDOW,
)
from scripts.reviews.imaging_candidate_b import CENTER, OUT, BAND
from scripts.reviews.imaging_candidate_study import DEST as PREV, FISH, IMAGES, stretch

PARENT="e4e3c94c3e0a846bf454eb4819ec4a5cd57170a0a18da37246aee7a8cbde6be9"
RUN="f9011b3ae4a950ac2565faa38de72daae4c2f1073861d5fd580d9720b3a4d84b"
CAT=DATA/"fish-experiment-memberships-20261229-v06"
CAT_SHA="c0df8537d8a7f51b447d74e37207ce29c98aeb9745d994974fc27cb82888df64"
DEST=STUDY/"recording-atlas-20261229-v05"
FIGS=("b-sections","b-depth","b-prediction","b-all","b-choice")


def table(name):
    return rows(OUT/(name+".csv"))


def plate(mode,preview=False):
    ref,theme=style()
    verify(OUT,RUN)
    profile=table("profile")
    with np.load(OUT/"display.npz") as f:
        images={k:f[k] for k in f.files}
    stack=images["stack"]
    shown=stretch(ndi.gaussian_filter(stack,(0,1,1)))
    width=560
    height={"b-sections":532,"b-depth":521,"b-prediction":303,"b-all":506,"b-choice":201}[mode]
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
    if mode in ("b-all","b-sections"):
        entire=mode=="b-all"
        n=11 if entire else 5
        w=46 if entire else 94
        gap=3 if entire else 5
        margin=(width-n*w-(n-1)*gap)/2
        label(margin,10,"Candidate B    /    "+("All 88 saved sections" if entire else "Same location through 25 consecutive anatomical sections"),8,"left",True)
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
    elif mode=="b-depth":
        label(12,10,"Candidate B    /    Two cuts through the same column",8,"left",True)
        label(548,10,"Saved slices 44–68",7,"right")
        # Orthogonal sections are 5-pixel slab means. No filtering across Z.
        for j,(slab,title) in enumerate(((stack[44:69,:,58:63].mean(2),"Along the image width"),
                                       (stack[44:69,58:63,:].mean(1)[:,::-1],"Along the image height"))):
            left=34+j*270
            label(left+119,24,title,7.3,bold=True)
            ax=axes(left,33,236,96)
            ax.imshow(stretch(ndi.gaussian_filter(slab,(0,1))),cmap="gray",vmin=0,vmax=1,interpolation="nearest",aspect="auto",extent=(-60.5,60.5,68.5,43.5))
            ax.set_yticks([44,51,57,61,65,68])
            ax.set_xticks([-60,-30,0,30,60])
            ax.tick_params(labelsize=6.5,length=2.2,pad=2)
            ax.set_xlabel("Distance from center (pixels)",fontsize=7,labelpad=2)
            ax.set_ylabel("Slice",fontsize=7,labelpad=2)
            for x in (-7,7):
                ax.axvline(x,color=cyan,lw=.65,alpha=.87)
            for z in [57,61,65]:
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
        for k in (57,61,65):
            ax.scatter([k],[vals[k]],color=blue,s=9,zorder=4)
            ax.text(k,vals[k]+22,str(k),ha="center",size=6.5,weight="bold",color=blue,bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=.5))
        ax.set_ylim(-25,max(465,max(float(q["center_mean"]) for q in profile)+35))
        ax.set_xlim(0,87)
        ax.set_xticks([0,10,20,30,40,50,60,70,80,87])
        ax.tick_params(labelsize=6.5,pad=2,length=2)
        ax.set_ylabel("Camera counts",size=7)
        ax.set_xlabel("Saved anatomical slice",size=7,labelpad=2)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),frameon=False,ncol=3,fontsize=6.8,borderaxespad=0)
        label(280,342,"The blue band marks slices 60–63.   Center radius 6 px.   Surround 15–23 px.   Each section averages five raw images.",6.7)
        label(12,366,"How well do the neighbors match each anatomical slice when B is hidden?",8,"left",True)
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
        label(280,510,"Dots mark the best two-cue average for each pass. Each pass includes two cues. Reversing the frame split changes both best matches.",6.7)
    elif mode=="b-choice":
        label(12,10,"Candidate B    /    Two peaks compete for the same prediction",8,"left",True)
        label(548,10,"CS 45    ·    All clear pages",7,"right")
        verify(PRIOR,PIN)
        with np.load(PRIOR/"display.npz") as f:
            signal=f["cs45"]
        coords,_=peaks(signal)
        group=coords[(coords[:,0]>=BAND[0])&(coords[:,0]<BAND[1])]
        row,=[r for r in table("predictions") if r["mode"]=="all" and r["cs"]=="45" and r["saved"]=="61"]
        p=np.array([int(row["pred_row"]),int(row["pred_col"])])
        q=np.array([int(row["b_row"]),int(row["b_col"])])-CENTER+p
        other=group[1:][np.linalg.norm(group[1:]-p,axis=1).argmin()]
        assert list(group[0])==[465,225] and list(other)==[460,216]
        assert abs(np.linalg.norm(other-p)-float(row["next_peak"]))<1e-8
        tile=np.rot90(stretch(ndi.gaussian_filter(signal,1))[p[0]-22:p[0]+23,p[1]-22:p[1]+23])
        for j,(prediction,title) in enumerate(((p,"Fixed center from slice 63"),(q,"Local peak on slice 61"))):
            left=36+262*j
            label(left+65,26,title,7.2,bold=True)
            ax=panel(left,36,130,130,tile)
            for point,col,marker in ((prediction,cyan,"+"),(group[0],"#ffd15e","o"),(other,"#f992c2","s")):
                dy,dx=point-p
                ax.plot(22+dy,22-dx,marker,markerfacecolor="none",markersize=9,markeredgewidth=1.2,color=col)
            label(left+139,63,"+  Predicted",7,"left",True,"#116184")
            label(left+139,94,f"○  B   {np.linalg.norm(group[0]-prediction):.2f} px",7,"left",True,"#965800")
            label(left+139,125,f"□  Other   {np.linalg.norm(other-prediction):.2f} px",7,"left",True,"#aa285e")
        label(280,185,"Same frame average and slice-61 alignment. Changing only the anatomical point changes which peak is closer.",7)
    else:
        label(12,10,"Can surrounding tissue predict where B will appear?",8,"left",True)
        label(548,10,"Visit 1    ·    20241015_01",7,"right")
        # Illustrate the actual exclusion on the training half. The held half is never used for fitting.
        for j,k in enumerate((5,45)):
            left=12+j*274
            train=images[f"fit{k}"]
            img=stretch(ndi.gaussian_filter(train,1))
            field=np.rot90(img[269:,98:284])
            ax=panel(left,34,261,261*186/345,field)
            ax.axvspan(185.5,257.5,color="#254452",alpha=1,lw=0)
            ax.text(221.5,93,"B hidden",ha="center",va="center",color="white",weight="bold",fontsize=7)
            label(left+130.5,25,f"Pass {j+1}   ·   CS {k}   ·   fitting pages",7.5,bold=True)
        for j,k in enumerate(CUES):
            row,=[r for r in table("predictions") if r["mode"]=="odd_even" and int(r["saved"])==63 and int(r["cs"])==k]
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
        label(280,295,"Each circle centers on the predicted location from slice 63. The peak in the test pages was measured after prediction.",6.8)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size=list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)


def overlap():
    # Keep the original four cue peaks. Change only the transfer from image to stack.
    from scipy.spatial.distance import cdist
    motion=rows(PRIOR/"motion.csv")
    fits=table("predictions")
    lines=[]
    with np.load(PRIOR/"display.npz") as f:
        for z in DEPTH:
            coords,_=peaks(f[f"z{z}"])
            old,new=[],[]
            for cs in CUES:
                m,=[r for r in motion if r["source"]==f"slice{z}" and int(r["query"])==cs]
                n,=[r for r in fits if r["mode"]=="all" and int(r["cs"])==cs and int(r["saved"])==z]
                target=np.array([int(n["test_row"]),int(n["test_col"])])
                for fit,out in ((m,old),(n,new)):
                    out.append(target-np.array([int(fit["dy"]),int(fit["dx"])]))
            a,b=[cdist(coords,q).max(1) for q in (old,new)]
            lines.append([z,f"{min(a):.2f}",int(sum(a<=5)),f"{min(b):.2f}",int(sum(b<=5))])
    assert [r[2] for r in lines]==[0,0,0,1] and [r[4] for r in lines]==[1,1,0,0]
    return grid(["Slice","Earlier radius","Within 5 px","B hidden radius","Within 5 px"],lines)


def interpretation():
    def refs(*names):
        return " · ".join(href(k,OUT/k,DEST/"ca8") for k in names)
    p=table("profile")
    scores=table("slice_scores")
    pred=table("predictions")
    full=[r for r in scores if r["mode"]=="all"]
    assert len(p)==len(full)==88
    assert [int(max(p,key=lambda r:float(r[k]))["saved"]) for k in
            ("center_mean","contrast","radius4","radius9","ring13_19","alternate")]==[61,61,61,60,61,61]
    profile_rows=[]
    for z in (51,57,60,61,62,63,64,65,68):
        r=p[z]
        profile_rows.append([z,*[f"{float(r[k]):.1f}" for k in ("center_mean","ring_median","contrast")],
                             r["peaks10"],r["peaks25"],
                             *[f"{float(full[z][k]):.3f}" for k in ("first","second")],full[z]["any_boundary"]])
    variants=[]
    for mode in ("all","odd_even","even_odd","early_late","late_early","unfiltered","upper","lower","full","wide"):
        across=[f"{float(r['miss']):.2f}" for r in table("across") if r["mode"]==mode]
        zz=[r for r in scores if r["mode"]==mode]
        best=[max(zz,key=lambda r:float(r[k]))["saved"] for k in ("first","second")]
        q=[r for r in pred if r["mode"]==mode and int(r["saved"]) in DEPTH]
        assert len(q)==16 and len(across)==2
        miss=[float(r["observed_miss"]) for r in q if r["observed_miss"]]
        variants.append([mode,*across,*best,
                         f"{max(float(r['fixed_miss']) for r in q):.2f}",f"{len(miss)}/16",
                         f"{max(miss):.2f}" if miss else "—",sum(r["boundary"]=="True" for r in q)])
    return "\n\n".join([
        "## Candidate B through the anatomical stack",
        "**29 December 2026 · exploratory.** B recurs in the functional images, yet the stack admits competing explanations. Keep the four cue records, the two passes and the original signed command (−25 µm) separate. Neither an exact physical depth nor a single neuron ID follows.",
        "[All 88 sections](images/b-all.png) · [Side views](images/b-depth.png) · [Position test](images/b-prediction.png) · [Competing peaks](images/b-choice.png) · [Methods](../methods.md#candidate-b-method) · [Compare A](#candidate-a-through-the-anatomical-stack)",
        "### 1. Follow the original position",
        "![Twenty-five consecutive sections centered on the same position](images/b-sections.png)",
        "B is the second strongest peak in the original CS 5 screen. Only saved slice 63 met the original four-cue rule for B, at native row 491, column 193. Cyan ticks stay there throughout. Some variants selected row 492, column 196 at slice 60. We tested this alternative separately. Read across, then down. Each crop is 91 × 91 pixels, rotated 90° counterclockwise, using the same display scale as A.",
        "- **44–56.** Several structures cross the central region. A bright patch anywhere in this column is insufficient evidence of identity.\n- **57–61.** A compact spot strengthens close to the center. The six-pixel-radius contrast peaks at 61. Five peaks lie within 25 pixels there, compared with one for A.\n- **62–65.** The center dims, then brightens again. The closest peak shifts and at 64 none lies within ten pixels.\n- **66–68.** Fluorescence persists. By 68 the center is still bright, but the detector again finds no peak within ten pixels.",
        "### 2. Compare the structures along Z",
        "![Side views and scores for all 88 sections](images/b-depth.png)",
        "The side views average perpendicular five-pixel slabs. Slice numbers increase downward with expanded spacing. Cyan lines flank the fixed center. The camera counts below come from the original means. The last columns measure how well the surrounding tissue matches each pass and flag any cue reaching the translation limit.",
        grid(["Slice","Center","Ring","Difference","Peaks ≤10 px","Peaks ≤25 px","Pass 1 r","Pass 2 r","Limit hit"],profile_rows),
        "The three-dimensional search finds nearby maxima at 61, 64 and 65, including two at 64. These are fluorescent structures. Counting them as neurons would require segmentation evidence. Radius 4 and a different ring retain the contrast maximum at 61. Radius 9 moves it to 60. The five individual repeat maxima across the full stack are 63, 61, 61, 62 and 68. These repeats belong to the same fish.",
        refs("profile.csv","axial_lobes.csv","slice_scores.csv"),
        "### 3. Predict B with its band hidden",
        "![Independent pages showing the prediction from slice 63](images/b-prediction.png)",
        "The top row shows the hidden band on two training images. The circles below show predictions from the fixed slice-63 point using odd list positions. We measured the strongest peak in the hidden band on even positions. In CS order 5, 6, 45, 46 the errors are 5, 4, 5 and 5 pixels. The alternative slice-60 point gives 3.16, 3.16, 3.16 and 3.00 pixels. That alternative was already known from earlier variants. Neither result validates a new cell label.",
        "Direct functional comparisons omit the stack. With all usable pages, B moves as predicted from the surrounding tissue to within 0.00 px for CS 5 to 45 and 1.41 px for CS 6 to 46. Exact coincidence is measured on an integer grid. The early-to-late check raises the second error to 5.66 px.",
        "### 4. Check whether a nearby peak could win",
        "![Competing positions in the same CS 45 image](images/b-choice.png)",
        "Both crops show the same CS 45 average with the same alignment to slice 61. Hold the slice-63 coordinate fixed and B is 7.00 px away while a competitor is 5.39 px away. Use the local maximum on 61 and B is 4.12 px away. The orange circle marks B throughout. The pink square marks the competitor. The cyan cross moves with the predicted position. Choosing whichever point fits best after seeing the image would bias this check.",
        "At slice 62 the effect reverses. The fixed point favors B and the re-detected point favors the other peak. The screen below holds the four functional peaks fixed and asks for the smallest radius around one anatomical peak that covers all four projected points. The count columns show how many anatomical peaks qualify. The earlier alignment used the full field. The new one also changes the region and filtering, so the difference cannot be attributed to masking alone.",
        overlap(),
        "Neither alignment passes all four sections. The five-pixel criterion is an exploratory choice from the earlier Visit 1 analysis. It is absent from the acquisition controller.",
        "### 5. Test sensitivity before deciding",
        grid(["Variant","5 to 45","6 to 46","Best 1","Best 2","Max fixed","Available","Max local","Boundary"],variants),
        "All distances are native pixels. The first pair compares functional images directly. Best 1 and 2 use the two-cue average within each pass. The first three variants search all 88 sections. Other variants only compare 60–63. The last four columns refer to the 16 cue-by-section comparisons at 60–63. Max fixed uses the original point. Max local requires exactly one anatomical peak within ten pixels. Available counts usable local comparisons. Boundary counts individual fits reaching ±40 pixels.",
        "The full comparison favors 60, 60, 61 and 61 in cue order. Reversing the alternating split moves both pass averages to 57. At 60 and 63 there are two local peaks in the test anatomy for that split, so each section loses all four local comparisons. A missing match is left blank. The short strip alone supplies very little information.",
        refs("windows.csv","screen.csv","predictions.csv","across.csv"),
        "**Migration consequence.** Retain independent event, page and visit identities. Use B as a case where assigning a unique cell is unsafe. Return to the timing and acquisition comparison before any production registration or trace join."
    ])


def technical():
    return "\n\n".join([
        "## Candidate B method",
        "[Images and interpretation](ca8/20241015_01.md#candidate-b-through-the-anatomical-stack) · "+href("Analysis producer",ROOT/"scripts/reviews/imaging_candidate_b.py",DEST)+" · "+href("Verified v2 run",OUT/"manifest.json",DEST)+" · "+href("Original peaks",PRIOR/"candidates.csv",DEST)+" · "+href("Earlier variants",PRIOR/"alternatives.csv",DEST),
        "We reused the Visit 1 reader, detector and stack checks described under [A](#candidate-a-method). All 77 original clear pages in CS 5, 6, 45 and 46 contribute (21, 21, 18 and 17). Saved slice 63 equals raw index 66. The original screen asks whether exactly one anatomical peak falls within five pixels of all four projected cue positions on each slice. To pass the continuity test this must hold at 60–63 with successive displacements at most five pixels. The new fixed-position test is a different question.",
        "For B, keep row 491 and column 193 fixed. Use row 492 and column 196 at 60 as a sensitivity check. Remove rows 455–526 before filtering either image. The primary unrotated strips are rows 269–454 and 527–613, all columns. After the ±40 margin, they contribute 106 and 7 reference rows. The fit is dominated by the first strip. The short strip alone is a stress test. Full extends the first strip to row zero. Wide removes rows 435–526 to give CS 45 more clearance. The strongest detected test peak in the original band remains the target even when another peak lies closer. The alternative distance in predictions.csv uses the second fixed point, with slice 60 as its original reference.",
        "Odd and even refer to list positions, including separate anatomical repeats. Early and late use the first and next six clear pages with the full anatomy. All frames contributed to candidate discovery. These splits measure repeatability within the recording. The percentages of correct cell assignments, physical Z travel and anatomical direction are unknown.",
        "Legacy controller 4cefa24 (Image several planes.py lines 55–77, my_functions.py lines 214–257) saved the stack and used binned planes for alignment. The hidden-band test and competing-peak comparison are new exploratory checks. No change to behavior, registration policy, trial eligibility or cell labels was adopted. The first attempt failed a JSON tuple comparison after saving. Only the corrected v2 run is used here."
    ])


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    assert verify(OUT,RUN)["execution"]["readback"]=="passed"
    assert ph(ROOT/"scripts/reviews/imaging_candidate_b.py")==ph(OUT/"producer.py.txt")
    assert verify(PRIOR,PIN)["execution"]["readback"]=="passed"
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}
    def insert(path,target,section):
        s=retained[path].decode()
        assert s.count(target)==1
        retained[path]=s.replace(target,section+"\n\n"+target).encode()
    insert(FISH,"## Candidate A through the anatomical stack",interpretation())
    insert(FISH,"[Candidate A through the stack](#candidate-a-through-the-anatomical-stack)","[Candidate B through the stack](#candidate-b-through-the-anatomical-stack) · [All 88 images of B](images/b-all.png)")
    for old,new in [
        ("B remains open.","The [B test](#candidate-b-through-the-anatomical-stack) also leaves identity unresolved."),
        ("Apply the same exclusion test around B before considering a rule for other candidates.","The independent test for B is above."),
        ("Carry forward the two-pass order and preserve ambiguous tissue matches. Compare local landmarks and stable cells before merging any visit identities.",
         "Keep both passes separate. Compare all cue IDs, their TIFF windows and visit assignments against the archived trial table and canonical behavior events before generalizing the acquisition reader.")]:
        assert old.encode() in retained[FISH]
        retained[FISH]=retained[FISH].replace(old.encode(),new.encode())
    insert("study.md","## Candidate A through depth","## Candidate B through depth\n\n[20241015_01 · fixed stack, side views and hidden target](ca8/20241015_01.md#candidate-b-through-the-anatomical-stack) · [All 88 sections](ca8/images/b-all.png) · [Competing peaks](ca8/images/b-choice.png)\n\nThe peak recurs across passes. The anatomical point changes which nearby peak is closest. Keep the two measurements separate and return to the event and page mapping.")
    insert("ca8/study.md","## Legacy comparison","[Candidate B through the anatomical stack](20241015_01.md#candidate-b-through-the-anatomical-stack) · [Competing peaks](images/b-choice.png)\n\nNeighboring tissue predicts a recurring feature in Visit 1, but a second peak can be closer. Keep event identities separate. The next comparison is the original cue mapping against the canonical behavior events.")
    insert("methods.md","## Candidate A method",technical())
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
        style=parent["style"]+" B retains A's 560 pt design, microscopy intensity scale and typography. Different vertical count limits accommodate B. Markers in the competing-peak view use distinct shapes.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_candidate_b_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
