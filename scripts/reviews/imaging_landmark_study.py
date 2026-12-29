"""Publish the Visit 1 figures and extend the verified recording atlas in a fresh version."""
from pathlib import Path
import io
import json
import os
import re
import sys
import subprocess

from scripts.reviews.imaging_recording_atlas import (
    style, fmt, grid, href, ATLAS as PREV, STUDY, mpl, plt, Image,
)
from scripts.reviews.imaging_visit_one import (
    np, ndi, OUT, ROOT, DATA, PRIOR, PIN, PILOT, ph, verify, rows, read, dump, now,
    peaks, cdist, CUES, DEPTH, H, W,
)

PARENT="2d2e220a9a2218ddcb328e5c0ae99bbdde72011337573f8f03133c1458166134"
RUN="628fa6500d3c912e45327a85f78c8ad8c8ade980cfe8c4d98e3e2a07436428a1"
CAT=DATA/"fish-experiment-memberships-20261229-v04"
CAT_SHA="14aa5cb90f7f13b2f63036fe8b00ed325b1caac130df40a59e30a2e63c9ba25b"
DEST=STUDY/"recording-atlas-20261229-v03"
IMAGES="ca8/images/"
FIGS=("visit1","detail","recurrence")
FISH="ca8/20241015_01.md"


def table(name):
    return rows(OUT/(name+".csv"))


def point(row,k):
    return np.array([int(row[f"row{k}"]),int(row[f"col{k}"])])


def transforms():
    return {(r["source"],int(r["query"])):r for r in table("motion")}


def shift(r,method=""):
    return np.array([int(r[method+"dy"]),int(r[method+"dx"])])


def distances():
    records=table("candidates")
    offsets=transforms()
    data=[]
    with np.load(OUT/"display.npz") as im:
        for record in records[:2]:
            for z in DEPTH:
                pts,_=peaks(im[f"z{z}"])
                value=[]
                for prefix in ("","box_","strip_"):
                    predicted=[point(record,k)-shift(offsets[f"slice{z}",k],prefix) for k in CUES]
                    dist=cdist(pts,predicted).max(axis=1)
                    value.append(float(dist.min()))
                data.append((record["id"],z,*[fmt(x,2) for x in value]))
    return data


def plate(mode,preview=False):
    ref,theme=style()
    verify(OUT,RUN)
    offsets=transforms()
    records=table("candidates")
    assert [r["row5"] for r in records[:2]]==["171","478"]
    loc=[point(r,5) for r in records[:2]]
    yes=[r for r in records if r["repeated"]=="True"]
    assert len(yes)==12
    with np.load(OUT/"display.npz") as values:
        images={k:values[k] for k in values.files}
    def show(a):
        return np.arcsinh(np.clip(ndi.gaussian_filter(a,1)-90,0,1100)/80)/np.arcsinh(1100/80)
    disp={k:show(v) for k,v in images.items()}
    offsets_cs={5:np.array([0,0]),45:shift(offsets["5",45]),6:shift(offsets["5",6])}
    offsets_cs[46]=offsets_cs[6]+shift(offsets["6",46])
    offsets_z={z:-shift(offsets[f"slice{z}",5]) for z in DEPTH}
    width=560
    height={"visit1":351,"detail":304,"recurrence":322}[mode]
    mpl.rcParams.update({"savefig.bbox":None, "font.family":"Arial","figure.constrained_layout.use":False})
    fig=plt.figure(figsize=(width/72,height/72),facecolor="white")
    def label(x,y,s,size=7,align="center",bold=False,color="#242b34"):
        fig.text(x/width,1-y/height,s,fontsize=size,ha=align,va="center",weight="bold" if bold else "normal",color=color)
    def panel(x,y,w,data):
        h=w*data.shape[1]/data.shape[0]
        ax=fig.add_axes((x/width,1-(y+h)/height,w/width,h/height))
        ax.imshow(np.rot90(data),cmap="gray",interpolation="nearest",vmin=0,vmax=1,aspect="auto")
        ax.set_axis_off()
        return ax
    colors=["#6fe8fd","#ffcb63"]
    if mode=="visit1":
        label(143,10,"Pass 1   ·   cue only",8,bold=True)
        label(417,10,"Pass 2   ·   cue and UV",8,bold=True)
        for i,pair in enumerate(((5,45),(6,46),(60,63))):
            for j,k in enumerate(pair):
                base=np.array([16,56])
                if i<2:
                    v=disp[f"cs{k}"]
                    offset=offsets_cs[k]
                    desc=f"CS {k}   ·   {read(OUT/'manifest.json')['summary']['coverage'][str(k)]} clear pages"
                else:
                    v=disp[f"z{k}"]
                    offset=offsets_z[k]
                    desc=f"Anatomy   ·   saved slice {k}"
                a,b=base+offset
                data=v[a:a+580,b:b+186]
                assert data.shape==(580,186)
                x,y=9+j*274,20+i*105
                ax=panel(x,y,268,data)
                for t,p in enumerate(loc):
                    u,h=p-base
                    h=185-h
                    ax.add_patch(plt.Circle((u,h),17,fill=False,color=colors[t],lw=.85))
                    ax.text(u+21,h+9,"AB"[t],weight="bold",fontsize=8,color=colors[t],va="center")
                label(x+134,y+92,desc)
        label(280,342,"Fixed positions in the CS 5 frame.   A and B mark the two strongest local peaks in CS 5.   Shared contrast and magnification.")
    elif mode=="detail":
        dist=distances()
        for t in (0,1):
            for j,k in enumerate((5,6,45,46,60,61,62,63)):
                a,b=loc[t]+(offsets_cs[k] if j<4 else offsets_z[k])
                v=disp[("cs" if j<4 else "z")+str(k)]
                x=9+(j%4)*67+t*276
                y=36+(j//4)*102
                w=63
                if j==0:
                    label(x,10,("A    Isolated peak","B    Peak in a cluster")[t],8,align="left",bold=True)
                label(x+w/2,y-9,f"CS {k}" if j<4 else f"Slice {k}",7,bold=True)
                ax=panel(x,y,w,v[a-35:a+36,b-35:b+36])
                for xx,yy in (([0,6],[35,35]),([64,70],[35,35]),([35,35],[0,6]),([35,35],[64,70])):
                    ax.plot(xx,yy,color=colors[t],lw=.95)
                if j<4:
                    label(x+w/2,y+71,"Pass 1" if j<2 else "Pass 2")
                else:
                    label(x+w/2,y+71,dist[t*4+j-4][2]+" px")
        label(12,227,"How close are the four projected positions to the same anatomical peak?",8,align="left",bold=True)
        for t in (0,1):
            label(9+276*t,243,"A" if not t else "B",8,align="left",bold=True)
            label(27+276*t,243,"Every slice within 5 px" if not t else "Only slice 63 within 5 px",7,align="left")
            label(9+276*t,257,"With A masked out during alignment",7,align="left")
            label(9+276*t,269,"    ".join(f"{r[1]}   {r[3]} px" for r in dist[t*4:t*4+4]),7,align="left",bold=True)
        label(12,289,"Ticks show fixed centers. Each field covers 71 × 71 pixels. Distances show the largest miss across the four cues. The tolerance is exploratory.",6.7,align="left")
    else:
        label(10,11,"All twelve recurring features   ·   sorted by CS 5 peak contrast",8,align="left",bold=True)
        for m,r in enumerate(yes):
            block,i=divmod(m,6)
            x=9+block*276
            y=34+i*44
            if i==0:
                for j,k in enumerate((5,6,45,46)):
                    label(x+46+44*j,25,f"CS {k}",7,bold=True)
                label(x+231,25,"Slices hit",7,bold=True)
            label(x+9,y+19,r["id"],7,bold=True)
            for j,k in enumerate((5,6,45,46)):
                a,b=point(r,k)
                panel(x+26+44*j,y,39,disp[f"cs{k}"][a-17:a+18,b-17:b+18])
            label(x+231,y+19,r["slices"]+" / 4",7)
        label(10,311,"Centers follow each detected peak in this view. The count shows slices with a unique peak within 5 px of all four projected positions.",6.7,align="left")
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        size=list(im.size)
        im.verify()
    return raw,dict(reference=ref,pixels=size,width_pt=width,height_pt=height)

def visit_text():
    folder=DEST/"ca8"
    def refs(*names):
        return " · ".join(href(name,OUT/name,folder) for name in names)
    data=table("candidates")
    results=table("sensitivity")
    alt=table("alternatives")
    support={}
    loops={}
    for variant in ("all","withhold_box","withhold_strip"):
        support[variant]=[r["id"] for r in alt if r["variant"]==variant and r["continuous"]=="True"]
        loops[variant]=[r["id"] for r in alt if r["variant"]==variant and r["repeated"]=="True"]
    assert list(support.values())==[["1"],["2"],["2","11","14"]]
    assert len(loops["all"])==12 and all(v==loops["all"] for v in loops.values())
    assert len(table("shifted"))==16 and all(r["repeated"]=="0" for r in table("shifted"))
    return "\n\n".join([
        "## Visit 1 across both passes",
        "**Exploratory · 29 December 2026.** A is the clearest candidate for the same neuron. Its round, isolated profile persists in four cue averages and across neighboring anatomical sections. B sits among several peaks. The same functional features recur when the alignment changes, but the anatomical test changes its choice. Keep individual identities unresolved.",
        "![Visit 1, two passes and two anatomical sections](images/visit1.png)",
        "Left, CS 5 and 6. Right, CS 45 and 46. Each is the mean of the clear pages for that cue. The lower row shows slices 60 and 63 of the same anatomical stack. These are the earlier joint winners for each pass. The circles stay at the two strongest peaks of CS 5 after global translation. They do not follow the peaks locally. The planned offset was −25 µm throughout. All page numbers start at one, all pixel coordinates and saved stack indices at zero.",
        "### What makes A a plausible repeat",
        "![Two regions, first in each cue and then through consecutive slices](images/detail.png)",
        "For A the centered patch correlations are 0.962 for CS 5 versus 45 and 0.977 for CS 6 versus 46. Among the other detected peaks in the corresponding second-pass images the best alternatives score 0.749 and 0.821. These similarities describe local appearance. They are not probabilities. In the fixed view, compare the bright isolated spot with the smaller structure above and to its left.",
        "The zoom uses 71 × 71 pixel fields. Ticks stay at fixed coordinates. The distance in each column is the smallest radius around a detected anatomical peak that includes all four projected cue centers. A pass requires one such peak within 5 px and no adjacent step greater than 5 px. The lower numbers in the image use the box exclusion. The table shows both exclusions.",
        grid(["Peak ID","Saved slice","Full fit (px)","Box omitted (px)","Strip omitted (px)"],distances()),
        "**Why this remains open.** Under the full fit, A is the only feature to pass all four slices. Omit an 81 × 81 px box around A from the registration score and B passes instead. A misses at slice 61 by 0.10 px. Omit the full 141-row strip through A and IDs 2, 11 and 14 pass. A misses slices 60 and 61. The exclusions apply after filtering and only around A. They change the global transform applied to every feature. All three fits find the same twelve recurring functional features. No feature passes the anatomical rule under all three fits.",
        "### Every recurring feature",
        "![Every recurring peak in four cue means](images/recurrence.png)",
        "This view centers a 35 × 35 px crop on each detected peak. The ID is its rank in the CS 5 contrast image. A is ID 1, B is ID 2. A local maximum can also mark an edge or a process, as illustrated by the elongated signal at ID 26.",
        grid(["ID","CS 5 row, col","CS 5 vs 45 r","CS 6 vs 46 r","First miss (px)","Second miss (px)","Slices hit"],
             [(r["id"],r["row5"]+", "+r["col5"],fmt(r["r1"],3),fmt(r["r2"],3),fmt(r["d1"]),fmt(r["d2"]),r["slices"]) for r in data if r["repeated"]=="True"]),
        "Miss is the residual center separation after global XY translation. The two r values compare 31 × 31 px patches centered on each detected peak. A hit is one slice satisfying the full-fit distance rule. The complete candidate table includes failures.",
        "### Source windows and controls",
        "The archived four trial templates were labeled 61 throughout. Rematching those templates yielded 59, 61, 61 and 61. The independent all-clear estimates were 60, 60, 63 and 63 in CS order 5, 6, 45, 46. The archived objects contain trial images and masks. We found no verified cell identities. We use four disjoint sets of 21, 21, 18 and 17 clear pages from the green TIFF. CS 45 and 46 include reinforcement, so the first twelve clear pages per cue provide an equal-length early check. Brightness alone cannot identify neurons.",
        "1. Detect peaks separately on each cue mean. The contrast is a Gaussian at σ 2 px minus one at σ 7 px. Require contrast ≥65 camera counts and smoothed value ≥180, retain the stronger of peaks closer than 10 px, and leave an 18 px border. The ordered cues give 40, 37, 42 and 32 peaks.\n"
        "2. Estimate whole-field translations using the 99.5th percentile cap and Gaussian scales 2 and 14 px in the earlier image matcher, searching ±40 px. For each of four pairings require reciprocal nearest peaks within 4 px, a distance advantage of at least 4 px over each alternative and patch r ≥0.60.\n"
        "3. Twenty matches link CS 5 to 45. Eighteen link CS 6 to 46. A feature must also connect CS 5 to 6 and 45 to 46, reaching the same CS 46 peak by both paths. Twelve close this loop. These are repeated observations in one selected fish. The second cue pair checks repeatability within the visit. The four images and winning slice interval were already inspected in the earlier comparison.\n"
        "4. Separately project each cue onto each of slices 60–63. Require a common peak as above. No local deformation is fitted. The main panel places CS 45 and 6 relative to CS 5, then CS 46 relative to CS 6. Each anatomical panel is placed relative to CS 5. All fields are rotated 90° counterclockwise, smoothed at σ 1 px and displayed with the same asinh stretch from 90 to 1,190 counts, scale 80. The wider range than the four-visit panel keeps bright centers visible.\n"
        "5. Perturb both between-pass translations together by 12 or 24 px per shifted axis in eight directions. None of the sixteen controls closes a loop. These offsets are descriptive negative controls. They do not give a false discovery rate. Changing the detector, radius or sampled pages changes the count.",
        grid(["Check","Initial pairs","Recurring","Continuous","A recurs","A supported"],
             [(r["variant"],r["initial"],r["repeated"],r["continuous"],r["anchor_repeats"],r["anchor_supported"]) for r in results]),
        "Odd and even refer to the order in each clear-page list. Supported requires continuity plus both between-pass correlations exceeding the highest competing patch correlation. Thresholds, crops and additional exclusion tests are exploratory. We have no independent labels, neuron counts or inference across fish.",
        refs("candidates.csv","windows.csv","motion.csv","alternatives.csv","sensitivity.csv","shifted.csv","manifest.json"),
        href("Archived templates",PILOT/"archive.csv",folder)+" · "+href("Previous cue comparison",PRIOR/"cues.csv",folder)+" · "+href("Landmark method",ROOT/"scripts/reviews/imaging_visit_one.py",folder),
        "**Next test.** Before joining signals across visits, predict each candidate from surrounding landmarks with that candidate omitted, compare neighboring possible cells in three dimensions and check on independent frames. Preserve A and B as candidates in the meantime.",
        "[Arduino and C# evidence](../methods.md#controller-and-firmware-comparison) · [Earlier four-visit comparison](#four-visits-compared-with-anatomy)"
    ])


def hardware_text():
    def links(*names):
        return " · ".join(href(name,OUT/name,DEST) for name in names)
    return "\n\n".join([
        "## Controller and firmware comparison",
        "[20241015_01 · Visit 1](ca8/20241015_01.md#visit-1-across-both-passes) · "+href("Migration and version notes",ROOT/"Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md",DEST),
        "The evidence below applies to this recording. It is a reconstruction from retained code, protocol intervals, logged events and detector darkness. No upload record or wiring diagram identifies the exact firmware or optical switching times.",
        "### Follow one command",
        "1. The nested twoPhoton C# controller at 4cefa24 reads the protocol fields at lines 175–190 of StimControl.xaml.cs. Its active command at line 389 forces a final repetition count of one. The source at 4f0744e has the same file blob. The pilot template is the 2p_7 file.\n"
        "2. Protocol lines 25–26 give CS 5 and 6, reconstructed as `STIM 0 1 0 0 0 1`. Lines 94–95 give CS 45 and 46, reconstructed as `STIM 1 1 100 50 9000 1`. These encode mode, side, duration in ms, power setting, latency in ms and repetition count. The latter two have a 100 ms pulse scheduled at 9 s.\n"
        "3. In the named two-photon Arduino sketch at 79f83f9, lines 133–152 parse six fields. Lines 189–197 and 230 drive pin 4 during acquisition commands or cleanup. Lines 310–331 trigger UV without a timed PMT gate. In the gated sketch at 82ff83d, lines 99–116 take the first five fields. Lines 214–279 and 379–417 gate pin 4 around the pulse. Acquisition start and stop use pin 13 separately.\n"
        "4. The board reports B and E for cue boundaries and b and e for reinforcement. C# lines 235–288 timestamp reception on the PC in Unix milliseconds. The p and P handler is commented. The inspected controller contains no separate per-pulse gate timer. The retained C# files at 4cefa24 do not send STARTACQUISITION or STOPACQUISITION. INTERRUPT has no explicit handler in these two sketch versions.\n"
        "5. C# emits a completed interval. In all 40 paired cases the reinforcer row precedes the cue row. Raw lines 82–85 are US 37, CS 45, US 38 and CS 46. The recorded onset differences are 8,996 and 9,002 ms. Match onset timestamps and event IDs before comparing behavior and images.\n"
        "6. Negative trial numbers use a separate path. C# lines 337–384 write relative Z and drift state to files for the acquisition helpers. At 8d28e87 the nested controller uses a generic else at line 377. The outer copy and 4cefa24 use an explicit −2 test. The pilot steps follow disable commands. A write does not establish motor completion.",
        "### Which timing agrees with the recording?",
        grid(["Gated revision","Before (ms)","After (ms)","p and P notifications"],[(r["commit"][:7],r["before_ms"],r["after_ms"],r["p_P"]) for r in table("sketches")]),
        "These are values in source. The controller can be compiled independently of the sketch. In the long-gate family the Arduino schedules the gate 500 ms before the paired pulse and waits 500 ms before an isolated pulse. The reset at pulse end matters for the >1,000 ms reopening test.",
        grid(["Assumed wait for US alone (ms)","Intervals","Mean absolute error (ms)"],[(r["wait_ms"],r["n"],fmt(r["mae_ms"])) for r in table("waits")]),
        "Only 31 of 99 successive active intervals discriminate between those waits. Observed minus scheduled, reversing sign on exiting an isolated pulse, gives 494–504 ms with median 500. Separately, across 66 bracketed events the median dark span minus logged pulse duration is 1,488 ms. The span uses fractional page boundaries multiplied by this recording’s measured scan period. This total cannot identify the two margins separately. Both checks favor the long-gate family. Two saved sketches share those settings. Commit dates and present folder labels cannot identify deployed code.",
        links("revisions.csv","sketches.csv","commands.csv","transitions.csv","waits.csv","dark.csv","manifest.json")
    ])


def build():
    parent=verify(PREV,PARENT)
    assert verify(CAT,CAT_SHA)["atlas"]["sha256"]==PARENT
    assert verify(OUT,RUN)["execution"]["readback"]=="passed"
    assert ph(ROOT/"scripts/reviews/imaging_visit_one.py")==ph(OUT/"producer.py.txt")
    assert verify(PRIOR,PIN)["execution"]["readback"]=="passed"
    retained={k:(PREV/k).read_bytes() for k in parent["files"] if k!="source.py.txt"}
    def insert(path,target,section):
        s=retained[path].decode()
        assert s.count(target)==1
        retained[path]=s.replace(target,section+"\n\n"+target).encode()
    insert(FISH,"## Four visits compared with anatomy",visit_text())
    insert(FISH,"## Identity and assignment","[Visit 1 landmarks](#visit-1-across-both-passes) · [Controller comparison](../methods.md#controller-and-firmware-comparison)")
    insert("study.md","## Four visits in the CA8 pilot","## Visit 1 in 20241015_01\n\n[Images and interpretation](ca8/20241015_01.md#visit-1-across-both-passes) · [C# and Arduino](methods.md#controller-and-firmware-comparison)\n\nTwelve fluorescent features recur. None has stable support across all three fits to anatomy. Individual neuron identities remain open.")
    insert("ca8/study.md","## Legacy comparison","[20241015_01 · Visit 1](20241015_01.md#visit-1-across-both-passes) · [Controller and firmware](../methods.md#controller-and-firmware-comparison)")
    insert("methods.md","## Evidence and limits",hardware_text())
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
        style=parent["style"]+" Visit 1 uses the same profile, 560 pt width, fixed center markers in cyan and amber and a wider display range to resolve bright peaks. No vector axes.",
        execution=dict(start=start,finish=now(),python=sys.version,matplotlib=mpl.__version__,readback=True,checks=checks,
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_landmark_study"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
        files=pins)
    dump(DEST/"manifest.json",json.loads(json.dumps(data,default=str)))
    pin=ph(DEST/"manifest.json")
    print(pin,verify(DEST,pin)["execution"]["checks"])


if __name__=="__main__":
    run()
