"""Write the editable recording atlas and quantitative comparison plates."""
import argparse
import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import os
import re
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.theme import apply_theme
from scripts.paper.shared.frozen_style import Snapshot, reference
from scripts.reviews.imaging_catalogue import rows, read, DATA, BOOK, key_path
from scripts.reviews.imaging_visit_comparison import (
    CAT, CAT_SHA, OUT, PILOT, PILOT_SHA, REC, ROOT, STUDY, ORDER, verify, ph, dump,
)

PIN = "2d488c98cd9c29cbe4e43626b46804fca9016eae4d24b4c8a11da1e3998984d6"
ATLAS = STUDY/"recording-atlas-20261229-v02"
HISTORY = DATA/"imaging-top-neuron-history-20261229-v1"
GROUPS = {"Single plane":"single", "15 planes top":"top", "15 planes bottom":"bottom",
          "15 planes CA8":"ca8", "4 planes JC":"jc"}
TITLES = {"single":"Single plane", "top":"15 planes · top", "bottom":"15 planes · bottom",
          "ca8":"15 planes · CA8", "jc":"4 planes · JC"}


def style():
    ref = reference("1:DE", Snapshot([]))
    for k in ("svg","freeze","legend"):
        assert ph(Path(ref[k]["path"])) == ref[k]["sha256"]
    profile = load_presentation_profile("nature-main")
    theme = apply_theme(profile=profile)
    return ref, theme


def display(image):
    blurred = ndimage.gaussian_filter(image, 1)
    return np.arcsinh(np.clip(blurred-90, 0, 460)/46)/np.arcsinh(10)


def merge(x, y):
    return np.stack((y, x, y), axis=-1)


def plate(mode, preview=False):
    """Display equal-sized common crops. Rotate every field together to fit the page."""
    verify(OUT, PIN)
    refs, theme = style()
    values = np.load(OUT/"display.npz")
    visits, pairs = rows(OUT/"visits.csv"), rows(OUT/"pairs.csv")
    f = [display(x) for x in values["mean"]]
    a = [display(x) for x in values["ref"]]
    assert [int(r["visit"]) for r in visits[::2]] == list(ORDER)
    mpl.rcParams.update({"savefig.bbox":None, "font.family":"Arial"})
    mpl.rcParams["figure.constrained_layout.use"] = False
    # Physical page geometry in points, sized for single-screen and full-resolution reading.
    width = 560
    pad, gap, left = 9, 4, 66
    panels = []
    if mode == "comparison":
        columns = ["Anatomy  ·  pass 1","Pass 1","Pass 2","Anatomy  ·  pass 2"]
        for i in range(0,8,2):
            u,v = visits[i:i+2]
            label = (f'Visit {u["visit"]}', f'{int(u["planned_um"]):+d} µm', f'XY r = {float(pairs[i//2]["best_xy"]):.2f}')
            panels.append((label, [a[i],f[i],f[i+1],a[i+1]], [
                f'Slice {u["best"]}', f'CS {u["cs1"]} + {u["cs2"]}',
                f'CS {v["cs1"]} + {v["cs2"]}', f'Slice {v["best"]}']))
        footer = "Same contrast and field size throughout.   Stack indices start at zero.   XY r compares functional images after translation."
    elif mode == "fields":
        from scripts.reviews.imaging_visit_comparison import sources
        _, _, means, _ = sources()
        columns = ["Pass 1  ·  first cue", "Pass 1  ·  second cue", "Pass 2  ·  first cue", "Pass 2  ·  second cue"]
        for i in range(0,8,2):
            u,v = visits[i:i+2]
            ids = [int(q[c]) for q in (u,v) for c in ("cs1","cs2")]
            panels.append(((f'Visit {u["visit"]}',f'{int(u["planned_um"]):+d} µm',""), [display(means[k]) for k in ids],
                           [f'CS {j}' for j in ids]))
        footer = "Complete unregistered fields, one per cue.   Each image averages the clear pages only.   The same contrast is used throughout."
    elif mode == "overlap":
        columns = ["Visit 2", "Visit 11", "Overlay", "Anatomy"]
        for i,j in [(2,4),(3,5)]:
            label = (f'Pass {i-1}',f'Slice {visits[i]["best"]}',f'XY r = {float(pairs[i+2]["best_xy"]):.2f}')
            panels.append((label, [f[i],f[j],merge(f[i],f[j]),a[i]],
                           ["+5 µm", "+10 µm","Green 2  ·  magenta 11",f'Slice {visits[i]["best"]}']))
        footer = "White indicates overlapping signal after registration to the stack.   Coloured edges show differences in position or intensity."
    else:
        columns = ["Pass 1", "Pass 2", "Overlay"]
        for i in range(0,8,2):
            u,v = visits[i:i+2]
            label = (f'Visit {u["visit"]}',f'{int(u["planned_um"]):+d} µm',f'XY r = {float(pairs[i//2]["best_xy"]):.2f}')
            panels.append((label, [f[i],f[i+1],merge(f[i],f[i+1])],
                           [f'Slice {u["best"]}', f'Slice {v["best"]}',"Green 1  ·  magenta 2"]))
        footer = "Both passes use anatomical coordinates.   White indicates overlapping fluorescence.   Colour differences alone cannot identify cells."
    w = (width-left-pad-gap*(len(columns)-1))/len(columns)
    h = w*(350/614 if mode=="fields" else 230/494)
    height = 22+(h+16)*len(panels)+14
    fig = plt.figure(figsize=(width/72,height/72), facecolor="white")
    def label(x,y,s,weight="normal",size=7,align="center",color="black"):
        fig.text(x/width, 1-y/height, s, ha=align, va="center", fontsize=size, weight=weight, color=color)
    for j,title in enumerate(columns):
        label(left+(w+gap)*j+w/2,11,title,"bold",8)
    for i,(header,pics,tags) in enumerate(panels):
        top = 21+i*(h+16)
        label(pad, top+h/2-9,header[0],"bold",8, "left")
        label(pad, top+h/2+1,header[1],align="left")
        label(pad, top+h/2+11,header[2],align="left",color=theme.qualitative_colors[3])
        for j,(pic,tag) in enumerate(zip(pics,tags)):
            x = left+j*(w+gap)
            ax = fig.add_axes((x/width, 1-(top+h)/height, w/width, h/height))
            ax.imshow(np.rot90(pic),cmap="gray",vmin=0,vmax=1,interpolation="nearest",aspect="auto")
            ax.set_axis_off()
            label(x+w/2,top+h+6,tag)
    label(pad,height-7,footer,align="left",size=6.6,color="#393939")
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=154 if preview else 320)
    plt.close(fig)
    raw = buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        dims = list(im.size)
        im.verify()
    return raw, dict(reference=refs, pixels=dims, width_pt=width, height_pt=height)



def fmt(v, n=2):
    if v in ("", None):
        return "—"
    try:
        x = float(v)
        return str(int(x)) if x.is_integer() else f"{x:.{n}f}"
    except ValueError:
        return v


def safe(v):
    return str(v or "—").replace("|", r"\|").replace("\n", " / ").replace("\r", "")


def grid(labels, lines):
    def row(line):
        return "| " + " | ".join(safe(str(x) if x is not None else "") for x in line) + " |"
    return "\n".join([row(labels), row(["---"]*len(labels)), *map(row, lines)])


def href(label, path, start):
    return f"[{label}](<{Path(os.path.relpath(path, start)).as_posix()}>)"


def path_link(path):
    if not path:
        return "—"
    def part(p):
        return f"[{Path(p).name}](<{Path(p).as_posix()}>)"
    return " · ".join(part(x) for x in path.splitlines())


def by(records, column):
    grouped = defaultdict(list)
    for r in records:
        grouped[r[column]].append(r)
    return grouped


def table(name):
    return rows(CAT/("imaging-"+name+".tsv"))


def observations():
    verify(OUT, PIN)
    verify(PILOT, PILOT_SHA)
    verified = verify(CAT, CAT_SHA)
    sources = {}
    for k, (name,pin) in verified["inputs"].items():
        if k != "catalog":
            verify(DATA/name,pin)
        sources[k] = DATA/name
    verify(HISTORY, "315e7c7599223f86262c970a80cd3dcccca82e8c7eb9610c533476aa37b6e000")
    assert read(HISTORY/"manifest.json")["execution"]["windows_checked"] == 540
    assert read(sources["top"]/"manifest.json")["execution"]["returncode"] == 0
    assert ph(STUDY/"manifest.json") == "d1dc7ca09addb74ddbd500f9e127ef1967ad9cd3518b0c9bf0cd93ec746e81fe"
    return sources


def numeric_log(path, hashes):
    if not path or not path.is_file():
        return []
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    result = []
    for line, text in enumerate(raw.decode("utf-8-sig").splitlines(),1):
        p = text.split("\t")
        if len(p)==3 and p[0].isdigit() and p[1].isdigit():
            result.append((line, int(p[0]), int(p[1]), p[2]))
    return result


def controller(s, group, full, hashes):
    root = Path(s["Acquisition folder"])
    drift = root/"Drift correction log.txt"
    plane = root/"Where is the plane.txt"
    obs = numeric_log(plane, hashes)
    moves = numeric_log(drift, hashes)
    lines = ["## Online depth estimates", ""]
    if not obs and not moves:
        return "## Online depth estimates\n\nNo numeric plane or correction rows were recovered from this folder. This cannot establish a stationary plane."
    coherent = bool(obs and moves) and [r[1:3] for r in obs] == [r[1:3] for r in moves[-len(obs):]]
    comments = []
    if not coherent:
        comments.append("The two logs do not establish a matching series. Keep both sets of rows separate.")
    if len(moves)>len(obs):
        comments.append("The drift file has additional rows. The controller could append a drift file while replacing its plane file. Earlier rows may belong to another attempt.")
    if coherent:
        comments.append(f"All {len(obs)} plane rows agree with the tail of the correction log on page count and bin.")
    if any(t[1] > int(full["TIFF pages"] or 0) for t in obs+moves):
        comments.append("Some counts exceed the surveyed TIFF length. They cannot be treated as valid page assignments.")
    lines.append(" ".join(comments))
    lines += ["", "A count describes the growing TIFF when the software checked it. The bin is an online image estimate. A Z entry is a request in the file’s native units. The XY text is preserved verbatim because controller versions can report two row maxima instead of a 2D peak.", ""]
    if obs:
        lines += [path_link(str(plane)), "", grid(["Line","TIFF count","Bin","XY as logged"], obs), ""]
    if moves:
        lines += [path_link(str(drift)), "", grid(["Line","TIFF count","Bin","Z as logged"], moves)]
    return "\n".join(lines)


def notebooks(entries):
    if not entries:
        return "## Notebook evidence\n\nNo entry with this recording label was found in the two surveyed books."
    lines = ["## Notebook evidence", "", "Entries are transcribed by recording label. Repeated entries, blank fields and possible column shifts remain unresolved. Check the original sheet before using them to relabel an acquisition.", ""]
    for r in entries:
        lines.extend([f"**{r['Book']}** · {r['Sheet']} · row {r['Row']}", "",
                      grid(["Recorded field","Value"],[(k,v) for k,v in r.items() if k not in ("Recording","Book","Sheet","Row") and v]), ""])
    return "\n".join(lines)


def files_section(s):
    fields = ("Acquisition folder","Green TIFF","Feedback","Stimulus log","Camera","Tracking",
              "Plane log","Settings image","Controller image","Settings XML","Anatomical files",
              "Unpaired log candidate","Overlap with")
    links = [(k,path_link(s[k])) for k in fields if s.get(k)]
    extra = []
    for field in ("XML points to","Other TIFFs","Separate behavior key"):
        if s.get(field):
            extra.append(f"- {field} · " + " · ".join("⟨"+v+"⟩" for v in s[field].splitlines()))
    return "## Original files\n\n"+grid(["Source","Recorded location"], links)+"\n\n"+"\n".join(extra)


def timing(r,t,cues,folder):
    drift = t["Drift (ms/h)"]
    n, m = t["US logged"], t["US in fit"]
    if drift:
        detail = (f"The PMT fit uses **{m} of {n} reinforcement events** across {fmt(t['Fit span (h)'])} h. "
                  f"Relative drift is **{fmt(drift)} ms/h**. A negative slope places the midpoint of blanking progressively earlier relative to logged pulses.")
    else:
        detail = "No supported drift estimate is available. Preserve the reason below and keep uncertainty open."
    if r["Imaging group"]=="Single plane":
        detail += " This is a historical drift result. The original bundle has no structured execution status."
    if r["Imaging group"]=="4 planes JC":
        detail += " This earlier review is retained for reference. Further JC analysis remains deferred."
    lines = ["## Acquisition and clock", "", detail, "",
             grid(["Measure","Value"],[
                 ("Green raster and stored pages",f"{r['Width (px)']} × {r['Height (px)']} px · {r['TIFF pages']} pages"),
                 ("Measured raster period (ms)",fmt(t["Period (ms)"],3)),
                 ("XML role",r["XML role"]), ("Behavior check",r["Behavior check"]),
                 ("Logged cues / reinforcements",f"{fmt(r['CS logged'])} / {fmt(r['US logged'])}"),
                 ("Timing status",t["Timing evidence"]), ("Startup peak (ms)",fmt(t["Peak (ms)"])),
                 ("First regular return (ms)",fmt(t["First regular return (ms)"])),
                 ("First regular return page · galvo / PMT",f"{fmt(t['Galvo page'])} / {fmt(t['PMT page'])}"),
                 ("Regular returns",fmt(t["Regular returns"])),
                 ("Signed page balance / basis",f"{fmt(t['Pages after last return'])} / {fmt(t['Balance based on'])}"),
                 ("Later MAE · linear / constant (ms)",f"{fmt(t['Later linear MAE (ms)'])} / {fmt(t['Later constant MAE (ms)'])}"),
                 ("Largest absolute residual (ms)",fmt(t["Peak residual (ms)"])),
                 ("Camera rate (Hz)",fmt(t["Capture rate (Hz)"],4)),
                 ("Camera / tracking / grid rows"," / ".join(fmt(t[k]) for k in ("Camera rows","Tracking rows","Grid rows"))),
                 ("Cues assessed / clear pages",f"{fmt(t['CS assessed'])} / {fmt(t['Clear pages'])}")]), ""]
    if t["Galvo page"] and t["PMT page"]:
        message = ("agree" if t["Galvo page"]==t["PMT page"] else "disagree")
        lines.append(f"The two page candidates {message}. Neither establishes absolute exposure time. The page balance counts stored positions after the last regular return under the listed basis. A negative value alone cannot locate a missing image.")
    if t["Rate evidence"]:
        links = [href(k,DATA/t[k]/"manifest.json",folder) for k in ("Rate evidence","Startup evidence","Pilot evidence") if t[k]]
        lines += ["", " · ".join(links)]
    if cues:
        lines += ["", "### Whole-cue support", "",
                  "The two provisional origins must both contain a whole page. Clear pages also avoid the PMT darkness mask. These values do not establish anatomical position.", "",
                  grid(["CS","Stimulus line","Common","Dark","Clear","Status"],
                       [(x["CS"],x["source_line"],fmt(x.get("common_n",x.get("common"))),
                         fmt(x.get("dark_n",x.get("dark"))),fmt(x.get("clear_n",x.get("clear"))),
                         x.get("status") or ("invalid" if x.get("valid")=="False" else "conditional")) for x in cues])]
    return "\n".join(lines)


def protocol(r,p):
    lines = ["## Protocol and recorded events", ""]
    if p["Log match"]=="unpaired stem":
        lines.append("Behavior and imaging have different stems. No timing, event schedule or visit order transfers from the separate behavior record.")
    elif p["Log match"]!="candidate":
        lines.append("No tested template meets the timing check. Any nearest file is a comparison lead only. No planned depth series has been assigned.")
    else:
        lines.append(f"The interval check returned {p['Candidates']} candidate file(s). The smallest mean absolute interval error was {fmt(p['Mean interval error (ms)'],3)} ms. A close match cannot establish the exact loaded file or achieved depth.")
    if p["Prefix only"]=="True":
        lines.append("Only the logged prefix is listed. Later positions in the template have no matching recorded cues here.")
    if p["Best file for comparison"]:
        lines += ["", "Closest file · "+path_link(p["Best file for comparison"])]
    lines += ["",grid(["Evidence","Value"],[("Survey template IDs",p["Template IDs"]),
              ("Planned positions / step (µm)",f"{fmt(p['Planned positions'])} / {fmt(p['Nominal step (µm)'])}"),
              ("Cues with US near −1 / +3 / +10 s from cue end",
               " / ".join(fmt(p[k]) for k in ("CS with US near −1 s","CS with US near +3 s","CS with US near +10 s")))])]
    if p["Planned relative depth by CS (µm)"] and r["CS logged"]:
        z = [int(x) for x in p["Planned relative depth by CS (µm)"].split(",")][:int(r["CS logged"])]
        assert len(z)==int(r["CS logged"])
        groups = []
        first = 0
        for j in range(1,len(z)+1):
            if j==len(z) or z[j]!=z[first]:
                groups.append((str(j) if j==first+1 else f"{first+1}–{j}",f"{z[first]:+d}"))
                first=j
        lines += ["", "Consecutive cues at each nominal offset are combined below. Absolute anatomical orientation is unknown.", "",
                  grid(["CS","Planned relative Z (µm)"], groups)]
    return "\n".join(lines)


def top_evidence(k, ev, folder):
    top = ev["sources"]["top"]
    summary, = ev["top_summary"][k]
    visits = ev["visits"][k]
    paired = [r for r in visits if int(r["block"])]
    assert len(paired)==int(summary["n_visits"])
    assert sum(r["supported"]=="True" for r in paired)==int(summary["n_consistent"])
    lines = ["## Image evidence by cue", "",
        f"Of {len(paired)} cues in the two visit blocks, {summary['n_valid']} have a valid six-page sample and {summary['n_consistent']} pass the exploratory checks. The table retains reference cues and failed checks. Slices refer to this fish’s **binned and filtered** stack. The wide search permits more lateral displacement.",
        "",grid(["CS","Stimulus line","Pass","Slot","Pages","Planned µm","Bin","Wide","Image check"],
        [(r["CS"],r["source_line"],r["block"] if int(r["block"]) else "ref",r["slot"],
          r["page_first"]+"–"+r["page_last"],fmt(r["planned_relative_um"]),fmt(r["estimated_stack_index"]),
          fmt(r["wide_stack_index"]),r["status"]) for r in visits]),"",
        "### Image recurrence", "", "The independent comparison asks whether a second cue or later visit most resembles its intended pair. A match does not establish cell identity.", "",
        grid(["Comparison","Matches","Tested"], [(label,summary[k+"_correct"],summary[k+"_n"])
             for k,label in (("first_pair","First pass pairs"),("second_pair","Second pass pairs"),("repeat","Between passes"))]),"",
        " · ".join(href(name,top/name,folder) for name in ("visits.csv","visit-summary.csv","bounded-repeats.csv","controller-rows.csv"))]
    old = ev["archive"][k]
    if old:
        mismatches = [r for r in old if r["first_code_correct"]!="True"]
        lines += ["","### Historical trial objects","",
                  f"{sum(x['target_seen']=='True' for x in old)} of {len(old)} archived windows contain the intended cue. In {len(mismatches)} windows the first visible cue code differs from the target.",
                  "",href("Historical windows",HISTORY/"trial-windows.csv",folder)]
        for x in mismatches:
            lines.append(f"Target CS {x['target_CS']} has saved starts {x['all_saved_CS_beg']}. Identify the target by cue ID before using the window.")
    if k=="20240910_03":
        depth = rows(HISTORY/"depth-comparison.csv")
        assert len(depth)==30 and all(x["recording"]==k for x in depth)
        change = [int(x["archived_later"])-int(x["archived_early"]) for x in depth]
        assert all(delta == -int(x["archived_early_minus_later"]) for delta,x in zip(change,depth))
        lines += ["","### Archived revisit depths","",
                  f"The {len(depth)} comparisons in the archived depth analysis have later minus earlier shifts of {min(change)} to {max(change)} stack indices (median {np.median(change):g}). The old plot used the opposite subtraction order. Keep the archived index separate from the binned review index. This file supplies depth estimates only.",
                  "",href("Earlier and later archived indices",HISTORY/"depth-comparison.csv",folder)]
    return "\n".join(lines)


def ca8_pilot(folder):
    visits = rows(PILOT/"visits.csv")
    cue = rows(PILOT/"cue-depths.csv")
    parts = ["## Plane reconstruction", "",
        "The matching protocol 7 template specifies 31 nonzero scheduled changes. All 31 have a local image change in the expected direction. Two sweeps present 15 nominal positions in the same order. Position IDs are zero-based in the generator. Slot numbers here run from 1 to 15. Reference cues are CS 1–4 and 35–44.",
        "",grid(["Slot","Z (µm)","CS first","Slices","CS second","Slices","Shift","Archive"],
        [(r["slot"],r["planned_um"],r["pass1_cs"],r["pass1_first"]+", "+r["pass1_second"],
          r["pass2_cs"],r["pass2_first"]+", "+r["pass2_second"],r["shift_slices"],r["archive"]) for r in visits]), "",
        "The signed shift compares second and first pair means. Slice indices start at zero in the saved 88-slice reference. The 95 raw files contain five repeats each. The 88 saved planes equal the means at raw indices 3–90. The 28 online bins are median-filtered averages of triples. Bin b centers on saved slice 3b + 1.", "",
        "### What the controller did", "",
        "Revision 4cefa24 names this fish. In the 79 preceding images it looked for a stable run of 42 and averaged the inner 40. It matched that average to the binned stack and requested 3 × (bin − 13) µm, limited to ±5 µm. The exact replay reproduces all 39 logged bins and XY entries. Sixteen checks requested movement. Read the logged values as pre-correction estimates.",
        "", "The old reader starts six bytes before the TIFF strip. Starting at the correct byte changes five estimates. At count 13,180 the previous winner confines the search to bins 13–23. The restricted choice is 14 and the full-search choice is 11, implying opposite corrections. Counts need not be dispatch times. During the second correction period the strongest changes follow the logged counts by 13–78 pages.",
        "", "### Saved analysis and exceptions", "",
        "All 60 archived trial groups agree with the positional rule. The March dictionary variant would retain 45 in the wrong slots. The historical depth array assigns index 61 to 20 trials. Registering the archived templates independently restores the direction of all 14 adjacent transitions in each sweep. The creator of the old HDF5 is unverified.",
        "", "Flag CS 37 and CS 39 at candidate pages 13,339 and 13,904. CS 39 has a larger early/late difference. The imaging XML points to fish 02 anatomy. Use the locally verified TIFF and reference files.", "",
        " · ".join(href(name,PILOT/name,folder) for name in ("summary.json","protocol.csv","anatomy.csv","archive.csv","drift-replay.csv","scheduled-steps.csv","movie-blocks.csv")), "",
        "### Cue-level depth evidence", "", "The previous visit review used early and late triplets. The [four-visit comparison](#four-visits-compared-with-anatomy) tests a different method. Keep the estimates separate.", "",
        grid(["CS","Slot","Planned µm","Early","Late","Saved index","Archive","Image check"],
             [(r["cs"],r["slot"] or "ref",r["planned_um"],r["early"],r["late"],r["stack_index"],r["archived_index"],r["evidence"]) for r in cue])]
    return "\n".join(parts)


def prior_depths(ids):
    raw = {r["cs"]:int(r["all_clear_raw_index"]) for r in rows(PILOT/"cue-depths.csv") if r["cs"] in ids}
    saved = {r["cs"]:int(r["alternate"]) for r in rows(OUT/"cues.csv")}
    assert all(raw[k]-3 == saved[k] for k in ids)
    return " and ".join(str(raw[k]) for k in ids), " and ".join(str(saved[k]) for k in ids)


def comparison(folder):
    full_raw, full_saved = prior_depths(["49","50"])
    visits, pairs = rows(OUT/"visits.csv"), rows(OUT/"pairs.csv")
    return "\n".join(["## Four visits compared with anatomy","",
        "![Two passes and the matched stack slices](images/comparison.png)", "",
        "Both passes use the same anatomical coordinate system. The middle images are the two-cue means. Each outside reference is the highest-scoring saved slice for the adjacent pass. All images share a display scale and a central crop.",
        "",grid(["Visit","Pass","Cues","Clear pages","Previous slices","Joint slice","Raw file","Stack r"],
            [(r["visit"],r["sweep"],r["cs1"]+", "+r["cs2"],r["clear1"]+" + "+r["clear2"],
              r["prior1"]+", "+r["prior2"],r["best"],r["raw"],fmt(r["peak"],3)) for r in visits]),"",
        "### Lateral movement and depth", "",
        grid(["Comparison","No XY shift","Best XY","Δy / Δx (px)","Stack aligned","Earlier rank / 15"],
            [(f"Visit {a['visit_a']}" if a["visit_a"]==a["visit_b"] else f"2 vs 11 · pass {a['pass_a']}",
              fmt(a["zero_xy"],3),fmt(a["best_xy"],3),a["dy"]+" / "+a["dx"],
              fmt(a["aligned_to_stack"],3),a["previous_rank"]) for a in pairs]),
        "", "![Two passes overlaid in stack coordinates](images/between.png)", "",
        "- **Visit 1** has the strongest repeat. Lateral translation recovers much of the similarity. The stack match still shifts from 60 to 63. CS 45 had a method-sensitive estimate in the earlier check.",
        "- **Visits 2 and 11** are more similar to one another within each pass than either is to its own later visit. Their different nominal offsets give the same best slice in each pass. The previous all-slot comparison preferred slot 13 for both. Preserve separate event identities.",
        f"- **Visit 3** has sparse signal in the shared field. Its second-pass stack match is weaker. Index 77 here differs from the earlier 80 and 78. For CS 49 and 50 the earlier analysis using all clear pages found raw indices {full_raw}, equivalent to saved slices {full_saved}. The broad direction survives, while the exact section remains uncertain.",
        "", "![Visit 2 against visit 11](images/overlap.png)", "",
        "### Original field of view", "",
        "![All sixteen cue means before alignment](images/fields.png)", "",
        "These full fields retain the outer structures lost in the common registration crop. They are cue averages with the same display adjustment, before XY translation. Green and magenta in the overlays distinguish views, not fluorophores.",
        "", "### How to interpret the comparison","",
        "One animal and four deliberately selected visits. All clear pages are shared by the two provisional origins and avoid detected PMT darkness. Each cue contributes one mean, so unequal page counts do not give one cue greater weight. We compare each cue to all 88 saved slices with a fixed 494 × 230 pixel central target and valid integer translations up to 60 pixels in each direction. The two cues share a winning slice but can have different translations. No rotation or deformation enters the fit.",
        "", "Registration caps each mean at its 99.5th percentile and subtracts a Gaussian blur of 14 pixels from one of 2 pixels. The displayed images use the uncapped means. For display only we rotate all fields together 90° counterclockwise, apply Gaussian smoothing with σ = 1 pixel and the same asinh stretch from 90 to 550 counts with scale 46. Brightness cannot be interpreted as a response measure.",
        "", "XY r is a separate best-translation comparison of the two functional pair means before alignment to anatomy. Δy and Δx give the second image’s sampling offsets in original pixels. Stack-aligned r uses the images registered independently to their winning reference slices. White in overlays means overlapping intensity. Similarity scores are optimized on the same images and cannot establish cell identity. The earlier rank uses the original pooled-image method across all 15 slots.",
        "", " · ".join(href(name,OUT/name,folder) for name in ("visits.csv","pairs.csv","cues.csv","scores.csv","windows.csv","manifest.json"))])


LEGACY = {
    "single": "The older single-plane join also used cue IDs as positions in a shortened vector. Its fallback could return the full sequence. Use logged IDs directly. The PMT comparison concerns relative drift. It cannot identify the first stored image by counting extra peaks.",
    "top": "The positional joins selected CS 5–34 and 45–74. Indexing the selected list by position differs from looking up offsets as cue IDs in the March rewrite. Check every retained ID. The image review searches a binned stack. A visit number is neither a bin nor an anatomical label.",
    "bottom": "The 15-plane joins used pairs within two sweeps. The March dictionary variant confuses offsets with cue IDs. Reconstruct the local protocol before assigning slots. Page balance uses the PMT proposal here. Timing support alone cannot assign tissue depth.",
    "ca8": "Older CA8 settings can point to the top folder, duplicate a condition key or assume 70 CS and 71 US. Keep measured counts. The older joins group positions in a selected list. The March variant instead uses those offsets as literal cue IDs. Only the archived pilot has been checked against this distinction here.",
    "jc": "The four-plane legacy selector includes an empty range and repeated IDs. The eight ranges give 90 entries with 80 distinct IDs. A dictionary would collapse repetitions. Keep the group deferred. Do not assign the 15-plane schedule to these recordings.",
}
NEXT = {"single":"Keep the first-image convention provisional until an independent exposure marker is available.",
        "top":"Compare supported visits against their wider-search matches before linking repeated anatomy.",
        "bottom":"Verify this acquisition’s anatomy and controller variant before matching the two sweeps.",
        "ca8":"Check this fish’s reference stack and actual movie before transferring any visit assignments.",
        "jc":"Preserve the historical observations. Resume only if the author reopens JC."}


def main_page(r,s,folder,ev,hashes):
    k, key = r["Recording"], r["Fish key"]
    g = GROUPS[r["Imaging group"]]
    t,p = ev["timing"][key][0], ev["protocols"][key][0]
    assert key==s["Fish key"] and t["Recording"]==p["Recording"]==k
    rec = ev["fish"][key][0]
    question = r["Open concerns"] or "No additional conflict recorded in this inventory. Absolute exposure timing remains provisional."
    status = "Deferred" if g=="jc" else "Individual image review" if k==REC else "Sampled anatomical review" if g=="top" else "Clock and source review"
    if not t["Drift (ms/h)"] and g!="jc":
        status = "Timing unresolved"
    links = "[Experiment](study.md) · [All recordings](../study.md) · [Legacy versions](../methods.md)"
    if k==REC:
        links += " · [Images](#four-visits-compared-with-anatomy)"
    out = [f"# {k} · {TITLES[g]}",links, f"**{status}** · {r['Condition ID']} · {r['Setup']} · {r['Reporter in folder']} · {fmt(r['Age (dpf)'])} dpf",
           f"Full inventory key · \u0060{key}\u0060", f"**Review notes.** {question}","## Identity and assignment",
           grid(["Field","Evidence"],[("Experiment",r["Folder"]),("Acquisition stem",r["Imaging stem"]),
                ("Catalog link",r["Catalog match"]),("Original label",rec["Assigned filename condition"]),
                ("Intended protocol",rec["Intended protocol"]),("Observed protocol",rec["Observed protocol by block"]),
                ("Log verification",rec["Verification"]),("Recorded discard status",rec["Discarded"]),
                ("Inventory notes",rec["Notes and conflicts"])]),
           "## Legacy comparison",LEGACY[g], protocol(r,p)]
    if k==REC:
        out.append(comparison(folder))
    out.append(timing(r,t,ev["coverage"][k],folder))
    if g=="top":
        out.append(top_evidence(k, ev, folder))
    elif k==REC:
        out.append(ca8_pilot(folder))
    elif g in ("ca8","bottom"):
        out.append("## Plane evidence\n\nNo image-derived visit sequence is assigned in this review. A candidate command sequence or a controller bin alone cannot establish the plane visible during a cue.")
    if g in ("top","bottom","ca8"):
        out.append(controller(s,g,r,hashes))
    if g=="single":
        raw = read(ev["sources"]["single"]/"drift.json")[str(int(k[-2:]))]
        out.append("## PMT record\n\n"+grid(["Check","Result"],[("Unmatched reinforcement IDs",str(raw["unmatched_US"])),
                  ("Detected dark intervals",str(raw["detected_count"])),("Unmatched darkness",str(raw["unmatched_dark"])),
                  ("Mean absolute residual (ms)",fmt(raw["mean_abs_residual_ms"]))]))
    if s.get("Unpaired log candidate"):
        out.append("See the [separate behavior record](20241022_02-behavior.md).")
    others = ev["other"].get(k)
    if others:
        out.append("Other source with this label · "+href("surveyed separately",ATLAS/"sources"/(k+".md"),folder))
    out += [notebooks(ev["notes"][k]),files_section(s),
            "## Next check", NEXT[g] if k!=REC else "Carry forward the two-pass order and preserve ambiguous tissue matches. Compare local landmarks and stable cells before merging any visit identities.",
            " · ".join(href(name,CAT/name,folder) for name in ("imaging-records.tsv","imaging-protocols.tsv","imaging-timing.tsv","imaging-sources.tsv"))]
    return "\n\n".join(out)


def method_page():
    folder = ATLAS
    plan = ROOT/"Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md"
    return "\n\n".join(["# Reading the imaging records", "[Atlas](study.md) · "+href("Plan 11",plan,folder)+" · "+href("Legacy code inventory",STUDY/"source/index.md",folder)+" · "+href("Acquisition walkthrough",STUDY/"acquisition.md",folder),
    "## What each record establishes",
    "1. Match the entire imaging folder and stimulus path to the inventory. Keep aliases, unpaired logs and notebook labels separate. The experiment is defined by the folder. Condition, reporter and raster are attributes.\n"
    "2. Read stimulus times from the recorded behavior events. CS denotes the cue and US the reinforcement. A close protocol match suggests a command sequence. Negative instructions can change position or turn drift correction on and off. Their waits still contribute to timing.\n"
    "3. Read the measured scan period and regular galvo train. A startup peak is provisionally the image beginning. The first regular return may occur several images later. Compare PMT blanking to logged US pulses to estimate relative drift. Lower prediction error with a linear fit supports a rate difference. Adjacent page assignments can remain plausible.\n"
    "4. Preserve uncertainty when selecting complete pages. Whole-cue support is conditional on recorded time coverage and PMT masking. No estimate here determines the alignment of a single bout. Missing measurements appear as an em dash.\n"
    "5. Distinguish the schedule, pre-correction estimates, correction requests and similarities to a stack. None supplies continuous stage readback. A repeated nominal depth does not establish matching neurons. Use signed offsets and stack indices only.\n"
    "6. Retain the original condition and historical discard fields. An open concern is a review flag. It never removes a fish.",
    "## Which versions matter",
    grid(["Source","Relevant behavior","How to use it"],[
        ("February behavior settings and retained copy","The CA8 case points to the top folder, repeats the Delay key and assumes 70 CS and 71 US.","Use the verified source folder and recorded event counts."),
        ("Imaging notebook I39 and Sync matrix I45","Earlier code selected cues by position. The notebook and later scripts used different trial windows.","Check both the cue identity and the extraction window."),
        ("I13 and January I14","The selected CS list is 5–34 followed by 45–74. Zero-based slot p reads positions 2p, 2p+1, 2p+30 and 2p+31.","Treat this as a testable grouping. Preserve missing positions."),
        ("March I14","Looks up the same offsets as literal dictionary keys. On complete 15-plane data this would keep 45 of 60 and misassign them.","The archived pilot follows the earlier grouping. Dates alone cannot identify the executable."),
        ("Motion I15, I16 and I77","Match templates with sliding correlations, then constrain later searches using the first pair.","A poor initial estimate may propagate."),
        ("Motion I17, I78 and I81","Attempts flattened correlation on differently cropped images. Allocates the number of trials from slot zero.","Check vector lengths and unequal trial counts before using any output."),
        ("2Photon 4cefa24","Names the CA8 pilot. Matches an average to 28 bins, then requests a limited correction. Its XY pair comes from maxima in two rows and its TIFF offset is six bytes early.","Reproduces the online estimates for one fish. Keep the TIFF tag address for new measurements."),
        ("Other 2Photon variants","Random order, first-image and geometric references, spacing and timing settings differ.","Verify the settings independently for every acquisition.")]),
    "## Scope by experiment",
    *[f"**{TITLES[k]}.** {v}" for k,v in LEGACY.items()],
    "## Evidence and limits",
    "The atlas reads authenticated run snapshots. It does not reprocess all movies. Top records include existing sampled six-page checks against binned anatomy, which differ from the 88-slice CA8 pilot review. Online logs retain their original line numbers, including earlier attempts when available. The field called bin identifies the logged index, without assuming that all rigs used identical binning. Notebook entries match on label only.",
    " · ".join([href("History",STUDY/"history.md",folder),href("Code comparison",STUDY/"synchronization.md",folder),
                 href("Source survey",DATA/"imaging-raw-settings-20261229-v1/manifest.json",folder),
                 href("Input inventory",CAT/"manifest.json",folder),href("Pilot reconstruction",PILOT/"manifest.json",folder),
                 href("Four-visit analysis",OUT/"manifest.json",folder)]),
    "Generated records are versioned. Keep manual notes with their source version. Refresh from the latest verified inventory and compare changes before updating the catalog links."])


def prepare():
    sources = observations()
    coverage = defaultdict(list)
    for k in ("origin","coverage","bottom","CA8"):
        for r in rows(sources[k]/"cue-coverage.csv"):
            coverage[r.get("recording") or "20240910_03"].append(r)
    ev = dict(sources=sources, coverage=coverage, fish=by(rows(CAT/"fish-catalogue.tsv"),"Fish key"),
              notes=by(table("notebooks"),"Recording"), timing=by(table("timing"),"Fish key"),
              protocols=by(table("protocols"),"Fish key"), visits=by(rows(sources["top"]/"visits.csv"),"recording"),
              top_summary=by(rows(sources["top"]/"visit-summary.csv"),"recording"),
              archive=by(rows(HISTORY/"trial-windows.csv"),"recording"))
    all_sources = table("sources")
    main = {s["Recording"]:s for s in all_sources if s["Source scope"]=="Main"}
    other = by([s for s in all_sources if s["Source scope"]!="Main"],"Recording")
    assert len(main)==80 and len(other)==15 and len(all_sources)==95
    ev["other"] = other
    raw = {str(Path(x["imaging_folder"]).parent if Path(x["imaging_folder"]).name.lower()=="imaging"
               else Path(x["imaging_folder"])).lower():x for x in rows(sources["survey"]/"recordings.csv")}
    docs, hashes, index = {}, {}, []
    def add(rel, text, k, sector, scope, key, folder=""):
        assert rel not in docs
        docs[rel]=text
        index.append(dict(recording=k, group=sector, scope=scope, key=key, folder=folder, path=rel))
    records = table("records")
    grouped = by(records,"Imaging group")
    overview = []
    for group,g in GROUPS.items():
        subset = grouped[group]
        header, = [x for x in table("experiments") if x["Imaging group"]==group]
        assert int(header["Main folders"]) == len(subset)
        listing = []
        for r in subset:
            k = r["Recording"]
            s = main[k]
            folder = ATLAS/g
            page = main_page(r,s,folder,ev,hashes)
            add(f"{g}/{k}.md",page,k,group,"Main",r["Fish key"],s["Acquisition folder"])
            t, = ev["timing"][r["Fish key"]]
            listing.append((f"[{k}]({k}.md)",r["Condition ID"],fmt(r["CS logged"]),fmt(r["US logged"]),
                          fmt(r["TIFF pages"]),r["Protocol status"],t["Timing evidence"],fmt(t["Drift (ms/h)"]),
                          r["Open concerns"] or "—"))
        page = [f"# {TITLES[g]}","[All experiments](../study.md) · [Methods and code versions](../methods.md)",
                f"**{header['Work status']}** · {header['Source experiment']}",
                grid(["Inventory","Evidence"],[(k,header[k]) for k in ("Main folders","Matched logs","Full pilots","Original conditions","Raster sizes (px)")]),
                "## Legacy comparison",LEGACY[g],"## Recording index",
                grid(["Recording","Label","CS","US","Pages","Protocol","PMT review","ms/h","Concerns"],listing)]
        if g=="ca8":
            page += ["[Four-visit comparison](20241015_01.md#four-visits-compared-with-anatomy) · [Separate 2p-1 behavior record](20241022_02-behavior.md)"]
        if g=="jc":
            page += ["[Sidelined locations](../sources/study.md) retain their original status."]
        if g=="top":
            page += ["The image evidence covers both visit blocks plus the reference cues. Verify flags before transferring any historical label. [Additional source locations](../sources/study.md) include nine overlapping labels."]
        page += ["## Next check", NEXT[g]]
        docs[g+"/study.md"] = "\n\n".join(page)
        overview.append((f"[{TITLES[g]}]({g}/study.md)",len(subset),header["Matched logs"],
                         header["Original conditions"],header["Work status"]))
    listings = []
    for k, entries in other.items():
        s, = entries
        survey = raw[str(Path(s["Acquisition folder"])).lower()]
        assert survey["recording"] == k
        key = s["Fish key"]
        intro = ["# "+k+" · "+s["Source scope"],"[Other locations](study.md) · [Atlas](../study.md)",
                 "This is a surveyed location outside the main count. Its historical folder status does not settle eligibility."]
        if k in main:
            intro.append(f"[Main recording](../top/{k}.md) · Identical stem in the survey · {s['Identical stem']}. Do not transfer the main clock or registration automatically.")
        intro += [grid(["Field","Survey"],[("Key",key),("Catalog evidence",s["Catalog evidence"]),
                    ("Condition",survey["condition_label"]),("Reporter",survey["reporter_label"]),
                    ("Raster (px)",fmt(survey["width"])+" × "+fmt(survey["height"])),("Pages",survey["candidate_pages"]),
                    ("Plane rows",survey["plane_rows"]),("Matched stem",survey["matched_behavior_stem"]),
                    ("CS / US",fmt(survey["cs_logged"])+" / "+fmt(survey["us_logged"])),("XML role",survey["xml_path_role"])]),
                    "## Evidence limit","Preserve the recorded paths. No new timing, anatomical assignment or paper membership is inferred from this location.",
                    notebooks(ev["notes"][k]),files_section(s)]
        add(f"sources/{k}.md","\n\n".join(intro),k,s["Folder group"],s["Source scope"],key,s["Acquisition folder"])
        listings.append((f"[{k}]({k}.md)",s["Source scope"],s["Catalog evidence"],survey["candidate_pages"]))
    docs["sources/study.md"] = "\n\n".join(["# Additional imaging locations","[Atlas](../study.md)",
        "Separate main recordings from alternate locations, tests and sidelined sessions. Refer to the complete key in each record.",
        grid(["Label","Scope","Match","Pages"],listings)])
    held = main["20241022_02"]["Separate behavior key"]
    h, = ev["fish"][held]
    assert held != main["20241022_02"]["Fish key"]
    add("ca8/20241022_02-behavior.md","\n\n".join(["# 20241022_02 · separate behavior source",
        "[CA8](study.md) · [Imaging 2p-11](20241022_02.md)",
        "The behavior setup is 2p-1. The imaging stem names 2p-11. The shared label alone cannot resolve the discrepancy. No image timing was transferred.",
        grid(["Inventory field","Value"],[(n,h[n]) for n in ("Fish key","Condition ID","Setup","Age (dpf)","Genotype / strain","CS count by block","US count by block","Notes and conflicts")]),
        "## Recorded files",grid(["Type","Source"],[(n,path_link(h[n])) for n in ("Stimulus log paths","Camera paths","Tail paths")])]),
        "20241022_02","15 planes CA8","Separate behavior",held)
    unmatched = sorted(set(ev["notes"])-set(main)-set(other))
    listings = []
    for k in unmatched:
        entry=ev["notes"][k]
        add(f"notebooks/{k}.md",f"# {k} · notebook label\n\n[Unlinked records](study.md) · [Atlas](../study.md)\n\nNo matching recording label in the imaging survey. No inventory identity, clock or anatomical match assigned.\n\n"+notebooks(entry),
            k,"Notebook","Unlinked notes","")
        listings.append((f"[{k}]({k}.md)",len(entry),", ".join(sorted(set(r["Sheet"] for r in entry)))))
    docs["notebooks/study.md"] = "\n\n".join(["# Notebook labels without a surveyed acquisition","[Atlas](../study.md)",
        "Do not count these labels as additional fish or merge by date alone.",grid(["Label","Source rows","Sheet names"],listings),
        href("Transcribed notebook rows",CAT/"imaging-notebooks.tsv",ATLAS/"notebooks")])
    docs["methods.md"] = method_page()
    docs["study.md"] = "\n\n".join(["# Imaging experiments and recording notes",
        "[20241015_01 · visual comparison](ca8/20241015_01.md#four-visits-compared-with-anatomy) · [Methods and legacy versions](methods.md) · [Legacy source study](../study.md)",
        "## Main recordings", grid(["Experiment","Main folders","Matched logs","Original labels","Status"],overview),
        "The four active experiments contain 62 main recordings. JC retains 18 deferred records. Open an experiment to select a fish. Each entry separates the protocol, observed timing and available image evidence. Blank fields mean unknown or unassessed.",
        "## Other evidence",
        "- [15 additional locations](sources/study.md) include nine overlaps, four sidelined JC folders and two other sources.\n"
        "- [20241022_02 behavior](ca8/20241022_02-behavior.md) remains separate from the imaging key.\n"
        "- [36 unmatched notebook labels](notebooks/study.md) preserve 40 source rows without assigning more fish.",
        "## Four visits in the CA8 pilot",
        "![Two sweeps and the anatomical stack](ca8/images/comparison.png)",
        "Each row compares a signed command across both passes with its closest anatomical references. [Legend and evidence](ca8/20241015_01.md#four-visits-compared-with-anatomy). The four selected visits show variable spatial agreement across the two passes. No same-cell assignments were made.",
        href("Verified input catalog",CAT/"manifest.json",ATLAS)+" · "+href("Analysis and next checks",ROOT/"Plans/backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md",ATLAS)])
    assert len(index)==132 and len(unmatched)==36
    assert sum(len(ev["notes"][k]) for k in unmatched)==40
    folders = {r["Folder"] for r in records}
    expected = {key for key, (r,) in ev["fish"].items() if r["Imaging paths"] or r["Source experiment"] in folders}
    assert {r["key"] for r in index if r["key"]} == expected
    return docs, hashes, index


MODES = ("comparison", "overlap", "between", "fields")


def validate(docs, index):
    expected = set(docs) | {f"ca8/images/{m}.png" for m in MODES}
    assert len({r["key"] for r in index if r["key"]}) == 88
    assert len({r["folder"] for r in index if r["folder"]}) == 95
    visited, pending = set(), ["study.md"]
    external = set()
    while pending:
        rel = pending.pop()
        if rel in visited:
            continue
        visited.add(rel)
        for link in re.finditer(r"\]\((?:<([^>\n]+)>|([^)\n]+))\)",docs.get(rel,"")):
            path, _, anchor = (link[1] or link[2]).partition("#")
            if Path(path).is_absolute() or "://" in path:
                continue  # preserve acquisition and historical paths as captured
            target = Path(os.path.normpath((ATLAS/rel).parent/path)) if path else ATLAS/rel
            if target.is_relative_to(ATLAS):
                dest = target.relative_to(ATLAS).as_posix()
                assert dest in expected, (rel, dest)
                pending.append(dest)
                if anchor:
                    headings = [s.lstrip("# ").lower().replace(" ","-") for s in docs[dest].splitlines() if s.startswith("#")]
                    assert anchor in headings, (rel, dest, anchor)
            else:
                external.add(target)
    assert expected == visited, expected - visited
    missing = [str(x) for x in external if not x.exists()]
    assert not missing, missing[:5]
    return {"reachable":len(visited), "external_project_files":len(external)}


def run(check=False):
    import subprocess
    started = datetime.now(timezone.utc).isoformat()
    docs, hashes, index = prepare()
    checks = validate(docs, index)
    print(checks, flush=True)
    if check:
        return
    assert not ATLAS.exists()
    contents = {rel:(s.strip()+"\n").encode() for rel, s in docs.items()}
    figures = {}
    for mode in MODES:
        contents[f"ca8/images/{mode}.png"], figures[mode] = plate(mode)
    contents["directory.json"] = json.dumps(index, indent=2, ensure_ascii=False).encode()
    contents["source.py.txt"] = Path(__file__).read_bytes()
    ATLAS.mkdir()
    for rel, data in contents.items():
        p = ATLAS/rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
        assert p.read_bytes() == data
    assert read(ATLAS/"directory.json") == index
    assert validate({k:(ATLAS/k).read_text(encoding="utf-8") for k in docs},index) == checks
    manifest = dict(run=ATLAS.name, chat="01a23796-fbd2-7fc0-9920-b1d98b081de8",
        status="Exploratory acquisition review. No exclusions, cell assignments or anatomical orientation.",
        execution=dict(start=started, finished=datetime.now(timezone.utc).isoformat(),
            command=[sys.executable,"-B","-X","utf8","-m","scripts.reviews.imaging_recording_atlas"],
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            python=sys.version, matplotlib=mpl.__version__, readback=True, checks=checks),
        inputs={str(p):ph(p/"manifest.json") for p in (CAT, PILOT, OUT, HISTORY, STUDY)},
        logs=hashes, figures=figures,
        revision="Corrects the earlier full-clear raw/saved index explanation for CS 49–50 and restores the 20240910_03 depth link. The four images and all quantitative estimates are unchanged.",
        style="1:DE frozen typography and spacing reference, nature-main. No matching frozen microscopy panel. Arial 7 pt, 8 pt headings, 6.6 pt footer and blue score labels. Axis-free raster fields share aspect, crop within plate and intensity mapping. Review visually at full resolution. No SVG dimensions apply.",
        counts=dict(pages=len(docs), detail=len(index), scopes=Counter(x["scope"] for x in index),
                    groups=Counter(x["group"] for x in index if x["scope"]=="Main")),
        files={k:ph(ATLAS/k) for k in sorted(contents)})
    dump(ATLAS/"manifest.json",json.loads(json.dumps(manifest,default=str)))
    pin = ph(ATLAS/"manifest.json")
    print(pin, verify(ATLAS,pin)["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Verify all page links without writing")
    run(parser.parse_args().check)
