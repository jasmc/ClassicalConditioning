"""Publish the imaging extension to the current fish inventory from verified acquisition audits.

Run with the Analysis interpreter and a fresh --destination under DATA.
Keep the input catalogue immutable. Review the input pins before any refresh.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "Processed Data/paper-behavioral-reanalysis"
OLD = "fish-experiment-memberships-20261229-v01"
BOOK = "Historical experiment and fish inventory - paper memberships.xlsx"
SOURCES = {
    "drift": ("imaging-top-drift-20240910-20261230-v01","9e79e4f6030fa04ec21bbcd3b8143c7245a97a909ca82616ebcc96fcf6609365"),
    "transfer": ("imaging-top-recording-20240910-03-20261230-v01","b77e9e8fbf91fdd3dca4afce8a50a5518685ee10eda57a27a6e5d11d9579072b"),
    "recording": ("imaging-top-recording-20240910-02-20261230-v01", "612d6cf4c3b0b15f0413045daddafbd409a7490219e66c0d056f4f93bab75a9b"),
    "cue_slot": ("imaging-top-slot-20240910-02-20261230-v01", "44461046d0c42df83d4616418e1b73189bf920557fff133ff43e765c27980e15"),
    "cue_pair": ("imaging-top-pair-20240910-02-20261230-v01", "d4bd842a25b983613419aafb81d25fe6840ef6b4cfdd4f2b903a3edff937e3f1"),
    "cue_trace": ("imaging-top-cue-20240910-02-20261229-v01", "55212b4677a6138eeab115474b5cb9773445b3d3aa3568d6723be233aefef72e"),
    "startup": ("imaging-top-startup-20240910-02-20261229-v1", "adde19b19462c446ff9cadcca788a36d5a32c83a83dbdbbe549ddde54170c479"),
    "candidate_b": ("imaging-ca8-visit1-candidate-b-20241015-01-20261229-v2", "f9011b3ae4a950ac2565faa38de72daae4c2f1073861d5fd580d9720b3a4d84b"),
    "candidate": ("imaging-ca8-visit1-candidate-a-20241015-01-20261229-v1", "f8e6dc78001c10a378958ba864ae830f4dc9852bd70a1b900036a6b1eb916934"),
    "landmarks": ("imaging-ca8-visit1-landmarks-20241015-01-20261229-v1", "628fa6500d3c912e45327a85f78c8ad8c8ade980cfe8c4d98e3e2a07436428a1"),
    "comparison": ("imaging-ca8-visit-comparison-20241015-01-20261229-v1", "2d488c98cd9c29cbe4e43626b46804fca9016eae4d24b4c8a11da1e3998984d6"),
    "catalog": (OLD, "f46a86852728a65d69d0dda1593056f417ee9fd9cf03898ae5b3d9f2fa2f2243"),
    "survey": ("imaging-raw-settings-20261229-v1", "3ecfc0acf5baf502129f96457f7f8c79a1cbbf545db8fa3d1ab1b6b90cd52f4b"),
    "single": ("imaging-pmt-drift-20261229-v1", "5ca2c9882df0bc575c6fb5fcadcab9a94d498d5b094b65322865421ec1c87525"),
    "JC": ("imaging-four-plane-pmt-drift-20261229-v1", "4ed0b2bb0c607d406bcedce84a4f34a1d33d6111631055b5bc4237d56c1aa5b7"),
    "top": ("imaging-top-visits-20261229-v1", "b26493bfb1d38abe09203f0ada091ef54a94b97382c8805693bfcdc269afac45"),
    "origin": ("imaging-top-clock-origin-03-20261229-v1", "9114faacbaa125ed97c7525f20b2796cbce8e33428dba377ce4535cad321822b"),
    "top02": ("imaging-top-clock-origin-20261229-v1", "2e2cf2425e22dbe2aa419c2ccf05c215a45675c011df9fa2bfa1e6733c43a72c"),
    "coverage": ("imaging-top-cue-coverage-20261229-v1", "1b748b1df5488b3f1de30152085546af3d245589dcc43ace01978bcd7f168262"),
    "bottom": ("imaging-bottom-clock-origin-20261229-v1", "521112a9cc693c4a309edc4dd25900370aaf60eefe0431b617e78181afada65b"),
    "visits": ("imaging-ca8-planes-20241015-01-20261229-v1", "b009f371da5f9da61a78f11cdef5864b29b72d4ed8c9dd9781cf0b3681860f11"),
    "CA8": ("imaging-ca8-clock-origin-20261229-v1", "2b6c739a34ffc6088116b12b08294631ebd4f3786ddd9f7b0001e19afeb8dfad"),
}
LABEL = {"single": "Single plane", "top": "15 planes top", "bottom": "15 planes bottom",
         "CA8": "15 planes CA8", "JC": "4 planes JC", "2P Data": "Other source"}
PILOT = {"20240910_02": "top02", "20240910_03": "origin",
         "20241016_02": "bottom", "20241015_01": "CA8"}
ATTENTION = {
    "20240416_01": "Different raster and cadence. Deferred.",
    "20240909_01": "Earlier scan attempts. Deferred.",
    "20240911_02": "Damaged TIFF windows. US 44–66 unresolved.",
    "20240910_03": "Weak startup peak. Threshold affects page choice.",
    "20240919_01": "Movement within CS 44. Keep the affected cue flagged.",
    "20240927_02": "CS 44 is clipped inside the CS 45 window. Check before cue analysis.",
    "20240919_03": "Threshold affects page choice.",
    "20241017_03": "No distinct startup peak. PMT suggests page 2.",
    "20241021_01": "No distinct startup peak. PMT suggests page 5.",
    "20241020_01": "One more return than stored positions under page 2.",
    "20241002_02": "Too few PMT brackets for a rate. Timing unresolved.",
    "20241003_02": "Short log. Limited overlap and atypical relative drift.",
    "20241015_01": "Extra 9.2 s dark interval before US 1. Cause unknown.",
    "20241022_02": "Imaging 2p-11 and behavior 2p-1 remain separate.",
    "20241024_02": "US 69 unmatched in the historical drift check.",
    "20241013_02": "Five stored pages. No sampled US window or drift fit. JC deferred.",
    "20241014_02": "Notebook control conflicts with 3 s timing. JC deferred.",
    "20241014_03": "Notebook control conflicts with 3 s timing. JC deferred.",
}
for _id in ("20240411_01", "20240920_01", "20240920_03"):
    ATTENTION[_id] = "Peak about 56 ms after projection. Phase deferred."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ","))


def verify_sources():
    paths = {}
    for key, (name, pin) in SOURCES.items():
        p = DATA / name
        raw = (p / "manifest.json").read_bytes()
        if digest(raw) != pin:
            raise ValueError(f"Unverified manifest for {key}")
        m = json.loads(raw)
        for file, h in m["outputs" if key == "catalog" else "files"].items():
            if digest((p / file).read_bytes()) != h:
                raise ValueError(f"Source changed: {name}/{file}")
        for field, value in m.get("execution", {}).items():
            if field == "returncode" or "exit" in field:
                if isinstance(value, (int, list)) and any(value if isinstance(value, list) else [value]):
                    raise ValueError(f"Execution failed: {name}/{field}")
        paths[key] = p
    return paths


def key_path(path, imaging=False):
    if not path:
        return ""
    p = PureWindowsPath(path.strip())
    if imaging and p.name.casefold() == "imaging":
        p = p.parent
    return str(p).casefold()


def lookup(fish, column):
    index = {}
    for f in fish:
        for path in f[column].splitlines():
            norm = key_path(path, column == "Imaging paths")
            if norm and index.setdefault(norm, f["Fish key"]) != f["Fish key"]:
                raise ValueError(f"Ambiguous source: {path}")
    return index


def number(value):
    if value in ("", None):
        return None
    n = float(value)
    if not math.isfinite(n):
        raise ValueError(value)
    return int(n) if n.is_integer() else n


def unique(items, *cols):
    index = {tuple(x[c] for c in cols): x for x in items}
    if len(index) != len(items):
        raise ValueError(f"Repeated key in {cols}")
    return index


def add_plane_evidence(result, path):
    """Attach an authenticated reconstruction to one full imaging identity."""
    pilot = "20241015_01"
    records = result["Imaging records"]
    entry, = [r for r in records if r["Recording"] == pilot]
    source, = [r for r in result["Imaging sources"]
               if r["Fish key"] == entry["Fish key"] and r["Source scope"] == "Main"]
    info = read(path/"extraction.json")
    assert all(source[k] in info["inputs"] for k in ("Green TIFF", "Stimulus log", "Plane log"))
    cue = rows(path/"cue-depths.csv")
    assert len(cue) == entry["CS logged"] and all(r["recording"] == pilot for r in cue)
    assert [int(r["cs"]) for r in cue] == list(range(1, len(cue)+1))
    scheduled = [r for r in result["Imaging protocols"] if r["Fish key"] == entry["Fish key"]]
    assert len(scheduled) == 1
    assert [number(r["planned_um"]) for r in cue] == [
        int(x) for x in scheduled[0]["Planned relative depth by CS (µm)"].split(",")]
    key = entry["Fish key"]
    for r in records:
        r["Visit evidence"] = path.name if r["Fish key"] == key else None
    issue = ("Settings XML points to fish 02 anatomy. Candidate changes inside CS 37 and 39. "
             "Repeated targets can match different slices. Keep archived depth separate.")
    entry["Open concerns"] += " " + issue
    result["Imaging concerns"].append({"Experiment":entry["Folder"], "Fish ID":pilot,
        "Review status":"Open", "Evidence or remaining question":issue})
    for r in rows(path/"visits.csv"):
        result["Imaging visits"].append({
            "Recording":pilot, "Slot":number(r["slot"]), "Planned Z (µm)":number(r["planned_um"]),
            "Pass 1 cues":r["pass1_cs"], "Pass 1 slices":r["pass1_first"]+", "+r["pass1_second"],
            "Pass 2 cues":r["pass2_cs"], "Pass 2 slices":r["pass2_first"]+", "+r["pass2_second"],
            "Shift (slices)":number(r["shift_slices"]), "Generator ID":number(r["code_plane"]),
            "Best pass 2 slot":number(r["best_in_pass2_for_pass1"]),
            "Alternate best slot":number(r["alt_other_pass"]),
            "Archived indices":r["archive"], "Fish key":key})
    for r in cue:
        result["Imaging cues"].append({
            "Recording":pilot, "CS":number(r["cs"]), "Phase":r["phase"], "Slot":number(r["slot"]),
            "Planned Z (µm)":number(r["planned_um"]), "Stack index":number(r["stack_index"]),
            "Early":number(r["early"]), "Late":number(r["late"]), "Image check":r["evidence"],
            "Change page":number(r["change_page"]), "Clear pages":number(r["clear_count"]),
            "First clear":number(r["first_clear"]), "Last clear":number(r["last_clear"]),
            "Raw index":number(r["raw_file_index"]), "All clear raw index":number(r["all_clear_raw_index"]),
            "Archive index":number(r["archived_index"]), "Template rematch":number(r["template_rematch"]),
            "Protocol line":number(r["protocol_line"]), "Stimulus line":number(r["stimulus_line"]),
            "Fish key":key})
    logs = unique(rows(path/"drift-replay.csv"), "drift_line")
    changes = []
    for filename in ("scheduled-steps.csv", "drift-changes.csv"):
        for r in rows(path/filename):
            step = "protocol_line" in r
            log = {} if step else logs[(r["drift_line"],)]
            delta = number(r["delta_um"] if step else r["request_um"])
            changes.append({"Recording":pilot, "Source":"Protocol" if step else "Drift" if delta else "Zero request",
                "Line":number(r.get("protocol_line") or r["drift_line"]), "Request (µm)":delta,
                "Projected page":number(r.get("predicted_page")), "TIFF count":number(r.get("observation_page")),
                "Peak change page":number(r["candidate_page"]), "Before (index)":number(r["before_index"]),
                "After (index)":number(r["after_index"]), "Sign agrees":r["sign_agrees"],
                "Online bin":number(log.get("logged_bin")), "Legacy replay":number(log.get("legacy_bin")),
                "Tag offset replay":number(log.get("tag_offset_bin")), "Full search":number(log.get("full_search_bin")),
                "Fish key":key})
    result["Imaging movements"] = sorted(changes, key=lambda x:x["Peak change page"])
    result["Imaging guide"].extend([
        {"Topic":"Imaging visits", "Interpretation":"Read each cue pair left to right. Slices are zero-based matches in the 88-slice saved stack. Shift is the second pair mean minus the first. The best matching slot can differ between passes."},
        {"Topic":"Imaging cues", "Interpretation":"For 20241015_01, compare early and late matches with the archive. Add three to a saved index to get the raw file index. All clear raw index uses all clear pages and all 95 references."},
        {"Topic":"Imaging movements", "Interpretation":"The Source column distinguishes scheduled steps from online drift checks. Peak change locates the strongest local image difference, even for zero requests. A peak alone cannot establish motion."},
        {"Topic":"Online bins", "Interpretation":"A bin combines three saved slices. Its center is at saved index 3 × bin + 1. The controller read six bytes early. The alternate replay starts at the TIFF strip address."}])
    assert len(result["Imaging visits"]) == 15 and len(changes) == 70


ATLAS = ROOT.parent/"Paper Figures/Workspace/Shared Studies/studies/behavior-imaging-legacy-reference/recording-atlas-20261230-v05"
ATLAS_SHA = "4100d1ff18915486e60cae24af4d90064b2ed0000a48cbb5e0283bffc296c5da"


def directory():
    manifest = ATLAS/"manifest.json"
    assert digest(manifest.read_bytes()) == ATLAS_SHA
    info = read(manifest)
    assert info["execution"]["readback"] and info["inputs"][str(DATA/SOURCES["comparison"][0])] == SOURCES["comparison"][1]
    assert info["inputs"][str(DATA/SOURCES["landmarks"][0])] == SOURCES["landmarks"][1]
    assert info["inputs"][str(DATA/SOURCES["candidate"][0])] == SOURCES["candidate"][1]
    assert info["inputs"][str(DATA/SOURCES["candidate_b"][0])] == SOURCES["candidate_b"][1]
    assert info["inputs"][str(DATA/SOURCES["startup"][0])] == SOURCES["startup"][1]
    assert info["inputs"][str(DATA/SOURCES["cue_trace"][0])] == SOURCES["cue_trace"][1]
    assert info["inputs"][str(DATA/SOURCES["cue_pair"][0])] == SOURCES["cue_pair"][1]
    assert info["inputs"][str(DATA/SOURCES["cue_slot"][0])] == SOURCES["cue_slot"][1]
    assert info["inputs"][str(DATA/SOURCES["recording"][0])] == SOURCES["recording"][1]
    assert info["inputs"][str(DATA/SOURCES["transfer"][0])] == SOURCES["transfer"][1]
    assert info["inputs"][str(DATA/SOURCES["drift"][0])]==SOURCES["drift"][1]
    for name,pin in info["files"].items():
        assert digest((ATLAS/name).read_bytes()) == pin, name
    return read(ATLAS/"directory.json")


def add_atlas(result, path):
    entries = directory()
    assert {r["key"] for r in entries if r["scope"]=="Main"} == {r["Fish key"] for r in result["Imaging records"]}
    assert len(entries)==132 and len({r["key"] for r in entries if r["key"]})==88
    result["Imaging directory"] = [{"Recording":r["recording"],"Scope":r["scope"],
        "Experiment":r["group"],"Open Markdown":r["path"],"Fish key":r["key"]} for r in entries]
    pilot = "20241015_01"
    rec, = [r for r in result["Imaging records"] if r["Recording"]==pilot]
    detail = " Visits 2 and 11 share best saved slices within passes. Visit 3 has sparse signal and method-sensitive depth. Keep separate visits and avoid cell assignments."
    detail += " Visit 1 has 12 recurring fluorescent features. Anatomical matches change with alignment. Firmware unresolved."
    detail += " A recurs near saved slice 61. Multiple bright regions share its XY location. Exact depth and neuron identity unresolved."
    detail += " B recurs in the movie. Its anatomical match changes with the alignment and nearby peaks compete. Keep both passes separate."
    rec["Open concerns"] += detail
    flag, = [r for r in result["Imaging concerns"] if r["Fish ID"]==pilot and "CS 37" in r["Evidence or remaining question"]]
    flag["Evidence or remaining question"] += detail
    same = {r["visit_a"]:r for r in rows(path/"pairs.csv") if r["visit_a"]==r["visit_b"]}
    across = {r["pass_a"]:r for r in rows(path/"pairs.csv") if r["visit_a"]!=r["visit_b"]}
    result["Visit comparison"] = []
    for r in rows(path/"visits.csv"):
        k, sweep = r["visit"], r["sweep"]
        pair = same[k]
        assert r["recording"] == pilot and pair["index_a" if sweep=="1" else "index_b"] == r["best"]
        result["Visit comparison"].append({"Recording":pilot, "Visit":int(k), "Pass":int(sweep),
            "Planned Z (µm)":int(r["planned_um"]), "Cue pair":r["cs1"]+" + "+r["cs2"],
            "Previous slices":r["prior1"]+", "+r["prior2"], "Joint slice":int(r["best"]),
            "Stack r":float(r["peak"]), "Clear pages":r["clear1"]+" + "+r["clear2"],
            "No shift r":float(pair["zero_xy"]), "Across passes XY r":float(pair["best_xy"]),
            "Stack aligned r":float(pair["aligned_to_stack"]),
            "2 vs 11 XY r":float(across[sweep]["best_xy"]) if k in ("2","11") else None,
            "Fish key":rec["Fish key"]})
    assert len(result["Visit comparison"]) == 8
    result["Imaging guide"].extend([
        {"Topic":"Imaging directory","Interpretation":"Click column D for the individual Markdown page. Filter Scope to Main for the 80 recordings. Other entries include additional locations, one separate behavior source and unmatched notebook labels."},
        {"Topic":"Study index","Interpretation":str(ATLAS/"study.md")},
        {"Topic":"Visit comparison","Interpretation":"Four selected visits in 20241015_01. Joint slice is the best mean of two cue scores in the saved stack at native sampling. Stack r is that mean. Previous slices come from the earlier cue triplets."},
        {"Topic":"Comparison scores","Interpretation":"Across passes compares each visit with itself. No shift and XY r use the original fields before and after a translation search. Stack aligned uses independent registration to anatomy. 2 vs 11 is within each pass. Repeated scores are the same comparison. No cell identities assigned."}])


def add_landmarks(result, path):
    key, = [r["Fish key"] for r in result["Imaging records"] if r["Recording"]=="20241015_01"]
    data=rows(path/"candidates.csv")
    fits=rows(path/"alternatives.csv")
    variants=("all","withhold_box","withhold_strip")
    marked={v:{int(r["id"]):r for r in fits if r["variant"]==v} for v in variants}
    assert list(marked["all"].values())==[dict(variant="all",**r) for r in data]
    assert len(data)==40
    table=[]
    for r in data:
        i=int(r["id"])
        trio=[marked[v][i] for v in variants]
        assert all((t["row5"],t["col5"])==(r["row5"],r["col5"]) for t in trio)
        repeat=r["repeated"]=="True"
        assert all(t["repeated"]==r["repeated"] for t in trio)
        def count(t):
            return int(t["slices"]) if repeat else None
        def coordinate(n):
            return r["row"+n]+", "+r["col"+n] if r["row"+n] else None
        table.append({"Recording":"20241015_01","Visit":1,"Peak ID":i,
            "CS 5 row, col":coordinate("5"),"First match":"Yes" if r["first"]=="True" else "No",
            "Four cues":"Yes" if repeat else "No","CS 5 vs 45 r":number(r["r1"]) if r["r1"] else None,
            "CS 6 vs 46 r":number(r["r2"]) if repeat else None,
            "Full hits":count(trio[0]),"Box hits":count(trio[1]),"Strip hits":count(trio[2]),
            "CS 6 row, col":coordinate("6"),"CS 45 row, col":coordinate("45"),"CS 46 row, col":coordinate("46"),
            "Fish key":key})
    assert sum(r["Four cues"]=="Yes" for r in table)==12
    assert not any(all(int(t[i]["slices"])==4 for t in marked.values()) for i in marked["all"])
    result["Visit 1 landmarks"]=table
    result["Imaging guide"].extend([
        {"Topic":"Visit 1 landmarks","Interpretation":"20241015_01. Rows are CS 5 contrast peaks, not cell IDs. Positions are zero-based raw row and column in pixels. First match links CS 5 to 45. Four cues requires consistent matches through both CS 6 and 46. Correlations use centered 31 by 31 pixel patches."},
        {"Topic":"Anatomical hits","Interpretation":"Number of slices 60–63 with one nearby common peak under full alignment, excluding a box around peak 1 or excluding its strip. Blank means no four-cue match. No peak passed all three fits. Open the pilot page for the images and assumptions."},
        {"Topic":"Controller evidence","Interpretation":"Pilot only. CS 5 and 6 were cue-only. CS 45 and 46 paired with US 37 and 38. The interval and darkness checks favor the 500 and 1,000 ms family. Uploaded firmware and wiring remain unverified. See methods.md in the atlas."}])


def add_depth_profile(result, path, peak_id=1):
    key, = [r["Fish key"] for r in result["Imaging records"] if r["Recording"]=="20241015_01"]
    source=rows(path/"profile.csv")
    fits=[r for r in rows(path/"slice_scores.csv") if r["mode"]=="all"]
    assert len(source)==len(fits)==88
    sheet=[]
    for z,(r,f) in enumerate(zip(source,fits)):
        assert int(r["saved"])==int(f["saved"])==z and int(r["raw_index"])==z+3
        assert abs(float(r["center_mean"])-float(r["ring_median"])-float(r["contrast"]))<1e-8
        sheet.append({"Recording":"20241015_01","Visit":1,"Peak ID":peak_id,"Saved slice":z,
            "Raw index":z+3,"Center mean":number(r["center_mean"]),
            "Ring median":number(r["ring_median"]),"Contrast":number(r["contrast"]),
            "Peaks in 25 px":number(r["peaks25"]),"Pass 1 r":number(f["first"]),
            "Pass 2 r":number(f["second"]),"Limit hit":"Yes" if f["any_boundary"]=="True" else "No",
            "Fish key":key})
    if peak_id==2:
        assert [max(sheet,key=lambda r:r[field])["Saved slice"] for field in
                ("Center mean","Contrast","Pass 1 r","Pass 2 r")]==[61,61,60,61]
        result["Candidate B depth"]=sheet
        result["Imaging guide"].extend([
            {"Topic":"Candidate B depth","Interpretation":"20241015_01, Visit 1, peak 2. Same counts and ring as A. Native row 491, column 193 comes from saved slice 63. Peak counts include competitors. See the recording page for the alternative point and the direct functional comparison."},
            {"Topic":"B ambiguity","Interpretation":"Neighbors favor 60 and 61 in the full pass averages. Reversing the alternating split gives 57 for both passes. CS 45 has a closer competitor at 60 and 61 for the original point. Retain the signed visit and separate events. No shared cell ID."}])
        return
    assert peak_id==1
    assert [max(sheet,key=lambda r:r[field])["Saved slice"] for field in
            ("Center mean","Contrast","Pass 1 r","Pass 2 r")]==[51,61,60,61]
    result["Candidate A depth"]=sheet
    result["Imaging guide"].extend([
        {"Topic":"Candidate A depth","Interpretation":"Visit 1 peak 1 in 20241015_01. Rows are saved stack slices. Each averages five raw images. At native row 180 and column 169, subtract the median in a 15–23 px ring from the 6 px radius mean. Values use camera counts. Peak counts include the center if detected."},
        {"Topic":"Neighborhood match","Interpretation":"Pass scores average two cue correlations for tissue outside the hidden band. Limit hit flags a ±40 px search boundary on any cue. Individual best slices vary. Candidate A recurs near 61, but no cross-pass cell ID was assigned. See the recording page for images, depth alternatives and separate test pages."}])


def link_pages(doc, page, spec, package):
    uri = "http://schemas.openxmlformats.org/package/2006/relationships"
    rels = ET.Element("Relationships", xmlns=uri)
    links = ET.Element(NS+"hyperlinks")
    doc.insert(list(doc).index(doc.find(NS+"autoFilter"))+1,links)
    for i, row in enumerate(spec["grid"][1:],2):
        target = (ATLAS/row[3]).resolve(strict=True)
        assert target.is_relative_to(ATLAS.resolve())
        rid = f"rIdPage{i}"
        ET.SubElement(links, NS+"hyperlink", ref=f"D{i}", attrib={"{"+REL+"}id":rid}, tooltip="Open the recording notes")
        ET.SubElement(rels, "Relationship", Id=rid, Type=REL+"/hyperlink", Target=target.as_uri(), TargetMode="External")
    package[f"xl/worksheets/_rels/sheet{page}.xml.rels"] = ET.tostring(rels,encoding="utf-8")


def add_startup(result, path):
    rec = "20240910_02"
    entry, = [r for r in result["Imaging records"] if r["Recording"] == rec]
    manifest = read(path/"manifest.json")
    assert manifest["recording"] == rec and manifest["execution"]["readback"] == "passed"
    assert manifest["stem"] == entry["Imaging stem"]
    assert entry["Folder"] == "2024 03_Delay 2-P 15 planes top part"
    fit = read(path/"clock.json")["results"]
    check = read(path/"compare.json")["results"]
    pages = rows(path/"pages.csv")
    assert len(pages) == read(path/"movie.json")["results"]["pages"]
    assert check["first_by_count"] == 4 and check["timing_checks"] == "unchanged"
    assert [int(r["page"]) for r in pages] == list(range(1,len(pages)+1))
    result["Top startup"] = [{
        "Recording":rec, "Page":int(r["page"]), "Legacy (ms)":round(number(r["legacy_ms"]),3),
        "Legacy source":r["legacy_source"], "Marker":r["candidate"],
        "Page 4 model (ms)":number(r["feedback_ms"]),
        "Page 5 model (ms)":number(r["alternative_feedback_ms"]),
        "Fit support":r["support"], "Fit offset (ms)":number(r["conditional_capture_ms"]),
        "Fish key":entry["Fish key"],
    } for r in pages[:10]]
    assert all(not r["conditional_first_native_id"] for r in pages[:10])
    issue = ("Settings XML refers to fish 03 anatomy. Page 1 marker precedes capture support. "
             "Pages 2 and 3 unresolved. Under either assignment (page 4 or 5), each of 66 complete blanking intervals surrounds its logged reinforcement.")
    entry["Open concerns"] = (entry["Open concerns"]+" "+issue).strip()
    result["Imaging concerns"].append({"Experiment":entry["Folder"], "Fish ID":rec,
        "Review status":"Open", "Evidence or remaining question":issue})
    result["Imaging guide"].extend([
        {"Topic":"Top startup", "Interpretation":"20240910_02. First ten TIFF pages, numbered from 1. "
         "Times in ms from first LabVIEW sample. Model labels give the page of the first regular return. "
         "Blank time means unresolved. No accepted absolute phase."},
        {"Topic":"Fit support", "Interpretation":f"Page 4 model only. Historical one-hour subtraction. "
         f"Offset from fitted camera reference {fit['reference_id']}. Before means no supported frame. "
         f"All {fit['edge_count']} behavior boundaries agree. No eligibility change."},
        {"Topic":"Full startup evidence", "Interpretation":str(path/"manifest.json")},
    ])


def add_cue_trace(result, path):
    rec = "20240910_02"
    entry, = [r for r in result["Imaging records"] if r["Recording"] == rec]
    m = read(path/"manifest.json")
    r = read(path/"result.json")
    assert m["execution"]["readback"]=="passed" and r["stem"]==entry["Imaging stem"]
    assert entry["Folder"]=="2024 03_Delay 2-P 15 planes top part"
    assert (r["recording"],r["cs"],r["us"])==(rec,45,37)
    pages = rows(path/"pages.csv")
    assert [int(p["page"]) for p in pages if p["common_clear"]=="True"]==r["shared_clear"]
    for k in ("4","5"):
        assert [int(p["page"]) for p in pages if p["US_"+k]=="True"]==[r["models"][k]["pulse_page"]]
    result["Top cue 45"] = [{
        "Recording":rec, "Page":int(p["page"]),
        "Start 4 (ms)":number(p["start_4_ms"]), "End 4 (ms)":number(p["stop_4_ms"]),
        "Start 5 (ms)":number(p["start_5_ms"]), "End 5 (ms)":number(p["stop_5_ms"]),
        "Full on 4":p["full_4"], "Full on 5":p["full_5"],
        "Gated rows":int(p["dark_rows"]), "Common clear":p["common_clear"],
        "US 37 on 4":p["US_4"], "US 37 on 5":p["US_5"],
        "Legacy start (ms)":number(p["legacy_relative_ms"]), "Archive good":p["good"],
        "Fish key":entry["Fish key"],
    } for p in pages]
    issue = ("CS 45. US 37 falls on page 13521 or 13522 inside the blank interval. "
             "The archive read starts three samples early. Logs end before this cue. Planned Z only.")
    entry["Open concerns"] += " "+issue
    concern, = [x for x in result["Imaging concerns"] if x["Fish ID"]==rec
                and x["Experiment"]==entry["Folder"] and "Settings XML" in x["Evidence or remaining question"]]
    concern["Evidence or remaining question"] += " "+issue
    result["Imaging guide"].extend([
        {"Topic":"Top cue 45", "Interpretation":"20240910_02. CS 45 and US 37. Page numbers start at 1. "
         "Times are ms from logged CS onset. 4 and 5 indicate the page assigned to the first regular return. "
         "Retain the two neighboring context pages. The cue spans 0 to 9996 ms. US spans 8996 to 9094 ms."},
        {"Topic":"Top cue 45 coverage", "Interpretation":"Full requires a complete page inside the cue. "
         "Gated rows include short bridged gaps out of 398 rows. Common clear requires a full page under both "
         "assignments outside blanking. The archive flag is separate. Neither establishes valid fluorescence."},
        {"Topic":"Top cue 45 source", "Interpretation":str(path/"manifest.json")},
    ])


def add_cue_pair(result, path):
    rec = "20240910_02"
    entry, = [r for r in result["Imaging records"] if r["Recording"]==rec]
    m,r = read(path/"manifest.json"), read(path/"result.json")
    assert m["execution"]["readback"]=="passed" and r["stem"]==entry["Imaging stem"]
    assert entry["Folder"]=="2024 03_Delay 2-P 15 planes top part" and r["recording"]==rec
    assert list(r["cues"])==["5","45"] and r["cutoff_ms"]==8996
    pages,depth = rows(path/"pages.csv"),rows(path/"depth.csv")
    pairs = []
    for c,d in r["cues"].items():
        group = [p for p in pages if p["CS"]==c]
        assert [int(p["page"]) for p in group if p["common_clear"]=="True"]==d["clear"]
        assert d["us"]==(None if c=="5" else 37)
        archived = [p for p in group if p["matched_start"]=="True"]
        def peak(method):
            scores = [p for p in depth if p["CS"]==c and p["series"]=="matched" and p["method"]==method]
            assert len(scores)==50
            return int(max(scores,key=lambda p:float(p["score"]))["index0"])
        for k,v in d["models"].items():
            assert [int(p["page"]) for p in group if p["pre_"+k]=="True"]==v["pre"]
            pairs.append({"Recording":rec, "CS":int(c), "First return":int(k),
                "Logged US":str(d["us"]) if d["us"] else "None", "Cue (ms)":d["duration_ms"],
                "Clear in cue":len(v["clear"]), "Clear by 8996":len(v["pre"]),
                "Common clear":len(d["clear"]), "Matched pages":f"{d['matched'][0]}–{d['matched'][-1]}",
                "Begin (ms)":v["matched_ms"][0], "End (ms)":v["matched_ms"][1],
                "Legacy good":sum(p["good"]=="True" for p in archived),
                "Absolute rule":sum(p["light_only"]=="True" for p in archived),
                "Planned Z (µm)":d["planned_um"], "Stack narrow":peak("bounded"), "Stack wide":peak("wide"),
                "Stack native":peak("native"), "Grid rows":d["grid_rows"], "Fish key":entry["Fish key"]})
    result["Top cue pair"] = pairs
    issue = ("CS 5 and 45 share planned Z. Depth depends on the image method. "
             "The absolute brightness rule would discard nine early CS 5 images kept in the archive.")
    entry["Open concerns"] += " "+issue
    concern, = [x for x in result[CONCERNS] if x["Fish ID"]==rec and x["Experiment"]==entry["Folder"]
                and "Settings XML" in x["Evidence or remaining question"]]
    concern["Evidence or remaining question"] += " "+issue
    result["Imaging guide"].extend([
        {"Topic":"Top cue pair","Interpretation":"20240910_02. Four scenarios for two cues. First return is a one-based "
         "page assignment. Clear means complete and outside detected blanking. 8996 ms is the CS 45 pulse latency, "
         "used for comparison only on CS 5. All times are from the respective logged cue onset."},
        {"Topic":"Top cue pair images","Interpretation":"Common clear counts the two-origin intersection for each entire cue. "
         "Matched pages use the first equal count before 8996 ms under both clocks. Begin and end apply to this subset. "
         "Stack peaks are zero-based, with narrow and wide binned searches and an independent native search."},
        {"Topic":"Top cue pair legacy","Interpretation":"Legacy good and Absolute rule count historical starts before "
         "8996 ms with the stored flag or the absolute 10% brightness check. Repeated rows describe the same images. "
         "Keep both clocks, masks and visits distinct. No response or cell assignment."},
        {"Topic":"Top cue pair source","Interpretation":str(path/"manifest.json")},
    ])


def add_slot(result, path):
    rec = "20240910_02"
    entry, = [r for r in result["Imaging records"] if r["Recording"]==rec]
    m,r = read(path/"manifest.json"), read(path/"result.json")
    assert m["execution"]["readback"]=="passed" and r["stem"]==entry["Imaging stem"]
    assert entry["Folder"]=="2024 03_Delay 2-P 15 planes top part" and r["recording"]==rec
    assert list(r["cues"])==["5","6","45","46"] and r["cutoff_ms"]==8996
    pages,depth,old = [rows(path/name) for name in ("pages.csv","depth.csv","archive.csv")]
    assert len({p["page"] for p in old})==r["unique_pages"]==619 and len(old)==642
    records = []
    for c,d in r["cues"].items():
        group = [p for p in pages if p["CS"]==c]
        assert [int(p["page"]) for p in group if p["common_clear"]=="True"]==d["clear"]
        trial = [p for p in old if p["CS"]==c]
        n_good = sum(p["strict_start"]==p["good"]=="True" for p in trial)
        def peak(method):
            scores = [p for p in depth if p["CS"]==c and p["series"]=="matched" and p["method"]==method]
            assert len(scores)==50
            return int(max(scores,key=lambda p:float(p["score"]))["index0"])
        for k,v in d["models"].items():
            assert [int(p["page"]) for p in group if p["pre_"+k]=="True"]==v["pre"]
            records.append({"Recording":rec, "Pass":1 if int(c)<45 else 2, "CS":int(c), "First return":int(k),
                "US":str(d["us"]) if d["us"] else "None", "Duration (ms)":d["duration_ms"],
                "Clear in cue":len(v["clear"]), "Clear by 8996":len(v["pre"]),
                "Clear either way":len(d["clear"]), "Inside shared time":len(d["inside_all"]),
                "Pulse page":str(v["pulse_pages"][0]) if d["us"] else "None",
                "Mean pages":f"{d['matched'][0]}–{d['matched'][-1]}",
                "Begin (ms)":v["matched_ms"][0], "End (ms)":v["matched_ms"][1],
                "Trial images":len(trial), "Legacy good":n_good,
                "Absolute rule":sum(p["strict_start"]==p["light_only"]=="True" for p in trial),
                "Planned Z (µm)":d["planned_um"], "Stack narrow":peak("bounded"), "Stack wide":peak("wide"),
                "Stack native":peak("native"), "Grid rows":d["grid_rows"], "Fish key":entry["Fish key"]})
    result["Top slot 1"] = records
    fits = {(int(v["ref_CS"]),int(v["test_CS"]),v["series"]):v for v in rows(path/"translation.csv")}
    pairs = []
    for (a,b,series),v in fits.items():
        if series!="matched":
            continue
        pairs.append({"Recording":rec,"First CS":a,"Second CS":b,"Passes":"Same" if (a<45)==(b<45) else "Different",
            "Row offset":int(v["dy"]),"Column offset":int(v["dx"]),
            "Unshifted r":number(v["unshifted"]),"Shifted r":number(v["shifted"]),
            "Shared time r":number(fits[a,b,"inside_all"]["shifted"]),
            "Check 1 r":number(fits[a,b,"train_0"]["shifted"]),"Check 2 r":number(fits[a,b,"train_1"]["shifted"]),
            "Fish key":entry["Fish key"]})
    assert len(pairs)==6 and len(records)==8
    result["Top slot alignment"] = pairs
    issue = ("CS 6 page 3908 changes membership with the event clock. CS 46 page 13755 passes the historical "
             "flag despite partial PMT blanking. The two passes show overlapping tissue with uncertain depth.")
    entry["Open concerns"] += " "+issue
    concern, = [x for x in result[CONCERNS] if x["Fish ID"]==rec and x["Experiment"]==entry["Folder"]
                and "Settings XML" in x["Evidence or remaining question"]]
    concern["Evidence or remaining question"] += " "+issue
    result["Imaging guide"].extend([
        {"Topic":"Top slot 1","Interpretation":"One fish, four cues. The first regular return goes on page 4 or 5. "
         "Each row is one scenario. Clear means a complete scan outside the PMT gate. Clear by 8996 uses the earlier "
         "reinforcement latency for all four cues. Clear either way counts common full cue pages outside the gate."},
        {"Topic":"Top slot timing","Interpretation":"Inside shared time counts complete pages inside 842.609 to "
         "7613.124 ms in both models, computed before rounding. Begin and end apply to the first 15 clear scans "
         "shared before the earlier pulse. Clock values are relative to the logged cue onset."},
        {"Topic":"Top slot archive","Interpretation":"Trial images count entries. 23 physical pages occur twice. "
         "Legacy good and Absolute rule count the stored flags and absolute 10% screen among 18 strict historical "
         "starts per cue. The repeat on 3832 has opposite flags. Page 13755 touches blanking despite a good flag."},
        {"Topic":"Top slot alignment","Interpretation":"Filtered spatial correlations, first 15 common clear pages in order. "
         "Sample second CS at first CS coordinates plus offsets in pixels. Shared time uses the stricter time subset. "
         "Checks fit alternating pages and evaluate the others. Stack indices start at zero. No cell or activity inference."},
        {"Topic":"Top slot source","Interpretation":str(path/"manifest.json")},
    ])


def add_drift(result,path):
    manifest=read(path/"manifest.json")
    assert manifest["execution"]["readback"]=="passed"
    notes={
        "20240910_02":"Seven inter-pass checks have zero requests. Early CS 35–44 images are stable in fine index, "
            "with transient post-US changes. Check regional overlap across visits before combining them.",
        "20240910_03":"Two negative requests precede apparent field changes. CS 35–37 resemble pass 1 and CS 38–44 "
            "resemble pass 2 at zero. Hold same-field pooling for review. No automatic exclusion."}
    entries={}
    for rec,note in notes.items():
        entry,=[r for r in result["Imaging records"] if r["Recording"]==rec]
        entries[rec]=entry
        assert entry["Folder"]=="2024 03_Delay 2-P 15 planes top part"
        item,=[c for c in result[CONCERNS] if c["Fish ID"]==rec and c["Experiment"]==entry["Folder"]
               and "All 74 cues have two clock assignments" in c["Evidence or remaining question"]]
        item["Evidence or remaining question"]+=" "+note
        entry["Open concerns"]+=" "+note
    events=rows(path/"requests.csv")
    assert len(unique(events,"recording","count"))==13
    requests=[]
    for e in events:
        rec=e["recording"]
        assert e["matches"]=="True" and e["um"]==e["projected_um"]
        requests.append({"Recording":rec,"Count":number(e["count"]),"Request µm":number(e["um"]),
            "Log line":number(e["log_line"]),"Logged bin":number(e["logged"]),"XY text":e["logged_xy"],
            "First used":number(e["first"]),"Last used":number(e["last"]),
            "Joint row":number(e["joint_row"]),"Joint column":number(e["joint_col"]),
            "Origin A":number(e["origin"]),"Origin B":number(e["alternate"]),
            "Count CS A":number(e["main_overlap_CS"]) or "Outside","Count CS B":number(e["alt_overlap_CS"]) or "Outside",
            "Input CS A":number(e["main_measure_CS"]) or "Outside","Input CS B":number(e["alt_measure_CS"]) or "Outside",
            "Fine before":number(e["before_z"]),"Fine after":number(e["after_z"]),"Fine late":number(e["late_z"]),
            "Pages before":number(e["before_n"]),"Pages after":number(e["after_n"]),"Pages late":number(e["late_n"]),
            "Split page":number(e["first_new"]) if number(e["um"]) else None,
            "Lag pages":number(e["lag"]) if number(e["um"]) else None,"Fish key":entries[rec]["Fish key"]})
    result["Top drift checks"]=requests
    fields=rows(path/"fields.csv")
    data=[]
    for r in rows(path/"windows.csv"):
        if r["role"]!="cue" or not 35<=number(r["cs"])<=44:
            continue
        rec=r["recording"]
        cs=number(r["cs"])
        def match(block):
            values=[float(f["r"]) for f in fields if f["recording"]==rec and number(f["CS"])==cs and number(f["block"])==block]
            assert len(values)==2
            return sum(values)/2
        a,b=match(1),match(2)
        data.append({"Recording":rec,"CS":cs,"First page":number(r["first"]),"Last page":number(r["last"]),
            "Pages":number(r["n"]),"Fine index":number(r["z"]),"Fine r":number(r["r"]),"Gap":number(r["gap"]),
            "Prior bin":number(r["prior_z"]),"Pass 1 r":a,"Pass 2 r":b,
            "Closer to":"Pass 1" if a>b else "Pass 2" if b>a else "Tie","Fish key":entries[rec]["Fish key"]})
    assert len(unique(data,"Recording","CS"))==20
    result["Top zero offset"]=data
    result["Imaging guide"].extend([
        {"Topic":"Top drift checks","Interpretation":"All CS 35–44 checks. Count is TIFF length at sampling. "
         "XY text is the legacy diagnostic. Joint row and column are template locations. First and last used describe "
         "the 40 replay pages. Count and input cue overlap are separate under both origins."},
        {"Topic":"Fine positions","Interpretation":"Indices are zero-based in the individual fine stack. "
         "Before uses −20 to −5, after +12 to +27 and late +41 to +56 pages from count, excluding blanking. "
         "Split and lag describe the image change near nonzero requests. They are descriptive and give no motor time."},
        {"Topic":"Top zero offset","Interpretation":"15 shared early pages per cue. Prior bin is the original three-slice "
         "estimate. Gap compares the best and second fine correlation. Compare to the two zero-offset images in each "
         "pass after independent XY matching. No exclusion, relabeling or shared regional coverage assumed."},
        {"Topic":"Controller evidence","Interpretation":str(path/"manifest.json")}])


def add_recording(result, path):
    rec = read(path/"manifest.json")["recording"]
    lead,alt,limit = {"20240910_02":("4","5",8994),"20240910_03":("2","3",8995)}[rec]
    entry, = [r for r in result["Imaging records"] if r["Recording"]==rec]
    m, r = read(path/"manifest.json"), read(path/"result.json")
    assert m["execution"]["readback"]=="passed" and r["stem"]==entry["Imaging stem"]
    assert entry["Folder"]=="2024 03_Delay 2-P 15 planes top part" and r["recording"]==rec
    assert r["cutoff"]==limit and r["verified_archive_windows"]==60
    cues,scenarios,planes,pulses = [rows(path/(k+".csv")) for k in ("cues","scenarios","planes","pulses")]
    index = unique(cues,"CS")
    assert len(index)==74 and len(unique(scenarios,"CS","origin"))==148
    assert len(unique(pulses,"US"))==66 and len(unique(planes,"slot"))==15
    timing,slots,events = [],[],[]
    for v in scenarios:
        c = index[v["CS"],]
        assert v["slot"]==c["slot"] and int(v["native_z"])==int(c["origin"+v["origin"]])
        timing.append({"Recording":rec,"CS":int(v["CS"]),"First return":int(v["origin"]),"Early ms":limit,
            "US":number(v["US"]) or "None","Pass":number(v["block"]) or "Outside",
            "Slot":number(v["slot"]) or "Outside","Planned µm":number(v["planned_um"]),
            "Raw line":int(v["line"]),"Duration ms":int(v["duration_ms"]),"Beyond ms":number(v["beyond_ms"]),
            "First page":int(v["first"]),"Last page":int(v["last"]),"Full":int(v["full"]),
            "Clear":int(v["clear_model"]),"Early":int(v["early"]),"Shared clear":int(v["clear"]),
            "Shared early":int(c["early"]),"Inside":int(c["inside_n"]),"Stack index":int(v["native_z"]),
            "Archived":"Yes" if c["archived"]=="True" else "Absent",
            "Old starts":number(c["legacy"]),"Unflagged":number(c["good"]),"Unflagged gated":number(c["good_gate"]),
            "Unflagged early":number(c["good_both"]),
            "Zero arrays":number(c.get("archive_zero")),"Old index":number(c.get("archived_index")),"First grid ID":int(v["grid_first"]),
            "Grid rows":int(v["grid_n"]),"Fish key":entry["Fish key"]})
    for p in planes:
        n = int(p["slot"])
        assert [int(index[c,]["slot"]) for c in p["CS"].split()]==[n]*4
        slots.append({"Recording":rec,"Slot":n,"Planned µm":number(p["planned_um"]),"CS order":p["CS"],
            "Shared stack":p["matched"],"Leading stack":p["origin"+lead],"Alternate stack":p["origin"+alt],
            "Inside stack":p["inside"],"Best slot 1st":number(p["best_1"]),"Best slot 2nd":number(p["best_2"]),
            "Margin 1st":number(p["margin_1"]),"Margin 2nd":number(p["margin_2"]),
            "Row shift":number(p["dy"]),"Column shift":number(p["dx"]),"Before r":number(p["before"]),
            "Fixed shift r":number(p["transfer"]),"Review":"Competing field" if any(int(p[k])!=n for k in ("best_1","best_2")) else "Intended ranks first",
            "Fish key":entry["Fish key"]})
    for p in pulses:
        if int(p["CS"]):
            assert index[p["CS"],]["US"]==p["US"]
        event={"Recording":rec,"US":int(p["US"]),"CS":number(p["CS"]) or "Outside",
               "Log line":int(p["line"]),"Main origin":int(lead),"Alt origin":int(alt),"Duration ms":number(p["duration_ms"])}
        for label,a in (("Main",lead),("Alt",alt)):
            event.update({f"{label} first":number(p["first_"+a]),f"{label} last":number(p["last_"+a]),
                          f"{label} lead ms":number(p["lead_ms_"+a]),f"{label} lag ms":number(p["lag_ms_"+a])})
        events.append({**event,"Fish key":entry["Fish key"]})
    result.setdefault("Top session cues",[]).extend(timing)
    result.setdefault("Top session planes",[]).extend(slots)
    result.setdefault("Top session pulses",[]).extend(events)
    if rec=="20240910_02":
        note = ("All 74 cues have two clock assignments. The archive covers 60. Slots 12 and 13 have competing "
                "fields. Keep both timing models, all planned labels and separate PMT and trial flags.")
        flag = "Settings XML"
    else:
        note = ("All 74 cues have two clock assignments. The older archive has dense protocol arrays and inferred "
                "pages. CS 34 has 146 empty images. The strongest comparison favors +10 µm in 13 slots. "
                "Keep all signed requests and both visits with uncertain achieved depth.")
        flag = "Weak startup peak"
        comparison=rows(path/"comparison.csv")
        assert len(comparison)==15
        result["Top signed Z"]=[{
            "Planned µm":number(x["planned_um"]), "02 slot":number(x["slot_02"]), "03 slot":number(x["slot_03"]),
            "02 first z":number(x["z_first_02"]), "02 later z":number(x["z_second_02"]),
            "03 first z":number(x["z_first_03"]), "03 later z":number(x["z_second_03"]),
            "02 change":number(x["change_02"]), "03 change":number(x["change_03"]),
            "02 best minus plan µm":number(x["winner_minus_planned_1_02"]),
            "03 best minus plan µm":number(x["winner_minus_planned_1_03"]),
            "02 second cue µm":number(x["winner_minus_planned_2_02"]),
            "03 second cue µm":number(x["winner_minus_planned_2_03"])} for x in comparison]
    entry["Open concerns"]+=" "+note
    concern, = [x for x in result[CONCERNS] if x["Fish ID"]==rec and x["Experiment"]==entry["Folder"]
                and flag in x["Evidence or remaining question"]]
    concern["Evidence or remaining question"]+=" "+note
    result["Imaging guide"].extend([
        {"Topic":rec+" full run","Interpretation":str(path/"manifest.json")},
    ])
    if rec=="20240910_02":
        return
    result["Imaging guide"].extend([
        {"Topic":"Top session cues","Interpretation":"Two fish, each with 74 cues shown twice. First return assigns the "
         "first regular galvo crossing to page 4 or 5 in 02 and 2 or 3 in 03. Pages start at 1. Beyond counts ms past "
         "landmark support. Whole scans outside PMT blanking are clear. Early uses the earliest paired US latency in each fish."},
        {"Topic":"Shared pages","Interpretation":"Shared requires the same physical scans in both assignments. Inside restricts "
         "whole scans to the common continuous time range within each fish. Old starts use stored CS to first US or +9 s. "
         "Unflagged uses the stored good flag for 02 and inverse bad flag for 03. It is not approval for use."},
        {"Topic":"03 archive","Interpretation":"The older 03 file has a dense protocol without image timestamps. Its "
         "page correspondence is inferred. Zero arrays counts empty images throughout the window. Old index is in "
         "the original stack units. Both fields apply only to archived 03 cues. Blank archive counts indicate absence."},
        {"Topic":"Top session planes","Interpretation":"Stack indices start at zero and follow CS order. Shared uses the first "
         "15 common early pages. Leading and alternate use all early pages per model. Compare first and second cues "
         "across passes. Margin is intended r minus best competing r. Transfer the first shift in pixels to the second pair."},
        {"Topic":"Top session pulses","Interpretation":"66 reinforcements per fish including 26 outside cues. "
         "First and last are pages intersecting a pulse. Lead precedes onset and lag follows offset. Both refer to "
         "complete detector gates. Each fish also has an incomplete terminal interval with no pulse."},
        {"Topic":"Top signed Z","Interpretation":"Join the two sessions by the signed planned offset. The stack "
         "indices are two-cue means within fish. Change is later minus first. Both winner columns for each fish show "
         "the best later field’s nominal offset minus the intended one for each repeat. These are not measured movements."},
    ])


def tables(paths):
    old, survey = paths["catalog"], paths["survey"]
    fish = rows(old / "fish-catalogue.tsv")
    by_key = unique(fish, "Fish key")
    assert len(by_key) == read(old / "manifest.json")["checks"]["inventory_keys"]
    by_image = lookup(fish, "Imaging paths")
    by_stim = lookup(fish, "Stimulus log paths")
    raw = rows(survey / "recordings.csv")
    obs = unique(read(survey / "source-observations.json"), "location", "family", "imaging_folder")
    protocol = unique(rows(survey / "protocol-comparison.csv"), "family", "recording")
    templates = {str(r["template"]): r for r in read(survey / "protocol-checks.json")["templates"]}
    notes = read(survey / "notes.json")
    overlap = {key_path(r["second"], True): r for r in rows(survey / "overlaps.csv")}
    clocks = {k: unique(rows(paths[k] / "clock-summary.csv"), "recording") for k in ("top", "bottom", "CA8")}
    jc = unique(rows(paths["JC"] / "session-summary.csv"), "fish")
    single = read(paths["single"] / "drift.json")
    top = unique(rows(paths["origin"] / "top-origins.csv"), "recording")
    pilots = {k: read(paths[v] / "behavior.json") for k, v in PILOT.items()}
    cue = defaultdict(list)
    for k in ("origin", "coverage", "bottom", "CA8"):
        for row in rows(paths[k] / "cue-coverage.csv"):
            cue[row.get("recording") or "20240910_03"].append(row)
    result = defaultdict(list)
    summary = defaultdict(list)
    def order(x):
        return (list(LABEL).index(x["family"]), x["scope"], x["recording"])
    for row in sorted(raw, key=order):
        fam, scope, rec = (row[c] for c in ("family", "scope", "recording"))
        group = LABEL[fam]
        raw_info = obs.pop((scope, fam, row["imaging_folder"]))
        folder = PureWindowsPath(raw_info["folder"]).parts[1]
        assert raw_info["stem"].startswith(rec)
        ip = key_path(row["imaging_folder"], True)
        imkey = by_image.get(ip, "")
        skey = by_stim.get(key_path(row["stim_log"]), "")
        if imkey and skey and imkey != skey:
            raise ValueError(f"Conflicting catalog keys: {rec}")
        fk = imkey or skey
        f = by_key[(fk,)] if fk else {}
        candidate = protocol.get((fam, rec), {}) if scope == "main" else {}
        link = "Both paths" if imkey and skey else "Image path only" if imkey else "Log path only" if skey else "No exact key"
        overlap_row = overlap.get(ip, {})
        main = scope == "main"
        status = "Main" if main else "Sidelined JC" if scope == "sidelined" else "Overlapping source" if overlap_row else "Other source"
        logs = raw_info["logs"]
        def paths_for(key):
            return "\n".join(z["path"] for z in logs[key] if z.get("stem_match"))
        def component(key):
            return (raw_info.get(key) or {}).get("path")
        potential = candidate.get("stim_path") if candidate.get("status") == "unpaired stem" else ""
        result["Imaging sources"].append({
            "Recording": rec, "Folder group": group, "Source scope": status, "Catalog evidence": link,
            "Fish key": fk, "Acquisition folder": raw_info["folder"], "Green TIFF": row["green_file"],
            "Feedback": row["feedback"], "Stimulus log": row["stim_log"], "Camera": paths_for("camera"),
            "Tracking": paths_for("tracking"), "Plane log": component("plane"), "Settings image": component("vi"),
            "Controller image": component("mainvi"), "Settings XML": component("settings"),
            "XML points to": row["xml_log_path"], "Anatomical files": "\n".join(a["path"] for a in raw_info["anatomy"]),
            "Overlap with": overlap_row.get("first"), "Identical stem": overlap_row.get("identical_stem"),
            "Unpaired log candidate": potential, "Separate behavior key": by_stim.get(key_path(potential)),
            "Other TIFFs": "\n".join(f"{z['path']} ({z['candidate_pages']} pages)" for z in raw_info["tiffs"]
                                      if key_path(z["path"]) != key_path(row["green_file"])),
            "Source evidence": SOURCES["survey"][0] + "/source-observations.json"})
        if not main:
            continue
        assert imkey and f["Fish ID"] == rec and f["Condition ID"] == row["condition_label"]
        assert bool(skey) == (row["matched_behavior_stem"] == "True")
        for field, name in (("cs_logged", "CS"), ("us_logged", "US")):
            assert number(row[field]) == number(f[name+" count by block"])
        assert rec == "20241022_02" or skey
        if not skey:
            assert potential and by_stim[key_path(potential)] != imkey
        if skey:
            assert key_path(candidate["stim_path"]) == key_path(row["stim_log"])
        c = dict(clocks[fam][rec,]) if fam in clocks else {}
        if fam == "JC":
            c = dict(jc[rec,])
            c["candidate_page"] = c.get("candidate_first_regular_page")
            c["returns"] = c.get("galvo_returns")
        elif fam == "single":
            d = single[str(int(rec[-2:]))]
            c = dict(logged=d["logged"], matched=d["matched"], period_ms=d["mean_scan_ms"],
                     rate_ms_h=d["joint"]["rate_ms_h"], span_h=d["joint"]["span_hr"],
                     late_linear_mae_ms=d["joint"]["later_linear_mae_ms"],
                     late_constant_mae_ms=d["joint"]["later_constant_mae_ms"],
                     peak_residual_ms=d["joint"]["resid_peak_ms"])
        elif fam == "top":
            t = top[rec,]
            c.update(startup_page=t["first_return_page"], peak_ms=t["peak_ms"], first_return_ms=t["first_return_ms"],
                     after_last_return=t["after_last_return"])
        if skey:
            assert number(c["logged"]) == number(row["us_logged"])
        if fam in clocks:
            basis = "candidate_page" if fam == "bottom" else "startup_page"
            expected = number(row["candidate_pages"]) - number(c["returns"]) - number(c[basis]) + 1
            assert expected == number(c["after_last_return"]), rec
        if fam == "CA8":
            c["matched"] = c.get("bracketed") if c.get("rate_ms_h") else None
        b = pilots.get(rec, {})
        if b:
            assert b["recording"] == rec and b["cs_count"] == number(row["cs_logged"])
        timing = c.get("status") or ("JC deferred" if fam == "JC" else
            "Full US match" if number(c["matched"]) == number(c["logged"]) else "Partial US match")
        concerns = []
        if rec == "20241008_01":
            concerns.append("Separate 96-page 2p-1 TIFF alongside 2p-4. JC deferred.")
        if rec in ATTENTION:
            concerns.append(ATTENTION[rec])
        if fam == "top" and "6s" in row["reporter_label"]:
            concerns.append("Folder says 6s. Notebooks say 6f.")
        if fam == "CA8" and number(c["after_last_return"]) < 0:
            concerns.append("Returns extend beyond stored pages under the startup estimate.")
        if fam == "CA8" and timing == "Partial US match":
            concerns.append("Partial timing coverage. Preserve unmatched events.")
        if rec in ("20241003_01", "20241023_01"):
            concerns.append("Notebook and candidate protocol numbers differ.")
        if candidate["status"] == "unresolved":
            concerns.append("No qualifying protocol match.")
        if candidate["prefix_only"] == "True":
            concerns.append("Only a protocol prefix was logged. Planned depths include the full template.")
        if fam == "bottom" and rec.startswith("20241020_"):
            concerns.append("Repeated notebook entries.")
        if fam != "single" and number(row["plane_rows"]) == 0:
            concerns.append("No plane observations in surveyed log.")
        if rec == "20241020_02":
            concerns.append("Largest bottom clock residual is 67 ms.")
        concern = " ".join(concerns)
        if concern:
            result["Imaging concerns"].append({"Experiment": folder, "Fish ID": rec,
                "Review status": "Deferred" if fam == "JC" or "defer" in concern.lower() else "Open",
                "Evidence or remaining question": concern})
        common = {"Recording": rec, "Imaging group": group}
        result["Imaging records"].append({**common, "Condition ID": f["Condition ID"],
            "Timing evidence": timing, "Open concerns": concern, "Catalog match": link,
            "Behavior check": "Full pilot" if b else "Identity unresolved" if not skey else "See inventory",
            "Setup": f["Setup"], "Reporter in folder": row["reporter_label"], "Age (dpf)": number(f["Age (dpf)"]),
            "CS logged": number(row["cs_logged"]), "US logged": number(row["us_logged"]),
            "Width (px)": number(row["width"]), "Height (px)": number(row["height"]),
            "TIFF pages": number(row["candidate_pages"]), "Plane log rows": number(row["plane_rows"]),
            "XML X": row["xml_x"], "XML Y": row["xml_y"], "XML Z": row["xml_z"], "XML rate": row["xml_rate"],
            "XML role": row["xml_path_role"], "Protocol status": candidate["status"],
            "Folder": folder, "Imaging stem": raw_info["stem"], "Fish key": fk})
        if not skey:
            candidate = dict.fromkeys(candidate, "") | {"status": "unpaired stem"}
        keys = candidate["template_numbers"].split() if candidate["status"] == "candidate" else []
        scheduled = {tuple(templates[num]["cs_depth_um"]) for num in keys}
        plan = next(iter(scheduled)) if len(scheduled) == 1 else ()
        result["Imaging protocols"].append({**common, "Log match": candidate["status"],
            "Prefix only": candidate["prefix_only"], "Template IDs": candidate["template_numbers"],
            "Candidates": number(candidate["candidates"]), "Mean interval error (ms)": number(candidate["best_mae_ms"]),
            "Planned positions": number(candidate["position_count"]) if keys else None,
            "Nominal step (µm)": number(candidate["step_um"]) if keys else None,
            "CS with US near −1 s": number(row["n_minus_1s"]), "CS with US near +3 s": number(row["n_plus_3s"]),
            "CS with US near +10 s": number(row["n_plus_10s"]), "Best file for comparison": candidate["candidate_path"],
            "Planned relative depth by CS (µm)": ", ".join(map(str, plan)), "Fish key": fk})
        ct = cue[rec]
        measured = [number(z.get("clear_n", z.get("clear"))) for z in ct]
        measured = [z for z in measured if z is not None]
        if ct:
            assert len(ct) == number(row["cs_logged"])
        result["Imaging timing"].append({**common, "Timing evidence": timing,
            "US logged": number(c.get("logged")), "US in fit": number(c.get("matched")),
            "Drift (ms/h)": number(c.get("rate_ms_h")), "Fit span (h)": number(c.get("span_h")),
            "Period (ms)": number(c.get("period_ms")), "Peak (ms)": number(c.get("peak_ms")),
            "First regular return (ms)": number(c.get("first_return_ms")),
            "Galvo page": number(c.get("startup_page")), "PMT page": number(c.get("candidate_page")),
            "Regular returns": number(c.get("returns")), "Pages after last return": number(c.get("after_last_return")),
            "Balance based on": {"top": "Galvo", "bottom": "PMT", "CA8": "Galvo"}.get(fam),
            "Distinct startup (bottom)": c.get("distinct_startup"),
            "Later linear MAE (ms)": number(c.get("late_linear_mae_ms")),
            "Later constant MAE (ms)": number(c.get("late_constant_mae_ms")),
            "Peak residual (ms)": number(c.get("peak_residual_ms")),
            "CS assessed": len(measured) if ct else None, "Clear pages": sum(measured) if measured else None,
            "Capture rate (Hz)": b.get("fps"), "Camera rows": b.get("camera_rows"), "Tracking rows": b.get("tracking_rows"),
            "Grid rows": b.get("grid_rows"), "Rate evidence": SOURCES[fam][0],
            "Startup evidence": SOURCES["origin"][0] if fam == "top" else SOURCES[fam][0] if fam in ("bottom","CA8") else None,
            "Pilot evidence": SOURCES[PILOT[rec]][0] if b else None, "Fish key": fk})
        summary[fam].append((row, timing, bool(b), bool(skey), folder))
    assert not obs and len(result["Imaging records"]) == len(protocol) == 80
    assert len(unique(result["Imaging records"], "Fish key")) == 80
    for fam, items in summary.items():
        counts = Counter(r["condition_label"] for r, *_ in items)
        sizes = sorted({f'{r["width"]} × {r["height"]}' for r, *_ in items})
        result["Imaging experiments"].append({"Imaging group": LABEL[fam], "Work status": "Deferred" if fam == "JC" else "Exploratory",
            "Main folders": len(items), "Matched logs": sum(a[3] for a in items), "Full pilots": sum(a[2] for a in items),
            "Original conditions": ", ".join(f"{k} ({v})" for k,v in sorted(counts.items())),
            "Raster sizes (px)": ", ".join(sizes), "Source experiment": items[0][4], "Survey": SOURCES["survey"][0]})
    for z in notes["rows"]:
        result["Imaging notebooks"].append({"Recording": z["recording"], "Book": PureWindowsPath(notes["sources"][z["book"]]["path"]).name,
            "Sheet": z["sheet"], "Row": z["row"], **{n: str(z[n]) if z.get(n) is not None else None for n in
            ["Condition","Protocol number","Fish line","Age (dpf)","Number of planes imaged","Space between planes (um)","PMT gain","Power (angle)",
             "Part of the brain","Experiment type","CS position","How anatomical stack","Behavior quality","Notes"]},
            "Embedding": z.get("When embbed")})
    unique(result["Imaging records"], "Recording")
    result["Imaging guide"] = [{"Topic": topic, "Interpretation": detail} for topic, detail in (
        ("Scope", "Exploratory acquisition review. Use Experimental conditions and Fish inventory for original assignments. Paper membership remains separate."),
        ("Imaging experiments", "Each row summarizes one main folder. Counts refer to acquisition folders. Four-plane JC stays deferred. Full pilots count detailed behavior reconstructions in this review."),
        ("Imaging records", "Use the full fish key to look up inventory details. CS means conditioned stimulus and US means unconditioned stimulus. A blank is unknown or unassessed. Zero is observed."),
        ("Imaging protocols", "Intervals suggest candidate templates. Planned relative depth is in cue order. It cannot establish actual visits, plane order or movement during a cue."),
        ("Imaging timing", "Negative drift means that the PMT blanking midpoint moves earlier relative to logged pulses. Full and partial refer to logged US events in the fit. MAE is mean absolute error on later events."),
        ("Page origin", "Galvo and PMT pages are candidates for the first regular return, counting from 1. Peak times are relative to feedback start. A negative balance indicates excess returns under that candidate. It does not diagnose lost images."),
        ("Cue support", "Clear pages are shared by the two candidate origins and pass the sampled darkness check within the supported window. These counts do not validate exact page phase or bout timing."),
        ("Imaging sources", "One row per surveyed location, including alternate copies, tests and sidelined folders. Filter Source scope to Main for the overview. Source paths are historical. An unpaired log has no assigned timing."),
        ("Imaging notebooks", "Original book, sheet and row preserve repeated and conflicting observations. A recording label alone does not establish identity. Check the original headings for displaced notes."),
        ("Open concerns", "Imaging concerns follow the original entries. Flags preserve outstanding questions without changing discard, eligibility or paper decisions."),
        ("Evidence", "Run names refer to sibling folders in paper-behavioral-reanalysis. Input manifest hashes are in manifest.json. The single-plane drift summary is a historical reference."),
    )]
    add_plane_evidence(result, paths["visits"])
    add_atlas(result, paths["comparison"])
    add_landmarks(result, paths["landmarks"])
    add_depth_profile(result, paths["candidate"])
    add_depth_profile(result, paths["candidate_b"],2)
    add_startup(result, paths["startup"])
    add_cue_trace(result, paths["cue_trace"])
    add_cue_pair(result, paths["cue_pair"])
    add_slot(result, paths["cue_slot"])
    add_recording(result, paths["recording"])
    add_recording(result, paths["transfer"])
    add_drift(result,paths["drift"])
    return result


NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
ET.register_namespace("", NS[1:-1])
ET.register_namespace("r", REL)
ORDER = ("Imaging guide", "Imaging experiments", "Imaging records", "Imaging protocols",
         "Imaging timing", "Imaging sources", "Imaging notebooks", "Imaging visits",
         "Imaging cues", "Imaging movements", "Imaging directory", "Visit comparison", "Visit 1 landmarks", "Candidate A depth", "Candidate B depth", "Top startup", "Top cue 45", "Top cue pair",
         "Top slot 1", "Top slot alignment", "Top session cues", "Top session planes", "Top session pulses", "Top signed Z", "Top drift checks", "Top zero offset", "Imaging concerns")
CONCERNS = ORDER[-1]
WB = "xl/workbook.xml"
RELS = "xl/_rels/workbook.xml.rels"
TYPES = "[Content_Types].xml"
SHEET = "xl/worksheets/sheet{}.xml"


def specs_for(tables):
    specs = {}
    for name in ORDER:
        records = tables[name]
        headers = list(records[0])
        assert all(list(row) == headers for row in records)
        grid = [headers] + [[None if v == "" else round(v, 6) if isinstance(v, float) else v
                             for v in row.values()] for row in records]
        widths = []
        for j, values in enumerate(zip(*grid)):
            longest = max(len(line) for val in values if val is not None for line in str(val).split("\n"))
            width = max(17, min(65, int(longest * 1.10) + 4), len(headers[j]) + 6)
            widths.append(width)
        if name == "Imaging guide":
            widths = [30, 95]
        if name == CONCERNS:
            widths = [52, 18, 35, 110]
        specs[name] = dict(grid=grid, widths=widths)
    return specs


def col(j):
    return (col((j-1)//26) if j > 26 else "") + chr(65 + (j-1) % 26)


def height(row, widths):
    lines = max(sum(max(1, len(textwrap.wrap(line, int(w*.8)))) for line in str(val).split("\n"))
                for val, w in zip(row, widths))
    return str(9 + 17 * lines)


def data_rows(document):
    return document.find(NS+"sheetData")


def cells(row):
    return {re.sub("[0-9]", "", c.get("r")): "".join(c.itertext()) for c in row}


def append_authored(doc, authored, shared, spec, name):
    """Reuse the template's style IDs and convert the separate shared-string indices."""
    target = data_rows(doc)
    grid, widths = spec["grid"], spec["widths"]
    start = len(target) if name == CONCERNS else 0
    if start:
        assert start == 697 and list(cells(target[0]).values()) == grid[0]
    assert len(data_rows(authored)) == len(grid)
    for i, row in enumerate(data_rows(authored)):
        if start and i == 0:
            continue
        n = start+i if start else i+1
        out = ET.SubElement(target, NS+"row", r=str(n), customHeight="1",
                            ht=height(grid[i], widths) if i else "34")
        for c in row:
            assert c.find(NS+"f") is None
            letter = re.sub("[0-9]", "", c.get("r"))
            v = "".join(c.itertext())
            if not v:
                continue
            kind = c.get("t", "n")
            if kind == "s":
                v = shared[int(v)]
            assert kind in ("n", "s", "inlineStr", "str"), (name, c.attrib)
            style = "11" if kind == "n" else "12"
            if start or name == "Imaging records" and letter == "E":
                style = "13"
            dest = ET.SubElement(out, NS+"c", r=f"{letter}{n}", s=style if i else "9")
            if kind == "n":
                ET.SubElement(dest, NS+"v").text = v
            else:
                dest.set("t", "inlineStr")
                t = ET.SubElement(ET.SubElement(dest, NS+"is"), NS+"t")
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                t.text = v
    ref = f"A1:{col(len(widths))}{len(target)}"
    doc.find(NS+"dimension").set("ref", ref)
    doc.find(NS+"autoFilter").set("ref", ref)


def worksheet(template, name, widths):
    doc = ET.fromstring(template)
    data_rows(doc).clear()
    cols = doc.find(NS+"cols")
    cols.clear()
    for i, w in enumerate(widths, 1):
        ET.SubElement(cols, NS+"col", min=str(i), max=str(i), width=str(w), customWidth="1")
    view = doc.find(".//"+NS+"sheetView")
    view.set("showGridLines", "0")
    if name in ("Imaging guide", "Imaging experiments", "Imaging notebooks"):
        view.find(NS+"pane").attrib.update(xSplit="1", topLeftCell="B2")
    ET.SubElement(doc, NS+"pageSetup", orientation="landscape")
    return doc


def build(old, authored, specs):
    """Splice only the new sheets and the Open concerns extension into v01."""
    with zipfile.ZipFile(old) as z, zipfile.ZipFile(authored) as added:
        package = {p: z.read(p) for p in z.namelist()}
        shared = ["".join(el.itertext()) for el in ET.fromstring(added.read("xl/sharedStrings.xml"))] \
            if "xl/sharedStrings.xml" in added.namelist() else []
        wb = ET.fromstring(package[WB])
        sheets = wb.find(NS+"sheets")
        assert len(sheets) == 21 and sheets[4].get("name") == "Open concerns"
        template = package[SHEET.format(5)]
        for idx, (name, spec) in enumerate(specs.items(), 1):
            authored_sheet = ET.fromstring(added.read(SHEET.format(idx)))
            if name == CONCERNS:
                page = 5
                doc = ET.fromstring(template)
                for d in wb.iter(NS+"definedName"):
                    if d.get("localSheetId") == "4" and d.text == "'Open concerns'!$A$1:$D$697":
                        d.text = d.text[:-3] + str(696+len(spec["grid"]))
                        break
                else:
                    raise ValueError("Unexpected filter definition")
            else:
                page = 21+idx
                rid = f"rIdImaging{page}"
                doc = worksheet(template, name, spec["widths"])
                ET.SubElement(sheets, NS+"sheet", name=name, sheetId=str(page),
                              attrib={"{"+REL+"}id": rid})
                path = "/" + SHEET.format(page)
                rel = f'<Relationship Type="{REL}/worksheet" Target="{path}" Id="{rid}"/>'
                mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
                override = f'<Override PartName="{path}" ContentType="{mime}"/>'
                for member, end, new in ((RELS, b"</Relationships>", rel), (TYPES, b"</Types>", override)):
                    assert package[member].count(end) == 1
                    package[member] = package[member].replace(end, new.encode()+end)
            append_authored(doc, authored_sheet, shared, spec, name)
            if name == "Imaging directory":
                link_pages(doc,page,spec,package)
            package[SHEET.format(page)] = ET.tostring(doc, encoding="utf-8")
        package[WB] = ET.tostring(wb, encoding="utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for path, data in package.items():
            out.writestr(path, data)
    return buf.getvalue()


def reconcile(path, old, specs):
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(old / BOOK) as prev:
        for name in prev.namelist():
            if name not in (WB, RELS, TYPES, SHEET.format(5)):
                assert z.read(name) == prev.read(name), name
        before = data_rows(ET.fromstring(prev.read(SHEET.format(5))))
        after = data_rows(ET.fromstring(z.read(SHEET.format(5))))
        assert [cells(r) for r in before] == [cells(r) for r in after[:len(before)]]
        fish = rows(old / "fish-catalogue.tsv")
        def original(page):
            return [cells(r) for r in data_rows(ET.fromstring(z.read(SHEET.format(page)))) if int(r.get("r")) > 4]
        inventory = {r["A"]: r for r in original(2)}
        assert len(inventory) == len(fish)
        for f in fish:
            r = inventory[f["Fish key"]]
            for j in (2, 3, 4, 9, 43, 44, 45, 46, 47):
                assert r.get(col(j), "") == list(f.values())[j-1], (f["Fish key"], j)
        counts = Counter((f["Source experiment"], f["Condition ID"]) for f in fish)
        conditions = original(1)
        placeholders = [r for r in conditions if r["B"] == "source coverage"]
        assert len(placeholders) == 5 and all(r["E"] == "0" for r in placeholders)
        conditions = [r for r in conditions if r["B"] != "source coverage"]
        assert len(conditions) == len(counts)
        assert {(r["A"], r["B"]): int(r["E"]) for r in conditions} == counts
        new_cells = 0
        for i, (name, spec) in enumerate(specs.items(), 22):
            doc = ET.fromstring(z.read(SHEET.format(5 if name == CONCERNS else i)))
            if name == "Imaging directory":
                targets = {v.get("Id"):v.get("Target") for v in ET.fromstring(z.read(f"xl/worksheets/_rels/sheet{i}.xml.rels"))}
                links = doc.find(NS+"hyperlinks")
                assert len(targets)==len(links)==len(spec["grid"])-1
                for pos,link in enumerate(links,2):
                    assert link.get("ref")==f"D{pos}"
                    assert targets[link.get("{"+REL+"}id")] == (ATLAS/spec["grid"][pos-1][3]).resolve(strict=True).as_uri()
            data = list(data_rows(doc))
            if name == CONCERNS:
                data = [data[0], *data[len(before):]]
            assert len(data) == len(spec["grid"])
            for line, (expected, saved) in enumerate(zip(spec["grid"], data), 1):
                values = cells(saved)
                for j, value in enumerate(expected, 1):
                    raw = values.get(col(j), "")
                    actual = number(raw) if isinstance(value, (float, int)) else raw or None
                    assert value == actual, (name, line, j, value, actual)
                    new_cells += 1
    return dict(inventory_keys=len(inventory), original_condition_groups=len(counts),
                coverage_placeholders=len(placeholders), prior_concerns=len(before)-1, extension_cells_checked=new_cells,
                historical_membership_columns_unchanged=True, original_sheets_preserved=21)


def evidence(records):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode("utf-8-sig")


def run(args):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    started = datetime.now(timezone.utc)
    dest = args.destination.resolve()
    if (dest.parent != DATA.resolve() or dest.exists() or
            not re.fullmatch(r"fish-experiment-memberships-\d{8}-v\d+", dest.name)):
        raise ValueError("Expected a fresh dated catalogue folder under Processed Data")
    paths = verify_sources()
    old = paths["catalog"]
    source = read(old / "manifest.json")
    records = tables(paths)
    specs = specs_for(records)
    js = Path(__file__).with_suffix(".mjs")
    producer = {f.name: digest(f.read_bytes()) for f in (Path(__file__), js)}
    files = {f: (old / f).read_bytes() for f in source["outputs"] if f != BOOK}
    index = source["tables"].copy()
    for name in specs:
        filename = name.lower().replace(" ", "-")+".tsv"
        files[filename] = evidence(records[name])
        index[name] = dict(file=filename, rows=len(records[name]), columns=len(records[name][0]))
    with tempfile.TemporaryDirectory() as work:
        new = Path(work) / "new.xlsx"
        complete = Path(work) / BOOK
        subprocess.run([args.node, js, args.modules, new], input=json.dumps(specs).encode(), check=True)
        complete.write_bytes(build(old / BOOK, new, specs))
        subprocess.run([args.python, args.tools / "set_default_font.py", complete, "--calculation-only"], check=True)
        checks = reconcile(complete, old, specs)
        files[BOOK] = complete.read_bytes()
    assert verify_sources() == paths and directory()
    assert all(producer[f.name] == digest(f.read_bytes()) for f in (Path(__file__), js))
    dest.mkdir()
    outputs = {}
    for name, data in files.items():
        with (dest / name).open("xb") as f:
            f.write(data)
        assert (dest / name).read_bytes() == data
        outputs[name] = digest(data)
        if name in source["outputs"] and name != BOOK:
            assert outputs[name] == source["outputs"][name]
    assert reconcile(dest / BOOK, old, specs) == checks
    for name in specs:
        actual = rows(dest / index[name]["file"])
        assert actual == [{k: "" if v is None else str(v) for k,v in r.items()} for r in records[name]]
    manifest = dict(outputs=outputs, files=outputs, tables=index, checks=checks,
                    atlas=dict(path=str(ATLAS), sha256=ATLAS_SHA, links_verified=len(records["Imaging directory"])),
                    scope="Imaging evidence extension. Historical assignments and memberships unchanged. "
                          "Imaging concerns append to Open concerns. Workbook shows six decimal places at most. "
                          "Original provenance.json covers the inherited catalog only.",
                    chat=os.environ.get("CODEX_THREAD_ID"), inputs=SOURCES, producer=producer,
                    execution=dict(start=started.isoformat(), finish=datetime.now(timezone.utc).isoformat(),
                                   command=[sys.executable, "-B", "-X", "utf8", *sys.argv],
                                   node_exit=0, calculation_check_exit=0, saved_readback="passed"))
    with (dest / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    assert read(dest / "manifest.json")["outputs"] == outputs
    print(dest, checks, digest((dest / "manifest.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("destination", "node", "python", "tools", "modules"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
