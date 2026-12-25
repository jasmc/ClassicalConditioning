"""Publish the December 24 comparison of the historical catalog and selected paper figures."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import re
from tempfile import TemporaryDirectory

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import TableColumn

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT.parent
DATA = HOME / "Processed Data/paper-behavioral-reanalysis"
OLD = DATA / "fish-experiment-memberships-20261206-v1"
OUT = DATA / "fish-experiment-memberships-20261224-v1"
FIG = HOME / "Paper Figures"
F2 = FIG / "Workspace/Figures/figure-02"
RUN = F2 / "assembly/versions/figure-02-event-windows-20261207-v1"
TAG = "figure-02-event-windows-20261216-v02"
BOOK = "Historical experiment and fish inventory - paper memberships.xlsx"
OLD_LABEL = "Paper experiments using this fish"
CURRENT = "Selected Figure 2 assay and group"
PRIOR = "December 6 membership labels (historical)"
ASSAYS = {"Delay": "Delay", "3 s trace": "Fixed 3-s Trace", "10 s trace": "Fixed 10-s Trace"}
inputs = {}


def verify(path, expected=None):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is not None and value != expected:
        raise ValueError(f"Digest mismatch: {path}")
    inputs[str(path)] = value
    return path


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def dump(path, header, records):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(header)
        writer.writerows(records)


def add_tab(workbook, name, headers, records, widths):
    tab = workbook.create_sheet(name)
    tab.append(headers)
    for record in records:
        tab.append(record)
    tab.freeze_panes = "C2"
    tab.auto_filter.ref = tab.dimensions
    for cell in tab[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="274860")
    for i, width in enumerate(widths, 1):
        tab.column_dimensions[get_column_letter(i)].width = width
    return tab


def publish(dest):
    old_manifest = json.loads(verify(OLD / "manifest.json").read_bytes())
    excel_manifest = json.loads(verify(OLD / "excel-manifest.json").read_bytes())
    baseline = verify(OLD / BOOK, excel_manifest["sha256"])
    old_rows = rows(verify(OLD / "fish-catalogue.tsv", old_manifest["outputs"]["fish-catalogue.tsv"]), "\t")
    history = rows(verify(OLD / "membership-evidence.tsv", old_manifest["outputs"]["membership-evidence.tsv"]), "\t")
    state = json.loads(verify(ROOT / "docs/paper/figures/figure-02/current-state.json").read_bytes())
    display = state["frozen_display"]
    assert state["default_display"] == "frozen_display"
    freeze_path = F2 / "frozen" / TAG / "freeze.json"
    freeze = json.loads(verify(freeze_path, display["freeze_manifest"]["sha256"]).read_bytes())
    verify(FIG / "figure-02" / (TAG + "-legend.md"), display["legend"]["sha256"])
    verify(FIG / "figure-02" / (TAG + ".svg"), display["working_svg"]["sha256"])
    lock = json.loads(verify(RUN / "version-lock.json", freeze["selection_record"]["sha256"]).read_bytes())
    def locked(name):
        return verify(RUN / name, lock["files_relative_to_package"][name]["sha256"])
    roster = rows(locked("roster.csv"))
    blocks = defaultdict(list)
    for assay, folder in zip(ASSAYS, ["delay", "trace3", "trace10"]):
        for row in rows(locked(folder + "/fish-blocks.csv")):
            if row["Eligible"].lower() == "true":
                blocks[(assay, row["fish_id"])].append(row["Selected block"])
    fig1 = verify(FIG / "figure-01/figure-01-robust-z-score-20261216-v01-legend.md",
                  "584efe3031a59b174169084e4be606f7bf07d60bb213cb9720a59ffc0897ac69")
    examples = {"20221115_09": "F (control)", "20221115_07": "G (Delay)", "20230419_10": "D/E/H (3 s trace)"}
    assert all(fish in fig1.read_text(encoding="utf-8") for fish in examples)
    draft = verify(FIG / "Workspace/Figures/figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1/fish.csv",
                   "cf89d588d22b15916f403d03ec94adbee3fdef4378c5263898e1fe12ca6ef2a3")
    draft_groups = {r["fish"]: r["condition"] for r in rows(draft)}
    tex = verify(HOME / "Manuscript/main.tex")
    tex_body = re.sub(r"(?m)%.*$", "", tex.read_text(encoding="utf-8"))
    optional = re.findall(r"\\includeoptionalfigure\{[\d.]+\}\{([^}]+)\}", tex_body)
    missing = [v for v in optional if not (tex.parent / v).is_file()]
    assert len(missing) == len(optional) == 4
    ids = defaultdict(list)
    for r in old_rows:
        ids[r["Fish ID"]].append(r)
    prior_roster = {(r["Fish ID"],r["Paper experiment"],r["Group"]) for r in history if r["Roster"]=="figure2_v2_roster"}
    current_roster = {(r["fish_id"],r["assay"],r["group"]) for r in roster}
    assert len(current_roster)==len(roster)==314
    assert prior_roster==current_roster
    by_key = defaultdict(dict)
    group_counts = Counter()
    details = []
    detail_header = ["Fish ID","Fish key","Source experiment","Source condition","Figure 2 assay","Group","Roster panels","Eligible D/E/F blocks","Shared trace control","Training schedule","Roster protocol SHA-256","Historical protocol check","Figure 1 example"]
    shared = {r["fish_id"] for r in roster if r["assay"]=="10 s trace" and r["group"]=="Control"} & {r["fish_id"] for r in roster if r["assay"]=="3 s trace" and r["group"]=="Control"}
    for record in roster:
        fish, assay, group = (record[k] for k in ("fish_id","assay","group"))
        assert len(ids[fish])==1
        entry = ids[fish][0]
        key = entry["Fish key"]
        assert assay in ASSAYS and group in ("Control",assay)
        by_key[key][ASSAYS[assay]]=group
        group_counts[(assay,group)]+=1
        details.append([fish,key,entry["Source experiment"],entry["Condition ID"],ASSAYS[assay],group,record["panel_ids"],", ".join(blocks[assay,fish]) or "None",fish in shared,record["schedule"],record["protocol_sha256"],entry["Verification"],examples.get(fish,"")])
    assert len(by_key)==289 and len(shared)==25
    assert all(len({r["protocol_sha256"] for r in roster if r["fish_id"]==fish})==1 for fish in shared)
    evidence = defaultdict(set)
    for r in history:
        assay=ASSAYS.get(r["Paper experiment"],r["Paper experiment"])
        evidence[(r["Fish key"],assay)].add(r["Roster"])
    w=load_workbook(baseline)
    inv=w["Fish inventory"]
    archive=w["Paper cohort audit"]
    archive.title="Historical paper cohort audit"
    inv["A2"]="Selected Figure 2 assay and group identifies membership in the Dec 16 frozen presentation. Final whole-fish adjudication is pending. See Cohort review for scope."
    table=inv.tables["Fish"]
    assert inv["AQ4"].value==OLD_LABEL
    inv["AQ4"]=CURRENT
    table.tableColumns[-1].name=CURRENT
    extra=[PRIOR,"Selected Figure 1 example","Figure 3 draft group"]
    for column,title in enumerate(extra,44):
        inv.cell(4,column,title)
        table.tableColumns.append(TableColumn(id=column,name=title))
        inv.column_dimensions[get_column_letter(column)].width=42
    table.ref=f"A4:AT{inv.max_row}"
    if table.autoFilter:table.autoFilter.ref=table.ref
    diffs=[]
    old_with=0
    for index,r in enumerate(old_rows,5):
        key,fish,old=r["Fish key"],r["Fish ID"],r.pop(OLD_LABEL)
        assert inv.cell(index,1).value==key and (inv.cell(index,43).value or "")==old
        memberships=by_key.get(key,{})
        value=" | ".join(f"{a} ({g})" for a,g in memberships.items())
        example=examples.get(fish,"")
        candidate=draft_groups.get(fish,"")
        if candidate or example:assert len(ids[fish])==1
        fields=(value,old,example,candidate)
        for col,v in enumerate(fields,43):
            inv.cell(index,col).value=v or None
        r.update(dict(zip([CURRENT,*extra],fields)))
        prior={part.removesuffix(" (provisional)") for part in old.split(" | ")}
        historical=prior.intersection(ASSAYS.values())
        if historical:old_with+=1
        for a in sorted(historical.symmetric_difference(memberships)):
            diffs.append([fish,key,a,old,value,"Earlier evidence only" if a in historical else "Newly documented",", ".join(sorted(evidence[key,a])),candidate])
    assert old_with==352 and all(d[5]=="Earlier evidence only" for d in diffs)
    diff_header=["Fish ID","Fish key","Assay","December 6 labels","Selected Figure 2 assignments","Comparison","December 6 evidence scopes","Figure 3 draft group"]
    scope=[["Figure 2","Dec 16 frozen presentation, based on Dec 7 provisional observational analysis.",str(freeze_path)],
           ["Manuscript","Final paper inclusion unverified. Four optional figure targets in main.tex are absent, and the draft captions reserve approval.",str(tex)],
           ["Missing manuscript targets",", ".join(missing),str(tex)],
           ["Population vs contribution","Roster membership is assay-specific. The D/E/F blocks field lists eligible five-trial blocks. Contribution to individual heatmap bins or model estimates can vary.",str(RUN)],
           ["Whole-fish adjudication","Pending. Historical or draft-only status does not establish a biological exclusion.",str(FIG/"figure-02"/(TAG+"-legend.md"))],
           ["Figure 1","Three selected example fish. The example panels are recorded separately.",str(fig1)],
           ["Figure 3","Draft results have their own group field. Six fish occur in this Delay draft outside the selected Figure 2 roster.",str(draft)],
           ["Figure 4","Draft comparisons use other cohorts. Final manuscript membership is unverified.",str(tex)],
           ["Training schedule","The selected 3 s Trace group includes partially reinforced fish. Source experiment and schedule are retained.",str(RUN/"roster.csv")],
           ["Historical evidence","The December 6 labels and older paper-cohort audit retain historical, candidate and MK-801 scopes. The current column covers the three requested assays.",str(baseline)]]
    add_tab(w,"Cohort review",["Scope","Finding or limitation","Evidence"],scope,[31,120,105])
    add_tab(w,"Selected Figure 2 fish",detail_header,details,[17,72,48,30,22,18,18,24,24,32,68,31,24])
    add_tab(w,"Membership changes",diff_header,diffs,[17,72,22,54,48,24,64,25])
    w.save(dest/BOOK)
    dump(dest/"fish-catalogue.tsv",old_rows[0].keys(),[r.values() for r in old_rows])
    dump(dest/"membership-evidence.tsv",detail_header,details)
    dump(dest/"membership-changes.tsv",diff_header,diffs)
    dump(dest/"review-limits.tsv",["Scope","Finding or limitation","Evidence"],scope)
    saved=load_workbook(dest/BOOK,read_only=True)
    actual=list(saved["Fish inventory"].values)[4:]
    assert [(r[0],r[42] or "",r[43] or "") for r in actual]==[(r["Fish key"],r[CURRENT],r[PRIOR]) for r in old_rows]
    assert len(actual)==2194 and len(list(saved["Selected Figure 2 fish"].values))==315
    saved.close()
    manifest={"scope":"Selected Figure 2 population and figure-specific context. Manuscript inclusion unresolved.",
              "population":len(by_key),"shared_trace_controls":len(shared),"assay_assignments":len(details),"historical_only_assignments":len(diffs),
              "historical_only_fish":old_with-len(by_key),"counts":{f"{a} / {g}":n for (a,g),n in group_counts.items()},
              "source_sha256":inputs,"producer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "outputs":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()}}
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("source_sha256","outputs","producer_sha256")}))


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=DATA) as stage:
        # Keep the temporary directory itself available for automatic cleanup.
        bundle=Path(stage)/OUT.name
        bundle.mkdir()
        publish(bundle)
        bundle.rename(OUT)

