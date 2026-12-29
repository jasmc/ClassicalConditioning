"""Export the fish catalogue with roster-backed paper memberships."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import xml.etree.ElementTree as ET
import zipfile

from classical_conditioning.pc_working_storage import PC_VOLUME_GUID, _volume_guid

HOME = Path("F:/Analysis + Paper")
DATA = HOME / "Processed Data"
CATALOGUE = HOME / "Paper Figures/Recovery/Maintenance Records/repository-history/2026-12-06-cross-drive-catalogue"
MEMBERSHIP_RUN = DATA / "paper-behavioral-reanalysis/fish-experiment-memberships-20261206-v1"
MK = DATA / "paper-behavioral-reanalysis/mk801-delay-fixed3s-20261206-v1"
INPUTS = DATA / "paper-behavioral-reanalysis/catalogue-inputs-20261202-v01"
WORKBOOK = INPUTS / "Historical experiment and fish inventory - corrected 2026-12-02.xlsx"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
DISPLAY = "Paper experiments using this fish"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sheet(book, number):
    rows = ET.fromstring(book.read(f"xl/worksheets/sheet{number}.xml"))
    table = []
    for row in rows.iter(f"{NS}row"):
        if int(row.attrib["r"]) < 4:
            continue
        table.append({c.attrib["r"].rstrip("0123456789"): "".join(c.itertext()) for c in row})
    headers, *body = table
    return [{label: row.get(col, "") for col, label in headers.items()} for row in body if row]


def verify_saved(verified, inventory):
    """Check the issued catalogue against its bound inputs without replaying retired studies."""
    manifest = json.loads(verified(MEMBERSHIP_RUN / "manifest.json",
        "75a8f7881c7732a4ce0049b9412583fcaaaa6df54aa2c399042d3505aebff26e"))
    verified(INPUTS / "inventory-source.xlsx",
             "9d22c71d46e5728ed1ba55c99ed91123da68645323990827c15ac2605e1fac26")

    def table(name):
        body = verified(MEMBERSHIP_RUN / name, manifest["outputs"][name])
        return csv.DictReader(io.StringIO(body.decode("utf-8-sig")), delimiter="\t")

    keys = {row["Fish key"]: row["Fish ID"] for row in inventory}
    roster = list(table("fish-catalogue.tsv"))
    if (len(keys) != len(inventory) or len(keys) != manifest["summary"]["inventory_rows"]
            or [(r["Fish key"], r["Fish ID"], r["Experiment"]) for r in inventory] !=
               [(r["Fish key"], r["Fish ID"], r["Source experiment"]) for r in roster]):
        raise ValueError("Saved catalogue identities or source experiments changed")
    seen = set()
    unresolved = 0
    for row in table("membership-evidence.tsv"):
        key = row["Fish key"]
        if not key:
            unresolved += 1
        elif keys.get(key) != row["Fish ID"]:
            raise ValueError("Saved membership identity changed")
        else:
            seen.add(key)
    if (len(seen) != manifest["summary"]["rows_with_membership"]
            or unresolved != manifest["summary"]["unresolved_links"]):
        raise ValueError("Saved membership coverage changed")
    print("Verified saved membership baseline and workbook inputs. No historical replay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--publish", action="store_true")
    modes.add_argument("--verify-saved", action="store_true",
                       help="Validate the saved baseline without reading retired study inputs.")
    args = parser.parse_args()
    if _volume_guid(Path("F:/")) != PC_VOLUME_GUID:
        raise ValueError("The catalogue volume is not the enrolled project disk")
    provenance = {}

    def verified(path, expected=None):
        path = Path(path).absolute()
        if ".." in path.parts:
            raise ValueError(f"Unverified path: {path}")
        old_figures = HOME / "ClassicalConditioning Outputs/figures"
        if path.is_relative_to(old_figures):
            path = HOME / "Paper Figures/Workspace/Figures" / path.relative_to(old_figures)
        former = Path("F:/Digested Data")
        if path.is_relative_to(former):
            path = DATA / path.relative_to(former)
        if not path.is_relative_to(HOME) or any(
            p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            for p in (*reversed(path.parents), path)
        ):
            raise ValueError(f"Unverified path: {path}")
        raw = path.read_bytes()
        actual = digest(raw)
        if expected and actual != expected:
            raise ValueError(f"Source digest differs: {path}")
        provenance[str(path)] = actual
        return raw

    original = verified(WORKBOOK, "d171f844e68bb7c4cfa76598cecd1806236ddce1ed31193bd5720f2d29d40c3b")
    with zipfile.ZipFile(io.BytesIO(original)) as book:
        inventory, historical = sheet(book, 2), sheet(book, 3)
    if args.verify_saved:
        return verify_saved(verified, inventory)
    keys = {row["Fish key"]: row for row in inventory}
    assert len(keys) == len(inventory) == 2194
    by_id = defaultdict(list)
    for key, row in keys.items():
        by_id[row["Fish ID"]].append(key)
    evidence = defaultdict(set)
    unresolved = set()

    def add(fish, experiment, group, scope, source, key=None):
        if not key:
            if len(by_id[fish]) != 1:
                unresolved.add((fish, experiment, group, scope, source))
                return
            key = by_id[fish][0]
        if key not in keys or keys[key]["Fish ID"] != fish:
            raise ValueError(f"Identity conflict: {fish}, {key}")
        evidence[key].add((experiment, group, scope, source))

    for row in historical:
        if row["Roster status"] == "Used":
            add(row["Recording ID"], row["Paper assay"], row["Paper group"],
                "Figure 2 historical membership", "Corrected inventory, Paper cohort audit", row["Inventory fish key"] or None)

    index = json.loads(verified(CATALOGUE / "fish-processing-versions.json"))
    sources = index["figure_inputs"]

    def rows(spec):
        return csv.DictReader(io.StringIO(verified(spec["path"], spec["sha256"]).decode("utf-8-sig")))

    for name in ("figure2_v2_roster", "figure2_presentation_v1_roster", "figure2_latest_pipeline_v1_roster"):
        for row in rows(sources[name]):
            add(row["fish_id"], row["assay"], row["group"], "Figure 2 saved roster", name)
    for panel in ("2e", "2h"):
        name = f"figure2_october_review_{panel}"
        for fish in {row["fish_id"] for row in rows(sources[name])}:
            add(fish, "Fixed 3-s Trace", "", "Figure 2 historical membership", name)
    for row in rows(sources["figure3_december_delay"]["results"]):
        add(row["fish"], "Delay", "", "Figure 3 saved result", "Figure 3 December Delay results")
    example = sources["figure1_december_examples"]
    cells = json.loads(verified(example["path"], example["sha256"]))["panel_cells"]
    for panel, fish, assay, group in (
        ("F", "20221115_09", "Delay", "Control"),
        ("G", "20221115_07", "Delay", "Delay"),
        ("H", "20230419_10", "Fixed 3-s Trace", "Conditioned"),
    ):
        assert cells[panel]["recording"] == fish
        add(fish, assay, group, f"Figure 1{panel} example", "Figure 1 panel audit")

    retained = json.loads(verified(MK / "zero-dose-reuse.json", "34edea018dee725756b93654e09503e5d177aa8c3126800320240177d50d68a7"))
    for row in retained["verified_acquisitions"]:
        experiment = "Delay MK-801" if row["assay"] == "Delay" else "Fixed 3-s Trace MK-801"
        add(row["recording_id"], experiment, f"{row['condition']}, 0 µM", "MK-801 shared observation, provisional", "MK-801 zero-dose reuse verification")
        add(row["recording_id"], row["assay"], row["condition"], "Untreated observational roster, provisional", "MK-801 zero-dose reuse verification")

    canonical = {"3 s trace": "Fixed 3-s Trace", "3strace": "Fixed 3-s Trace",
                 "10 s trace": "Fixed 10-s Trace", "10strace": "Fixed 10-s Trace",
                 "fixed 3-s trace": "Fixed 3-s Trace", "fixed 10-s trace": "Fixed 10-s Trace"}
    for row in inventory:
        key = row["Fish key"]
        row["Source experiment"] = row.pop("Experiment")
        uses = defaultdict(set)
        for experiment, _, scope, _ in evidence.get(key, ()):
            uses[canonical.get(experiment.casefold(), experiment)].add(scope)
        row[DISPLAY] = " | ".join(
            experiment if any("provisional" not in label for label in labels) else f"{experiment} (provisional)"
            for experiment, labels in sorted(uses.items())
        )
    fields = list(inventory[0])
    fields.remove("Source experiment")
    fields.remove(DISPLAY)
    fields[2:2] = ["Source experiment", DISPLAY]
    stats = {"inventory_rows": len(inventory), "rows_with_membership": len(evidence),
             "unresolved_links": len(unresolved), "zero_dose_inputs": len(retained["verified_acquisitions"])}
    for fish in ("20240607_01", "20230419_01"):
        row = keys[by_id[fish][0]]
        assert "MK-801" in row[DISPLAY] and " | " in row[DISPLAY]
        print(fish, row[DISPLAY])
    print(stats)
    if not args.publish:
        return
    destination = MEMBERSHIP_RUN
    destination.mkdir()
    catalogue = destination / "fish-catalogue.tsv"
    with catalogue.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(inventory)
    with catalogue.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream, delimiter="\t")) == inventory
    ledger = destination / "membership-evidence.tsv"
    with ledger.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["Fish ID", "Fish key", "Paper experiment", "Group", "Evidence status", "Roster"])
        for key in sorted(evidence):
            for membership in sorted(evidence[key]):
                writer.writerow([keys[key]["Fish ID"], key, *membership])
        for fish, experiment, group, scope, source in sorted(unresolved):
            writer.writerow([fish, "", experiment, group, f"Identity unresolved: {scope}", source])
    manifest = {"summary": stats, "inputs": provenance, "producer": str(Path(__file__).absolute()),
                "producer_sha256": digest(Path(__file__).read_bytes()),
                "outputs": {f.name: digest(f.read_bytes()) for f in (catalogue, ledger)}}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
