"""Publish the roster-backed membership column in the original Excel catalogue."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

from fish_catalogue_memberships import CATALOGUE, DISPLAY, NS, WORKBOOK, sheet

SHEET = "xl/worksheets/sheet2.xml"
TABLE = "xl/tables/table2.xml"
ET.register_namespace("", NS[1:-1])

ARTIFACT = """
import fs from 'node:fs/promises';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
const [modules, original, input, output] = process.argv.slice(1);
const require = createRequire(modules + '/catalogue-builder.cjs');
const { FileBlob, SpreadsheetFile, Workbook } = await import(
  pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const source = await SpreadsheetFile.importXlsx(await FileBlob.load(original));
const fish = source.worksheets.getItem('Fish inventory');
if (fish.getRange('A4:C4').values[0].join('|') !== 'Fish key|Fish ID|Experiment') {
  throw new Error('Unexpected Fish inventory header');
}
const catalogue = Workbook.create();
const column = catalogue.worksheets.add('Memberships');
const values = JSON.parse(await fs.readFile(input, 'utf8'));
column.getRange('A1:A' + values.length).values = values.map(value => [value]);
const result = await SpreadsheetFile.exportXlsx(catalogue);
await result.save(output);
"""


def authored_cells(path):
    with zipfile.ZipFile(path) as workbook:
        shared = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            xml = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared = ["".join(el.itertext()) for el in xml]
        for cell in ET.fromstring(workbook.read("xl/worksheets/sheet1.xml")).iter(NS + "c"):
            if cell.attrib["r"].startswith("A"):
                value = "".join(cell.itertext())
                yield int(cell.attrib["r"][1:]), shared[int(value)] if cell.get("t") == "s" else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True)
    parser.add_argument("--modules", required=True)
    args = parser.parse_args()
    destination = CATALOGUE / "fish-experiment-memberships-20261206-v1"
    tsv = destination / "fish-catalogue.tsv"
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert hashlib.sha256(tsv.read_bytes()).hexdigest() == manifest["outputs"][tsv.name]
    with tsv.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream, delimiter="\t"))
    output = destination / "Historical experiment and fish inventory - paper memberships.xlsx"
    assert hashlib.sha256(WORKBOOK.read_bytes()).hexdigest() == "d171f844e68bb7c4cfa76598cecd1806236ddce1ed31193bd5720f2d29d40c3b"
    assert not output.exists()
    with zipfile.ZipFile(WORKBOOK) as original:
        old_rows = sheet(original, 2)
        assert [x["Fish key"] for x in old_rows] == [x["Fish key"] for x in data]
        values = [DISPLAY, *(x[DISPLAY] for x in data)]
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            source = path / "column.json"
            source.write_text(json.dumps(values), encoding="utf-8")
            authored = path / "column.xlsx"
            subprocess.run([args.node, "--input-type=module", "-e", ARTIFACT, args.modules,
                            str(WORKBOOK.absolute()), str(source), str(authored)], check=True)
            cells = dict(authored_cells(authored))
            assert [cells.get(i, "") for i in range(1, len(values) + 1)] == values
        # Merge the authored column into the existing package. Preserve the other
        # tabs, tables, styles, and formulas as original ZIP members.
        worksheet = ET.fromstring(original.read(SHEET))
        worksheet.find(NS + "dimension").set("ref", "A1:AQ2198")
        columns = worksheet.find(NS + "cols")
        ET.SubElement(columns, NS + "col", min="43", max="43", width="62", customWidth="1")
        for row in worksheet.iter(NS + "row"):
            ordinal = int(row.get("r"))
            value = cells.get(ordinal - 3, "")
            if ordinal < 4 or not value:
                continue
            cell = ET.SubElement(row, NS + "c", r=f"AQ{ordinal}", t="inlineStr")
            template = row.find(f"{NS}c[@r='AP{ordinal}']")
            if template is not None and "s" in template.attrib:
                cell.set("s", template.attrib["s"])
            ET.SubElement(ET.SubElement(cell, NS + "is"), NS + "t").text = value
        table = ET.fromstring(original.read(TABLE))
        table.set("ref", "A4:AQ2198")
        auto_filter = table.find(NS + "autoFilter")
        if auto_filter is not None:
            auto_filter.set("ref", "A4:AQ2198")
        columns = table.find(NS + "tableColumns")
        columns.set("count", "43")
        ET.SubElement(columns, NS + "tableColumn", id="43", name=DISPLAY)
        staging = output.with_suffix(".pending")
        with zipfile.ZipFile(staging, "x", compression=zipfile.ZIP_DEFLATED) as result:
            for name in original.namelist():
                contents = {SHEET: ET.tostring(worksheet), TABLE: ET.tostring(table)}
                result.writestr(name, contents.get(name, original.read(name)))
        with zipfile.ZipFile(staging) as result:
            assert result.testzip() is None
            for name in set(original.namelist()) - {SHEET, TABLE}:
                assert result.read(name) == original.read(name), name
            catalogue = sheet(result, 2)
            assert [row.pop(DISPLAY) for row in catalogue] == values[1:]
            assert catalogue == old_rows
        assert not output.exists()
        staging.rename(output)
    receipt = destination / "excel-manifest.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump({"source": str(WORKBOOK), "catalogue_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                   "producer": str(Path(__file__)), "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                   "verified_rows": len(data)}, stream, indent=2)
    print(output, len(data), "rows verified", flush=True)


if __name__ == "__main__":
    main()
