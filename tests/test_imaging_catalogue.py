"""Small independent checks for imaging catalog identities and workbook readback."""
import csv
import io
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from scripts.reviews import imaging_catalogue as cat


class CatalogTests(unittest.TestCase):
    def test_only_strip_terminal_imaging_component(self):
        self.assertEqual(cat.key_path("D:/Images/2p-11/Imaging", True), r"d:\images\2p-11")
        self.assertNotEqual(cat.key_path("D:/Images/2p-11/Imaging", True),
                            cat.key_path("D:/Images/2p-1", True))
        self.assertEqual(cat.key_path("D:/Imaging/file.xls", True), r"d:\imaging\file.xls")
        self.assertEqual(cat.key_path(None), "")

    def test_same_path_cannot_select_two_fish(self):
        records = [{"Fish key": "A", "Imaging paths": "D:/Test/Fish/Imaging"},
                   {"Fish key": "B", "Imaging paths": "d:/test/fish"}]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            cat.lookup(records, "Imaging paths")
        with self.assertRaisesRegex(ValueError, "Repeated"):
            cat.unique(records * 2, "Fish key")

    def test_changed_manifest_rejected_before_reading_members(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "Unverified manifest"):
                cat.verify_sources()

    def test_evidence_keeps_unknown_zero_and_newlines_distinct(self):
        records = [{"Clock": None, "Flags": "one\ntwo", "US": 0, "ID": "20241022_02"}]
        data = cat.evidence(records).decode("utf-8-sig")
        row, = csv.DictReader(io.StringIO(data), delimiter="\t")
        self.assertEqual(row, {"Clock": "", "Flags": "one\ntwo", "US": "0", "ID": "20241022_02"})
        for value in ("nan", "-inf"):
            with self.assertRaises(ValueError):
                cat.number(value)

    def test_authored_rows_preserve_sparse_cells_and_numeric_types(self):
        tag = cat.NS
        doc = ET.Element(tag+"worksheet")
        ET.SubElement(doc, tag+"dimension")
        ET.SubElement(doc, tag+"sheetData")
        ET.SubElement(doc, tag+"autoFilter")
        source = ET.fromstring(f'<worksheet xmlns="{tag[1:-1]}"><sheetData>'
                               '<row><c r="A1" t="s"><v>0</v></c></row>'
                               '<row><c r="A2" t="s"><v>1</v></c><c r="C2"><v>0</v></c></row>'
                               '</sheetData></worksheet>')
        spec = {"widths": [22, 18, 18], "grid": [["ID", None, None], ["01", None, 0]]}
        cat.append_authored(doc, source, ["ID", "01"], spec, "Imaging timing")
        self.assertEqual(cat.cells(cat.data_rows(doc)[1]), {"A": "01", "C": "0"})
        self.assertEqual(doc.find(tag+"autoFilter").get("ref"), "A1:C2")
        self.assertIsNotNone(cat.data_rows(doc)[1][1].find(tag+"v"))
        self.assertEqual(cat.col(29), "AC")


if __name__ == "__main__":
    unittest.main()
