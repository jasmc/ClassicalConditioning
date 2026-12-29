"""Regression checks for the Figure 2 analysis boundary."""
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.paper.figure_02 import population as pop


class Figure2Selection(unittest.TestCase):
    def setUp(self):
        self.audit = pd.DataFrame([{"fish_id": "partial", "protocol_sha256": "p", "key": "other"}])
        self.reviewed = {"partial": {"family": "partial-3s", "protocol_sha256": "p"}}
        self.rows = pd.DataFrame([
            ("full", "3 s trace", "3 s trace"),
            ("shared", "3 s trace", "Control"),
            ("shared", "10 s trace", "Control"),
        ], columns=pop.MEMBERSHIP)
        self.rows["Fish key"] = ["full key", "shared key", "shared key"]
        self.rows["schedule"] = "standard"
        self.rows["Source condition"] = ["trace", "control", "control"]

    def test_schedule_and_identity_each_veto(self):
        pop._check_selection(self.rows, self.reviewed, self.audit)
        for column, value in (("schedule", "partial-3s"), ("fish_id", "partial"), ("Fish key", "other"),
                              ("Source condition", "tracepartiallyreinforced")):
            altered = self.rows.copy()
            altered.loc[0, column] = value
            with self.subTest(field=column), self.assertRaises(ValueError):
                pop._check_selection(altered, self.reviewed, self.audit)

    def test_cannot_drop_an_exclusion_from_the_audit(self):
        with self.assertRaises(ValueError):
            pop._check_selection(self.rows, self.reviewed, self.audit.iloc[:0])

    def test_shared_control_belongs_in_both_assays(self):
        with patch.object(pop, "roster", return_value=self.rows):
            pop.require_memberships(self.rows)
            pop.require_memberships(self.rows.iloc[:2], "3 s trace")
            with self.assertRaises(ValueError):
                pop.require_memberships(self.rows.assign(schedule="partial-3s"))
            with self.assertRaises(ValueError):
                pop.require_memberships(self.rows.iloc[:2])
            with self.assertRaises(ValueError):
                pop.require_memberships(self.rows.assign(fish_id=["partial", "shared", "shared"]))

    def test_same_size_roster_swap(self):
        rows = self.rows.reindex(columns=pop.IDENTITY, fill_value="saved")
        with patch.object(pop, "roster", return_value=rows):
            pop.require_roster(rows.iloc[::-1])
            for column in ("fish_id", "Fish key", "protocol_sha256", "group", "schedule", "panel_ids"):
                altered = rows.copy()
                altered.loc[0, column] = "changed"
                with self.subTest(field=column), self.assertRaises(ValueError):
                    pop.require_roster(altered)


    def test_trial_values_cannot_be_relabelled(self):
        ledger = self.rows[pop.MEMBERSHIP].assign(margin_ms=100, acquisition_cs=10, response=1.0)
        with patch.object(pop, "roster", return_value=self.rows), patch.object(pop, "table", return_value=ledger):
            pop.require_trials(ledger.iloc[::-1])
            with self.assertRaises(ValueError):
                pop.require_trials(ledger.assign(response=2.0))
            with self.assertRaises(ValueError):
                pop.require_trials(pd.concat([ledger, ledger.iloc[:1]]))

    def test_shared_ledger_keeps_figure3(self):
        records = pd.concat([self.rows, self.rows.iloc[:1].assign(fish_id="partial")], ignore_index=True)
        records["figure2"] = True
        records["figure3"] = [True, False, False, True]
        before = records.copy()
        with (patch.object(pop, "roster", return_value=self.rows),
              patch.object(pop, "_manifest", return_value={}),
              patch.object(pop, "_exclusion_audit", return_value=self.audit)):
            allowed = pop.flag_figure2(records)
            with self.assertRaises(ValueError):
                pop.flag_figure2(records.replace({"partial": "unknown"}))
        self.assertEqual(allowed.tolist(), [True, True, True, False])
        pd.testing.assert_frame_equal(records, before)

    def test_alternative_checks_the_whole_adjustment_family(self):
        source = pd.DataFrame([
            ("full", "3 s trace", "3 s trace"), ("shared", "3 s trace", "Control"),
            ("ten", "10 s trace", "10 s trace"), ("shared", "10 s trace", "Control"),
            ("delay", "Delay", "Delay"), ("other", "Delay", "Control"),
        ], columns=pop.MEMBERSHIP)
        fish = pd.DataFrame([
            ("D", "full", "trace"), ("D", "shared", "control"),
            ("E", "ten", "trace"), ("E", "shared", "control"),
            ("H", "delay", "delay"), ("H", "other", "control"),
            ("J0", "separate", "delay"),
            ("J10", "other dose", "delay"), ("J100", "high dose", "delay"),
        ], columns=["scope", "fish_id", "condition_id"])
        fish = fish.loc[fish.index.repeat(3)].reset_index(drop=True)
        fish["phase"] = ["PT", "ET", "LT"] * (len(fish) // 3)
        tests = pd.DataFrame([
            (scope, family) for scope in fish.scope.unique()
            for family in ["zero"] * 6 + ["between"] * 3 + ["change"] * 3 + ["within"] * 6
        ], columns=["scope", "family"])
        with (patch.object(pop, "roster", return_value=source),
              patch.object(pop, "_manifest", return_value={}),
              patch.object(pop, "_exclusion_audit", return_value=self.audit),
              patch.object(pop, "table", side_effect=lambda name: fish if name.endswith("fish.csv") else tests)):
            pop.alternative()
            with patch.object(pop, "table", side_effect=[fish, tests.iloc[:-1]]), self.assertRaises(ValueError):
                pop.alternative()
            for index in (0, len(fish) - 1):
                original = fish.loc[index, "fish_id"]
                fish.loc[index, "fish_id"] = "partial"
                with self.assertRaises(ValueError):
                    pop.alternative()
                fish.loc[index, "fish_id"] = original
            fish.loc[0, "fish_id"] = "shared"
            with self.assertRaises(ValueError):
                pop.alternative()

    def test_input_and_diagnostics_cannot_substitute_for_current_products(self):
        with patch.object(pop, "_manifest", return_value={"files": {"schedule-audit.csv": "digest"}}):
            for name in ("schedule-audit.csv", "../roster.csv", "E-comparison.csv", "trajectory-comparison.csv"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pop.table(name)

    def test_direct_reader_rejects_replaced_bytes_before_parsing(self):
        with patch.object(pop, "_manifest", return_value={"files": {"roster.csv": "0" * 64}}):
            with patch.object(pop.Path, "is_junction", return_value=False), patch.object(
                pop.Path, "is_symlink", return_value=False
            ), patch.object(pop.Path, "open", return_value=pop.BytesIO(b"pooled")):
                with self.assertRaisesRegex(ValueError, "input changed"):
                    pop.table("roster.csv")

    def test_both_layouts_reject_direct_old_bytes(self):
        with patch.object(pop, "artwork", return_value=b"approved"):
            for name in ("main", "alternative"):
                pop.require_artwork(b"approved", name)
                with self.subTest(layout=name), self.assertRaises(ValueError):
                    pop.require_artwork(b"legacy pooled", name)


if __name__ == "__main__":
    unittest.main()
