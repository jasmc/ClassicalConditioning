"""Independent Figure 3 fixtures. No project data, refit or output needed."""
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.paper.figure_03 import population as gate


def csv(table, sep=","):
    return table.to_csv(index=False, sep=sep).encode()


def example():
    # Two flagged acquisitions and separate display numbers for the others.
    rows = []
    for i in range(36):
        control = i >= 20
        rows.append(dict(fish=f"20260101_{i:02}", code=f"{'U' if control else 'P'}{i:02}",
                         condition="Control" if control else "Delay", series=2026,
                         schedule="standard 94 CS/79 US", mode="observation_only",
                         list22=i == 0, list25=i == 35, either=i in (0, 35),
                         Discarded="Yes" if i == 0 else "", current_rule_eligible=True))
    audit = pd.DataFrame(rows)
    audit["Fish key"] = "key " + audit.fish
    audit["Whole fish review"] = gate.PENDING
    audit["QC status"] = "passed and analyzed"
    catalog = audit.rename(columns={"fish": "Fish ID"})
    keep = audit.loc[~audit.either].copy()
    keep["day"] = 20260101
    keep["label"] = [f"D{i:02}" for i in range(1, 20)] + [f"U{i:02}" for i in range(1, 16)]
    trials = pd.MultiIndex.from_product([keep.label, range(5, 95)], names=["label", "trial"])
    trials = trials.to_frame(index=False).assign(raw=0.1)
    trials.loc[2, "raw"] = float("nan")
    refs = trials[["label", "trial"]].merge(
        pd.DataFrame({"mode": ["inclusive", "other_days"]}), how="cross")
    refs = refs.assign(pool=0, members="", n=0)
    refs.loc[(refs.label == "D01") & (refs["mode"] == "inclusive"), ["pool", "members", "n"]] = [1, "U01", 1]
    members = catalog.rename(columns={"condition": "Group", "schedule": "Training schedule"})
    members["Figure 2 assay"] = "Delay"
    return {"membership-evidence.tsv": csv(members, "\t"),
            "audit.csv": csv(audit), "roster.csv": csv(keep), "trials.csv": csv(trials),
            "peers.csv": b"label,mode,peer\nD01,inclusive,U01\n", "references.csv": csv(refs),
            "processing.tsv": csv(catalog, "\t"), "fish-catalogue.tsv": csv(catalog, "\t"),
            "Discarded_fish_IDs.txt": b"'20260101_00'\n", "Fish to discard.txt": b"20260101_35 reason\n"}


def reader(**changes):
    with patch.object(gate, "_evidence", return_value={**example(), **changes}):
        return gate.DelayInputs(scope="exploratory")


class EligibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = reader()

    def test_primary_and_unknown_scope_blocked_before_read(self):
        with patch.object(gate, "_evidence") as read:
            for scope in ("primary", "Primary", "", None):
                with self.assertRaisesRegex(ValueError, "approved primary"):
                    gate.DelayInputs(scope=scope)
            read.assert_not_called()

    def test_crosswalk_and_gaps_survive_row_order(self):
        data = self.inputs
        data.require_targets(data.roster().iloc[::-1])
        trials = data.trials()
        data.require_trials(trials.iloc[::-1])
        self.assertEqual(trials.raw.isna().sum(), 1)
        self.assertEqual(trials.loc[trials.label.eq("U01"), "code"].unique().tolist(), ["U20"])

    def test_equal_counts_cannot_hide_swaps(self):
        for col in gate.IDENTITY:
            roster = self.inputs.roster()
            if col in ("day", "series"):
                roster.loc[0, col] += 1
            else:
                roster.loc[0, col] = "20260101_00"
            with self.subTest(col=col), self.assertRaises(ValueError):
                self.inputs.require_targets(roster)
        roster = self.inputs.roster()
        roster.loc[[0, 1], "label"] = ["D02", "D01"]
        with self.assertRaises(ValueError):
            self.inputs.require_targets(roster)

    def test_only_retained_controls_and_no_self(self):
        focal = "20260101_20"
        pool = self.inputs.control_trials(focal)
        self.assertEqual(pool.fish.nunique(), 14)
        self.assertTrue(pool.condition.eq("Control").all())
        self.assertNotIn(focal, set(pool.fish))
        self.assertEqual(len(self.inputs.control_trials(focal, [])), 0)
        self.assertEqual(len(self.inputs.control_trials(focal, ["20260101_21"])), 90)
        for bad in (focal, "20260101_01", "20260101_35", "U01", "20260101_21"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.inputs.control_trials(focal, ["20260101_21", bad])
        with self.assertRaises(ValueError):
            self.inputs.control_trials("20260101_00")

    def test_missing_duplicate_and_modified_trial(self):
        data = self.inputs
        trials = data.trials()
        with self.assertRaises(ValueError):
            data.require_trials(trials.iloc[1:])
        trials.loc[2, "raw"] = 0.1
        with self.assertRaises(ValueError):
            data.require_trials(trials)
        trials = data.trials()
        trials.loc[1, "trial"] = 5
        with self.assertRaises(ValueError):
            data.require_trials(trials)
        data.require_trials(data.trials())

    def test_mismatch_in_historical_list_or_catalog(self):
        for value in (b"Control", b"key ", b"standard", b"20260101_00"):
            altered = example()["membership-evidence.tsv"].replace(value, b"changed", 1)
            with self.assertRaisesRegex(ValueError, "membership"):
                reader(**{"membership-evidence.tsv": altered})
        for name in ("Discarded_fish_IDs.txt", "Fish to discard.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                reader(**{name: b""})
        q = example()["processing.tsv"].replace(gate.PENDING.encode(), b"accepted", 1)
        with self.assertRaisesRegex(ValueError, "processing.tsv"):
            reader(**{"processing.tsv": q})

    def test_bad_saved_peer_and_hidden_contributor(self):
        with self.assertRaises(ValueError):
            reader(**{"peers.csv": b"label,mode,peer\nD01,inclusive,D02\n"})
        refs = example()["references.csv"].replace(b"U01", b"U02", 1)
        with self.assertRaisesRegex(ValueError, "contributors"):
            reader(**{"references.csv": refs})

    def test_stale_digest_and_missing_evidence(self):
        with patch.object(Path, "glob", return_value=[gate.SOURCE_CATALOG]):
            with self.assertRaisesRegex(ValueError, "current fish catalog"):
                gate._catalog({})
        with patch.object(Path, "glob", return_value=[gate.CATALOG]):
            source = {"outputs": {"processing.tsv": "bound"}}
            current = {"inputs": {"catalog": ["wrong", "digest"]}, "outputs": {},
                       "execution": {"saved_readback": "passed", "node_exit": 0, "calculation_check_exit": 0}}
            for why in ("lineage", "inherited"):
                with patch.object(gate, "_read", side_effect=[json.dumps(source), json.dumps(current)]):
                    with self.assertRaisesRegex(ValueError, why):
                        gate._catalog({str(gate.SOURCE_CATALOG / "manifest.json"): "digest"})
                current["inputs"]["catalog"][0] = gate.SOURCE_CATALOG.name
        with self.assertRaisesRegex(ValueError, "Changed Figure 3 input"):
            gate._read(Path(__file__), "0" * 64)
        with self.assertRaises(FileNotFoundError):
            gate._read(Path(__file__).with_suffix(".absent"), "0" * 64)


@unittest.skipUnless(gate.RUN.is_dir(), "Local Figure 3 study unavailable")
class RetainedStudyTests(unittest.TestCase):
    def test_pooled_contributors_before_and_after_selection(self):
        # Same targets and scoring method, different inputs to the pooled fit.
        data = gate.DelayInputs(scope="exploratory")
        data.require_trials(data.trials())
        retained = set(data.roster().fish)
        source = gate.AUDIT.parent
        digest = "be323c54075314284494dfa0cc7fe81806d5e6bf885ae0fb0c704bae6d821f28"
        manifest = json.loads(gate._read(source / "manifest.json", digest))
        self.assertEqual(manifest["status"], "complete")

        def read(name):
            raw = gate._read(source / name, manifest["files"][name])
            return pd.read_csv(BytesIO(raw), keep_default_na=False)

        fits = read("fits.csv").set_index(["scenario", "fit"], verify_integrity=True)
        direct = read("direct.csv")
        for scenario in ("Original", "Without either"):
            rows = direct[direct.scenario.eq(scenario) & direct.fish.isin(retained)]
            self.assertEqual(set(rows.fish), retained)
            for row in rows.itertuples():
                members = fits.at[(scenario, row.fit), "contributors"].split("|")
                if scenario == "Original":
                    with self.assertRaises(ValueError):
                        data.require_controls(row.fish, members)
                else:
                    data.require_controls(row.fish, members)


if __name__ == "__main__":
    unittest.main()
