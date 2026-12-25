"""Plan 20 A. Test assigned groups separately from individual exposure and eligibility."""
from dataclasses import replace
from itertools import combinations
import unittest

import pandas as pd

from classical_conditioning.config.domain import ConditionSpec
from classical_conditioning.config.experiments import (
    get_experiment_spec, matched_condition_pair, resolve_condition,
)
from classical_conditioning.config.spaced_delay import experiment_id, map_cue, pairs
from classical_conditioning.exceptions import ConfigurationError
from classical_conditioning.ingestion.protocol_verification import evaluate_protocol
from tests.test_protocol_verification import audit, codes, session


# Expected IDs from acquisition conventions, independent of the spec builder.
ASSAYS = {
    "allDelay": ("delay", {"": None}),
    "all3sTrace": ("trace", {"": None}),
    "all10sTrace": ("trace", {"": None}),
    "delaymk801": ("delay", {"nomk801": 0, "lowmk801": 10, "highmk801": 100}),
    "tracemk801": ("trace", {"nomk801": 0, "mk801": 100}),
    "tracepuromycin": ("trace", {"nopuromycin": 0, "puromycin": 5}),
    **{f"delaySpacedPuromycin5mg-{b}": (
        "delay", {f"spacednopuromycin-{b}": 0, f"spacedpuromycin-{b}": 5}
    ) for b in (1, 2)},
}
PENDING = "treatment" not in ConditionSpec.__dataclass_fields__
HOLD = "Plan 20 A integration pending release of the pinned B producer"


def spaced(block, paired=True):
    # Independent clocks, four priming pulses and the reviewed physical ordinals.
    n, first, catches, short = ((64, 15, {30, 39, 50, 59}, 18) if block == 1
                                else (60, 31, {41, 55}, 15))
    events = [("Cycle", i * 100000, i * 100000 + 10000) for i in range(1, n + 1)]
    starts = [1000, 2000, 3000, 4000] + [120000 + i * 60000 for i in range(short - 4)]
    events.extend(("Reinforcer", t, t + (50 if block == 1 else 100)) for t in starts)
    for i in range(first, n + 1):
        if i not in catches:
            t = i * 100000 + (9000 if paired or block == 2 else 40000)
            events.append(("Reinforcer", t, t + 100))
    if block == 2:
        events.append(("Reinforcer", 6100000, 6100500))
    return pd.DataFrame(sorted(events, key=lambda e: e[1]), columns=["Type", "Beg", "End"])


def check(frame, block, arm="delay", suffix="puromycin"):
    return evaluate_protocol(frame, f"20231116_01_{arm}Spaced{suffix}-{block}_black",
                             experiment_name=experiment_id(block))


@unittest.skipIf(PENDING, HOLD)
class DrugMatchingTests(unittest.TestCase):
    def test_full_matrix_including_unknown_and_cross_block_ids(self):
        universe = {r + s for arm, doses in ASSAYS.values()
                    for r in ("control", arm) for s in doses} | {"unknown"}
        for assay, (arm, doses) in ASSAYS.items():
            expected = {frozenset(("control"+s, arm+s)): ("control"+s, arm+s) for s in doses}
            spec = get_experiment_spec(assay)
            self.assertEqual({c.condition_id for c in spec.conditions}, set().union(*expected))
            for a, b in combinations(sorted(universe), 2):
                ids = {a, b}
                self.assertEqual(matched_condition_pair(assay, ids), expected.get(frozenset(ids)),
                                 (assay, ids))
            for ids in (set(), {"control"}, universe):
                self.assertIsNone(matched_condition_pair(assay, ids))
            for c in spec.conditions:
                dose = doses[c.condition_id.removeprefix("control").removeprefix(arm)]
                block = int(assay[-1]) if "Spaced" in assay else None
                key = (("MK-801", dose, None, None) if "mk801" in assay else
                       ("puromycin", None, dose, block) if dose is not None else
                       (None, None, None, None))
                self.assertEqual(c.treatment_key, key)

    def test_invalid_units_and_missing_dose(self):
        c = get_experiment_spec("tracepuromycin").conditions[0]
        for changes in (dict(dose_um=5), dict(dose_mg_l=None), dict(treatment=None),
                        dict(dose_mg_l=-1), dict(dose_mg_l=False), dict(recording_block=3)):
            with self.assertRaises(ConfigurationError):
                replace(c, **changes)

    def test_malformed_events_and_aliases(self):
        for block in (1, 2):
            frame = spaced(block)
            for value in (None, float("inf"), 1.5, "invalid"):
                bad = frame.astype({"Beg": object})
                bad.loc[0, "Beg"] = value
                result = check(bad, block)
                self.assertIn("invalid_timestamps", codes(result))
                self.assertIn("event_count_mismatch", codes(result))
                self.assertEqual(result["events"][-1]["source_row"], len(frame))
            self.assertIn("filename_experiment_mismatch",
                          codes(check(frame, block, suffix="puro-mycin")))
        self.assertIn("control_has_fixed_pairing", codes(check(spaced(1), 1, "control")))


class DrugProtocolTests(unittest.TestCase):
    def test_trace_puromycin(self):
        for suffix in ("NoPuromycin", "Puromycin"):
            result = audit(session(), "Trace"+suffix, "tracepuromycin")
            self.assertEqual(result["status"], "pass", result["findings"])
            self.assertIn("paired_timing_mismatch",
                          codes(audit(session(9000), "Trace"+suffix, "tracepuromycin")))
            self.assertIn("control_has_fixed_pairing",
                          codes(audit(session(), "Control"+suffix, "tracepuromycin")))
            self.assertIn("us_count", codes(audit(session().iloc[:-1], "Trace"+suffix, "tracepuromycin")))

    def test_phases_catches_roles_and_clocks(self):
        for block in (1, 2):
            phases = (["startup"]*4 + ["baseline"]*10 + ["training"]*50 if block == 1
                      else ["retention"]*30 + ["retraining"]*30)
            self.assertEqual([map_cue(block, i+1) for i in range(len(phases))], phases)
            catches = {30, 39, 50, 59} if block == 1 else {41, 55}
            spec = get_experiment_spec(experiment_id(block))
            self.assertEqual({t.trial_number for t in spec.analysis_trials if t.catch}, catches)
            self.assertEqual(pairs(block, False), {} if block == 1 else pairs(2, True))
            for arm in ("control", "delay"):
                frame = spaced(block, arm == "delay")
                for suffix in ("NoPuromycin", "Puromycin"):
                    result = check(frame, block, arm, suffix)
                    self.assertEqual(result["status"], "pass", result["findings"])
                    token = f"{arm}Spaced{suffix}{block}"
                    self.assertEqual(resolve_condition(experiment_id(block), token), result["condition_id"])
                    with self.assertRaises(ConfigurationError):
                        resolve_condition(experiment_id(3-block), token)
            self.assertIn("event_count_mismatch", codes(check(spaced(block).iloc[:-1], block)))

    def test_timing_boundaries(self):
        for block, index, allowed, code in (
            (1, 0, (25, 75), "us_pulse_duration"),
            (1, 18, (75, 125), "us_pulse_duration"),
            (2, 0, (75, 125), "us_pulse_duration"),
            (2, 43, (476,), "terminal_check_duration"),
        ):
            frame = spaced(block)
            row = frame.index[frame.Type == "Reinforcer"][index]
            for ms in (*allowed, min(allowed)-1, max(allowed)+1):
                frame.loc[row, "End"] = frame.loc[row, "Beg"] + ms
                self.assertEqual(code in codes(check(frame, block)),
                                 ms < min(allowed) or (len(allowed) > 1 and ms > max(allowed)))
        for delta in (-201, -200, 200, 201):
            frame = spaced(2)
            frame.loc[frame.Beg == 3100000, "End"] += delta
            findings = codes(check(frame, 2))
            for code in ("cs_duration", "unresolved_paired_us_gap"):
                self.assertEqual(code in findings, abs(delta) > 200)
