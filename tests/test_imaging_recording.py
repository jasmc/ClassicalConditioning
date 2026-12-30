"""Checks for the full recording review independent of the raw disk."""
import numpy as np
import pandas as pd
import unittest

from classical_conditioning.reviews.imaging_recording import schedule, pulse_span, rank_profile, slot_keys


class Recording(unittest.TestCase):
    def test_signed_increments_and_wait(self):
        s = schedule(["fields","initial", "-1 -10 0 0 0 0 0 60", "2 0 1 0 0 0 1 50",
                      "-3 70 0 0 0 0 0 40", "4 1 1 100 50 9000 1 20"])
        assert [r["planned_um"] for r in s] == [-10,60]
        assert [r["nominal_elapsed_ms"] for r in s] == [60,150]
        assert [r["template_line"] for r in s] == [4,6]


    def test_half_open_and_split(self):
        start = np.arange(4)*500.
        stop = start+500
        r = pulse_span(start,stop,(1.5,3.5,True),450,550)
        assert (r["first"],r["last"],r["lead_ms"],r["lag_ms"]) == (1,2,200,700)
        assert pulse_span(start,stop,(1.5,3.5,True),450,500)["last"] == 1
        assert not pulse_span(start,stop,(2,3,True),450,500)["enclosed"]
        with self.assertRaises(ValueError):
            pulse_span(start,stop,(1.5,3.5,False),450,550)
        with self.assertRaises(ValueError):
            pulse_span(start,stop,(1.5,3.5,True),-1,550)


    def test_ties_and_boundaries(self):
        p = rank_profile([.2,.6,.6],[(0,1),(3,-1),(0,0)],3)
        assert (p["z"],p["second"],p["gap"],p["limit"]) == (1,2,0,True)
        with self.assertRaises(ValueError):
            rank_profile([.2,np.nan],[(0,1),(0,0)],3)


    def test_group_by_archive_positions(self):
        trials = pd.DataFrame(dict(plane=[0]*4,local_trial=[2,1,0,3],target_CS=[45,6,5,46]))
        assert slot_keys(trials)=={1:(5,6,45,46)}
        with self.assertRaises(ValueError):
            slot_keys(trials.iloc[:3])
        with self.assertRaises(ValueError):
            slot_keys(pd.concat([trials,trials]))
