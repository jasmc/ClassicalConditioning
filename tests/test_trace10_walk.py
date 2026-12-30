"""The fixed 10 s transfer must never use the shared controls' 13 s endpoint."""
import unittest
from scripts.paper.figure_03 import trace10_walk as ten


class TenSecond(unittest.TestCase):
    def test_endpoints(self):
        w=ten.A.win
        self.assertEqual(w.resolve_endpoint(15000,25001,20000,None),35000)
        self.assertEqual(w.resolve_endpoint(15000,25001,20000,35009),35009)
        self.assertEqual(w.event_windows(15000,35009,100),((0,14900),(15100,34909)))
        with self.assertRaises(ValueError):
            w.resolve_endpoint(15000,25001,20000,28001)

    def test_shock_in_extra_seven_seconds(self):
        w=ten.A.win
        self.assertEqual(w.overlap_ids([(30000,30100)],w.event_windows(15000,35000,100)[1]),[1])
        self.assertEqual(w.overlap_ids([(30000,30100)],w.event_windows(15000,28000,100)[1]),[])

    def test_rule(self):
        self.assertIn('Drift-Adjusted-Late-15',ten.RULE)
        self.assertNotIn('13 s',ten.RULE)
        self.assertNotIn('six source',ten.RULE)
        self.assertEqual(ten.T.METHOD,'Drift-Adjusted-Late-15')
