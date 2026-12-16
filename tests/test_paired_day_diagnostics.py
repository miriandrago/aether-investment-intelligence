import unittest
from paired_day_diagnostics import paired_day_diagnostics

class PairedDayTests(unittest.TestCase):
    def test_equal_day_and_row_weighted(self):
        r=paired_day_diagnostics(["a","a","b"],[4,4,1],[1,1,3])
        self.assertEqual(r["days_improved"],1)
        self.assertEqual(r["equal_day_mean_gain"],.5)
        self.assertAlmostEqual(r["row_weighted_mean_gain"],4/3)
        self.assertEqual(r["leave_one_day_out_gain_range"],[-2.,3.])
    def test_single_day(self):
        r=paired_day_diagnostics(["a"],[2],[2])
        self.assertEqual(r["days_tied"],1)
        self.assertIsNone(r["leave_one_day_out_gain_range"])
    def test_invalid(self):
        for d,a,b in [([],[],[]),(["a"],[1,2],[1,2]),(["a"],[1],[float("nan")]),(["a"],[-1],[0])]:
            with self.assertRaises(ValueError):paired_day_diagnostics(d,a,b)
if __name__=="__main__":unittest.main()
