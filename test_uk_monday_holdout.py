import unittest
from uk_monday_holdout import holdout_schedule,check_coverage
from uk_expanded_portfolio import schedule

class MondayHoldoutTests(unittest.TestCase):
    def test_fixed_calendar_disjoint(self):
        slots=holdout_schedule()
        self.assertEqual(len(slots),24)
        self.assertEqual(len({d for d,p in slots}),12)
        self.assertEqual(slots[0],("2025-08-04",13))
        self.assertEqual(slots[-1],("2025-10-20",37))
        self.assertFalse({d for d,p in slots}&{d for d,p in schedule()})
    def test_coverage_no_replacement(self):
        s=[("2025-08-04",13)]
        a=[{"date":s[0][0],"period":13,"joined":95,"forecast_keys":100}]
        check_coverage(s,a)
        with self.assertRaises(ValueError):check_coverage(s,[{**a[0],"joined":94}])
        with self.assertRaises(ValueError):check_coverage(s,[])
if __name__=="__main__":unittest.main()
