import unittest
from uk_expanded_portfolio import schedule
from uk_fixed_position_risk import schedule as friday
from uk_alternate_benchmark import schedule as alternate
from uk_retrospective_pilot import schedule as original
from uk_source_audit import DATES

class ExpandedPortfolioTests(unittest.TestCase):
    def test_schedule(self):
        s=schedule();dates={d for d,p in s}
        self.assertEqual(len(s),110)
        self.assertEqual(len(dates),110)
        self.assertEqual([sum(a<=d<=b for d in dates) for a,b in [("2025-01-01","2025-04-30"),("2025-05-01","2025-07-31"),("2025-08-01","2025-10-24")]],[34,40,36])
        self.assertFalse(dates&{d for d,p in friday()+alternate()+original()})
        self.assertFalse(dates&set(DATES))
        self.assertEqual({p for d,p in s},{13,37})
if __name__=="__main__":unittest.main()
