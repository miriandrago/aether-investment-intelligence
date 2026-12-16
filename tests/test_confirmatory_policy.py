import unittest
from aether import timestamp
from confirmatory_policy import available
class AvailabilityTests(unittest.TestCase):
    def test_monthly_lag(self):
        self.assertFalse(available(timestamp("2025-10-10"),timestamp("2025-12-01")))
        self.assertTrue(available(timestamp("2025-10-10"),timestamp("2026-01-01")))
        self.assertFalse(available(timestamp("2026-01-10"),timestamp("2026-03-01")))
        self.assertTrue(available(timestamp("2026-01-10"),timestamp("2026-03-20")))
    def test_future_never_eligible(self):
        self.assertFalse(available(timestamp("2026-03-20"),timestamp("2026-03-19")))
if __name__=="__main__":unittest.main()
