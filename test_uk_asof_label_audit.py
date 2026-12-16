import unittest
from uk_asof_label_audit import audit_schedule,summarize
class AsOfAuditTests(unittest.TestCase):
    def test_fixed_monthly_sample(self):
        slots=audit_schedule()
        self.assertEqual(len(slots),14)
        self.assertEqual(len(set(slots)),14)
        self.assertTrue(all(d<"2025-08-01" for d,p in slots))
    def test_availability_only_with_timestamp(self):
        rows=[{"unit":"A","actual":10.},{"unit":"B","actual":12.}]
        actual=[{"nationalGridBmUnitId":"A","halfHourEndTime":"2025-01-02T06:30:00Z","publishTime":"2025-01-03T00:00:00Z","quantity":4.},
                {"nationalGridBmUnitId":"B","halfHourEndTime":"2025-01-02T06:30:00Z","publishTime":None,"quantity":6.}]
        r=summarize(rows,actual,"2025-07-31T12:00:00Z","2025-01-02",13)
        self.assertEqual(r["available_units"],1)
        self.assertEqual(r["mean_absolute_revision_mwh"],1.)
if __name__=="__main__":unittest.main()
