import unittest
from uk_retrospective_pilot import schedule,join

class UKRetrospectiveTests(unittest.TestCase):
    def test_fixed_schedule(self):
        s=schedule()
        self.assertEqual(len(s),48)
        self.assertEqual(len(set(s)),48)
        self.assertEqual(len({d for d,p in s}),24)
        self.assertEqual({p for d,p in s},{13,37})
        self.assertTrue(all(d not in {"2025-02-03","2025-07-07","2025-10-26"} for d,p in s))
    def test_signed_rf_join(self):
        f={"Generator_Name":"A","Timestamp":"2025-02-11T10:00:00","Datetime":"2025-02-12T06:00:00","Capacity":100,"Wind_Forecast":50}
        a={"nationalGridBmUnitId":"A","halfHourEndTime":"2025-02-12T06:30:00Z","quantity":-2,"settlementRunType":"RF"}
        rows,c=join([f],[a],"2025-02-12",13)
        self.assertEqual(rows[0]["actual"],-4.)
        self.assertEqual(c["negative_meter"],1)
        rows,c=join([f],[a,a],"2025-02-12",13)
        self.assertEqual(len(rows),0)
        self.assertEqual(c["missing_or_duplicate_rf"],1)
        rows,c=join([dict(f,Timestamp="2025-02-11T13:00:00")],[a],"2025-02-12",13)
        self.assertEqual(len(rows),0)
if __name__=="__main__":unittest.main()
