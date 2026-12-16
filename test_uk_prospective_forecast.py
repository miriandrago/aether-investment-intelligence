import unittest
from uk_prospective_forecast import select_forecasts,source_timestamp,probe_schedule,UK

class ForecastCaptureTests(unittest.TestCase):
    def row(self,**kw):
        return {**{"Generator_Name":"A","Timestamp":"2026-12-16T10:00:00","Datetime":"2026-12-17T06:00:00","Wind_Forecast":40,"Capacity":100},**kw}
    def select(self,rows,received="2026-12-16T11:00:00Z",total=None):
        return select_forecasts({"success":True,"result":{"records":rows,"total":len(rows) if total is None else total}},"2026-12-17",13,received)
    def test_latest_at_receipt(self):
        r,d=self.select([self.row(Timestamp="2026-12-16T09:00:00",Wind_Forecast=30),self.row(),self.row(Timestamp="2026-12-16T11:30:00",Wind_Forecast=50)])
        self.assertEqual(r["A"]["forecast_mw"],40.)
        self.assertEqual(d["issued_after_receipt"],1)
        self.assertEqual(len(r["A"]["forecast_source_sha256"]),64)
    def test_duplicate_and_invalid_latest(self):
        r,d=self.select([self.row(),self.row(),self.row(Generator_Name="B",Timestamp="2026-12-16T09:00:00"),self.row(Generator_Name="B",Capacity=0)])
        self.assertEqual(r,{})
        self.assertEqual(d["duplicate_latest"],1)
        self.assertEqual(d["invalid_latest_numeric"],1)
    def test_late_and_truncated(self):
        with self.assertRaises(ValueError):self.select([self.row()],received="2026-12-16T12:00:01Z")
        with self.assertRaises(ValueError):self.select([self.row()],total=2)
    def test_dst(self):
        with self.assertRaises(ValueError):source_timestamp("2026-10-25T01:30:00",UK)
        with self.assertRaises(ValueError):source_timestamp("2026-03-29T01:30:00",UK)
        self.assertEqual(source_timestamp("2026-07-01T11:00:00",UK).hour,10)
    def test_probe_after_cutoff(self):
        self.assertEqual(probe_schedule("2026-12-16T13:00:00Z"),[("2026-12-18",13),("2026-12-18",37),("2026-12-19",13),("2026-12-19",37)])
if __name__=="__main__":unittest.main()
