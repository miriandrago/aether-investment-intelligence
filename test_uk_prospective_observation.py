import unittest
from uk_prospective_observation import select_observations,probe_schedule,timestamp_diagnostics

class SettlementCaptureTests(unittest.TestCase):
    def row(self,**changes):
        return {**{"nationalGridBmUnitId":"A","settlementRunType":"SF","halfHourEndTime":"2026-12-09T06:30:00Z","quantity":-2.,"publishTime":None},**changes}
    def select(self,rows,received="2026-12-16T11:00:00Z"):
        return select_observations(rows,date="2026-12-09",period=13,run="SF",units={"A","B"},received_at=received)
    def test_signed_observation_and_missing_publication(self):
        out,d=self.select([self.row()])
        self.assertEqual(out["A"]["actual_mwh"],-2.)
        self.assertIsNone(out["A"]["source_publish_time"])
        self.assertEqual(d["missing_units"],1)
        self.assertEqual(d["without_source_publication"],1)
    def test_run_type_and_duplicate(self):
        out,d=self.select([self.row(),self.row(),self.row(nationalGridBmUnitId="B",settlementRunType="RF")])
        self.assertEqual(out,{})
        self.assertEqual(d["duplicate_units"],1)
        self.assertEqual(d["wrong_run"],1)
    def test_publication_chronology(self):
        out,d=self.select([self.row(publishTime="2026-12-17T00:00:00Z"),self.row(nationalGridBmUnitId="B",publishTime="2026-12-09T05:00:00Z")])
        self.assertEqual(out,{})
        self.assertEqual(d["invalid_latest"],2)
        with self.assertRaises(ValueError):self.select([self.row()],received="2026-12-09T06:29:00Z")
    def test_exact_end_and_timestamp(self):
        out,d=self.select([self.row(halfHourEndTime="2026-12-09T07:00:00Z"),self.row(nationalGridBmUnitId="B",halfHourEndTime="2026-12-09T06:30:00")])
        self.assertEqual(out,{})
        self.assertEqual(d["wrong_target"],1)
        self.assertEqual(d["invalid_end"],1)
    def test_timestamp_diagnostics(self):
        rows=[self.row(halfHourEndTime="2026-12-09T06:30:00"),self.row(halfHourEndTime=None),self.row()]
        r=timestamp_diagnostics(rows,{"A"},"2026-12-09",13,"SF")
        self.assertEqual(r["counts"]["naive_end"],1)
        self.assertEqual(r["counts"]["missing_end"],1)
        self.assertEqual(r["counts"]["aware_exact_end"],1)
        self.assertEqual(r["counts"]["naive_wall_clock_matches_utc"],1)
    def test_probe_ages(self):
        self.assertEqual([x[2] for x in probe_schedule("2026-12-16T11:00:00Z")],[7,21,45,90])
if __name__=="__main__":unittest.main()
