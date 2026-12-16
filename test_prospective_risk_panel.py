import unittest
from prospective_risk_panel import register_plan,freeze_case,evaluate_panel,case_key

class ProspectivePanelTests(unittest.TestCase):
    def plan(self,**changes):
        args=dict(registered_at="2026-12-16T00:00:00Z",model_frozen_at="2026-12-15T00:00:00Z",
          model_hashes={"sdk":"a"*64,"empirical_direct":"b"*64,"linear_direct":"c"*64},
          cases=[("A","2026-12-17T06:00:00Z",.5),("A","2026-12-17T06:00:00Z",.75)],
          observation_deadline="2027-01-31T00:00:00Z")
        return register_plan(**{**args,**changes})
    def bundle(self,p,level=.5,**changes):
        args=dict(unit="A",target_start="2026-12-17T06:00:00Z",level=level,
          issued_at="2026-12-16T10:00:00Z",captured_at="2026-12-16T11:00:00Z",
          forecast_mw=60.,capacity_mw=100.,forecast_source_sha256="d"*64,
          outputs={k:{"probability_shortfall":.4,"expected_shortfall_mwh":v} for k,v in
                   (("sdk",5.),("empirical_direct",4.),("linear_direct",3.))})
        return freeze_case(p,**{**args,**changes})
    def obs(self,**changes):
        return {**dict(unit="A",target_end="2026-12-17T06:30:00Z",received_at="2026-12-18T00:00:00Z",
                       actual_mwh=20.,source_sha256="e"*64),**changes}
    def test_complete_scores(self):
        p=self.plan();r=evaluate_panel(p,[self.bundle(p),self.bundle(p,.75)],[self.obs()])
        self.assertEqual(r["status"],"complete")
        self.assertEqual(r["scores"]["0.5"]["methods"]["sdk"]["normalized_expected_deficit_mse"],0.)
        self.assertAlmostEqual(r["scores"]["0.5"]["methods"]["linear_direct"]["normalized_expected_deficit_mse"],.0016)
        self.assertFalse(r["production_authorized"])
    def test_incomplete_no_scores(self):
        p=self.plan();r=evaluate_panel(p,[self.bundle(p)],[])
        self.assertEqual(r["missing_prediction_cases"],1)
        self.assertEqual(r["missing_observation_cases"],2)
        self.assertIsNone(r["scores"])
    def test_duplicates_and_different_forecast(self):
        p=self.plan();b=self.bundle(p)
        with self.assertRaises(ValueError):evaluate_panel(p,[b,b],[])
        with self.assertRaises(ValueError):evaluate_panel(p,[b,self.bundle(p,.75,forecast_mw=61.)],[self.obs()])
        with self.assertRaises(ValueError):evaluate_panel(p,[b],[self.obs(),self.obs()])
    def test_decision_and_deadline(self):
        p=self.plan()
        with self.assertRaises(ValueError):self.bundle(p,captured_at="2026-12-16T12:01:00Z")
        with self.assertRaises(ValueError):evaluate_panel(p,[self.bundle(p)],[self.obs(received_at="2027-02-01T00:00:00Z")])
        with self.assertRaises(ValueError):self.plan(registered_at="2026-12-16T12:00:00Z")
    def test_dst_and_summer(self):
        self.assertEqual(case_key("A","2026-07-01T05:00:00Z",.5)[1],"2026-07-01T05:00:00+00:00")
        with self.assertRaises(ValueError):case_key("A","2026-10-25T06:00:00Z",.5)
if __name__=="__main__":unittest.main()
