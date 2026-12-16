import unittest,tempfile
from prospective_risk_ledger import freeze_prediction,attach_observation,write_once,digest

class ProspectiveLedgerTests(unittest.TestCase):
    def prediction(self,**changes):
        args=dict(unit="A",target_start="2026-12-17T06:00:00Z",issued_at="2026-12-16T10:00:00Z",
          captured_at="2026-12-16T11:00:00Z",model_frozen_at="2026-12-15T00:00:00Z",model_sha256="a"*64,
          forecast_mw=60.,capacity_mw=100.,commitment_mw=50.,probability_shortfall=.4,expected_shortfall_mwh=3.)
        return freeze_prediction(**{**args,**changes})
    def observation(self,p,**changes):
        args=dict(unit="A",target_end="2026-12-17T06:30:00Z",received_at="2026-12-18T00:00:00Z",
                  actual_mwh=-2.,source_sha256="b"*64)
        return attach_observation(p,**{**args,**changes})
    def test_chronology(self):
        for changes in ({"captured_at":"2026-12-17T06:00:00Z"},{"model_frozen_at":"2026-12-17T00:00:00Z"},{"issued_at":"2026-12-16T12:00:00Z"}):
            with self.assertRaises(ValueError):self.prediction(**changes)
    def test_signed_actual_and_missing_source_publication(self):
        o=self.observation(self.prediction())
        self.assertEqual(o["observed_deficit_mwh"],27.)
        self.assertEqual(o["expected_deficit_squared_error_mwh2"],576.)
        self.assertIsNone(o["source_publish_time"])
    def test_mismatch_and_tampering(self):
        p=self.prediction()
        for changes in ({"unit":"B"},{"received_at":"2026-12-17T06:00:00Z"},{"source_publish_time":"2026-12-19T00:00:00Z"}):
            with self.assertRaises(ValueError):self.observation(p,**changes)
        with self.assertRaises(ValueError):self.observation({**p,"forecast_mw":70.})
    def test_exclusive_write(self):
        p=self.prediction()
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(write_once(d,p).exists())
            with self.assertRaises(FileExistsError):write_once(d,p)
            with self.assertRaises(ValueError):write_once(d,{**p,"capacity_mw":99.})
if __name__=="__main__":unittest.main()
