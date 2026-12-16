import unittest
import test_uk_receipt_only_capture as capture_tests
from uk_live_inference_smoke import infer_batch
from test_prospective_risk_models import frame,sklearn
from lead_independent_risk import LeadIndependentRiskModels

class LiveInferenceSmokeTests(unittest.TestCase):
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_real_model_capture_batch(self):
        model=LeadIndependentRiskModels().fit(frame("2025-01-01"),frame("2025-02-01"))
        capture=capture_tests.ReceiptOnlyTests().select([capture_tests.ReceiptOnlyTests().row()])[0]["A"]
        result=infer_batch(model,[capture],"fourteen_day")
        self.assertEqual(len(result),5)
        self.assertTrue(all(r["method_outputs"]==3 for r in result.values()))
        with self.assertRaises(ValueError):infer_batch(model,[capture,capture],"fourteen_day")
        with self.assertRaises(ValueError):infer_batch(model,[capture],"day_ahead")
    def test_empty(self):
        with self.assertRaises(ValueError):infer_batch(None,[],"fourteen_day")
if __name__=="__main__":unittest.main()
