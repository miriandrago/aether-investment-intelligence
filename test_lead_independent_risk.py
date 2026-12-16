import unittest
import pandas as pd
from lead_independent_risk import LeadIndependentRiskModels
from test_prospective_risk_models import frame,sklearn
from uk_sdk_lead_ablation import remove_lead
from prospective_risk_models import PairedRiskModels

class LeadIndependentTests(unittest.TestCase):
    def test_unfit(self):
        with self.assertRaises(ValueError):LeadIndependentRiskModels().predict(pd.DataFrame(),.5)
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_parity_and_schema(self):
        a,b=frame("2025-01-01"),frame("2025-02-01")
        model=LeadIndependentRiskModels().fit(a,b)
        ref=PairedRiskModels().fit(remove_lead(a),remove_lead(b))
        x=frame("2025-03-01").iloc[:5]
        curve=model.predict_curve(x[["forecast","capacity","period"]])
        self.assertEqual(set(curve),{"0.25","0.375","0.5","0.625","0.75"})
        for q in (.25,.375,.5,.625,.75):
            actual=model.predict(x[["forecast","capacity","period"]],q)
            self.assertEqual(curve[str(q)],actual)
            expected=ref.predict(remove_lead(x),q)
            self.assertEqual(actual["methods"],expected["methods"])
            self.assertEqual(actual["outside_training_feature_range"],expected["outside_training_feature_range"])
            self.assertFalse(actual["issue_timestamp_required"])
        with self.assertRaises(ValueError):model.predict(x,.5)
        with self.assertRaises(ValueError):model.predict_curve(x)
        with self.assertRaises(ValueError):model.predict_capture({"forecast_mw":50.,"capacity_mw":100.,"period":13,"issued_at":"fake"},.5)
        self.assertEqual(model.predict_capture({"forecast_mw":50.,"capacity_mw":100.,"period":13},.5)["status"],"experimental_lead_independent")
if __name__=="__main__":unittest.main()
