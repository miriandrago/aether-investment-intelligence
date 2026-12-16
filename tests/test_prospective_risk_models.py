import unittest
import numpy as np
import pandas as pd
from prospective_risk_models import PairedRiskModels,predict_case
from prospective_risk_panel import register_plan,evaluate_panel
try:
    import sklearn
except ImportError:
    sklearn=None

def frame(day):
    a=np.linspace(0,100,240)
    return pd.DataFrame({"date":day,"actual":a,"forecast":a*.8+10,"capacity":100.,"period":13,"issue_lead_h":20.})

class PairedModelsTests(unittest.TestCase):
    def test_unfit(self):
        with self.assertRaises(ValueError):PairedRiskModels().predict(frame("2025-01-01"),.5)
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_end_to_end_and_reference_parity(self):
        from uk_expanded_sdk import evaluate
        a,b,c=frame("2025-01-01"),frame("2025-02-01"),frame("2025-03-01")
        models=PairedRiskModels().fit(a,b)
        ref=evaluate(a,b,c)
        for q in (.25,.375,.5,.625,.75):
            out=models.predict(c,q)["methods"]
            actual=c.actual.to_numpy()
            deficit=np.maximum(q*100-actual,0)*.5
            for name,v in out.items():
                self.assertAlmostEqual(np.mean((np.array(v["probability_shortfall"])-(deficit>0))**2),ref[str(q)]["scores"][name]["brier"],places=10)
                self.assertAlmostEqual(np.mean((np.array(v["expected_shortfall_mwh"])-deficit)**2)/2500,ref[str(q)]["scores"][name]["normalized_expected_shortfall_mse"],places=10)
        plan=register_plan(registered_at="2026-12-16T00:00:00Z",model_frozen_at="2026-12-15T00:00:00Z",
          model_hashes={"sdk":"a"*64,"empirical_direct":"b"*64,"linear_direct":"c"*64},
          cases=[("A","2026-12-17T06:00:00Z",.5)],observation_deadline="2027-01-31T00:00:00Z")
        bundle,flag=predict_case(models,plan,unit="A",target_start="2026-12-17T06:00:00Z",level=.5,
            issued_at="2026-12-16T10:00:00Z",captured_at="2026-12-16T11:00:00Z",forecast_mw=50.,capacity_mw=100.,forecast_source_sha256="d"*64)
        self.assertFalse(flag)
        result=evaluate_panel(plan,[bundle],[{"unit":"A","target_end":"2026-12-17T06:30:00Z","received_at":"2026-12-18T00:00:00Z","actual_mwh":20.,"source_sha256":"e"*64}])
        self.assertEqual(result["status"],"complete")
        self.assertFalse(result["production_authorized"])
if __name__=="__main__":unittest.main()
