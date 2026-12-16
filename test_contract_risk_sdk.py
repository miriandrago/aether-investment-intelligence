import unittest
import numpy as np
import pandas as pd
from contract_risk_sdk import ContractRiskModel,features,commitment_ratios,bounded_probability
try:
    import sklearn
except ImportError:
    sklearn=None

def frame(day,n=240):
    a=np.linspace(0,100,n)
    return pd.DataFrame({"date":[day]*n,"actual":a,"forecast":a*.8+10,"capacity":100.,"period":13,"issue_lead_h":20.})

class RiskSDKTests(unittest.TestCase):
    def test_features_and_unfit(self):
        f=frame("2025-01-01",10)
        self.assertEqual(features(f).shape,(10,4))
        with self.assertRaises(ValueError):features(f.assign(period=14))
        with self.assertRaises(ValueError):ContractRiskModel().predict(f,50.)
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_chronology_and_inference(self):
        a,b=frame("2025-01-01"),frame("2025-02-01")
        with self.assertRaises(ValueError):ContractRiskModel().fit(b,a)
        m=ContractRiskModel().fit(a,b)
        x=frame("2025-03-01",3).iloc[[1]].loc[:,["forecast","capacity","period","issue_lead_h"]]
        low=m.predict(x,25.);high=m.predict(x,75.)
        self.assertLessEqual(low["probability_shortfall"][0],high["probability_shortfall"][0])
        self.assertLessEqual(low["expected_shortfall_mwh"][0],high["expected_shortfall_mwh"][0])
        self.assertTrue(m.predict(x.assign(issue_lead_h=40),50.)["outside_training_feature_range"][0])
        with self.assertRaises(ValueError):m.predict(x,80.)
    def test_exact_commitment_anchors(self):
        cap=np.array([.3,123.456,123.456])
        q=np.array([.75,.5,.25])
        np.testing.assert_array_equal(commitment_ratios(cap*q,cap),q)
        with self.assertRaises(ValueError):commitment_ratios(cap*.751,cap)
    def test_probability_boundary_roundoff(self):
        np.testing.assert_array_equal(bounded_probability([-2e-16,.5,1+2e-16]),[0.,.5,1.])
        for p in ([-1e-5],[1.00001],[float("nan")]):
            with self.assertRaises(ValueError):bounded_probability(p)
    def test_invalid_numeric(self):
        with self.assertRaises(ValueError):features(frame("2025-01-01",1).assign(capacity=0))
        with self.assertRaises(ValueError):features(frame("2025-01-01",1).assign(forecast=np.nan))
if __name__=="__main__":unittest.main()
