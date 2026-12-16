import unittest,os
from unittest.mock import patch
from forecast_stress import scenario,validate
def hour(t="2025-05-01T12:00:00Z",r="2025-04-30T12:00:00Z"):
    return {"target_utc":t,"reference_utc":r,"winds_ms":[8]*6,"operator_mwh":10000,"day_ahead_prices":[80]*4,"imbalance_prices":[200]*4}
def pred(h):
    return {"target_utc":h["target_utc"],"quantiles_mwh":{"p10":6000,"p20":8000,"p50":10000,"p90":12000}}
class ForecastStressTests(unittest.TestCase):
    def test_merchant_paths(self):
        h=hour();r=scenario([h],[pred(h)],.001)
        self.assertAlmostEqual(r["scenario_cash_flows"]["p10"]["operator"]["net_settlement_eur"],0)
        self.assertAlmostEqual(r["scenario_cash_flows"]["p10"]["p20"]["net_settlement_eur"],240)
        self.assertAlmostEqual(r["scenario_cash_flows"]["p90"]["p50"]["net_settlement_eur"],1200)
    def test_contract(self):
        h=hour();r=scenario([h],[pred(h)],.001,"baseload",5,100)
        self.assertAlmostEqual(r["scenario_cash_flows"]["p10"]["operator"]["net_settlement_eur"],100)
    def test_reject_gap_and_crossed(self):
        h=hour();b=hour("2025-05-01T14:00:00Z","2025-04-30T14:00:00Z")
        with self.assertRaises(ValueError):validate([h,b],.001,"merchant",0,80)
        p=pred(h);p["quantiles_mwh"]["p10"]=9000
        with self.assertRaises(ValueError):scenario([h],[p],.001)
    def test_authenticated_endpoint(self):
        from fastapi.testclient import TestClient
        from api import app
        h=hour()
        with patch.dict(os.environ,{"AETHER_TOKEN":"local-test","AETHER_WIND_MODEL_DIR":"dummy"}),patch("wind_inference.predict_batch",return_value=[pred(h)]):
            c=TestClient(app)
            body={"hours":[h]}
            self.assertEqual(c.post("/energy-risk/forecast-stress",json=body).status_code,401)
            r=c.post("/energy-risk/forecast-stress",json=body,headers={"X-Aether-Token":"local-test"})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["status"],"illustrative_forecast_stress")
if __name__=="__main__":unittest.main()
