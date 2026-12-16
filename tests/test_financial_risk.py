import unittest
from dataclasses import asdict,replace
from financial_risk import Interval,evaluate,settle_interval,synthetic_intervals
from streamlit.testing.v1 import AppTest

class FinancialRiskTests(unittest.TestCase):
    def setUp(self):
        self.i=Interval("2024-12-12T00:00:00+00:00",25,18,16.25,25,80,80,180,250)
    def test_signed_cashflow_and_energy_identity(self):
        r=settle_interval(self.i)
        self.assertAlmostEqual(r["contract_eur"],2000)
        self.assertAlmostEqual(r["intraday_eur"],-1260)
        self.assertAlmostEqual(r["imbalance_eur"],-437.5)
        self.assertAlmostEqual(r["net_settlement_eur"],302.5)
        self.assertAlmostEqual(r["actual_mwh"],sum(r[k] for k in ("contract_delivery_mwh","day_ahead_sale_mwh","intraday_sale_mwh","imbalance_mwh")))
    def test_no_intraday_counterfactual(self):
        r=evaluate([self.i])
        self.assertAlmostEqual(r["no_intraday_adjustment_eur"],-187.5)
        self.assertAlmostEqual(r["intraday_adjustment_effect_eur"],490)
    def test_pay_as_produced_and_merchant(self):
        p=settle_interval(self.i,"pay_as_produced")
        self.assertEqual(p["net_settlement_eur"],1300)
        self.assertEqual(p["imbalance_mwh"],0)
        m=settle_interval(self.i,"merchant")
        self.assertEqual(m["contract_eur"],0)
        self.assertEqual(m["day_ahead_sale_mwh"],25)
    def test_negative_imbalance_prices_and_surplus(self):
        r=settle_interval(replace(self.i,imbalance_price=-100))
        self.assertEqual(r["imbalance_eur"],175)
        r=settle_interval(replace(self.i,actual_mwh=20,imbalance_price=-100))
        self.assertEqual(r["imbalance_eur"],-200)
    def test_quarter_hour_conversion(self):
        r=evaluate(synthetic_intervals())
        self.assertEqual(r["interval_count"],96)
        self.assertAlmostEqual(r["totals"]["actual_mwh"],390)
        self.assertAlmostEqual(r["totals"]["contract_delivery_mwh"],600)
        self.assertAlmostEqual(r["totals"]["net_settlement_eur"],7260)
        self.assertAlmostEqual(r["intraday_adjustment_effect_eur"],11760)
    def test_reject_invalid_data(self):
        for bad in [replace(self.i,actual_mwh=-1),replace(self.i,ppa_price=float("nan")),replace(self.i,timestamp="2024-12-12T00:02:00Z"),replace(self.i,timestamp="2024-12-12T00:00:00")]:
            with self.assertRaises(ValueError): settle_interval(bad)
        with self.assertRaises(ValueError): evaluate([self.i,self.i])
        with self.assertRaises(ValueError): settle_interval(self.i,hedge_fraction=1.5)
    def test_authenticated_api(self):
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        import os,api
        client=TestClient(api.app)
        data={"intervals":[asdict(self.i)]}
        with patch.dict(os.environ,{"AETHER_TOKEN":"test-token"}):
            self.assertEqual(client.post("/energy-risk/settlement",json=data).status_code,401)
            r=client.post("/energy-risk/settlement",json=data,headers={"X-Aether-Token":"test-token"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertAlmostEqual(r.json()["totals"]["net_settlement_eur"],302.5)
    def test_public_risk_lab(self):
        app=AppTest.from_file("../demo.py",default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Net settlement cash flow" for m in app.metric))
        next(r for r in app.radio if r.label=="Contract to investigate").set_value("pay_as_produced").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Net settlement cash flow" and "31,200" in m.value for m in app.metric))
if __name__=="__main__": unittest.main()
