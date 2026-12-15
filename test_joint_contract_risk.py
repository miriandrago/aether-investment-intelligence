import os,unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from api import app
from joint_contract_risk import contract_distribution,compare_contracts

class JointContractTests(unittest.TestCase):
    def setup_case(self):
        y=np.tile(np.r_[np.ones(48),np.full(48,3.)],(20,1))
        da=np.full_like(y,80.);over=np.full_like(y,50.);under=np.full_like(y,200.)
        return (y,da,over,under),np.full(96,2.)
    def test_contract_legs(self):
        p,b=self.setup_case()
        r=contract_distribution(p,b,10.,100.)
        np.testing.assert_allclose(r["physical_contract_shortfall_mwh"],72)
        np.testing.assert_allclose(r["imbalance_shortfall_mwh"],48)
        self.assertEqual(r["scheduled_day_ahead_buy_mwh"],48)
        np.testing.assert_allclose(r["contract_effect_eur"],4800)
        np.testing.assert_allclose(r["cash_flow_eur"],r["contract_revenue_eur"]+r["day_ahead_eur"]+r["imbalance_eur"])
    def test_merchant_and_signed_price(self):
        p,b=self.setup_case()
        r=contract_distribution(p,b,0.,80.)
        np.testing.assert_allclose(r["cash_flow_eur"],r["merchant_cash_flow_eur"])
        x=contract_distribution((p[0],-p[1],p[2],p[3]),b,10.,80.)
        self.assertTrue(np.all(x["scheduled_day_ahead_buy_cash_eur"]<0))
    def test_api_auth_and_alternatives(self):
        p,b=self.setup_case()
        scenarios=[dict(zip(("generation_mwh","day_ahead_eur_mwh","surplus_eur_mwh","shortfall_eur_mwh"),[v[i].tolist() for v in p])) for i in range(20)]
        payload={"day_start_utc":"2026-09-01T00:00:00Z","nomination_mwh":b.tolist(),"scenarios":scenarios,"contracts":[{"contract_mw":0,"ppa_price":80},{"contract_mw":10,"ppa_price":100}]}
        with patch.dict(os.environ,{"AETHER_TOKEN":"ci-local-test-token"}):
            c=TestClient(app);url="/energy-risk/joint-contract-risk"
            self.assertEqual(c.post(url,json=payload).status_code,401)
            r=c.post(url,json=payload,headers={"X-Aether-Token":"ci-local-test-token"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(len(r.json()["alternatives"]),2)
            payload["scenarios"][0]["generation_mwh"][0]=-1
            self.assertEqual(c.post(url,json=payload,headers={"X-Aether-Token":"ci-local-test-token"}).status_code,422)
if __name__=="__main__":unittest.main()
