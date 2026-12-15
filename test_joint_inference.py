import unittest,os
from datetime import datetime,timedelta,timezone
from unittest.mock import patch
import numpy as np
from api import app
from fastapi.testclient import TestClient
from aether import timestamp
from market_risk import market_features,build_rows,DAY,Q
from joint_inference import validate_request

class JointInferenceTests(unittest.TestCase):
    def payload(self):
        day=datetime(2026,9,1,tzinfo=timezone.utc)
        hours=[{"target_utc":(day+timedelta(hours=i)).isoformat(),"reference_utc":(day+timedelta(hours=i-24)).isoformat(),"winds_ms":[8,5,7,4,6,3],"operator_mwh":12000} for i in range(24)]
        market={k:[v]*96 for k,v in (("d2_da",80),("d7_da",90),("d2_wind",3000),("d7_wind",4000))}
        market.update({f"d{n}_day_utc":(day-timedelta(days=n)).isoformat() for n in (2,7)})
        return {"day_start_utc":day.isoformat(),"hours":hours,"market_history":market,"national_share":.001,"nomination_mwh":[3.]*96,"contracts":[{"contract_mw":10.,"ppa_price":80.}],"cash_floor_eur":0.}
    def test_features_equal_training(self):
        day=timestamp("2026-09-01")
        a,b,c,d=[np.arange(96,dtype=float)+n for n in (50,80,100,200)]
        da={day-2*DAY+i*Q:float(a[i]) for i in range(96)}
        da.update({day-7*DAY+i*Q:float(b[i]) for i in range(96)})
        wind={day-2*DAY+i*Q:float(c[i]) for i in range(96)}
        wind.update({day-7*DAY+i*Q:float(d[i]) for i in range(96)})
        for i in range(96):da[day+i*Q]=10.
        rows=build_rows(da,wind,{day+i*Q:(20.,30.) for i in range(96)},day,day+DAY)
        np.testing.assert_allclose(market_features(day,a,b,c,d),[r[1] for r in rows])
    def test_reject_wrong_reference(self):
        p=self.payload();validate_request(p)
        p["hours"][0]["reference_utc"]=p["hours"][0]["target_utc"]
        with self.assertRaises(ValueError):validate_request(p)
    def test_reject_wrong_lag(self):
        p=self.payload();p["market_history"]["d2_day_utc"]=p["day_start_utc"]
        with self.assertRaises(ValueError):validate_request(p)
    def test_unprovisioned_api(self):
        with patch.dict(os.environ,{"AETHER_TOKEN":"test-token","AETHER_JOINT_MODEL_DIR":""}):
            c=TestClient(app);url="/energy-risk/joint-forecast-contract"
            self.assertEqual(c.post(url,json=self.payload()).status_code,401)
            self.assertEqual(c.post(url,json=self.payload(),headers={"X-Aether-Token":"test-token"}).status_code,503)
if __name__=="__main__":unittest.main()
