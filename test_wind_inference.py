import unittest,os
from unittest.mock import patch
from wind_inference import features
class InferenceTests(unittest.TestCase):
    def test_feature_mapping(self):
        x=features("2025-05-01T12:00:00Z","2025-04-30T12:00:00Z",[8,5,7,4,6,3],12000)
        self.assertEqual(x[:6],[8,5,7,4,6,3])
        self.assertAlmostEqual(x[7],-1)
        self.assertEqual(x[8],12000)
    def test_invalid_horizon(self):
        with self.assertRaises(ValueError): features("2025-05-01T12:00:00Z","2025-05-01T12:00:00Z",[8]*6,12000)
        with self.assertRaises(ValueError): features("2025-05-01T12:00:00Z","2025-04-30T12:00:00Z",[float("nan")]*6,12000)
    def test_api_unprovisioned(self):
        from fastapi.testclient import TestClient
        from api import app
        with patch.dict(os.environ,{"AETHER_TOKEN":"test-token","AETHER_WIND_MODEL_DIR":""}):
            c=TestClient(app); data={"target_utc":"2025-05-01T12:00:00Z","reference_utc":"2025-04-30T12:00:00Z","winds_ms":[8]*6,"operator_mwh":12000}
            self.assertEqual(c.post("/energy-risk/predict",json=data).status_code,401)
            self.assertEqual(c.post("/energy-risk/predict",json=data,headers={"X-Aether-Token":"test-token"}).status_code,503)
if __name__=="__main__":unittest.main()
