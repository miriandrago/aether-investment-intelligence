import unittest
from risk_release_screen import comparison,evaluate,sdk_check

class RiskReleaseScreenTests(unittest.TestCase):
    def test_robust_gain_required(self):
        self.assertTrue(comparison(.8,1,{"leave_one_day_out_gain_range":[.1,.3]})["passed"])
        self.assertFalse(comparison(.8,1,{"leave_one_day_out_gain_range":[-.1,.3]})["passed"])
        self.assertFalse(comparison(1,1,{"leave_one_day_out_gain_range":[.1,.3]})["passed"])
    def test_missing_and_wrong_hash(self):
        self.assertEqual(sdk_check(None,"x")["status"],"pending")
        self.assertEqual(sdk_check({"input_sha256":"y"},"x")["status"],"blocked")
    def test_no_production_authorization(self):
        scores={k:{"crps_mw":v} for k,v in [("hybrid_mixture",1),("official_mixture",2),("linear_mixture",2)]}
        paired={"hybrid_mixture_vs_"+k:{"crps":{"leave_one_day_out_gain_range":[.1,.3]}} for k in ("official_mixture","linear_mixture")}
        r=evaluate({"input_sha256":"x","evaluation":{"scores":scores,"paired":paired}})
        self.assertEqual(r["portfolio"]["status"],"pass")
        self.assertFalse(r["production_authorized"])
if __name__=="__main__":unittest.main()
