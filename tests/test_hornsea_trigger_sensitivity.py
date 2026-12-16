import unittest
from hornsea_trigger_sensitivity import sensitivity
class HornseaSensitivityTests(unittest.TestCase):
    def test_monotonic_and_price_sign(self):
        r=sensitivity([4,5,7,9],[400,500,400,500],[100,100,-20,100],[50,50,30,50])
        self.assertEqual(r["mean_deficit_mwh"],20)
        self.assertEqual(r["price_valuations"]["day_ahead"]["mean_positive_price_proxy_gbp"],1000)
        self.assertEqual(r["price_valuations"]["day_ahead"]["mean_signed_valuation_gbp"],800)
        rows=r["thresholds"]
        self.assertEqual(rows[0]["trigger_count"],0)
        self.assertEqual(rows[-1]["trigger_count"],3)
        self.assertTrue(all(a["missed_trigger_given_deficit"]>=b["missed_trigger_given_deficit"] for a,b in zip(rows,rows[1:])))
        self.assertTrue(all(a["false_trigger_given_no_deficit"]<=b["false_trigger_given_no_deficit"] for a,b in zip(rows,rows[1:])))
        for x in rows:self.assertEqual(x["both"]+x["neither"]+x["payout_without_deficit_count"]+x["deficit_without_payout_count"],4)
    def test_invalid(self):
        with self.assertRaises(ValueError):sensitivity([5],[400],[float("nan")],[1])
if __name__=="__main__":unittest.main()
