import unittest
from uk_price_audit import parse_price

class UKPriceAuditTests(unittest.TestCase):
    def test_signed_prices_and_dst(self):
        r={"settlementDate":"2025-08-06","settlementPeriod":13,"startTime":"2025-08-06T05:00:00Z","systemBuyPrice":"-12","systemSellPrice":"-12","marketPrice":{"value":"20"}}
        p=parse_price(r,"2025-08-06",13)
        self.assertEqual(p["buy_gbp_mwh"],-12)
        self.assertTrue(p["single_price"])
        with self.assertRaises(ValueError):parse_price(r,"2025-08-06",14)
        with self.assertRaises(ValueError):parse_price(dict(r,startTime="2025-08-06T06:00:00Z"),"2025-08-06",13)
    def test_nonfinite(self):
        r={"settlementDate":"2025-08-06","settlementPeriod":13,"startTime":"2025-08-06T05:00:00Z","systemBuyPrice":"nan","systemSellPrice":"0","marketPrice":{"value":"20"}}
        with self.assertRaises(ValueError):parse_price(r,"2025-08-06",13)
if __name__=="__main__":unittest.main()
