import unittest
from hornsea_parametric import calculate

class ParametricExampleTests(unittest.TestCase):
    def test_four_cases(self):
        r=calculate([5,5,7,7],[400,500,400,500])
        self.assertEqual(r["trigger_frequency"],.5)
        self.assertEqual(r["payout_without_loss_proxy"],1)
        self.assertEqual(r["loss_proxy_without_payout"],1)
        self.assertEqual(r["both"],1)
        self.assertEqual(r["neither"],1)
        self.assertEqual(r["expected_generation_deficit_mwh_empirical"],20.)
        self.assertEqual(r["mean_hypothetical_payout_gbp"],500.)
    def test_strict_threshold(self):
        self.assertEqual(calculate([6],[480])["neither"],1)
    def test_invalid(self):
        with self.assertRaises(ValueError):calculate([5],[float("nan")])
if __name__=="__main__":unittest.main()
