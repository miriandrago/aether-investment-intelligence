import unittest
import numpy as np
from aether import timestamp
from financial_calibration import calibration_factors,calibrate,normalized_error,score
from market_risk import DAY
class FinancialCalibrationTests(unittest.TestCase):
    def test_asymmetric_median_preservation(self):
        v=np.linspace(-1000,1000,21)
        result=calibrate(v,(2.,.5,20))
        self.assertEqual(np.median(result),0)
        self.assertEqual(result[0],-2000)
        self.assertEqual(result[-1],500)
    def test_only_available_errors(self):
        old=timestamp("2026-01-01")
        scores=[(old+i*DAY,2. if i%2 else -2.) for i in range(25)]
        scores += [(timestamp("2026-03-01")+i*DAY,1000.) for i in range(20)]
        self.assertEqual(calibration_factors(scores,timestamp("2026-04-01")),(2.,2.,25))
        with self.assertRaises(ValueError):calibration_factors(scores,timestamp("2026-02-01"))
    def test_signed_error_and_finite_floor(self):
        v=np.zeros(20)
        self.assertEqual(normalized_error(v,-200),-2)
        self.assertEqual(normalized_error(v,300),3)
    def test_perfect_score(self):
        r=score(np.ones(20)*100,100)
        self.assertAlmostEqual(r["crps_eur"],0)
        self.assertEqual(r["coverage"],1)
if __name__=="__main__":unittest.main()
