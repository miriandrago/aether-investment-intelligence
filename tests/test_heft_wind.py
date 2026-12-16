import unittest
import numpy as np
from heft_wind import revenue,metrics

class HeftWindTests(unittest.TestCase):
    def test_half_hour_units(self):
        self.assertAlmostEqual(float(revenue([100],[100],[50],[80])[0]),2500)
        self.assertAlmostEqual(float(revenue([100],[120],[50],[80])[0]),3000-10*(80+.7))
        self.assertAlmostEqual(float(revenue([120],[100],[50],[80])[0]),2500+10*(80-.7))
    def test_negative_price(self):
        self.assertAlmostEqual(float(revenue([100],[100],[-50],[80])[0]),-2500)
    def test_quantile_metrics(self):
        r=metrics(np.array([5.,10.]),np.array([[1.,3.,5.,8.],[2.,4.,9.,12.]]))
        self.assertEqual(r["mae_mw"],.5)
        self.assertEqual(r["coverage"],1.)
if __name__=="__main__":unittest.main()
