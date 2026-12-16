import unittest
import numpy as np
from temporal_risk import full_days,paths,crps,energy_score,residual_library
from weather_risk import HOUR
class TemporalRiskTests(unittest.TestCase):
    def test_preserve_day_order_and_scale(self):
        q=np.tile([800,900,1000,1400],(24,1))
        z=np.tile(np.linspace(-1,1,24),(2,1))
        s=paths(q,z)
        self.assertAlmostEqual(s[0,0],800)
        self.assertAlmostEqual(s[0,-1],1400)
        self.assertTrue(np.all(np.diff(s[0])>=0))
    def test_scores(self):
        self.assertEqual(crps([0,2],1),.5)
        self.assertEqual(crps([3],1),2)
        self.assertEqual(energy_score(np.ones((2,24)),np.ones(24)),0)
    def test_full_days_missing_hour(self):
        rows=[(i*HOUR,[],1000,1000) for i in range(48) if i!=12]
        self.assertEqual(len(full_days(rows)),1)
    def test_library_requires_complete_days(self):
        with self.assertRaises(ValueError):residual_library([(i*HOUR,[],1000,1000) for i in range(24)],np.tile([800,900,1000,1400],(24,1)))
    def test_crossed_quantiles(self):
        with self.assertRaises(ValueError):paths(np.tile([1000,900,800,1400],(24,1)),np.ones((2,24)))
if __name__=="__main__":unittest.main()
