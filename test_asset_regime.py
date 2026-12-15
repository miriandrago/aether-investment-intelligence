import unittest
import numpy as np
import pandas as pd
from asset_regime import regime_weights,weighted_score,eligible
from temporal_risk import crps
from asset_adaptive import LAG_DAYS
class AssetRegimeTests(unittest.TestCase):
    def test_weather_weights_positive_and_prefer_near(self):
        h=np.arange(20.)[:,None]
        w=regime_weights(h,np.array([0.]),np.array([1.]))
        self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.all(w>=.5/20))
        self.assertGreater(w[0],w[-1])
    def test_weighted_crps_matches_uniform(self):
        v=np.array([1.,2.,4.,8.])
        self.assertAlmostEqual(weighted_score(v,3.,np.ones(4)/4)["crps"],crps(v,3.))
    def test_weighted_point_mass(self):
        self.assertAlmostEqual(weighted_score([10.,99.],12.,[1.,0.])["crps"],2.)
    def test_eligibility_excludes_recent_days(self):
        target=pd.Timestamp("2024-05-01",tz="UTC")
        h=[(target-pd.Timedelta(days=i),np.array([i]),np.full(48,i)) for i in range(40)]
        d,b=eligible(h,target)
        self.assertEqual(len(b),28)
        self.assertEqual(d[-1,0],LAG_DAYS+1)
        self.assertEqual(b[-1,0],LAG_DAYS+1)
if __name__=="__main__":unittest.main()
