import unittest
import numpy as np
from portfolio_mixture import mixed_samples,calibrate_weight

class PortfolioMixtureTests(unittest.TestCase):
    def test_exact_mixture(self):
        a=[1,3];b=[0,4]
        np.testing.assert_allclose(mixed_samples(a,b,.25),[1,3,0,4,0,4,0,4])
        self.assertAlmostEqual(mixed_samples(a,b,.75).mean(),2)
        with self.assertRaises(ValueError):mixed_samples(a,b,.3)
    def test_endpoints(self):
        self.assertEqual(set(mixed_samples([1,3],[0,4],0)),{0,4})
        self.assertEqual(set(mixed_samples([1,3],[0,4],1)),{1,3})
    def test_calibration_deterministic(self):
        r=np.array([[-1.,-1.],[1.,1.],[-2.,-2.],[2.,2.]])
        m=np.full_like(r,3.);c=np.ones_like(r);y=(r+m).sum(axis=1)
        a=calibrate_weight(r,m,c,y,["a","b","c","d"])
        self.assertEqual(a,calibrate_weight(r,m,c,y,["a","b","c","d"]))
        self.assertIn(a[0],(0,.25,.5,.75,1))
        with self.assertRaises(ValueError):calibrate_weight(r,m,c,y,["a"]*4)
if __name__=="__main__":unittest.main()
