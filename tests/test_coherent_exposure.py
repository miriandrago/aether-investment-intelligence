import unittest
import numpy as np
from coherent_exposure import exposure_curve,predict_curves

class CoherentExposureTests(unittest.TestCase):
    def test_signed_scenarios_and_strict_deficit(self):
        p,s=exposure_curve([-.1,.25,.5,1.],[.25,.5,.75])
        np.testing.assert_allclose(p,[.25,.5,.75])
        np.testing.assert_allclose(s,[.0875,.2125,.4])
    def test_shape_and_convexity(self):
        t=np.linspace(0,1,11)
        p,s=exposure_curve(np.linspace(-.1,1.2,100),t)
        self.assertTrue(np.all(np.diff(p)>=0))
        self.assertTrue(np.all(np.diff(s)>=0))
        self.assertTrue(np.all(np.diff(s,2)>=-1e-12))
        self.assertTrue(np.all(np.diff(s)<=.1+1e-12))
        with self.assertRaises(ValueError):exposure_curve([1],[.5,.25])
    def test_conditioned_distribution(self):
        p,s=predict_curves([.05]*100+[.85]*100,[-.1]*100+[.1]*100,[.05,.85],[.2,.7],[.25,.5,.75])
        np.testing.assert_allclose(p,[[1,1,1],[0,0,0]])
        np.testing.assert_allclose(s,[[.15,.4,.65],[0,0,0]])
if __name__=="__main__":unittest.main()
