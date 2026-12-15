import unittest
import numpy as np
from risk_moment_reconciliation import simplex,reconcile,support_from_training

class RiskProjectionTests(unittest.TestCase):
    def test_simplex(self):
        w=simplex(np.array([[.2,.4,.4],[-1.,2.,3.]]))
        np.testing.assert_allclose(w,[[.2,.4,.4],[0,0,1]],atol=1e-12)
    def test_reconcile_coherence(self):
        t=np.array([.25,.5,.75]);x=np.array([-.1,.25,.5,.75,1.])
        p,s,w=reconcile([[.9,.2,.6]],[[.3,.1,.2]],x,t)
        self.assertTrue(np.all(w>=0))
        np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-12)
        self.assertTrue(np.all(np.diff(p)>=-1e-12))
        self.assertTrue(np.all(np.diff(s)>=-1e-12))
        self.assertTrue(np.all(np.diff(s,2)>=-1e-12))
    def test_consistent_moments(self):
        t=np.array([.25,.5,.75]);x=np.array([0.,.5,1.])
        p,s,w=reconcile([[.2,.2,.7]],[[.05,.1,.275]],x,t)
        np.testing.assert_allclose(p,[[.2,.2,.7]],atol=1e-3)
        np.testing.assert_allclose(s,[[.05,.1,.275]],atol=1e-3)
        self.assertLess(support_from_training([-.1,.8],t)[0],0)
if __name__=="__main__":unittest.main()
