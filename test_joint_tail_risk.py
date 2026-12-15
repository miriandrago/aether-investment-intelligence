import unittest
import numpy as np
from joint_tail_risk import inverse_three,joint_paths,financial_scores

class JointTailTests(unittest.TestCase):
    def test_extension_continuous_and_signed(self):
        q=np.array([[-100.,0.,100.]])
        u=np.array([[.01],[.1],[.5],[.9],[.99]])
        a=inverse_three(q,u,True).ravel()
        self.assertLess(a[0],-100)
        self.assertGreater(a[-1],100)
        np.testing.assert_allclose(a[1:4],[-100,0,100])
        self.assertTrue(np.all(np.diff(a)>0))
    def test_degenerate_and_endpoint_finite(self):
        q=np.array([[0.,0.,0.]])
        np.testing.assert_allclose(inverse_three(q,np.array([[0.],[1.]]),True),0)
        q=np.array([[-10.,0.,10.]])
        self.assertTrue(np.isfinite(inverse_three(q,np.array([[0.],[1.]]),True)).all())
    def test_middle_quantiles_unchanged(self):
        q=np.array([[10.,20.,40.]])
        u=np.linspace(.1,.9,21)[:,None]
        np.testing.assert_allclose(inverse_three(q,u,True),inverse_three(q,u))
    def test_interval_score_penalty(self):
        # One quarter-hour, two simulated cash flows of 0 and 10 EUR.
        p=(np.array([[0.],[10.]]),np.ones((2,1)),np.ones((2,1)),np.ones((2,1)))
        r=financial_scores(p,np.array([0.]),(np.array([1.]),)*3,np.array([20.]))
        self.assertAlmostEqual(r["width_eur"],8.)
        self.assertAlmostEqual(r["interval_score_eur"],118.)
        self.assertEqual(r["above_p90"],1.)
        self.assertEqual(r["below_p10"],0.)

if __name__=="__main__":unittest.main()
