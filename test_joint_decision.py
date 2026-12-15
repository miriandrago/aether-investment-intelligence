import unittest
import numpy as np
from joint_decision import optimize,objective
from financial_policy import candidates
class JointDecisionTests(unittest.TestCase):
    def test_optimizer_uses_hour_specific_spread(self):
        op=np.full(24,10000.)
        q=np.tile([6000.,8000.,10000.,12000.],(24,1))
        ref=candidates(op,q)[1]
        y=np.full((20,96),2.5)
        da=np.tile(np.repeat(np.r_[np.full(12,200.),np.full(12,20.)],4),(20,1))
        p=np.full_like(y,100.)
        b,g,d=optimize((y,da,p,p),op,q,ref)
        np.testing.assert_allclose(b[:48],3.)
        np.testing.assert_allclose(b[48:],1.5)
        np.testing.assert_allclose(g,b)
        self.assertTrue(d["gate_pass"])
        self.assertGreater(d["scenario_mean_gain_eur"],0)
    def test_no_advantage_keeps_reference(self):
        op=np.full(24,10000.);q=np.tile([6000.,8000.,10000.,12000.],(24,1))
        ref=candidates(op,q)[1];y=np.full((20,96),2.5);p=np.full_like(y,100.)
        b,g,d=optimize((y,p,p,p),op,q,ref)
        np.testing.assert_allclose(b,ref)
        np.testing.assert_allclose(g,ref)
        self.assertEqual(d["changed_hours"],0)
    def test_reject_negative_generation(self):
        op=np.full(24,10000.);q=np.tile([6000.,8000.,10000.,12000.],(24,1))
        ref=candidates(op,q)[1];p=np.full((20,96),100.)
        with self.assertRaises(ValueError):optimize((-p,p,p,p),op,q,ref)
    def test_objective_penalizes_downside(self):
        self.assertLess(objective([-100,100]),objective([0,0]))
if __name__=="__main__":unittest.main()
