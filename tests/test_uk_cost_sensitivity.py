import unittest
import numpy as np
from uk_cost_sensitivity import target_quantile,conditional_quantile
from energy_commitment_loss import commitment_loss

class CostSensitivityTests(unittest.TestCase):
    def test_target_quantiles(self):
        for ratio,q in [(1,.5),(2,1/3),(4,.2),(9,.1),(19,.05)]:
            self.assertAlmostEqual(target_quantile(ratio),q)
        with self.assertRaises(ValueError):target_quantile(0)
    def test_conditioning(self):
        np.testing.assert_allclose(conditional_quantile([.05]*100+[.8]*100,[-.2]*100+[.3]*100,[.05,.8],.1),[-.2,.3])
    def test_cost_quantile_optimum(self):
        actual=np.arange(1.,101.)
        for ratio in (1,2,4,9,19):
            costs=[commitment_loss(np.full(100,c),actual,shortfall_cost=ratio)[0].mean() for c in actual]
            best=actual[np.argmin(costs)]
            self.assertLessEqual(abs(best-100*target_quantile(ratio)),1.1)

if __name__=="__main__":unittest.main()
