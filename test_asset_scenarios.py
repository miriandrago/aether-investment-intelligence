import unittest
import numpy as np
from asset_scenarios import trajectories,scores,CAP

class AssetScenariosTests(unittest.TestCase):
    def test_capacity_and_nonnegative(self):
        q=np.tile([0.,100.,600.,1200.],(48,1))
        b=np.vstack([np.full(48,-100.),np.full(48,100.)])
        a=trajectories(q,b,True)
        np.testing.assert_allclose(a[0],0)
        np.testing.assert_allclose(a[1],CAP)
    def test_perfect_trajectory_scores(self):
        y=np.full(48,500.)
        s=np.tile(y,(20,1))
        r=scores(s,y)
        self.assertEqual(r["daily_energy_crps"],0.)
        self.assertEqual(r["shortfall_900MW_crps"],0.)
        self.assertEqual(r["daily_energy_coverage"],1.)
    def test_crossed_quantiles_rejected(self):
        with self.assertRaises(ValueError):
            trajectories(np.tile([0.,500.,400.,1000.],(48,1)),np.zeros((20,48)),True)
if __name__=="__main__":unittest.main()
