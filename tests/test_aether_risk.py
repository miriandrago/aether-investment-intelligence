import unittest
from dataclasses import asdict
import numpy as np
from aether_risk import shortfall_curve, reconcile_risk, support_from_training

class ShortfallTests(unittest.TestCase):
    def test_analytic(self):
        r = shortfall_curve([20, 50, 80], [25, 50, 75], weights=[2, 5, 3])
        np.testing.assert_allclose(r.probability_shortfall, [.2, .2, .7])
        np.testing.assert_allclose(r.expected_shortfall_mwh, [.5, 3, 11.75])
        self.assertEqual(asdict(r)["commitments_mw"], (25., 50., 75.))

    def test_signed_and_exact(self):
        r = shortfall_curve([-5, 0, 5], [0, 5], duration_hours=1)
        np.testing.assert_allclose(r.probability_shortfall, [1/3, 2/3])
        np.testing.assert_allclose(r.expected_shortfall_mwh, [5/3, 5])
    
    def test_zero_weight_and_scale(self):
        r = shortfall_curve([0, 100], [50], weights=[0, 1e308])
        self.assertEqual(r.probability_shortfall, (0.,))
        self.assertEqual(r.expected_shortfall_mwh, (0.,))

    def test_invalid(self):
        cases = [([], [1], {}), ([1], [1,1], {}), ([1], [-1], {}),
                 ([float("nan")], [1], {}), ([1], [1], {"weights":[0]}),
                 ([1], [1], {"weights":[-1]}), ([1], [1], {"weights":[1,2]}),
                 ([1], [1], {"duration_hours":0}), ([1], [1], {"duration_hours":float("inf")})]
        for g,c,kw in cases:
            with self.subTest(g=g,c=c,kw=kw), self.assertRaises(ValueError):
                shortfall_curve(g,c,**kw)

class ReconciledTests(unittest.TestCase):
    def test_coherence(self):
        r = reconcile_risk([.25,.5,.75],[.9,.2,.6],[.3,.1,.2],
                           support=[-.1,.25,.5,.75,1.])
        self.assertTrue(np.all(np.asarray(r.weights)>=0))
        self.assertAlmostEqual(sum(r.weights),1,places=10)
        self.assertTrue(np.all(np.diff(r.probability_shortfall)>=-1e-12))
        self.assertTrue(np.all(np.diff(r.normalized_expected_shortfall,2)>=-1e-12))
        direct = shortfall_curve(r.support, r.thresholds, weights=r.weights, duration_hours=1.)
        np.testing.assert_allclose(direct.probability_shortfall,r.probability_shortfall)
        np.testing.assert_allclose(direct.expected_shortfall_mwh,r.normalized_expected_shortfall)
        self.assertGreater(r.mean_squared_moment_error,0)

    def test_consistent(self):
        r = reconcile_risk([.25,.5,.75],[.2,.2,.7],[.05,.1,.275],support=[0,.5,1])
        np.testing.assert_allclose(r.probability_shortfall,[.2,.2,.7],atol=1e-3)
        np.testing.assert_allclose(r.normalized_expected_shortfall,[.05,.1,.275],atol=1e-3)

    def test_support_and_invalid(self):
        support = support_from_training([0,.4,.8], [.25,.5,.75])
        self.assertTrue(np.all(np.diff(support)>0))
        for kwargs in ({"support":[1,0]}, {"support":[0,1], "iterations":0}):
            with self.assertRaises(ValueError):
                reconcile_risk([.25,.5], [.2,.5], [.05,.1], **kwargs)
        with self.assertRaises(ValueError):
            reconcile_risk([.5], [1.1], [.1], support=[0,1])

if __name__ == "__main__":
    unittest.main()
