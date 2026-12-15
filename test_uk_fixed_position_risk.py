import unittest
import numpy as np
from uk_fixed_position_risk import schedule,targets,conditional_mean
from uk_retrospective_pilot import schedule as original
from uk_alternate_benchmark import schedule as alternate

class FixedPositionTests(unittest.TestCase):
    def test_disjoint_schedule(self):
        s=schedule()
        self.assertEqual(len(s),54)
        self.assertFalse(set(s)&(set(original())|set(alternate())))
        self.assertEqual(len({d for d,p in s if d>="2025-08-01"}),13)
    def test_signed_shortfall(self):
        e,s=targets([-10,25,50,100],[100]*4,.5)
        np.testing.assert_array_equal(e,[1,1,0,0])
        np.testing.assert_allclose(s,[.6,.25,0,0])
        with self.assertRaises(ValueError):targets([1],[0],.5)
    def test_empirical_conditional(self):
        np.testing.assert_allclose(conditional_mean([.05]*100+[.85]*100,[.1]*100+[.9]*100,[.05,.85]),[.1,.9])
        with self.assertRaises(ValueError):conditional_mean([.1],[1],[.1])
if __name__=="__main__":unittest.main()
