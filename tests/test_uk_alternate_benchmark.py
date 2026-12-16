import unittest
import numpy as np
from uk_alternate_benchmark import schedule,conditional_quantiles,official_center,expand
from uk_retrospective_pilot import schedule as previous_schedule

class AlternateUKTests(unittest.TestCase):
    def test_disjoint_schedule(self):
        s=schedule()
        self.assertEqual(len(s),40)
        self.assertEqual(len({d for d,p in s}),20)
        self.assertFalse(set(s)&set(previous_schedule()))
    def test_conditional_quantiles(self):
        r=np.array([.05]*100+[.85]*100)
        e=np.array([-.1]*100+[.2]*100)
        np.testing.assert_allclose(conditional_quantiles(r,e,np.array([.05,.85])),[[-.1]*3,[.2]*3])
    def test_official_center(self):
        np.testing.assert_allclose(official_center(np.array([[1.,2.,3.],[5.,6.,7.]]),np.array([0.,9.])),[[0.,0.,3.],[5.,9.,9.]])
    def test_calibration(self):
        cal=np.tile([0.,1.,2.],(10,1))
        test=np.array([[1.,2.,3.]])
        out,q=expand(cal,test,np.full(10,3.),np.ones(10),np.array([2.]))
        self.assertEqual(q,1.)
        np.testing.assert_allclose(out,[[-1.,2.,5.]])
if __name__=="__main__":unittest.main()
