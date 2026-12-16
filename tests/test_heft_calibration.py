import unittest
import numpy as np
from heft_calibration import interval_adjustment,expand_interval

class HeftCalibrationTests(unittest.TestCase):
    def test_expansion(self):
        y=np.arange(20,dtype=float)
        d=interval_adjustment(y,y+2,y+5)
        self.assertEqual(d,2.)
        q=expand_interval([[1,3,4,1199]],5)
        np.testing.assert_array_equal(q,[[0,3,4,1200]])
    def test_no_shrink(self):
        y=np.arange(20,dtype=float)
        self.assertEqual(interval_adjustment(y,y-1,y+1),0.)
    def test_invalid_calibration(self):
        with self.assertRaises(ValueError): interval_adjustment([1],[0],[2])
        with self.assertRaises(ValueError): interval_adjustment(np.arange(20),np.ones(20),np.zeros(20))
        with self.assertRaises(ValueError): expand_interval([[1,2,3,4]],-1)
if __name__=="__main__":unittest.main()
