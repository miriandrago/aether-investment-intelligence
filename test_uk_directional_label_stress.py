import unittest
import numpy as np
from uk_directional_label_stress import losses,screen,SHIFTS,BASES

class DirectionalStressTests(unittest.TestCase):
    def test_shift_direction(self):
        actual=np.array([.45,.55])
        p=np.array([.8,.2]);s=np.array([.05,0.])
        neutral=losses(actual,.5,p,s,0.)
        np.testing.assert_allclose(neutral["shortfall_mse"],[0.,0.],atol=1e-15)
        down=losses(actual,.5,p,s,-.1)
        up=losses(actual,.5,p,s,.1)
        np.testing.assert_allclose(down["shortfall_mse"],[.01,.0025])
        np.testing.assert_allclose(up["shortfall_mse"],[.0025,0.])
        self.assertGreater(down["brier"][1],neutral["brier"][1])
        self.assertGreater(up["brier"][0],neutral["brier"][0])
    def test_invalid(self):
        with self.assertRaises(ValueError):losses([.5],.5,[1.1],[0.],0.)
        with self.assertRaises(ValueError):losses([.5],.5,[.5],[0.,1.],0.)
    def test_screen(self):
        d={"equal_day_mean_gain":1.,"leave_one_day_out_gain_range":[-.1,2.]}
        r=screen({"0.0":{"0.5":{b:{m:d for m in ("brier","shortfall_mse")} for b in BASES}}})
        self.assertEqual(r["0.0"]["shortfall_mse"],{"positive_equal_day":2,"positive_leave_one_out":0,"comparisons":2})
        self.assertEqual(len(SHIFTS),9)
if __name__=="__main__":unittest.main()
