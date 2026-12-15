import unittest
import numpy as np
import pandas as pd
from gefcom_calibration import split, eligible, interval, conformity, adjustment, bounds, interval_metrics, tail_scores, asymmetric_bounds, tail_metrics

class GEFComCalibrationTests(unittest.TestCase):
    def test_split_excludes_frozen_period(self):
        days=list(pd.date_range("2012-01-01",periods=663))
        train,warm,cal,dev=split(days)
        self.assertEqual(list(map(len,(train,warm,cal,dev))),[273,60,60,120])
        self.assertEqual(train+warm+cal+dev,days[:-150])
        self.assertLess(dev[-1],days[-150])
        with self.assertRaises(ValueError):split(days[:509])

    def test_embargo_calendar_days(self):
        d=pd.Timestamp("2013-02-01")
        rows=[(d-pd.Timedelta(days=i),i) for i in (12,9,8,7,0,-1)]
        self.assertEqual([x[1] for x in eligible(rows,d,2)],[9,8])

    def test_finite_sample_rank(self):
        self.assertEqual(adjustment(np.arange(60)),48.)
        with self.assertRaises(ValueError):adjustment([0.]*27)
        with self.assertRaises(ValueError):adjustment([0.]*59+[np.nan])
        with self.assertRaises(ValueError):adjustment([0.]*59+[-1.])

    def test_support_and_score(self):
        self.assertEqual(bounds(1,22,3,24),(0,24))
        self.assertEqual(conformity(1,4,5),1.)
        self.assertEqual(conformity(1,4,2),0.)
        self.assertEqual(interval_metrics(1,4,5)["interval_score"],13.)
        self.assertEqual(interval_metrics(0,5,5)["coverage"],1.)
        with self.assertRaises(ValueError):bounds(5,1,1,24)

    def test_weighted_midpoint(self):
        np.testing.assert_allclose(interval(np.array([3.,1.,2.]),np.array([.3,.3,.4])),[1.,3.])

    def test_asymmetric_tail_scores(self):
        self.assertEqual(tail_scores(2,5,1),(1.,0.))
        self.assertEqual(tail_scores(2,5,7),(0.,2.))
        self.assertEqual(tail_scores(2,5,3),(0.,0.))
        self.assertEqual(tail_metrics(2,5,1),{"lower_miss":1.,"upper_miss":0.})
        self.assertEqual(tail_metrics(2,5,7),{"lower_miss":0.,"upper_miss":1.})

    def test_asymmetric_bounds_and_rank(self):
        self.assertEqual(asymmetric_bounds(2,5,1,3,10),(1.,8.))
        self.assertEqual(asymmetric_bounds(2,5,4,9,6),(0.,6.))
        self.assertEqual(adjustment(np.arange(60),.1),54.)
        with self.assertRaises(ValueError):asymmetric_bounds(2,5,-1,3,10)

if __name__=="__main__":unittest.main()
