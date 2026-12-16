import unittest
import numpy as np
from hourly_policy import optimize,weights_for,weighted_tail
from financial_policy import LOOKBACK
from aether import timestamp
from weather_risk import HOUR

class HourlyPolicyTests(unittest.TestCase):
    def setup_case(self):
        start=timestamp("2026-01-01")
        op=np.full(24,10000.)
        q=np.tile([6000.,8000.,10000.,12000.],(24,1))
        da=np.repeat(np.r_[np.full(12,200.),np.full(12,20.)],4)
        history=[{"start":timestamp("2025-10-01")+i*24*HOUR,"operator":op.copy(),
                  "error":np.zeros(96),"da":da.copy(),"over":np.full(96,100.),
                  "under":np.full(96,100.)} for i in range(LOOKBACK)]
        return start,op,q,history
    def test_hour_specific_price_regime(self):
        start,op,q,history=self.setup_case()
        bids,choice,d=optimize(op,q,history,start)
        self.assertTrue(np.all(choice[:12]==4))
        self.assertTrue(np.all(choice[12:]==1))
        self.assertGreater(d["scenario_objective"],d["initial_objective"])
        self.assertEqual(bids.shape,(96,))
    def test_weighted_tail(self):
        self.assertAlmostEqual(weighted_tail([0,10],[.05,.95],.1),5)
    def test_weighted_regime(self):
        _,op,_,history=self.setup_case()
        history[-1]["operator"]=op*3
        w=weights_for(op,history)
        self.assertAlmostEqual(w.sum(),1)
        self.assertLess(w[-1],w[0])
        self.assertTrue(np.all(w>0))
    def test_future_data_rejected(self):
        start,op,q,history=self.setup_case()
        history[-1]["start"]=timestamp("2025-12-01")
        with self.assertRaises(ValueError):optimize(op,q,history,start)
if __name__=="__main__":unittest.main()
