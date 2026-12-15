import unittest
import numpy as np
from financial_policy import cash,lower_tail,candidates,select,LOOKBACK,EMBARGO
from weather_risk import HOUR
class FinancialPolicyTests(unittest.TestCase):
    def test_fractional_tail(self):
        self.assertAlmostEqual(lower_tail([1,2,3],.5),4/3)
        self.assertEqual(lower_tail([1,2,3],1),2)
    def test_signed_price(self):
        self.assertEqual(cash([8],[10],[80],[100],[200]),400)
    def test_candidates(self):
        q=np.tile([6000,8000,10000,12000],(24,1))
        b=candidates(np.ones(24)*10000,q)
        self.assertEqual(b.shape,(5,96))
        self.assertAlmostEqual(b[2].sum(),192)
    def test_no_future_history(self):
        start=100*24*HOUR
        days=[{"start":start-(LOOKBACK-i+3)*24*HOUR,"error":np.zeros(96),"da":np.ones(96)*80,"over":np.ones(96)*100,"under":np.ones(96)*200} for i in range(LOOKBACK)]
        q=np.tile([6000,8000,10000,12000],(24,1))
        self.assertIn(select(np.ones(24)*10000,q,days,start),range(5))
        days[-1]["start"]=start-24*HOUR
        with self.assertRaises(ValueError):select(np.ones(24)*10000,q,days,start)
if __name__=="__main__":unittest.main()
