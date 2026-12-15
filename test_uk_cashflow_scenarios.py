import unittest
import numpy as np
import pandas as pd
from uk_cashflow_scenarios import cashflow,price_join

class UKCashflowTests(unittest.TestCase):
    def test_cashflow_short_and_surplus(self):
        total,contract,imbalance,short,surplus=cashflow([10,10],[8,12],90,120,60)
        np.testing.assert_allclose(total,[330,510])
        np.testing.assert_allclose(contract,[450,450])
        np.testing.assert_allclose(imbalance,[-120,60])
        np.testing.assert_allclose(short,[1,0])
        np.testing.assert_allclose(surplus,[0,1])
    def test_single_price_identity_and_negative(self):
        total,*_=cashflow([10,10],[8,-2],90,-30,-30)
        np.testing.assert_allclose(total,np.array([8,-2])*(-30)*.5+10*(90+30)*.5)
        with self.assertRaises(ValueError):cashflow([-1],[1],90,120,60)
    def test_price_join_strict(self):
        test=pd.DataFrame({"date":["2025-08-06"]*2,"period":[13,13]})
        row={"date":"2025-08-06","period":13,"buy_gbp_mwh":76,"sell_gbp_mwh":76,"market_index_gbp_mwh":49.74}
        np.testing.assert_allclose(price_join(test,{"samples":[row]}),[[76,76,49.74]]*2)
        for rows in ([],[row,row],[dict(row,period=14)]):
            with self.assertRaises(ValueError):price_join(test,{"samples":rows})
if __name__=="__main__":unittest.main()
