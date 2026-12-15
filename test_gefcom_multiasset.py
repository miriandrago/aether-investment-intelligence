import unittest
import numpy as np
import pandas as pd
from gefcom_multiasset import prepare,common_days,weights,COLS
class MultiAssetTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame([(zone,t.strftime("%Y%m%d %H:%M"),.5,1.,2.,3.,4.) for zone in range(1,11) for t in pd.date_range("2012-01-01",periods=270*24,freq="h")],columns=COLS)
    def test_common_chronological_days(self):
        d=prepare(self.data())
        days=common_days(d)
        self.assertEqual(len(days),270)
        self.assertLess(days[-91],days[-90])
        self.assertEqual(len(days[:-150]),120)
    def test_conflicting_duplicate_rejected(self):
        raw=self.data().iloc[::100].copy()
        row=raw.iloc[[0]].copy();row["TARGETVAR"]=.7
        with self.assertRaises(ValueError):prepare(pd.concat([raw,row]))
    def test_normalized_range_enforced(self):
        raw=self.data().iloc[::100].copy();raw.iloc[0,2]=1.1
        with self.assertRaises(ValueError):prepare(raw)
    def test_regime_weight_floor(self):
        h=np.arange(28.)[:,None]
        w=weights(h,np.array([0.]),np.array([1.]))
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue(np.all(w>=.5/28))
        self.assertGreater(w[0],w[-1])
if __name__=="__main__":unittest.main()
