import unittest
import numpy as np
import pandas as pd
from asset_adaptive import eligible_blocks,simulate,interval_score,TEST_START,CAP

class AssetAdaptiveTests(unittest.TestCase):
    def test_embargo_and_fixed_history(self):
        start=TEST_START-pd.Timedelta(days=21)
        history=[(start+pd.Timedelta(days=i),np.full(48,i,dtype=float)) for i in range(50)]
        fixed=eligible_blocks(history,TEST_START+pd.Timedelta(days=15),False)
        rolling=eligible_blocks(history,TEST_START+pd.Timedelta(days=15),True)
        self.assertEqual(len(fixed),14)
        self.assertEqual(fixed[-1,0],13.)
        self.assertEqual(len(rolling),28)
        self.assertEqual(rolling[-1,0],28.)
    def test_insufficient_history_fails(self):
        with self.assertRaises(ValueError):eligible_blocks([],TEST_START)
    def test_physical_bounds(self):
        b=np.vstack([np.full((12,48),-2000.),np.full((12,48),2000.)])
        s=simulate(np.full(48,600.),b)
        self.assertEqual(s.min(),0.)
        self.assertEqual(s.max(),CAP)
    def test_interval_penalizes_misses(self):
        self.assertEqual(interval_score(np.array([10.]*20),10.),0.)
        self.assertEqual(interval_score(np.array([10.]*20),12.),20.)
if __name__=="__main__":unittest.main()
