import unittest
import numpy as np
from aether import timestamp
from market_risk import DAY,Q
from market_recent import recent_da_rows,da_quantiles,replace_da
class RecentDATests(unittest.TestCase):
    def test_cutoff_and_window(self):
        origin=timestamp("2026-09-01")
        rows=[(t,[],[]) for t in range(origin-100*DAY,origin+DAY,Q)]
        train=recent_da_rows(rows,origin)
        self.assertEqual(len(train),90*96)
        self.assertEqual(train[0][0],origin-91*DAY)
        self.assertEqual(train[-1][0],origin-DAY-Q)
    def test_seasonal_residual_preserves_signed_prices(self):
        t=timestamp("2026-06-01")
        train=[(t+i*DAY,[0]*5+[80]+[0]*7,[50,0,0]) for i in range(30)]
        pred=da_quantiles(train,[(t+31*DAY,[0]*5+[10]+[0]*7,[999,0,0])],"seasonal_residual")
        np.testing.assert_allclose(pred,[[-20,-20,-20]])
    def test_only_da_changes(self):
        orig=np.tile(np.array([[10,20,30],[-20,0,20],[-30,0,30]]),(2,1,1))
        new=np.array([[-50,-20,10],[-20,0,10]])
        out=replace_da(orig,new)
        np.testing.assert_allclose(out[:,0,:],new)
        np.testing.assert_allclose(out[:,1:,:],orig[:,1:,:])
        self.assertEqual(orig[0,0,0],10)
if __name__=="__main__":unittest.main()
