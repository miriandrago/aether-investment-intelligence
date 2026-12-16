import unittest
import numpy as np
from aether import timestamp
from market_risk import DAY,Q,build_rows,partition,empirical,metrics

class MarketRiskTests(unittest.TestCase):
    def test_feature_cutoff_and_signed_targets(self):
        day=timestamp("2026-01-10");t=day+20*Q
        da={day-2*DAY+j*Q:80. for j in range(96)}
        wind={k:100. for k in da}
        da[t-7*DAY]=70.;wind[t-7*DAY]=120.
        da[t]=200.;wind[t]=99999.
        r=build_rows(da,wind,{t:(-50.,300.)},t,t+Q)
        self.assertEqual(len(r),1)
        self.assertEqual(r[0][2],[200.,-250.,100.])
        da[t]=99999.;wind[t]=-99999.
        changed=build_rows(da,wind,{t:(-50.,300.)},t,t+Q)
        self.assertEqual(r[0][1],changed[0][1])
    def test_final_rebap_availability(self):
        start=timestamp("2025-10-01");end=timestamp("2026-02-01")
        rows=[(t,[0.]*13,[1.,2.,3.]) for t in range(start,end,Q)]
        train,test=partition(rows,timestamp("2026-01-01"),end)
        self.assertTrue(all(r[0]<timestamp("2025-11-01") for r in train))
        self.assertTrue(all(r[0]>=timestamp("2026-01-01") for r in test))
    def test_signed_quantile_metrics(self):
        y=np.array([[80.,-50.,20.]])
        q=np.repeat(y[:,:,None],3,axis=2)
        for r in metrics(y,q).values():
            self.assertEqual(r["mean_pinball_eur_mwh"],0)
            self.assertEqual(r["coverage_p10_p90"],1)
    def test_empirical_lag_offset(self):
        train=[(i*DAY,[0.]*5+[80.]+[0.]*7,[100.,-20.,30.]) for i in range(30)]
        test=[(31*DAY,[0.]*5+[120.]+[0.]*7,[0.,0.,0.])]
        p=empirical(train,test,True)
        np.testing.assert_allclose(p[0],[[140.]*3,[-20.]*3,[30.]*3])

if __name__=="__main__":unittest.main()
