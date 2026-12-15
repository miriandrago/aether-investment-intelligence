import unittest
import numpy as np
from aether import timestamp
from market_risk import DAY,Q,build_rows
from market_recent import build_da_rows
from october_recent_da import discover_october,REBAP_BASE,compare

class OctoberRecentTests(unittest.TestCase):
    def test_da_labels_do_not_require_rebap(self):
        day=timestamp("2026-10-01")
        da={};wind={}
        for lag in (2,7):
            for i in range(96):
                t=day-lag*DAY+i*Q;da[t]=float(i-30);wind[t]=float(i+1)
        for i in range(96):da[day+i*Q]=50.+i
        recent=build_da_rows(da,wind,day,day+DAY)
        self.assertEqual(len(recent),96)
        self.assertEqual(build_rows(da,wind,{},day,day+DAY),[])
        old=build_rows(da,wind,{day+i*Q:(90.,100.) for i in range(96)},day,day+DAY)
        np.testing.assert_allclose([r[1] for r in recent],[r[1] for r in old])
        np.testing.assert_allclose([r[2][0] for r in recent],[r[2][0] for r in old])
    def test_october_source_must_exist(self):
        html="".join(f'<a href="{REBAP_BASE}{m}_reBAP.CSV?ver=abc">CSV</a>' for m in ("202607","202608","202609"))
        with self.assertRaises(ValueError):discover_october(html)
        html+=f'<a href="{REBAP_BASE}202610_reBAP.CSV?ver=xyz">CSV</a>'
        self.assertEqual(len(discover_october(html)),4)
    def test_primary_paired_comparison_weights_volumes_equally(self):
        methods={}
        for mw in (0,10,20):
            for name,loss in (("recent_direct",10.),("conventional_recent",20.),("hybrid",15.),("conventional",25.)):
                methods[f"{name}_{mw}MW"]={"cash_flow_eur_crps_eur":loss}
        r=compare({"daily":[{"methods":methods} for _ in range(30)]})
        self.assertEqual(r["primary_recent_direct_vs_recent_statistical"]["mean_daily_ci95"],[10.,10.])
        self.assertEqual(r["secondary_vs_original_hybrid"]["mean_daily_difference"],5.)
if __name__=="__main__":unittest.main()
