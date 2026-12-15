import unittest
import numpy as np
from q3_frozen import paired_interval,discover_months,REBAP_BASE
class Q3FrozenTests(unittest.TestCase):
    def test_constant_paired_gain(self):
        r=paired_interval(np.full(90,20.))
        self.assertEqual(r["mean_daily_ci95"],[20.,20.])
        self.assertEqual(r["total_difference"],1800.)
    def test_zero_difference(self):
        r=paired_interval(np.zeros(90))
        self.assertEqual(r["mean_daily_ci95"],[0.,0.])
    def test_official_index_links(self):
        html="".join(f'<a href="{REBAP_BASE}{m}_reBAP.CSV?ver=abc">CSV</a>' for m in ("202607","202608","202609"))
        self.assertEqual(len(discover_months(html)),3)
        with self.assertRaises(ValueError):discover_months(html.replace(REBAP_BASE,"https://example.com/"))
if __name__=="__main__":unittest.main()
