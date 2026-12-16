import unittest
import pandas as pd
from hornsea_operational_strata import stratify,summarize
class HornseaOperationalTests(unittest.TestCase):
    def test_partition_and_bins(self):
        f=pd.DataFrame({"dtm":pd.to_datetime(["2024-02-20","2024-02-24","2024-02-25","2024-05-09","2024-05-10"],utc=True),"x1":[5.,6.,9.,7.,4.],"Wind_MW":[400.,480.,500.,200.,600.]})
        r=stratify(f)
        self.assertEqual([x["intervals"] for x in r],[1]*5)
        self.assertEqual(r[0]["deficit_frequency"],1)
        self.assertEqual(r[1]["wind_bins"][1]["intervals"],1)
        self.assertEqual(r[2]["wind_bins"][2]["intervals"],1)
        self.assertIsNone(r[2]["payment_given_deficit"])
        self.assertEqual(r[3]["payment_given_deficit"],0)
        self.assertIsNone(summarize(f.iloc[:0])["deficit_frequency"])
    def test_outside_window(self):
        f=pd.DataFrame({"dtm":pd.to_datetime(["2024-05-20"],utc=True),"x1":[5.],"Wind_MW":[400.]})
        with self.assertRaises(ValueError):stratify(f)
if __name__=="__main__":unittest.main()
