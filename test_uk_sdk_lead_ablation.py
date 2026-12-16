import unittest
import pandas as pd
from uk_sdk_lead_ablation import remove_lead,compare

class LeadAblationTests(unittest.TestCase):
    def test_constant_preserves_input(self):
        f=pd.DataFrame({"issue_lead_h":[18.,30.],"forecast":[1.,2.],"actual":[3.,4.]})
        out=remove_lead(f)
        self.assertEqual(out.issue_lead_h.nunique(),1)
        self.assertEqual(f.issue_lead_h.tolist(),[18.,30.])
        pd.testing.assert_frame_equal(out.drop(columns="issue_lead_h"),f.drop(columns="issue_lead_h"))
    def test_comparison_sign(self):
        a={"0.5":{"scores":{"sdk":{"brier":.1,"normalized_expected_shortfall_mse":.2}}}}
        b={"0.5":{"scores":{"sdk":{"brier":.2,"normalized_expected_shortfall_mse":.1}}}}
        r=compare(a,b)["0.5"]["sdk"]
        self.assertAlmostEqual(r["brier"]["relative_error_change"],-.5)
        self.assertAlmostEqual(r["normalized_expected_shortfall_mse"]["relative_error_change"],1.)
    def test_missing_original(self):
        with self.assertRaises(ValueError):remove_lead(pd.DataFrame({"forecast":[1.]}))
if __name__=="__main__":unittest.main()
