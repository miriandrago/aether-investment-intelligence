import unittest,math
from uk_label_sensitivity import bound,evaluate

class LabelSensitivityTests(unittest.TestCase):
    def test_exact_one_point_bound(self):
        r=bound([{"date":"a","baseline_loss":4.,"candidate_loss":1.}])
        self.assertAlmostEqual(r["strict_positive_gain_if_revision_rmse_below"],.5)
        # Worst-case opposite-direction predictions: a=-1, b=2, y=0.
        for e in (-.49,.49):
            self.assertGreater((2-e)**2-(-1-e)**2,0)
    def test_tie_and_invalid(self):
        self.assertEqual(bound([{"date":"a","baseline_loss":1.,"candidate_loss":1.}])["strict_positive_gain_if_revision_rmse_below"],0.)
        with self.assertRaises(ValueError):bound([{"date":"a","baseline_loss":-1.,"candidate_loss":1.}])
    def test_archived_report(self):
        import json
        from pathlib import Path
        r=evaluate(json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text()))
        self.assertEqual(len(r["levels"]),5)
        self.assertAlmostEqual(r["levels"]["0.25"]["empirical_direct"]["worst_leave_one_date_out"]["strict_positive_gain_if_revision_rmse_below"],.002268694103534583)
if __name__=="__main__":unittest.main()
