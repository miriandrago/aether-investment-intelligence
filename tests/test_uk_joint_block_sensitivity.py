import unittest
from uk_joint_block_sensitivity import minimum_gain,bootstrap,vectors

class JointBlockTests(unittest.TestCase):
    def test_minimum_not_average(self):
        rows=[[(10.,8.),(10.,11.)],[(10.,8.),(10.,11.)]]
        self.assertAlmostEqual(minimum_gain(rows,[0,1]),-.1)
        self.assertEqual(bootstrap(rows,2,reps=20)["all_comparisons_positive_fraction"],0.)
    def test_constant_positive(self):
        rows=[[(4.,3.),(2.,1.)]]*6
        r=bootstrap(rows,3,reps=100)
        self.assertEqual(r["all_comparisons_positive_fraction"],1.)
        self.assertEqual(r["minimum_relative_gain_percentile_2_5"],.25)
    def test_archived_alignment(self):
        import json
        from pathlib import Path
        j=json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text())
        dates,rows=vectors(j,"shortfall_mse")
        self.assertEqual(len(dates),36)
        self.assertEqual(len(rows[0]),10)
        self.assertGreater(minimum_gain(rows,range(36)),0.)
if __name__=="__main__":unittest.main()
