import unittest
from risk_block_sensitivity import block_sensitivity

class BlockSensitivityTests(unittest.TestCase):
    def test_constant_gain(self):
        r=block_sensitivity([{"date":str(i),"baseline_loss":2.,"candidate_loss":1.} for i in range(6)],draws=100)
        self.assertEqual(r["equal_date_relative_gain"],.5)
        for x in r["blocks"].values():
            self.assertEqual(x["resampled_gain_percentiles"],[1.,1.,1.])
            self.assertEqual(x["leave_contiguous_block_out_gain_range"],[1.,1.])
    def test_block_deletion(self):
        d=[{"date":str(i),"baseline_loss":float(v),"candidate_loss":1.} for i,v in enumerate([1,2,3,4])]
        r=block_sensitivity(d,lengths=(2,),draws=100)
        self.assertEqual(r["blocks"]["2"]["leave_contiguous_block_out_gain_range"],[.5,2.5])
    def test_invalid(self):
        d=[{"date":"same","baseline_loss":2.,"candidate_loss":1.}]*5
        with self.assertRaises(ValueError):block_sensitivity(d)
if __name__=="__main__":unittest.main()
