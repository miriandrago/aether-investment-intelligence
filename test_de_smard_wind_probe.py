import unittest
from de_smard_wind_probe import parse,summarize,epoch,STEP

class GermanSourceTests(unittest.TestCase):
    def test_mwh_alignment(self):
        a,n=parse({"series":[[0,2],[STEP,None],[2*STEP,4]]},0,3*STEP)
        self.assertEqual(n,1)
        r=summarize(a,{0:3,STEP:2,2*STEP:2})
        self.assertEqual(r["matched_intervals"],2)
        self.assertEqual(r["forecast_mae_mwh"],1.5)
        self.assertEqual(r["total_positive_forecast_deficit_mwh"],1.)
    def test_duplicate_and_invalid(self):
        for s in ([[0,1],[0,2]],[[0,-1]],[[100,2]]):
            with self.assertRaises(ValueError):parse({"series":s},0,STEP)
    def test_berlin_daylight_saving(self):
        self.assertEqual(epoch("2025-03-31")-epoch("2025-03-30"),23*3600000)
        self.assertEqual(epoch("2025-10-27")-epoch("2025-10-26"),25*3600000)
if __name__=="__main__":unittest.main()
