import unittest
from uk_sf_rf_revision import audit_schedule,quantities,metrics

class RevisionTests(unittest.TestCase):
    def test_schedule(self):
        slots=audit_schedule()
        self.assertEqual(len(slots),20)
        self.assertEqual(len(set(slots)),20)
    def test_signed_and_duplicates(self):
        a={"nationalGridBmUnitId":"A","settlementRunType":"SF","settlementDate":"2025-01-02",
           "settlementPeriod":13,"halfHourEndTime":"2025-01-02T06:30:00","quantity":-2.}
        self.assertEqual(quantities([a],"2025-01-02",13,"SF",{"A"}),{"A":-2.})
        self.assertEqual(quantities([a,a],"2025-01-02",13,"SF",{"A"}),{})
        self.assertEqual(quantities([{**a,"settlementRunType":"RF"}],"2025-01-02",13,"SF",{"A"}),{})
    def test_revision_metrics(self):
        out=metrics([(50,25,20),(50,20,20)])
        self.assertEqual(out["pairs"],2)
        self.assertEqual(out["mean_absolute_revision_mwh"],2.5)
        self.assertEqual(out["exact_match_fraction"],.5)
        self.assertEqual(out["levels"]["0.5"]["event_disagreement_fraction"],.5)
        self.assertAlmostEqual(out["levels"]["0.5"]["mean_absolute_normalized_deficit_revision"],.05)
        self.assertIsNone(metrics([]))
if __name__=="__main__":unittest.main()
