import datetime as dt
import unittest
from uk_fixed_cohort_preflight import overlap,observation_schedule,AGES

class FixedCohortPreflightTests(unittest.TestCase):
    def test_exact_cohort_no_substitution(self):
        r=overlap(["a","b"],{"a":{},"c":{}})
        self.assertEqual(r,{"planned_units":2,"eligible_units":1,"missing_units":1,"complete":False})
    def test_publication_required(self):
        records={"a":{"source_publish_time":"2026-12-15T00:00:00Z"},"b":{"source_publish_time":None}}
        self.assertTrue(overlap(["a","b"],records)["complete"])
        self.assertFalse(overlap(["a","b"],records,publication_required=True)["complete"])
    def test_fixed_ages(self):
        slots=observation_schedule(dt.date(2026,12,16))
        self.assertEqual({age for _,_,age in slots},set(AGES))
        self.assertEqual(len(slots),12)
if __name__=="__main__":unittest.main()
