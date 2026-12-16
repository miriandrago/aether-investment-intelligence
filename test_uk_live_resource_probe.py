import unittest
from uk_live_resource_probe import inspect_slot,schema_summary
class LiveProbeTests(unittest.TestCase):
    def response(self,stamp=True):
        r={"Generator_Name":"A","Datetime":"2026-12-17T06:00:00","Date":"2026-12-17","Wind_Forecast":40,"Capacity":100}
        if stamp:r["Timestamp"]="2026-12-16T10:00:00"
        return {"success":True,"result":{"records":[r],"total":1}}
    def test_missing_issue_not_inferred(self):
        r=inspect_slot(self.response(False),"2026-12-17",13,"2026-12-16T11:00:00Z")
        self.assertEqual(r["valid_target_numeric_units"],1)
        self.assertEqual(r["strict_issue_time_eligible_units"],0)
    def test_explicit_issue(self):
        r=inspect_slot(self.response(),"2026-12-17",13,"2026-12-16T11:00:00Z")
        self.assertEqual(r["strict_issue_time_eligible_units"],1)
    def test_source_failure(self):
        with self.assertRaises(ValueError):schema_summary({"success":False})
if __name__=="__main__":unittest.main()
