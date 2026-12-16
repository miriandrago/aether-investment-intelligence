import unittest
import pandas as pd
from hornsea_followup import day_audit
class HornseaFollowupTests(unittest.TestCase):
    def test_stage_counts(self):
        a=pd.DataFrame({"dtm":pd.date_range("2024-02-20",periods=48,freq="30min",tz="UTC")})
        b=a.iloc[:47]; empty=a.iloc[:0]
        rows=day_audit(a,a,b,b,empty)
        self.assertEqual(len(rows),90)
        self.assertEqual(rows[0],{"date":"2024-02-20","eligible_forecast_targets":48,"energy_targets":48,"matched_targets":47,"finite_complete_targets":47,"retained_targets":0})
        self.assertEqual(len(day_audit(a,a,a,a,a)),89)
    def test_real_calendar_count(self):
        self.assertEqual(len(pd.date_range("2024-02-20","2024-05-20",inclusive="left")),90)
if __name__=="__main__":unittest.main()
