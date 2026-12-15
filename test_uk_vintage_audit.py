import unittest
from uk_vintage_audit import summary

class UKVintageTests(unittest.TestCase):
    def test_join_and_vintage(self):
        forecasts=[{"Generator_Name":"A","Timestamp":"2025-02-02T10:00:00","Datetime":"2025-02-03T00:00:00","Capacity":100,"Wind_Forecast":20},{"Generator_Name":"B","Timestamp":"2025-02-02T13:00:00","Datetime":"2025-02-03T00:00:00","Capacity":100,"Wind_Forecast":20}]
        actual=[{"nationalGridBmUnitId":"A","halfHourEndTime":"2025-02-03T00:30:00Z","quantity":-1,"settlementRunType":"R1","publishTime":"2025-03-03T00:00:00Z"},{"nationalGridBmUnitId":"B","halfHourEndTime":"2025-02-03T00:30:00Z","quantity":1}]
        r=summary(forecasts,actual,"2025-02-03",1)
        self.assertEqual(r["numeric_matched_units"],1)
        self.assertEqual(r["negative_metered_units"],1)
        self.assertEqual(r["matched_publish_time_present"],1)
        self.assertEqual(r["matched_publish_lag_hours_range"],[672.,672.])
        r=summary(forecasts,actual+actual[:1],"2025-02-03",1)
        self.assertEqual(r["duplicate_units"],1)
        self.assertEqual(r["numeric_matched_units"],0)
    def test_dst_end(self):
        from uk_source_audit import start_time
        self.assertEqual(start_time("2025-10-26",1).isoformat(),"2025-10-25T23:00:00+00:00")
        self.assertEqual(start_time("2025-10-26",12).isoformat(),"2025-10-26T04:30:00+00:00")

if __name__=="__main__":unittest.main()
