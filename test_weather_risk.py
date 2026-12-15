import unittest
from weather_risk import weather_archive,joined_rows,split,risk_cost,scores,SITES,VARIABLES,HOUR
from aether import timestamp
import numpy as np

class WeatherRiskTests(unittest.TestCase):
    def test_archive_contract(self):
        def fetch(url):
            self.assertIn("previous_day1",url)
            self.assertIn("models=icon_eu",url)
            return {"utc_offset_seconds":0,"hourly_units":{k:"m/s" for k in VARIABLES},
                "hourly":{"time":["2024-10-01T00:00","2024-10-01T01:00"],VARIABLES[0]:[6,None],VARIABLES[1]:[4,3]}}
        rows,urls=weather_archive(fetch,[("2024-10-01","2024-10-01")])
        t=timestamp("2024-10-01")
        self.assertEqual(len(urls),3)
        self.assertEqual(len(joined_rows(rows,{t:20},{t:25})),1)
        self.assertEqual(len(joined_rows(rows,{t+HOUR:20},{t+HOUR:25})),0)
        self.assertEqual(joined_rows(rows,{t:20},{t:25})[0][1][:6],[6,4,6,4,6,4])
    def test_additional_leads(self):
        def fetch(url):
            self.assertIn("previous_day3",url)
            vars=("wind_speed_100m_previous_day3","wind_speed_10m_previous_day3")
            return {"utc_offset_seconds":0,"hourly_units":{k:"m/s" for k in vars},"hourly":{"time":["2024-10-01T00:00"],vars[0]:[6],vars[1]:[4]}}
        data,urls=weather_archive(fetch,[("2024-10-01","2024-10-01")],72)
        self.assertTrue(all("previous_day3" in u for u in urls))
        self.assertEqual(len(data["north"]),1)
        with self.assertRaises(ValueError): weather_archive(fetch,[],96)
    def test_temporal_split_embargo(self):
        start,end=timestamp("2024-10-01"),timestamp("2025-10-01")
        rows=[(t,[1.]*8,10.,12.) for t in range(start,end,HOUR)]
        a,b,c=split(rows)
        self.assertGreaterEqual(b[0][0]-a[-1][0],49*HOUR)
        self.assertGreaterEqual(c[0][0]-b[-1][0],49*HOUR)
        a,b,c=split(rows,72)
        self.assertGreaterEqual(b[0][0]-a[-1][0],97*HOUR)
        self.assertGreaterEqual(c[0][0]-b[-1][0],97*HOUR)
        with self.assertRaises(ValueError): split(rows[:100])
        with self.assertRaises(ValueError): split(rows[::-1])
    def test_asymmetric_cost(self):
        self.assertAlmostEqual(risk_cost(np.array([100.,100.]),np.array([110.,90.]),share=.001),1.5)
        self.assertEqual(risk_cost(np.array([100.]),np.array([100.])),0)
    def test_metrics(self):
        r=scores(np.array([1.,2.,10.]),np.array([1.,9.,10.]),5)
        self.assertEqual(r["low_generation_recall"],.5)
        self.assertEqual(r["low_generation_precision"],1.)
if __name__=="__main__": unittest.main()
