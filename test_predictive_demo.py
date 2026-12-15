import unittest
from streamlit.testing.v1 import AppTest

class PredictiveDemoTests(unittest.TestCase):
    def test_recorded_stress_ui(self):
        app=AppTest.from_string("from predictive_ui import render\nrender()",default_timeout=30).run()
        self.assertEqual(len(app.exception),0,[x.message for x in app.exception])
        self.assertTrue(any(x.value=="Interactive 24-hour financial stress lab" for x in app.subheader))
        app.number_input(key="recorded_imb").set_value(300.).run()
        self.assertEqual(len(app.exception),0,[x.message for x in app.exception])
        self.assertTrue(any(x.value=="German historical-price settlement" for x in app.subheader))
if __name__=="__main__":unittest.main()
