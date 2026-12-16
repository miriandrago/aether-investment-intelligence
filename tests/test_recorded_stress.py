import json,unittest
from pathlib import Path
from recorded_stress import reprice
class RecordedStressTests(unittest.TestCase):
    def test_reproduces_verified_smoke(self):
        case=json.loads((Path(__file__).resolve().parent.parent/"data/integrated_stress_case.json").read_text())
        rows=reprice(case,10,80,80,200)
        self.assertEqual(len(rows),9)
        for row in rows:
            expected=case["scenario_cash_flows"][row["Generation path"].lower()][row["Commitment"].lower()]
            self.assertAlmostEqual(row["Cash flow (EUR)"],expected["net_settlement_eur"],places=3)
    def test_invalid_assumption(self):
        with self.assertRaises(ValueError):reprice({},31,80,80,200)
if __name__=="__main__":unittest.main()
