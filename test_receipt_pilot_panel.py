import unittest
from receipt_pilot_panel import register,freeze_bundle,capture_outcomes,evaluate,LEVELS,METHODS
from private_risk_artifact import method_hashes
from uk_receipt_only_capture import select_capture
from prospective_risk_ledger import digest

def plan():
    return register(registered_at="2027-01-04T00:00:00Z",manifest={
        "schema":"aether-private-lead-independent-v1","frozen_at":"2027-01-03T00:00:00Z",
        "artifact_sha256":"a"*64,"method_hashes":method_hashes("a"*64)},units=["A"],dates=["2027-01-05"])

def bundle(p,period):
    h="06" if period==13 else "18"
    r={"Generator_Name":"A","Date":"2027-01-05","Settlement_Period":period,
       "Datetime":f"2027-01-05T{h}:00:00","Wind_Forecast":50,"Capacity":100}
    c=select_capture({"success":True,"result":{"records":[r],"total":1}},product="fourteen_day",
       date="2027-01-05",period=period,received_at="2027-01-04T11:00:00Z")[0]["A"]
    outputs={str(q):{m:{"probability_shortfall":.5,"expected_shortfall_mwh":5.} for m in METHODS} for q in LEVELS}
    return freeze_bundle(p,c,outputs,completed_at="2027-01-04T11:01:00Z")

def outcome(p,period,run="SF"):
    h="06" if period==13 else "18"
    rows=[{"nationalGridBmUnitId":"A","settlementRunType":run,"settlementDate":"2027-01-05",
       "settlementPeriod":period,"halfHourEndTime":f"2027-01-05T{h}:30:00",
       "quantity":20.,"publishTime":"2027-02-10T00:00:00Z"}]
    return capture_outcomes(p,rows,date="2027-01-05",period=period,received_at="2027-02-11T00:00:00Z")[0]

class ReceiptPilotTests(unittest.TestCase):
    def test_complete_and_incomplete(self):
        p=plan();b=[bundle(p,k) for k in (13,37)];o=sum([outcome(p,k) for k in (13,37)],[])
        self.assertEqual(evaluate(p,b,o)["status"],"complete")
        self.assertFalse(evaluate(p,b,o)["primary_screen_passed"])
        self.assertEqual(evaluate(p,b,o)["paired_diagnostics"]["0.5"]["empirical_direct"]["brier"]["equal_day_mean_gain"],0.)
        self.assertAlmostEqual(evaluate(p,b,o)["scores"]["0.5"]["sdk"]["normalized_expected_deficit_mse"],0.)
        self.assertIsNone(evaluate(p,b[:1],o)["scores"])
        with self.assertRaises(ValueError):evaluate(p,b+b,o)
    def test_wrong_run_and_late_prediction(self):
        p=plan();b=bundle(p,13)
        self.assertEqual(outcome(p,13,"RF"),[])
        with self.assertRaises(ValueError):freeze_bundle(p,b["capture"],b["outputs"],completed_at="2027-01-04T12:00:01Z")
    def test_earlier_sf_collection_window(self):
        p=plan()
        self.assertEqual(p["schema"],"aether-receipt-pilot-plan-v2")
        self.assertEqual(p["observation_first_day"],28)
        rows=[{"nationalGridBmUnitId":"A","settlementRunType":"SF","settlementDate":"2027-01-05",
               "settlementPeriod":13,"halfHourEndTime":"2027-01-05T06:30:00",
               "quantity":20.,"publishTime":"2027-02-02T06:30:00Z"}]
        for receipt in ("2027-02-02T06:30:00Z","2027-02-03T00:00:00Z"):
            o,_=capture_outcomes(p,rows,date="2027-01-05",period=13,received_at=receipt)
            self.assertEqual(len(o),1)
            self.assertEqual(evaluate(p,[bundle(p,13)],o)["paired_unit_slots"],1)
        with self.assertRaises(ValueError):
            capture_outcomes(p,rows,date="2027-01-05",period=13,received_at="2027-02-02T06:29:59Z")
    def test_semantic_tamper(self):
        p=plan();b=bundle(p,13);raw={k:v for k,v in b.items() if k!="bundle_sha256"}
        raw["plan_sha256"]="c"*64
        with self.assertRaises(ValueError):evaluate(p,[{**raw,"bundle_sha256":digest(raw)}],[])
if __name__=="__main__":unittest.main()
