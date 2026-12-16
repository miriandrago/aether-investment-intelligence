import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import datetime as dt
import pandas as pd
import local_receipt_pilot as runner
import test_receipt_pilot_panel as fixture
from uk_receipt_only_capture import select_capture
from prospective_risk_panel import METHODS

class FakeModel:
    def __init__(self,p):self.manifest={"artifact_sha256":p["artifact_sha256"],"frozen_at":p["model_frozen_at"]}
    def predict(self,frame,level):
        return {"methods":{m:{"probability_shortfall":[.5]*len(frame),"expected_shortfall_mwh":[5.]*len(frame)} for m in METHODS},
                "outside_training_feature_range":[False]*len(frame)}

    def predict_curve(self,frame):
        return {str(q):self.predict(frame,q) for q in runner.LEVELS}

class LocalPilotTests(unittest.TestCase):
    def test_atomic_authentication(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"record";key=b"k"*32
            runner.put(p,{"a":1},key)
            self.assertEqual(runner.get(p,key),{"a":1})
            with self.assertRaises(FileExistsError):runner.put(p,{"a":2},key)
            with self.assertRaises(ValueError):runner.get(p,b"x"*32)
            self.assertEqual(runner.get(p,key),{"a":1})
    def test_fixed_cohort_and_dates(self):
        a=pd.DataFrame({"date":["2025-01-01"]*2,"unit":["A","B"],"capacity":[100,200]})
        b=pd.DataFrame({"date":["2025-02-01"]*2,"unit":["A","C"],"capacity":[100,300]})
        self.assertEqual(runner.select_units(a,b,1),["A"])
        self.assertEqual(runner.planned_dates("2027-03-27",3),["2027-03-27","2027-03-29","2027-03-30"])
    def test_full_local_pipeline(self):
        p=fixture.plan();key=b"k"*32;model=FakeModel(p)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for kind in ("predictions","outcomes"):(root/kind).mkdir()
            runner.put(root/"plan.json",p,key)
            self.assertEqual(runner.report(root,key)["status"],"incomplete")
            for period in (13,37):
                c=fixture.bundle(p,period)["capture"]
                clock=dt.datetime.fromisoformat("2027-01-04T11:02:00+00:00")
                with patch.object(runner,"now",return_value=clock),patch.object(runner,"retrieve",return_value=({"A":c},{})):
                    self.assertEqual(runner.predict_slot(root,key,p,model,"2027-01-05",period),"saved")
                    self.assertEqual(runner.predict_slot(root,key,p,model,"2027-01-05",period),"already_saved")
                h="06" if period==13 else "18"
                rows=[{"nationalGridBmUnitId":"A","settlementRunType":"SF","settlementDate":"2027-01-05",
                    "settlementPeriod":period,"halfHourEndTime":f"2027-01-05T{h}:30:00",
                    "quantity":20.,"publishTime":"2027-02-10T00:00:00Z"}]
                clock=dt.datetime.fromisoformat("2027-02-11T00:00:00+00:00")
                with patch.object(runner,"now",return_value=clock),patch.object(runner,"request_observations",return_value=(rows,clock.isoformat())):
                    self.assertEqual(runner.observe_slot(root,key,p,"2027-01-05",period),"saved")
            result=runner.report(root,key)
            self.assertEqual(result["status"],"complete")
            self.assertEqual(result["paired_unit_slots"],2)
            self.assertFalse(result["production_authorized"])
    def test_health_deadlines_and_corruption(self):
        p=fixture.plan();key=b"k"*32
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for kind in ("predictions","outcomes"):(root/kind).mkdir()
            runner.put(root/"plan.json",p,key)
            def check(at):
                return runner.health(root,key,at=dt.datetime.fromisoformat(at))
            self.assertEqual(check("2027-01-04T09:59:00+00:00")["slots"]["predictions"]["pending"],2)
            self.assertEqual(check("2027-01-04T11:00:00+00:00")["slots"]["predictions"]["open"],2)
            self.assertEqual(check("2027-01-04T11:59:30+00:00")["slots"]["predictions"]["closing"],2)
            self.assertEqual(check("2027-01-04T12:00:00+00:00")["slots"]["predictions"]["missed"],2)
            path=runner.slot_path(root,"predictions","2027-01-05",13)
            runner.put(path,{"bundles":[fixture.bundle(p,13)]},key)
            r=check("2027-01-04T12:01:00+00:00")
            self.assertEqual(r["status"],"blocked")
            self.assertEqual(r["slots"]["predictions"]["saved"],1)
            self.assertEqual(r["slots"]["predictions"]["missed"],1)
            self.assertFalse(r["scores_computed"])
            path.write_text("invalid")
            self.assertEqual(check("2027-01-04T12:01:00+00:00")["slots"]["predictions"]["invalid"],1)
            self.assertEqual(check("2027-02-02T06:30:00+00:00")["slots"]["outcomes"]["open"],1)
    def test_wrong_model_blocked(self):
        p=fixture.plan();model=FakeModel(p);model.manifest["artifact_sha256"]="b"*64
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):runner.predict_slot(Path(d),b"k"*32,p,model,"2027-01-05",13)
if __name__=="__main__":unittest.main()
