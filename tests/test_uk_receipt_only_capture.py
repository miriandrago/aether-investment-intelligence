import unittest
from uk_receipt_only_capture import select_capture,verify_capture
from prospective_risk_ledger import digest

class ReceiptOnlyTests(unittest.TestCase):
    def row(self,**kw):
        return {**{"Generator_Name":"A","Date":"2026-12-17","Settlement_Period":13,
            "Datetime":"2026-12-17T06:00:00","Wind_Forecast":50,"Capacity":100},**kw}
    def select(self,rows,received="2026-12-16T11:00:00Z",total=None):
        response={"success":True,"result":{"records":rows,"total":len(rows) if total is None else total}}
        return select_capture(response,product="fourteen_day",date="2026-12-17",period=13,received_at=received)
    def test_receipt_and_provenance(self):
        r=self.row();out,diag=self.select([r])
        a=out["A"];self.assertIsNone(a["issued_at"])
        self.assertEqual(a["received_at"],"2026-12-16T11:00:00+00:00")
        self.assertEqual(a["source_sha256"],digest(r))
        seal=a.pop("capture_sha256");self.assertEqual(seal,digest(a))
        self.assertEqual(diag["eligible_units"],1)
    def test_duplicate_and_slot_rejected(self):
        out,diag=self.select([self.row(),self.row(),self.row(Generator_Name="B",Settlement_Period=37)])
        self.assertEqual(out,{})
        self.assertEqual(diag["duplicate_units"],1)
        self.assertEqual(diag["invalid_record"],1)
    def test_bad_schema_and_numeric(self):
        for kw in ({"Timestamp":"2026-12-16T09:00:00Z"},{"Wind_Forecast":-1},{"Capacity":True},{"Date":"2026-12-18"}):
            self.assertEqual(self.select([self.row(**kw)])[0],{})
    def test_capture_verification(self):
        a=self.select([self.row()])[0]["A"]
        self.assertEqual(verify_capture(a,product="fourteen_day")["unit"],"A")
        with self.assertRaises(ValueError):verify_capture(a,product="day_ahead")
        for changes in ({"forecast_mw":-1},{"issued_at":"2026-12-16T09:00:00Z"},
                        {"received_at":"2026-12-16T12:00:01Z"},{"resource_id":"wrong"}):
            p={k:v for k,v in a.items() if k!="capture_sha256"}
            p.update(changes)
            with self.assertRaises(ValueError):verify_capture({**p,"capture_sha256":digest(p)},product="fourteen_day")
        with self.assertRaises(ValueError):verify_capture({**a,"forecast_mw":10},product="fourteen_day")
    def test_cutoff_and_complete_response(self):
        with self.assertRaises(ValueError):self.select([self.row()],received="2026-12-16T12:00:01Z")
        with self.assertRaises(ValueError):self.select([self.row()],total=2)
        self.assertEqual(self.select([self.row()],received="2026-12-16T12:00:00Z")[1]["eligible_units"],1)
if __name__=="__main__":unittest.main()
