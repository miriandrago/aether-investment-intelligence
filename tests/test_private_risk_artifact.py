import unittest,tempfile
from pathlib import Path
from private_risk_artifact import save_local,load_local,signature,method_hashes
from prospective_risk_models import PairedRiskModels
from prospective_risk_panel import register_plan
from test_prospective_risk_models import frame,sklearn

class PrivateArtifactTests(unittest.TestCase):
    def test_key_and_method_identity(self):
        with self.assertRaises(ValueError):signature({},b"short")
        self.assertEqual(len(set(method_hashes("a"*64).values())),3)
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_authenticated_roundtrip(self):
        models=PairedRiskModels().fit(frame("2025-01-01"),frame("2025-02-01"))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"frozen";key=b"k"*32
            m=save_local(root,models,key=key,frozen_at="2026-12-15T00:00:00Z",training_sha256="a"*64,calibration_sha256="b"*64)
            with self.assertRaises(ValueError):load_local(root,key=b"x"*32,expected_artifact_sha256=m["artifact_sha256"])
            with self.assertRaises(ValueError):load_local(root,key=key,expected_artifact_sha256="c"*64)
            loaded=load_local(root,key=key,expected_artifact_sha256=m["artifact_sha256"])
            plan=register_plan(registered_at="2026-12-16T00:00:00Z",model_frozen_at=m["frozen_at"],
              model_hashes=m["method_hashes"],cases=[("A","2026-12-17T06:00:00Z",.5)],observation_deadline="2027-01-31T00:00:00Z")
            args=dict(unit="A",target_start="2026-12-17T06:00:00Z",level=.5,
               issued_at="2026-12-16T10:00:00Z",captured_at="2026-12-16T11:00:00Z",forecast_mw=50.,capacity_mw=100.,forecast_source_sha256="d"*64)
            from prospective_risk_models import predict_case
            self.assertEqual(loaded.predict_case(plan,**args),predict_case(models,plan,**args))
            other=register_plan(registered_at=plan["registered_at"],model_frozen_at=m["frozen_at"],
                model_hashes=method_hashes("f"*64),cases=plan["cases"],observation_deadline=plan["observation_deadline"])
            with self.assertRaises(ValueError):loaded.predict_case(other,**args)
            raw=root/"models.pkl";raw.write_bytes(raw.read_bytes()+b"x")
            with self.assertRaises(ValueError):load_local(root,key=key,expected_artifact_sha256=m["artifact_sha256"])
if __name__=="__main__":unittest.main()
