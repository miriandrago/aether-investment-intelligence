import unittest,tempfile
from pathlib import Path
from private_lead_artifact import train_and_freeze,restore
from test_prospective_risk_models import frame,sklearn
import hashlib
from observation_vintage import utc

class PrivateLeadArtifactTests(unittest.TestCase):
    @unittest.skipUnless(sklearn is not None,"optional research dependency")
    def test_frozen_roundtrip_and_provenance(self):
        a,b=frame("2025-01-01"),frame("2025-02-01")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"frozen";key=b"k"*32
            m=train_and_freeze(root,a,b,key=key)
            self.assertEqual(m["training_sha256"],hashlib.sha256(a.to_csv(index=False).encode()).hexdigest())
            self.assertEqual(m["calibration_sha256"],hashlib.sha256(b.to_csv(index=False).encode()).hexdigest())
            self.assertGreater(utc(m["frozen_at"]),utc("2025-02-01T00:00:00Z"))
            loaded=restore(root,key=key,expected_artifact_sha256=m["artifact_sha256"])
            f=a[["forecast","capacity","period"]].iloc[:3]
            for q in (.25,.375,.5,.625,.75):
                self.assertEqual(set(loaded.predict(f,q)["methods"]),{"sdk","empirical_direct","linear_direct"})
            with self.assertRaises(ValueError):restore(root,key=b"x"*32,expected_artifact_sha256=m["artifact_sha256"])
            with self.assertRaises(ValueError):restore(root,key=key,expected_artifact_sha256="a"*64)
            with self.assertRaises(FileExistsError):train_and_freeze(root,a,b,key=key)
            raw=root/"models.pkl";raw.write_bytes(raw.read_bytes()+b"x")
            with self.assertRaises(ValueError):restore(root,key=key,expected_artifact_sha256=m["artifact_sha256"])
if __name__=="__main__":unittest.main()
