"""Trusted-local persistence for the experimental lead-independent candidate.

Train and freeze in one operation; no caller-supplied training hashes or
backdated freeze time. No external pickle loading; private HMAC key required.
"""
import datetime as dt,hashlib,hmac,json,pickle
from pathlib import Path
from lead_independent_risk import LeadIndependentRiskModels
from private_risk_artifact import (environment,signature,method_hashes,write_private,
                                   read_bounded,MAX_BYTES)
from observation_vintage import utc
from prospective_risk_ledger import sha
from uk_source_audit import UTC

def fingerprint():
    e=environment()
    root=Path(__file__).resolve().parent
    for name in ("private_risk_artifact.py","private_lead_artifact.py","lead_independent_risk.py",
                 "uk_sdk_lead_ablation.py","uk_receipt_only_capture.py","uk_live_resource_probe.py",
                 "uk_prospective_forecast.py","uk_source_audit.py"):
        e["implementation"][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    return e

def train_and_freeze(directory,train,cal,*,key):
    # Snapshot caller data before fitting; hashes refer to these exact frames.
    a,b=train.copy(deep=True),cal.copy(deep=True)
    hashes=[hashlib.sha256(f.to_csv(index=False).encode()).hexdigest() for f in (a,b)]
    model=LeadIndependentRiskModels().fit(a,b)
    raw=pickle.dumps(model,protocol=5)
    if len(raw)>MAX_BYTES:raise ValueError("Artifact exceeds size limit")
    frozen=dt.datetime.now(UTC)
    if frozen.date().isoformat()<=model._paired._sdk._calibration_end:
        raise ValueError("Freeze must follow last calibration date")
    identity=hashlib.sha256(raw).hexdigest()
    manifest={"schema":"aether-private-lead-independent-v1","frozen_at":frozen.isoformat(),
        "training_sha256":hashes[0],"calibration_sha256":hashes[1],
        "training_rows":len(a),"calibration_rows":len(b),"artifact_sha256":identity,
        "method_hashes":method_hashes(identity),"environment":fingerprint()}
    tag=signature(manifest,key)
    root=Path(directory);root.mkdir(mode=0o700,exist_ok=False)
    write_private(root/"models.pkl",raw)
    write_private(root/"manifest.json",json.dumps({"manifest":manifest,"hmac_sha256":tag},sort_keys=True,indent=2).encode())
    return manifest

class FrozenLeadModel:
    def __init__(self,model,manifest):
        self._model=model;self._manifest=manifest
    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))
    def predict(self,frame,level):
        return self._model.predict(frame,level)
    def predict_curve(self,frame):
        return self._model.predict_curve(frame)

def restore(directory,*,key,expected_artifact_sha256):
    """Only restore artifacts created by a trusted local producer."""
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():raise ValueError("Require local artifact directory")
    envelope=json.loads(read_bounded(root/"manifest.json",1024*1024))
    m=envelope["manifest"]
    if not hmac.compare_digest(signature(m,key),sha(envelope["hmac_sha256"])):
        raise ValueError("Manifest authentication failed")
    if m["schema"]!="aether-private-lead-independent-v1" or m["environment"]!=fingerprint():
        raise ValueError("Incompatible artifact environment")
    expected=sha(expected_artifact_sha256)
    if m["artifact_sha256"]!=expected or m["method_hashes"]!=method_hashes(expected):
        raise ValueError("Artifact identity mismatch")
    raw=read_bounded(root/"models.pkl",MAX_BYTES)
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(),expected):
        raise ValueError("Artifact digest mismatch")
    model=pickle.loads(raw)
    if not isinstance(model,LeadIndependentRiskModels) or model._paired is None:
        raise ValueError("Invalid fitted candidate")
    if utc(m["frozen_at"]).date().isoformat()<=model._paired._sdk._calibration_end:
        raise ValueError("Invalid freeze chronology")
    return FrozenLeadModel(model,m)
