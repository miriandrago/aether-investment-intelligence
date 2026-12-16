"""Private authenticated persistence of locally trained experimental models.

Pickle is executable: never load an external/untrusted artifact, even if a
digest is supplied. HMAC assumes a private key and trusted local producer.
Exact dependency and implementation fingerprints required on restore.
"""
import hashlib,hmac,json,os,pickle,platform
from pathlib import Path
import numpy as np
import pandas as pd
from observation_vintage import utc
from prospective_risk_ledger import digest,sha
from prospective_risk_panel import METHODS,verify_plan
from prospective_risk_models import PairedRiskModels,predict_case

FILES=("prospective_risk_models.py","contract_risk_sdk.py","risk_moment_reconciliation.py",
       "uk_fixed_position_risk.py","prospective_risk_panel.py","prospective_risk_ledger.py",
       "observation_vintage.py")
MAX_BYTES=128*1024*1024

def environment():
    import sklearn
    import scipy
    root=Path(__file__).resolve().parent
    return {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
            "sklearn":sklearn.__version__,"scipy":scipy.__version__,
            "implementation":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in FILES}}

def signature(manifest,key):
    if not isinstance(key,bytes) or len(key)<32:raise ValueError("Require private HMAC key of at least 32 bytes")
    return hmac.new(key,digest(manifest).encode("ascii"),hashlib.sha256).hexdigest()

def method_hashes(artifact_sha256):
    return {name:digest({"artifact_sha256":sha(artifact_sha256),"method":name}) for name in METHODS}

def write_private(path,data):
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as f:
        f.write(data)

def read_bounded(path,limit):
    if path.is_symlink() or not path.is_file():raise ValueError("Require regular local artifact file")
    with path.open("rb") as f:data=f.read(limit+1)
    if len(data)>limit:raise ValueError("Artifact exceeds size limit")
    return data

def save_local(directory,models,*,key,frozen_at,training_sha256,calibration_sha256):
    if not isinstance(models,PairedRiskModels) or models._sdk is None:raise ValueError("Require fitted paired models")
    frozen=utc(frozen_at)
    if frozen.date().isoformat()<=models._sdk._calibration_end:
        raise ValueError("Freeze must follow final calibration date")
    artifact=pickle.dumps(models,protocol=5)
    if len(artifact)>MAX_BYTES:raise ValueError("Artifact exceeds size limit")
    a=hashlib.sha256(artifact).hexdigest()
    manifest={"schema":"aether-private-paired-model-v1","frozen_at":frozen.isoformat(),
        "training_sha256":sha(training_sha256),"calibration_sha256":sha(calibration_sha256),
        "artifact_sha256":a,"method_hashes":method_hashes(a),"environment":environment()}
    tag=signature(manifest,key)
    root=Path(directory)
    root.mkdir(mode=0o700,exist_ok=False)
    write_private(root/"models.pkl",artifact)
    write_private(root/"manifest.json",json.dumps({"manifest":manifest,"hmac_sha256":tag},sort_keys=True,indent=2).encode())
    return manifest

class FrozenLocalModels:
    def __init__(self,models,manifest):
        self._models=models
        self._manifest=manifest
    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))
    def predict_case(self,plan,**kwargs):
        verify_plan(plan)
        if plan["model_hashes"]!=self._manifest["method_hashes"] or plan["model_frozen_at"]!=self._manifest["frozen_at"]:
            raise ValueError("Plan does not match frozen local artifact")
        return predict_case(self._models,plan,**kwargs)

def load_local(directory,*,key,expected_artifact_sha256):
    """Trusted local producer only. Authenticate before executable deserialization."""
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():raise ValueError("Require local artifact directory")
    envelope=json.loads(read_bounded(root/"manifest.json",1024*1024))
    manifest=envelope["manifest"]
    if not hmac.compare_digest(signature(manifest,key),sha(envelope["hmac_sha256"])):
        raise ValueError("Manifest authentication failed")
    if manifest["schema"]!="aether-private-paired-model-v1" or manifest["environment"]!=environment():
        raise ValueError("Incompatible artifact environment")
    expected=sha(expected_artifact_sha256)
    if manifest["artifact_sha256"]!=expected or manifest["method_hashes"]!=method_hashes(expected):
        raise ValueError("Artifact identity mismatch")
    raw=read_bounded(root/"models.pkl",MAX_BYTES)
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(),expected):
        raise ValueError("Artifact digest mismatch")
    models=pickle.loads(raw)
    if not isinstance(models,PairedRiskModels) or models._sdk is None:
        raise ValueError("Invalid model object")
    return FrozenLocalModels(models,manifest)
