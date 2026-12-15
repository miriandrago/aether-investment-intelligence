"""Local experimental conditional wind inference; owner-provisioned model files only."""
import hashlib,json,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np

LEVELS=(.1,.2,.5,.9)
FEATURES=("north_100m","north_10m","east_100m","east_10m","central_100m","central_10m","hour_sin","hour_cos","operator_mwh")
FILES=("q10.json","q20.json","q50.json","q90.json")

def features(target_utc,reference_utc,winds,operator_mwh):
    def parse(s):
        try: t=datetime.fromisoformat(s.replace("Z","+00:00"))
        except (ValueError,AttributeError): raise ValueError("Invalid ISO timestamp") from None
        if t.utcoffset()!=timedelta(0): raise ValueError("Use UTC timestamps")
        return t
    target,ref=parse(target_utc),parse(reference_utc)
    if target.minute or target.second or target.microsecond or target-ref!=timedelta(hours=24):
        raise ValueError("Require hourly target and reference exactly 24 hours earlier")
    if len(winds)!=6 or not all(math.isfinite(x) and 0<=x<=100 for x in winds):
        raise ValueError("Supply six nonnegative finite wind speeds in m/s")
    if not math.isfinite(operator_mwh) or not 0<=operator_mwh<=100000:
        raise ValueError("Invalid national onshore forecast MWh")
    theta=2*math.pi*target.hour/24
    return [*winds,math.sin(theta),math.cos(theta),operator_mwh]

def predict_batch(directory,requests):
    """Evaluate 1–24 hourly requests; load and verify each native model once."""
    if not 1<=len(requests)<=24: raise ValueError("Require 1–24 forecast hours")
    x=np.array([features(r["target_utc"],r["reference_utc"],r["winds_ms"],r["operator_mwh"]) for r in requests])
    directory=Path(directory)
    manifest=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema")!="aether-conditional-wind-v1" or manifest.get("features")!=list(FEATURES):
        raise ValueError("Incompatible model package")
    from xgboost import XGBRegressor
    values=[]
    for name in FILES:
        path=directory/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest["files"][name]:
            raise ValueError("Model integrity mismatch")
        m=XGBRegressor(n_jobs=1)
        m.load_model(path)
        v=x[:,-1]+m.predict(x)
        if not np.isfinite(v).all(): raise ValueError("Nonfinite inference")
        values.append(np.maximum(0.,v))
    q=np.sort(np.column_stack(values),axis=1)
    return [{"status":"experimental_inference","target_utc":r["target_utc"],"reference_utc":r["reference_utc"],
        "quantiles_mwh":dict(zip(("p10","p20","p50","p90"),map(float,v))),
        "model_input_sha256":manifest.get("input_sha256"),"scope":"German national onshore hourly generation only",
        "limitations":["Client-supplied archived forecast inputs; issue times are not independently verified.",
                       "Experimental conditional model, not an approved operational forecast or trading instruction.",
                       "No asset-level prediction; no guarantee of calibration or economic benefit."]} for r,v in zip(requests,q)]

def predict(directory,target_utc,reference_utc,winds,operator_mwh):
    return predict_batch(directory,[{"target_utc":target_utc,"reference_utc":reference_utc,"winds_ms":winds,"operator_mwh":operator_mwh}])[0]
