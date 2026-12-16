"""Local prospective evidence ledger for unit-level risk validation.

Records explicit capture time, forecast issue, target and later observation.
No network access, raw data upload, model persistence or production approval.
Caller must supply trustworthy capture time and persist files privately.
"""
import datetime as dt
import hashlib,json,math
from pathlib import Path
from observation_vintage import utc

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError("Finite numeric value required")
    return float(value)

def sha(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Require lowercase SHA256 digest")
    return value

def freeze_prediction(*,unit,target_start,issued_at,captured_at,model_frozen_at,model_sha256,forecast_mw,capacity_mw,commitment_mw,probability_shortfall,expected_shortfall_mwh):
    if not isinstance(unit,str) or not unit.strip():raise ValueError("Unit identifier required")
    target,issued,captured,frozen=map(utc,(target_start,issued_at,captured_at,model_frozen_at))
    if not (issued<=captured<target and frozen<=captured):
        raise ValueError("Prediction and model must exist before target delivery")
    if target.minute not in (0,30) or target.second or target.microsecond:
        raise ValueError("Require aligned half-hour target")
    f,c,k,p,s=map(finite,(forecast_mw,capacity_mw,commitment_mw,probability_shortfall,expected_shortfall_mwh))
    if f<0 or c<=0 or not .25-1e-12<=k/c<=.75+1e-12 or not 0<=p<=1 or s<0:
        raise ValueError("Invalid risk prediction")
    payload={"schema":"aether-prospective-prediction-v1","unit":unit,"target_start":target.isoformat(),
        "issued_at":issued.isoformat(),"captured_at":captured.isoformat(),"model_frozen_at":frozen.isoformat(),
        "model_sha256":sha(model_sha256),"forecast_mw":f,"capacity_mw":c,"commitment_mw":k,
        "probability_shortfall":p,"expected_shortfall_mwh":s}
    return {**payload,"prediction_sha256":digest(payload)}

def attach_observation(prediction,*,unit,target_end,received_at,actual_mwh,source_sha256,source_publish_time=None):
    p=dict(prediction);claimed=p.pop("prediction_sha256",None)
    if claimed!=digest(p):raise ValueError("Prediction digest mismatch")
    if p.get("schema")!="aether-prospective-prediction-v1":raise ValueError("Unexpected prediction schema")
    # Validate the entire sealed payload again, not just its digest.
    fields={k:v for k,v in p.items() if k!="schema"}
    if freeze_prediction(**fields)!=prediction:raise ValueError("Noncanonical prediction")
    end,received=map(utc,(target_end,received_at))
    expected_end=utc(p["target_start"])+dt.timedelta(minutes=30)
    if unit!=p["unit"] or end!=expected_end or received<end:
        raise ValueError("Observation does not match completed target")
    published=utc(source_publish_time) if source_publish_time is not None else None
    if published is not None and not end<=published<=received:
        raise ValueError("Invalid source publication chronology")
    actual=finite(actual_mwh)
    deficit=max(p["commitment_mw"]*.5-actual,0.)
    payload={"schema":"aether-prospective-observation-v1","prediction_sha256":claimed,
        "unit":unit,"target_end":end.isoformat(),"received_at":received.isoformat(),
        "source_publish_time":published.isoformat() if published is not None else None,
        "source_sha256":sha(source_sha256),"actual_mwh":actual,"observed_deficit_mwh":deficit,
        "brier":(p["probability_shortfall"]-int(deficit>0))**2,
        "expected_deficit_squared_error_mwh2":(p["expected_shortfall_mwh"]-deficit)**2}
    return {**payload,"observation_sha256":digest(payload)}

def write_once(directory,record):
    """Exclusive local creation; digest checks detect edits, not clock fraud."""
    field={"aether-prospective-prediction-v1":"prediction_sha256",
           "aether-prospective-observation-v1":"observation_sha256"}.get(record.get("schema"))
    if field is None:raise ValueError("Unexpected ledger schema")
    payload=dict(record);key=sha(payload.pop(field,None))
    if digest(payload)!=key:raise ValueError("Ledger digest mismatch")
    path=Path(directory)/(key+".json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(record,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    return path
