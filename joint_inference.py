"""Owner-provisioned research inference package; no external requests."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timedelta,timezone
import numpy as np
from market_risk import market_features
from wind_inference import predict_batch
from joint_tail_risk import inverse_three
from joint_contract_risk import compare_contracts
from financial_risk import time_of,finite
from confirmatory_policy import available
from aether import timestamp
PRICE_FILES=tuple(f"market_{j}_{i}.json" for j in range(3) for i in range(3))
SCHEMA="aether-joint-research-v1"

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def validate_request(req):
    day=time_of(req["day_start_utc"])
    if day.hour or day.minute:raise ValueError("Require UTC midnight")
    if len(req["hours"])!=24:raise ValueError("Require 24 forecast hours")
    for i,r in enumerate(req["hours"]):
        if time_of(r["target_utc"])!=day+timedelta(hours=i):raise ValueError("Require 24 ordered consecutive target hours")
        if time_of(r["reference_utc"])!=day+timedelta(hours=i-24):raise ValueError("Require nominal 24-hour wind lead")
        from wind_inference import features
        features(r["target_utc"],r["reference_utc"],r["winds_ms"],r["operator_mwh"])
    profiles=req["market_history"]
    for key,lag in (("d2",2),("d7",7)):
        if time_of(profiles[key+"_day_utc"])!=day-timedelta(days=lag):raise ValueError("Incorrect lag date")
    x=market_features(int(day.timestamp()*1000),*[profiles[k] for k in ("d2_da","d7_da","d2_wind","d7_wind")])
    finite(req["national_share"],"national share",.000001,.01)
    return day,np.array(x)

def load_package(directory,day):
    root=Path(directory);manifest=json.loads((root/"joint-manifest.json").read_text())
    if manifest["schema"]!=SCHEMA:raise ValueError("Incompatible joint package")
    origin=time_of(manifest["origin_utc"]);end=time_of(manifest["end_utc"])
    if not origin<=day<end:raise ValueError("Target outside package evaluation window")
    expected=set(PRICE_FILES)|{"templates.npz","wind/manifest.json","wind/q10.json","wind/q20.json","wind/q50.json","wind/q90.json"}
    if set(manifest["files"])!=expected:raise ValueError("Unexpected model files")
    for name,sha in manifest["files"].items():
        if digest(root/name)!=sha:raise ValueError("Joint package integrity mismatch")
    with np.load(root/"templates.npz",allow_pickle=False) as f:
        ug,up,frac,starts=[f[k] for k in ("generation_ranks","price_ranks","fractions","starts")]
    n=len(starts)
    if not 20<=n<=60 or ug.shape!=(n,24) or up.shape!=(n,96,3) or frac.shape!=(n,24,4):raise ValueError("Invalid template shape")
    if not all(np.isfinite(v).all() for v in (ug,up,frac,starts)) or np.any((ug<0)|(ug>1)) or np.any((up<0)|(up>1)) or np.any(frac<0) or not np.allclose(frac.sum(axis=2),1):raise ValueError("Invalid templates")
    if np.any(np.diff(starts)<=0) or any(not available(int(t),int(origin.timestamp()*1000)) for t in starts):raise ValueError("Ineligible templates")
    return root,manifest,ug,up,frac

def evaluate_request(directory,req):
    day,x=validate_request(req)
    root,m,ug,up,frac=load_package(directory,day)
    from xgboost import XGBRegressor
    pq=np.empty((96,3,3))
    for j in range(3):
        for i in range(3):
            model=XGBRegressor(n_jobs=1);model.load_model(root/f"market_{j}_{i}.json")
            pq[:,j,i]=model.predict(x)
    pq=np.sort(pq,axis=2)
    forecast=predict_batch(root/"wind",req["hours"])
    gq=np.array([[r["quantiles_mwh"][k] for k in ("p10","p50","p90")] for r in forecast])
    generation=np.maximum(0,inverse_three(gq,ug,True))
    prices=inverse_three(pq,up,True)
    da=prices[:,:,0]
    paths=((generation[:,:,None]*frac).reshape(len(ug),96)*req["national_share"],da,da+prices[:,:,1],da+prices[:,:,2])
    result=compare_contracts(paths,req["nomination_mwh"],req["contracts"],req["cash_floor_eur"])
    return {**result,"status":"experimental_joint_model_inference","day_start_utc":day.isoformat(),
        "model_origin_utc":m["origin_utc"],"market_training_sha256":m["market_training_sha256"],
        "wind_training_sha256":forecast[0]["model_input_sha256"],"template_count":len(ug),
        "limitations":["Offline owner-provisioned historical model bundle, not live market data or asset forecast.",
        "Nominal 24-hour wind leads vary by delivery hour; common day-ahead auction issue vintage is not verified.",
        "Caller-supplied lagged observations and nominations. Templates fixed at package origin; not identical to daily rolling benchmark after origin.",
        "Scenario frequencies are not calibrated forward probabilities. No contract or trading recommendation."]}
