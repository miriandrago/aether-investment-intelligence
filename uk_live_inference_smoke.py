"""Transient trained-model inference on actual current forecast captures.

No durable predictions or model bytes uploaded. This is an engineering smoke
test, not a registered prospective experiment or accuracy evaluation.
"""
import datetime as dt,hashlib,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from uk_source_audit import UTC
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from lead_independent_risk import LeadIndependentRiskModels
from prospective_risk_panel import LEVELS,METHODS,decision_cutoff
from uk_prospective_forecast import probe_schedule
from uk_receipt_only_capture import retrieve,verify_capture

def infer_batch(model,records,product):
    captures=[verify_capture(r,product=product) for r in records]
    if not captures:raise ValueError("No eligible captures")
    if len({(r["unit"],r["target_start"]) for r in captures})!=len(captures):
        raise ValueError("Duplicate capture keys")
    if len({(r["target_start"],r["response_sha256"],r["received_at"]) for r in captures})!=1:
        raise ValueError("Require one consistent source snapshot")
    f=pd.DataFrame([{"forecast":r["forecast_mw"],"capacity":r["capacity_mw"],"period":r["period"]} for r in captures])
    results={}
    for q in LEVELS:
        out=model.predict(f,q)
        if set(out["methods"])!=set(METHODS):raise ValueError("Missing method")
        flags=np.asarray(out["outside_training_feature_range"])
        if flags.shape!=(len(f),):raise ValueError("Range flag shape")
        for name,p in out["methods"].items():
            a=np.asarray(p["probability_shortfall"]);b=np.asarray(p["expected_shortfall_mwh"])
            if a.shape!=(len(f),) or b.shape!=(len(f),) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any((a<0)|(a>1)) or np.any(b<0):
                raise ValueError("Invalid inference output")
        results[str(q)]={"units":len(f),"method_outputs":len(f)*len(METHODS),"outside_training_range":int(flags.sum())}
    return results

def main():
    report={"status":"transient_live_inference_smoke_only","started_at":dt.datetime.now(UTC).isoformat(),"samples":[],
       "limitations":["Historical RF revised labels used to train now, not a claim of historical as-of availability.",
       "Models held temporarily in CI memory; no durable private pilot artifact or predictions retained.",
       "Current fourteen-day forecast product portability and accuracy not established. No financial claim.",
       "Only aggregate counts, local timestamps and model/input digests retained. No trusted time evidence or production authorization."]}
    try:
        slots=schedule();df,audit=acquire_pilot(slots)
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Incomplete archived sample")
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        reference=json.loads(Path("data/uk_expanded_sdk_case.json").read_text())
        if h!=reference["input_sha256"]:raise ValueError("Archived input changed")
        report["input_sha256"]=h
        train,cal,_=split(df)
        train,cal=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in (train,cal)]
        report["training_rows"]=len(train);report["calibration_rows"]=len(cal)
        report["training_sha256"]=hashlib.sha256(train.to_csv(index=False).encode()).hexdigest()
        report["calibration_sha256"]=hashlib.sha256(cal.to_csv(index=False).encode()).hexdigest()
        model=LeadIndependentRiskModels().fit(train,cal)
        # Trusted in-process serialization only, no external artifact load.
        artifact=pickle.dumps(model,protocol=5)
        report["ephemeral_model_sha256"]=hashlib.sha256(artifact).hexdigest()
        report["model_fitted_at"]=dt.datetime.now(UTC).isoformat()
        model=pickle.loads(artifact)
        now=dt.datetime.now(UTC).isoformat()
        for date,period in probe_schedule(now):
            item={"date":date,"period":period,"product":"fourteen_day"}
            try:
                records,diag=retrieve("fourteen_day",date,period);item.update(diag)
                if records:
                    results=infer_batch(model,list(records.values()),"fourteen_day")
                    finished=dt.datetime.now(UTC)
                    if finished>decision_cutoff(next(iter(records.values()))["target_start"]):raise ValueError("Inference completed after cutoff")
                    item["inference_completed_at"]=finished.isoformat()
                    item["levels"]=results
            except Exception as exc:item["error"]=str(exc)
            report["samples"].append(item)
        if not report["samples"] or any("error" in x or not x.get("levels") for x in report["samples"]):
            raise ValueError("Incomplete live smoke sample")
    except Exception as exc:report["error"]=str(exc)
    Path("uk-live-inference-smoke.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_LIVE_INFERENCE_SMOKE="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report:raise SystemExit("Live inference smoke blocked")
if __name__=="__main__":main()
