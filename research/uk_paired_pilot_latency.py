"""Synthetic paired pilot benchmark: three methods, five levels, sealed records.

No source requests, real cohort IDs, durable secrets or real forecasts.
Measure computation plus authenticated local writes on a single CI runner.
"""
import datetime as dt,json,platform,statistics,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from lead_independent_risk import LeadIndependentRiskModels
import local_receipt_pilot as runner
from receipt_pilot_panel import register
from private_risk_artifact import method_hashes
from test_prospective_risk_models import frame
from uk_receipt_only_capture import select_capture

REPS=9
SIZES=(1,20,231)
KEY=b"synthetic-benchmark-only-key-0000"
ARTIFACT="a"*64

class Adapter:
    def __init__(self,model,manifest,optimized):
        self.model=model
        self.manifest=manifest
        self.optimized=optimized
    def predict_curve(self,x):
        if self.optimized:return self.model.predict_curve(x)
        return {str(q):self.model.predict(x,q) for q in runner.LEVELS}

def fixture(n):
    day="2027-01-05"
    units=[f"synthetic-{i:04d}" for i in range(n)]
    manifest={"schema":"aether-private-lead-independent-v1",
        "artifact_sha256":ARTIFACT,"frozen_at":"2027-01-03T00:00:00+00:00",
        "method_hashes":method_hashes(ARTIFACT)}
    plan=register(registered_at="2027-01-04T00:00:00Z",manifest=manifest,units=units,dates=[day])
    rows=[{"Generator_Name":u,"Date":day,"Settlement_Period":13,
        "Datetime":day+"T06:00:00","Wind_Forecast":float(10+80*i/max(n-1,1)),"Capacity":100.}
        for i,u in enumerate(units)]
    received="2027-01-04T11:00:00Z"
    captures,_=select_capture({"success":True,"result":{"records":rows,"total":len(rows)}},
        product=runner.PRODUCT,date=day,period=13,received_at=received)
    if set(captures)!=set(units):raise ValueError("Synthetic capture incomplete")
    return plan,manifest,captures

def measure(model,n,reps=REPS):
    plan,manifest,captures=fixture(n)
    clock=dt.datetime.fromisoformat("2027-01-04T11:02:00+00:00")
    timings={False:[],True:[]};expected=None
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);(root/"predictions").mkdir()
        path=runner.slot_path(root,"predictions","2027-01-05",13)
        with patch.object(runner,"now",return_value=clock),patch.object(runner,"retrieve",return_value=(captures,{})):
            for i in range(reps+1):
                for optimized in ((False,True) if i%2==0 else (True,False)):
                    if path.exists():path.unlink()
                    adapter=Adapter(model,manifest,optimized)
                    t=time.perf_counter_ns()
                    result=runner.predict_slot(root,KEY,plan,adapter,"2027-01-05",13)
                    elapsed=(time.perf_counter_ns()-t)/1e6
                    if result!="saved":raise ValueError("Synthetic slot not saved")
                    content=runner.get(path,KEY)
                    if expected is None:expected=content
                    elif content!=expected:raise ValueError("Sealed record differs between methods")
                    if i:timings[optimized].append(elapsed)
        count=len(expected["bundles"])
        size=path.stat().st_size
    a,b=timings[False],timings[True]
    ma,mb=statistics.median(a),statistics.median(b)
    return {"units":n,"method_level_outputs":count*15,"sealed_bytes":size,"repeats":reps,
        "individual_median_ms":ma,"curve_median_ms":mb,
        "individual_p90_ms":float(np.quantile(a,.9)),"curve_p90_ms":float(np.quantile(b,.9)),
        "median_speedup":ma/mb,"exact_authenticated_payload_parity":True,
        "individual_samples_ms":a,"curve_samples_ms":b}

def main():
    import sklearn
    model=LeadIndependentRiskModels().fit(frame("2025-01-01"),frame("2025-02-01"))
    report={"status":"synthetic_authenticated_pilot_latency",
        "environment":{"python":platform.python_version(),"machine":platform.machine(),
        "numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},
        "results":[measure(model,n) for n in SIZES],
        "limitations":["Synthetic fit and captures, mocked source and clock; no network or real pilot.",
        "Includes three methods, five levels, validation, canonical evidence, HMAC and local file write.",
        "Excludes training, model restore, source acquisition, outcome scoring and concurrent clients.",
        "Nine warmed alternating measurements on one shared runner; no production SLA."]}
    Path("uk-paired-pilot-latency.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_PAIRED_PILOT_LATENCY="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
