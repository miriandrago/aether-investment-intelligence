"""Reproducible synthetic latency comparison, not a production SLA."""
import json,platform,time,statistics
from pathlib import Path
import numpy as np
from contract_risk_sdk import ContractRiskModel
from test_contract_risk_sdk import frame

SIZES=(1,20,231,1000)
LEVELS=(.25,.375,.5,.625,.75)
REPS=9

def measure(model,x,reps=REPS):
    def singles():return [model.predict(x,x.capacity.to_numpy()*q) for q in LEVELS]
    def curve():return model.predict_curve(x,LEVELS)["results"]
    if singles()!=curve():raise ValueError("Curve differs from individual inference")
    a=[];b=[]
    for i in range(reps):
        for fn,timings in ((singles,a),(curve,b)) if i%2==0 else ((curve,b),(singles,a)):
            t=time.perf_counter_ns();fn();timings.append((time.perf_counter_ns()-t)/1e6)
    sa,sb=statistics.median(a),statistics.median(b)
    return {"rows":len(x),"levels":len(LEVELS),"repeats":reps,"individual_median_ms":sa,
            "curve_median_ms":sb,"individual_p90_ms":float(np.quantile(a,.9)),
            "curve_p90_ms":float(np.quantile(b,.9)),"median_speedup":sa/sb,
            "median_latency_reduction":1-sb/sa,"exact_output_parity":True,
            "individual_samples_ms":a,"curve_samples_ms":b}

def main():
    import sklearn,pandas
    model=ContractRiskModel().fit(frame("2025-01-01",2400),frame("2025-02-01",2400))
    results=[measure(model,frame("2025-03-01",n)) for n in SIZES]
    report={"status":"synthetic_inprocess_latency_benchmark","environment":{"python":platform.python_version(),
        "machine":platform.machine(),"numpy":np.__version__,"pandas":pandas.__version__,"sklearn":sklearn.__version__},
        "results":results,"limitations":["Synthetic training and inference rows, warmed in-process calls on one shared runner.",
          "Includes model inference and projection; excludes network, serialization and API overhead.",
          "Nine alternating repetitions per batch, no concurrency or cold-start measurements.",
          "Hardware, workload and deployment latency may differ; no throughput or SLA guarantee."]}
    Path("uk-risk-curve-latency.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_RISK_CURVE_LATENCY="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
