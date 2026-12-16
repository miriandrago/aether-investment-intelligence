"""Stress fixed historical risk predictions under directional label shifts.

All scenarios chosen before running, no refitting or selection of favourable
dates. Synthetic uniform capacity-proportional biases, not measured SF/RF
revisions. Aggregate results only.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from lead_independent_risk import LeadIndependentRiskModels
from prospective_risk_panel import LEVELS,METHODS
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from paired_day_diagnostics import paired_day_diagnostics

SHIFTS=(-.05,-.02,-.01,-.005,0.,.005,.01,.02,.05)
BASES=("empirical_direct","linear_direct")

def losses(actual_ratio,q,prob,expected,shift):
    actual_ratio,prob,expected=map(lambda x:np.asarray(x,float),(actual_ratio,prob,expected))
    if actual_ratio.ndim!=1 or actual_ratio.shape!=prob.shape or actual_ratio.shape!=expected.shape or not np.isfinite([actual_ratio,prob,expected]).all():
        raise ValueError("Invalid aligned arrays")
    if np.any((prob<0)|(prob>1)) or np.any(expected<0):raise ValueError("Invalid inference")
    deficit=np.maximum(q-actual_ratio-shift,0.)
    return {"brier":(prob-(deficit>0))**2,"shortfall_mse":(expected-deficit)**2}

def evaluate(train,cal,test,ref):
    model=LeadIndependentRiskModels().fit(train,cal)
    cap=test.capacity.to_numpy(float);actual=test.actual.to_numpy(float)/cap;days=test.date.to_numpy()
    report={str(s):{} for s in SHIFTS}
    for q in LEVELS:
        pred={name:[[],[]] for name in METHODS}
        for i in range(0,len(test),1000):
            part=test.iloc[i:i+1000]
            out=model.predict(part[["forecast","capacity","period"]],q)["methods"]
            for name,v in out.items():
                pred[name][0].extend(v["probability_shortfall"])
                pred[name][1].extend(v["expected_shortfall_mwh"])
        for name in METHODS:
            pred[name]=(np.asarray(pred[name][0]),np.asarray(pred[name][1])/(cap*.5))
        for name,(prob,expected) in pred.items():
            print("UK_STRESS_OUTPUT_RANGE="+json.dumps({"level":q,"method":name,
                 "probability_min":float(np.min(prob)),"probability_max":float(np.max(prob)),
                 "expected_min":float(np.min(expected)),"invalid_probability_count":int(np.sum((prob<0)|(prob>1))),
                 "nonfinite_count":int(np.sum(~np.isfinite(prob))+np.sum(~np.isfinite(expected)))},allow_nan=False),flush=True)
        for shift in SHIFTS:
            ls={name:losses(actual,q,*pred[name],shift) for name in METHODS}
            comparisons={}
            for base in BASES:
                comparisons[base]={}
                for metric in ("brier","shortfall_mse"):
                    d=paired_day_diagnostics(days,ls[base][metric],ls["sdk"][metric])
                    if shift==0:
                        r=ref["evaluation"][str(q)]["paired"][base][metric]
                        if not np.isclose(d["equal_day_mean_gain"],r["equal_day_mean_gain"],rtol=1e-9,atol=1e-12):
                            raise ValueError("Unshifted archived parity failed")
                    comparisons[base][metric]={k:d[k] for k in ("equal_day_mean_gain","leave_one_day_out_gain_range","days_improved")}
            report[str(shift)][str(q)]=comparisons
    return report

def screen(scenarios):
    out={}
    for shift,levels in scenarios.items():
        out[shift]={}
        for metric in ("shortfall_mse","brier"):
            values=[v[base][metric] for v in levels.values() for base in BASES]
            out[shift][metric]={"positive_equal_day":sum(x["equal_day_mean_gain"]>0 for x in values),
              "positive_leave_one_out":sum(x["leave_one_day_out_gain_range"][0]>0 for x in values),
              "comparisons":len(values)}
    return out

def main():
    report={"status":"fixed_prediction_directional_label_stress","limitations":[
        "Uniform signed generation shifts as fractions of reported capacity; synthetic, not measured revision errors.",
        "Fixed trained models and already inspected retrospective test dates; not independent validation.",
        "Signed generation retained, no clipping to physical capacity. No financial or operational guarantee.",
        "Equal-date and leave-one-date-out comparisons are descriptive, not confidence intervals."]}
    try:
        slots=schedule();df,audit=acquire_pilot(slots)
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Incomplete historical sample")
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        ref=json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text())
        if h!=ref["input_sha256"]:raise ValueError("Archived sample changed")
        report["input_sha256"]=h
        parts=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in split(df)]
        report["rows"]=[len(f) for f in parts]
        report["scenarios"]=evaluate(*parts,ref)
        report["screen"]=screen(report["scenarios"])
    except Exception as exc:report["error"]=str(exc)
    Path("uk-directional-label-stress.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_DIRECTIONAL_LABEL_STRESS="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report:raise SystemExit("Stress test blocked")
if __name__=="__main__":main()
