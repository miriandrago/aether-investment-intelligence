"""Retrospective ablation of forecast issue lead in the risk SDK.

A constant feature is a modeling control, NOT an inferred issue timestamp.
Use the exact expanded SDK sample. No claim of portability to 14-day forecasts.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from uk_expanded_sdk import evaluate

# Constant placeholder in the existing feature interface; zero variance
# removes predictive information from issue lead in all three candidates.
ABLATION_CONSTANT=24.0

def remove_lead(frame):
    if "issue_lead_h" not in frame:raise ValueError("Missing original issue lead")
    out=frame.copy()
    out["issue_lead_h"]=ABLATION_CONSTANT
    return out

def compare(ablated,reference):
    out={}
    for level,v in ablated.items():
        r=reference[level]
        out[level]={}
        for method,scores in v["scores"].items():
            out[level][method]={}
            for metric in ("brier","normalized_expected_shortfall_mse"):
                full=float(r["scores"][method][metric]);masked=float(scores[metric])
                if not np.isfinite([full,masked]).all() or full<0 or masked<0:
                    raise ValueError("Invalid benchmark scores")
                out[level][method][metric]={"full":full,"without_issue_lead":masked,
                    "relative_error_change":(masked-full)/full if full>0 else None}
    return out

def main():
    slots=schedule();df,audit=acquire_pilot(slots)
    report={"status":"retrospective_issue_lead_ablation","audit":audit,"joined_rows":len(df),
         "limitations":["Constant lead is a modeling placeholder, not an observation, issue time or receipt time.",
         "Same already-inspected historical sample; no independent validation.",
         "The current 14-day feed may use a different forecast horizon or model. Ablation does not establish portability.",
         "No commercial rights clearance, operational pilot or production authorization."]}
    try:
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Incomplete expanded schedule")
        digest=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        report["input_sha256"]=digest
        ref=json.loads(Path("data/uk_expanded_sdk_case.json").read_text())
        if digest!=ref["input_sha256"]:raise ValueError("Input changed from archived SDK sample")
        parts=split(df)
        eligible=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in parts]
        for name,frame in zip(("train","cal","test"),eligible):
            if len(frame)!=ref["eligibility"][name]["eligible"] or frame.date.nunique()!=ref["eligibility"][name]["dates"]:
                raise ValueError("SDK eligibility mismatch")
        report["evaluation"]=evaluate(*(remove_lead(f) for f in eligible))
        report["ablation_comparison"]=compare(report["evaluation"],ref["evaluation"])
        report["constant_feature_control"]=ABLATION_CONSTANT
    except Exception as exc:report["evaluation_error"]=str(exc)
    Path("uk-sdk-lead-ablation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_SDK_LEAD_ABLATION="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in report:raise SystemExit("Issue lead ablation blocked")
if __name__=="__main__":main()
