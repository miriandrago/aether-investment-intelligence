"""Fixed additional retrospective holdout, disjoint from expanded dates.

All Mondays Aug 1–Oct 24 2025, both periods 13 and 37. Frozen model
configuration and original train/calibration data; no new tuning, date
replacement or outcome-dependent selection. RF labels remain retrospective.
"""
import datetime as dt,hashlib,json
from pathlib import Path
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from uk_expanded_sdk import evaluate
from uk_sdk_lead_ablation import remove_lead

def holdout_schedule():
    d=dt.date(2025,8,1);out=[]
    while d<=dt.date(2025,10,24):
        if d.weekday()==0:out.extend((d.isoformat(),p) for p in (13,37))
        d+=dt.timedelta(days=1)
    return out

def check_coverage(slots,audit):
    if [(x["date"],x["period"]) for x in audit]!=slots or any(
        x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 or "error" in x for x in audit):
        raise ValueError("Incomplete fixed schedule or below 95% match")

def screen(evaluation):
    out={}
    for metric in ("shortfall_mse","brier"):
        records=[(q,base,d[metric]) for q,v in evaluation.items() for base,d in v["paired"].items()]
        out[metric]={"comparisons":len(records),
          "positive_equal_day":sum(d["equal_day_mean_gain"]>0 for _,_,d in records),
          "positive_leave_one_out":sum(d["leave_one_day_out_gain_range"][0]>0 for _,_,d in records),
          "minimum_relative_gain":min(d["equal_day_mean_gain"]/(sum(r["baseline_loss"] for r in d["daily"])/len(d["daily"])) for _,_,d in records)}
    return out

def main():
    slots=holdout_schedule()
    report={"status":"additional_disjoint_date_retrospective_holdout","schedule":slots,
      "limitations":["Disjoint dates from expanded train/calibration/test; same market, season and potentially same units, not independent weather or unseen market.",
       "Protocol fixed before acquiring these holdout scores; model configuration selected through earlier research.",
       "Historical RF revised labels, not contemporaneous as-of availability; not current forecast-product or financial validation.",
       "All 24 slots required with >=95% join coverage; no replacements or tuning. Equal-date diagnostics are descriptive."]}
    try:
        original=schedule()
        if {d for d,p in slots}&{d for d,p in original}:raise ValueError("Overlapping dates")
        df,audit=acquire_pilot(original);check_coverage(original,audit)
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        ref=json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text())
        if h!=ref["input_sha256"]:raise ValueError("Original sample changed")
        report["training_source_sha256"]=h
        train,cal,_=split(df)
        train,cal=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in (train,cal)]
        if (len(train),len(cal))!=(6995,8360):raise ValueError("Original training eligibility changed")
        test,audit=acquire_pilot(slots);report["holdout_audit"]=audit;check_coverage(slots,audit)
        report["holdout_input_sha256"]=hashlib.sha256(test.to_csv(index=False).encode()).hexdigest()
        test=test[(test.forecast>=0)&(test.issue_lead_h>0)].copy()
        if set(zip(test.date,test.period))!=set(slots) or cal.date.max()>=test.date.min():
            raise ValueError("Missing eligible slot or invalid chronology")
        report["rows"]={"train":len(train),"calibration":len(cal),"test":len(test)}
        report["test_dates"]=int(test.date.nunique())
        report["evaluation"]=evaluate(*(remove_lead(f) for f in (train,cal,test)))
        report["screen"]=screen(report["evaluation"])
    except Exception as exc:report["error"]=str(exc)
    Path("uk-monday-holdout.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_MONDAY_HOLDOUT="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report:raise SystemExit("Holdout blocked")
if __name__=="__main__":main()
