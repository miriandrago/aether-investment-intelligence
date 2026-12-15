"""Expanded disjoint-date portfolio benchmark, fixed calendar before evaluation.

Jan-Apr Tue/Thu fit; May-Jul Tue/Thu/Sat calibration; Aug-Oct 24
Tue/Thu/Sat test. One alternating delivery slot per day. No raw artifact.
"""
import datetime as dt
import hashlib,json
from pathlib import Path
import pandas as pd
from uk_retrospective_pilot import acquire_pilot
from uk_portfolio_dependence import evaluate_portfolio

def schedule():
    d=dt.date(2025,1,1); end=dt.date(2025,10,24); slots=[]
    while d<=end:
        if d.weekday() in ((1,3) if d.month<=4 else (1,3,5)):
            period=13 if (d.isocalendar().week+d.weekday()//2)%2==0 else 37
            slots.append((d.isoformat(),period))
        d+=dt.timedelta(days=1)
    return slots

def split(df):
    d=df.copy()
    d["month"]=pd.to_datetime(d.date).dt.month
    d["ratio"]=d.forecast/d.capacity
    import numpy as np
    d["logcap"]=np.log1p(d.capacity)
    frames=(d[d.month<=4],d[d.month.between(5,7)],d[d.month>=8])
    if tuple(x.date.nunique() for x in frames)!=(34,40,36):
        raise ValueError("Require all 110 planned dates")
    return frames

def main():
    slots=schedule();df,audit=acquire_pilot(slots)
    r={"status":"expanded_disjoint_date_retrospective_portfolio","scheduled_slots":len(slots),"joined_rows":len(df),"audit":audit,
       "limitations":["Calendar fixed before this evaluation, disjoint from prior Wednesday/Friday samples; same market and overlapping assets.",
       "One sampled half-hour per date; not continuous or independent observations. RF labels revised and used retrospectively.",
       "Forty calibration dates improve support but remain insufficient for validated extreme-tail estimates.",
       "Synthetic portfolio, no actual contract, financial or operational claim. No raw data published."]}
    try:
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 for x in audit):
            raise ValueError("Incomplete expanded schedule")
        if any(x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Slot below 95% matching threshold")
        r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        train,cal,test=split(df)
        r["split"]={"train_dates":34,"calibration_dates":40,"test_dates":36,"train_rows":len(train),"calibration_rows":len(cal),"test_rows":len(test)}
        r["evaluation"]=evaluate_portfolio(train,cal,test,mixture=True,linear=True)
    except Exception as exc:r["evaluation_error"]=str(exc)
    Path("uk-expanded-portfolio.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("UK_EXPANDED_PORTFOLIO="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in r:raise SystemExit("Expanded portfolio benchmark blocked")
if __name__=="__main__":main()
