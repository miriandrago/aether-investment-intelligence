"""Frozen model and policy, new Q1 2026 temporal evaluation.

Q4 2025 is history only. Price history must be at least 45 days past
local month end, before the nominal previous-day decision cutoff.
This is a conservative assumption, not a verified point-in-time archive.
"""
import json,hashlib
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import REQUESTS,TEST_START
from rebap_audit import FILES as OLD
from german_settlement import read_prices,quarter_series,TZ
from train_wind_model import train_export
from wind_inference import FILES
from financial_policy import evaluate,LOOKBACK,TAIL,RISK_WEIGHT,SHARE
NEW_START="2026-01-01"
NEW_END="2026-04-01"
MONTHS={**OLD,
"202601":"202601_reBAP.CSV?ver=cRfsR3YJmOyZyRyK-4Jdog%3D%3D",
"202602":"202602_reBAP.CSV?ver=th_kFGvHN7N1E1er4b3prA%3D%3D",
"202603":"202603_reBAP.CSV?ver=cODmXQoQZ8lFgRxNBbtnXA%3D%3D"}
WINDOWS=REQUESTS+[("2026-01-01","2026-02-28"),("2026-03-01","2026-03-31")]

def available(day_start,target_start):
    # Use local month containing the END of the historic UTC day, so
    # even a day straddling a local month boundary has a conservative date.
    local=datetime.fromtimestamp((day_start+24*3600000-1)/1000,timezone.utc).astimezone(TZ)
    month_end=(local.replace(day=28,hour=0,minute=0,second=0,microsecond=0)+timedelta(days=4)).replace(day=1)
    ready=month_end.astimezone(timezone.utc)+timedelta(days=45)
    decision=datetime.fromtimestamp(target_start/1000,timezone.utc)-timedelta(hours=24)
    return ready<=decision

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices(MONTHS)
    print("REBAP_Q1_PARSED="+json.dumps({k:v["quarters"] for k,v in hashes.items()}),flush=True)
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end)
    da,du=quarter_series(4169,"DE-LU",start,end)
    w,wu=weather_archive(windows=WINDOWS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,NEW_END)
    manifest=train_export(rows,Path("wind-model"))
    x=np.array([r[1]+[r[3]] for r in test]);op=x[:,-1]
    qs=[]
    for f in FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);qs.append(np.maximum(0,op+m.predict(x)))
    hq=np.sort(np.column_stack(qs),axis=1)
    bq=np.maximum(0,op[:,None]+np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9]))
    result=evaluate(test,bq,hq,actual,da,rebap,report_start=timestamp(NEW_START),available=available)
    if result["days"]<85: raise ValueError("Insufficient new-period complete evaluation days")
    result.update({"status":"q1_2026_post_holdout_diagnostic","history_price_lag_days_after_month_end":45,"nominal_decision_lead_hours":24,
        "lookback_days":LOOKBACK,"tail_probability":TAIL,"tail_weight":RISK_WEIGHT,"national_share":SHARE,
        "input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),"model_training_sha256":manifest["input_sha256"],
        "rebap_sources":hashes,"actual_sources":au,"day_ahead_sources":du,"weather_sources":wu,
        "limitations":["Post-holdout diagnostic: fixed P10 and P50 comparators added after observing Q1 policy counts. Original frozen evaluation retained separately in data/q1_policy_case.json.",
        "Final monthly reBAP availability assumed 45 days after month end; original publication timestamps and later revisions not verified.",
        "Fixed 24-hour forecast offset and national operator vintage unverified; nominal previous-day decision is not a verified market gate.",
        "Synthetic national share; no asset-specific data, PPA, fees, intraday trading or market impact.",
        "Historical price/error scenarios and empirical tail means are not calibrated prospective VaR or ES."]})
    Path("q1-policy-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Q1_POLICY="+json.dumps({k:v for k,v in result.items() if k not in ("daily_cash_flow","actual_sources","day_ahead_sources","weather_sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
