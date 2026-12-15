"""Bounded deterministic forecast-to-cash-flow scenarios; no joint probabilities."""
from datetime import timedelta
import math
from financial_risk import finite,time_of,Interval,evaluate
from wind_inference import features

def validate(hours,share,contract,contract_mw,ppa_price):
    if not 1<=len(hours)<=24: raise ValueError("Use 1–24 consecutive hourly targets")
    finite(share,"hypothetical national share",0.000001,.01)
    finite(contract_mw,"contract MW",0,1000)
    finite(ppa_price,"PPA price",-100000,100000)
    if contract not in ("baseload","merchant"): raise ValueError("Unsupported contract")
    if contract=="merchant" and contract_mw!=0: raise ValueError("Merchant contract requires zero fixed delivery")
    times=[]
    for h in hours:
        features(h["target_utc"],h["reference_utc"],h["winds_ms"],h["operator_mwh"])
        times.append(time_of(h["target_utc"]))
        for key in ("day_ahead_prices","imbalance_prices"):
            if len(h[key])!=4: raise ValueError("Four quarter-hour prices required")
            for v in h[key]: finite(v,key,-100000,100000)
    if any(b-a!=timedelta(hours=1) for a,b in zip(times,times[1:])): raise ValueError("Forecast hours must be consecutive")
    return times

def scenario(hours,predictions,share,contract="merchant",contract_mw=0,ppa_price=80):
    times=validate(hours,share,contract,contract_mw,ppa_price)
    if len(predictions)!=len(hours): raise ValueError("Prediction count mismatch")
    for h,p in zip(hours,predictions):
        if p["target_utc"]!=h["target_utc"]: raise ValueError("Prediction timestamp mismatch")
        vals=[finite(p["quantiles_mwh"][k],k,0,1_000_000) for k in ("p10","p20","p50","p90")]
        if vals!=sorted(vals): raise ValueError("Crossed quantiles")
    result={}
    for path in ("p10","p50","p90"):
        result[path]={}
        for policy in ("operator","p20","p50"):
            intervals=[]
            for h,p,t in zip(hours,predictions,times):
                q=p["quantiles_mwh"]
                bid=(h["operator_mwh"] if policy=="operator" else q[policy])*share/4
                gen=q[path]*share/4
                for j in range(4):
                    intervals.append(Interval((t+timedelta(minutes=15*j)).isoformat(),bid,bid,gen,contract_mw/4,ppa_price,h["day_ahead_prices"][j],0,h["imbalance_prices"][j]))
            totals=evaluate(intervals,contract,0)["totals"]
            result[path][policy]={k:totals[k] for k in ("actual_mwh","shortfall_mwh","surplus_mwh","contract_eur","day_ahead_eur","imbalance_eur","net_settlement_eur")}
    return {"status":"illustrative_forecast_stress","forecast_hours":len(hours),"national_share":share,"contract":contract,
        "contract_mw":contract_mw,"ppa_price":ppa_price,"forecasts":predictions,"scenario_cash_flows":result,
        "limitations":["Marginal quantiles applied simultaneously as deterministic stress paths; these are not joint-probability scenarios, calibrated VaR, expected shortfall or expected revenue.",
                       "Prices are caller-supplied assumptions; no live price prediction. Hourly energy split evenly into quarters. Single signed imbalance price per quarter; no intraday trade, fees or taxes.",
                       "Hypothetical national generation share, not a physical asset. No ranking or execution of trading decisions."]}
