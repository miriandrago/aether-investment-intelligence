"""Developmental walk-forward financial policy using past paired price/error days.

Fixed model, 28 prior complete UTC days, 48h availability embargo, discrete
commitment policies, fixed mean/lower-tail objective. No future realized prices
enter policy selection. Historical archive vintage remains unverified.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,HOUR,weather_archive,joined_rows,split
from confirmatory_weather import REQUESTS,TEST_START,TEST_END
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES
from temporal_risk import full_days
SHARE=.001
LOOKBACK=28
EMBARGO=48*HOUR
TAIL=.1
RISK_WEIGHT=.25
NAMES=("operator","p10","p20","p50","p90")

def cash(actual,bid,da,over,under):
    d=np.asarray(actual)-np.asarray(bid)
    return np.sum(np.asarray(bid)*da+d*np.where(d>=0,over,under),axis=-1)

def lower_tail(values,alpha=TAIL):
    """Empirical fractional lower-tail mean (equal-weight observations)."""
    v=np.sort(np.asarray(values,dtype=float))
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all() or not 0<alpha<=1:
        raise ValueError("Invalid tail sample")
    mass=len(v)*alpha
    n=int(np.floor(mass))
    return float((v[:n].sum()+((mass-n)*v[n] if n<len(v) else 0))/mass)

def candidates(operator,q):
    q=np.asarray(q);operator=np.asarray(operator)
    if q.shape!=(24,4) or operator.shape!=(24,) or not np.isfinite(q).all() or not np.isfinite(operator).all() or np.any(q<0) or np.any(operator<0) or np.any(np.diff(q,axis=1)<0):
        raise ValueError("Invalid daily forecast")
    return np.repeat(np.column_stack([operator,q]).T*SHARE/4,4,axis=1)

def select(operator,q,history,target_start):
    if len(history)!=LOOKBACK or any(d["start"]+24*HOUR>target_start-EMBARGO for d in history):
        raise ValueError("Require 28 completed historical days with 48-hour embargo")
    if any(b["start"]<=a["start"] for a,b in zip(history,history[1:])):
        raise ValueError("Nonchronological history")
    # Same historic day's error and prices are paired to retain their dependence.
    # Recenter errors on current median, then clip negative generation.
    median=np.repeat(q[:,2]*SHARE/4,4)
    simulated=np.maximum(0.,median+np.array([d["error"] for d in history]))
    da,over,under=[np.array([d[k] for d in history]) for k in ("da","over","under")]
    bids=candidates(operator,q)
    scores=[]
    for bid in bids:
        c=cash(simulated,bid,da,over,under)
        mean=float(c.mean());tail=lower_tail(c)
        scores.append((1-RISK_WEIGHT)*mean+RISK_WEIGHT*tail)
    return int(np.argmax(scores))

def evaluate(test,bq,hq,actual,da,rebap,report_start=None,available=None):
    history=[]; result=[]; counts={"conventional":{},"hybrid":{}}
    for ix in full_days(test):
        start=test[ix[0]][0]
        keys=[start+i*Q for i in range(96)]
        if not all(t in actual and t in da and t in rebap for t in keys): continue
        y=np.array([actual[t] for t in keys])
        hourly=np.array([test[i][2] for i in ix])
        if not np.allclose(y.reshape(24,4).sum(axis=1),hourly,rtol=.002,atol=1): raise ValueError("Energy reconciliation failed")
        y*=SHARE
        p=np.array([da[t] for t in keys]);over,under=np.array([rebap[t] for t in keys]).T
        op=np.array([test[i][3] for i in ix])
        # Only data from prior completed days, with explicit conservative latency.
        eligible=[d for d in history if d["start"]+24*HOUR<=start-EMBARGO and (available is None or available(d["start"],start))][-LOOKBACK:]
        if len(eligible)==LOOKBACK and (report_start is None or start>=report_start):
            row={"date":iso(start)[:10],"raw":float(cash(y,candidates(op,bq[ix])[0],p,over,under))}
            for key,q in (("conventional",bq[ix]),("hybrid",hq[ix])):
                hs=[{"start":d["start"],"error":d[key+"_error"],"da":d["da"],"over":d["over"],"under":d["under"]} for d in eligible]
                choice=select(op,q,hs,start);bid=candidates(op,q)
                counts[key][NAMES[choice]]=counts[key].get(NAMES[choice],0)+1
                row[key+"_adaptive"]=float(cash(y,bid[choice],p,over,under))
                row[key+"_fixed_p20"]=float(cash(y,bid[2],p,over,under))
                row[key+"_fixed_p10"]=float(cash(y,bid[1],p,over,under))
                row[key+"_fixed_p50"]=float(cash(y,bid[3],p,over,under))
            result.append(row)
        history.append({"start":start,"da":p,"over":over,"under":under,
            "conventional_error":y-np.repeat(bq[ix,2]*SHARE/4,4),
            "hybrid_error":y-np.repeat(hq[ix,2]*SHARE/4,4)})
    if len(result)<50: raise ValueError("Insufficient common evaluation days")
    strategies={}
    for k in result[0]:
        if k=="date":continue
        v=np.array([r[k] for r in result])
        strategies[k]={"total_cash_flow_eur":float(v.sum()),"daily_lower_tail_mean_10pct_eur":lower_tail(v),"daily_cash_flow_p10_eur":float(np.quantile(v,.1))}
    return {"days":len(result),"first_day":result[0]["date"],"last_day":result[-1]["date"],"strategies":strategies,"policy_counts":counts,"daily_cash_flow":result}

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices()
    start,end=timestamp(TEST_START),timestamp(TEST_END)
    actual,au=quarter_series(4067,"DE",start,end)
    da,du=quarter_series(4169,"DE-LU",start,end)
    w,wu=weather_archive(windows=REQUESTS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,TEST_END)
    manifest=train_export(rows,Path("wind-model"))
    x=np.array([r[1]+[r[3]] for r in test]);op=x[:,-1]
    q=[]
    for f in FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);q.append(np.maximum(0,op+m.predict(x)))
    hq=np.sort(np.column_stack(q),axis=1)
    bq=np.maximum(0,op[:,None]+np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9]))
    result=evaluate(test,bq,hq,actual,da,rebap)
    result.update({"status":"development_walk_forward_policy","lookback_days":LOOKBACK,"embargo_hours":48,"tail_probability":TAIL,"tail_weight":RISK_WEIGHT,"national_share":SHARE,
        "input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),"model_training_sha256":manifest["input_sha256"],
        "rebap_sources":hashes,"actual_sources":au,"day_ahead_sources":du,"weather_sources":wu,
        "limitations":["Previously inspected quarter; policy is developmental and requires untouched holdout.",
        "Past paired historical prices and generation errors are scenario assumptions, not price forecasts or guaranteed joint distribution.",
        "48-hour embargo is a proxy for publication latency; true forecast vintage and price revision times remain unverified.",
        "Hourly forecasts allocated evenly to quarter hours; hypothetical national share, no PPA, intraday, fees or market impact.",
        "Tail mean is empirical cash-flow downside, not validated prospective Expected Shortfall. Policy choices restricted to five candidates."]})
    Path("financial-policy-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("FINANCIAL_POLICY="+json.dumps({k:v for k,v in result.items() if k not in ("daily_cash_flow","actual_sources","day_ahead_sources","weather_sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
