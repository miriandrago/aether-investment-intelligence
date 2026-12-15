"""Chronological calibration of published national onshore wind forecasts.

Model: ridge regression on forecast magnitude and UTC hour; separate empirical
residual calibration. National generation is not asset-level production.
"""
import math
from datetime import datetime,timezone
import numpy as np

HOUR=3600000
def rows_checked(rows):
    out=[]
    for t,f,a in rows:
        if isinstance(t,bool) or not isinstance(t,int) or t%HOUR:
            raise ValueError("Use integer UTC hourly timestamps in milliseconds")
        if not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) and v>=0 for v in (f,a)):
            raise ValueError("Forecast and observation must be finite nonnegative MWh")
        out.append((t,float(f),float(a)))
    if any(b[0]<=a[0] for a,b in zip(out,out[1:])):
        raise ValueError("Rows must be strictly chronological, with no duplicate timestamps")
    return out

def features(t,f,scale):
    hour=datetime.fromtimestamp(t/1000,timezone.utc).hour
    theta=2*math.pi*hour/24
    return [1.,f/scale,math.sin(theta),math.cos(theta)]

def point(model,t,f):
    return max(0.,float(np.dot(model["coefficients"],features(t,f,model["scale_mwh"]))*model["scale_mwh"]))

def fit(train,calibration):
    train,calibration=rows_checked(train),rows_checked(calibration)
    if len(train)<168 or len(calibration)<168 or train[-1][0]>=calibration[0][0]:
        raise ValueError("Require at least seven days each of disjoint chronological training and calibration")
    scale=max(1.,float(np.mean([a for _,_,a in train])))
    x=np.array([features(t,f,scale) for t,f,a in train])
    y=np.array([a/scale for t,f,a in train])
    penalty=np.diag([0.,.01,.01,.01])
    coef=np.linalg.solve(x.T@x+penalty,x.T@y)
    m={"coefficients":coef.tolist(),"scale_mwh":scale,"training_end":train[-1][0],"calibration_end":calibration[-1][0],
       "training_n":len(train),"calibration_n":len(calibration)}
    residuals=[a-point(m,t,f) for t,f,a in calibration]
    base_residuals=[a-f for t,f,a in calibration]
    m["residual_quantiles_mwh"]=np.quantile(residuals,[.1,.5,.9]).tolist()
    m["raw_residual_quantiles_mwh"]=np.quantile(base_residuals,[.1,.5,.9]).tolist()
    # Nonoverlapping complete UTC days preserve within-day error dependence.
    blocks=[]
    for i in range(len(calibration)-23):
        block=calibration[i:i+24]
        if block[0][0]%(24*HOUR)==0 and all(b[0]-a[0]==HOUR for a,b in zip(block,block[1:])):
            blocks.append(residuals[i:i+24])
    m["residual_blocks_mwh"]=blocks
    return m

def predict(model,t,f,raw=False):
    if isinstance(t,bool) or not isinstance(t,int) or t%HOUR or not math.isfinite(f) or f<0:
        raise ValueError("Invalid forecast input")
    if t<=model["calibration_end"]:
        raise ValueError("Prediction must be after the calibration period")
    center=f if raw else point(model,t,f)
    q=model["raw_residual_quantiles_mwh" if raw else "residual_quantiles_mwh"]
    return [max(0.,center+v) for v in q]

def evaluate(model,test):
    test=rows_checked(test)
    if not test or test[0][0]<=model["calibration_end"]:
        raise ValueError("Test must be after calibration")
    def metrics(raw):
        pred=np.array([predict(model,t,f,raw) for t,f,a in test])
        actual=np.array([a for t,f,a in test])
        errors=actual[:,None]-pred
        quantiles=np.array([.1,.5,.9])
        return {"mae_mwh":float(np.mean(np.abs(errors[:,1]))),
                "coverage_p10_p90":float(np.mean((actual>=pred[:,0])&(actual<=pred[:,2]))),
                "mean_interval_width_mwh":float(np.mean(pred[:,2]-pred[:,0])),
                "mean_pinball_loss_mwh":float(np.mean(np.maximum(quantiles*errors,(quantiles-1)*errors)))}
    return {"test_n":len(test),"test_start":test[0][0],"test_end":test[-1][0],
            "calibrated_ridge":metrics(False),"raw_forecast_with_residual_calibration":metrics(True),
            "raw_point_mae_mwh":float(np.mean([abs(a-f) for t,f,a in test]))}

def financial_paths(model,forecasts,share,contract_mw,ppa_price,day_ahead_price,intraday_price,imbalance_price):
    """Illustrative proportional national exposure; no calibrated asset or price forecast."""
    from financial_risk import Interval,evaluate as settle
    if len(forecasts)!=24 or not 0<share<=.01 or not model["residual_blocks_mwh"]:
        raise ValueError("Require 24 hourly forecasts, a positive share <=1%, and complete calibration days")
    if forecasts[0][0]%(24*HOUR) or any(b[0]-a[0]!=HOUR for a,b in zip(forecasts,forecasts[1:])):
        raise ValueError("Require a complete UTC forecast day")
    medians=[predict(model,t,f)[1] for t,f in forecasts]
    totals=[]
    for residuals in model["residual_blocks_mwh"]:
        intervals=[]
        for (t,f),residual,median in zip(forecasts,residuals,medians):
            actual=max(0.,point(model,t,f)+residual)*share
            for q in range(4):
                iso=datetime.fromtimestamp((t+q*900000)/1000,timezone.utc).isoformat()
                intervals.append(Interval(iso,f*share/4,median*share/4,actual/4,contract_mw/4,
                    ppa_price,day_ahead_price,intraday_price,imbalance_price))
        r=settle(intervals)
        totals.append(r["totals"]["net_settlement_eur"])
    return {"scenario_count":len(totals),"cash_flow_p10_p50_p90_eur":np.quantile(totals,[.1,.5,.9]).tolist(),
            "cash_flow_negative_fraction":sum(v<0 for v in totals)/len(totals),
            "assumptions":"Historical residual-day scenarios; proportional national exposure, fixed assumed prices; equal weighting is not a calibrated financial probability. Hourly output is split equally into quarters."}
