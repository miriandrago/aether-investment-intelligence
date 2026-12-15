"""Developmental price-aware hourly nomination optimizer.

Condition paired historical error/price days on the current published wind
profile. Optimize a bounded discrete hourly nomination vector with a daily
cash-flow downside objective. No realized target-day price or generation is
available to the optimizer. This is not an operational bidding service.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,HOUR,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from confirmatory_policy import MONTHS,WINDOWS,NEW_START,NEW_END,available
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES
from temporal_risk import full_days
from financial_policy import SHARE,LOOKBACK,EMBARGO,TAIL,RISK_WEIGHT,cash,candidates,lower_tail,select

def weights_for(operator,history,conditional=True):
    """Similarity uses only the current and historical published forecasts."""
    op=np.asarray(operator,dtype=float)
    old=np.asarray([d["operator"] for d in history],dtype=float)
    if op.shape!=(24,) or old.shape!=(LOOKBACK,24) or not np.isfinite(old).all() or not np.isfinite(op).all():
        raise ValueError("Invalid weather-regime profiles")
    if not conditional: return np.full(LOOKBACK,1/LOOKBACK)
    scale=max(float(np.mean(np.abs(old))),1000.)
    dist=np.sqrt(np.mean(((old-op)/scale)**2,axis=1))
    bandwidth=max(float(np.median(dist)),.05)
    w=np.exp(-np.minimum(dist/bandwidth,20))
    # Blend with uniform history: prevent a tiny effective scenario sample.
    return .5*w/w.sum()+.5/LOOKBACK

def weighted_tail(values,w,alpha=TAIL):
    values=np.asarray(values,dtype=float);w=np.asarray(w,dtype=float)
    if values.ndim!=1 or w.shape!=values.shape or not np.isfinite(values).all() or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1) or not 0<alpha<=1:
        raise ValueError("Invalid weighted tail")
    i=np.argsort(values);v=values[i];p=w[i]
    taken=np.minimum(p,np.maximum(0,alpha-np.r_[0,np.cumsum(p)[:-1]]))
    return float(np.dot(v,taken)/alpha)

def objective(v,w):
    return (1-RISK_WEIGHT)*float(np.dot(v,w))+RISK_WEIGHT*weighted_tail(v,w)

def optimize(operator,q,history,target_start,conditional=True):
    """Coordinate search over 5 candidates/hour, from best whole-day policy.

    Strict improvement only; max two sweeps, so predictable computation.
    Returns the best scenario-objective solution found, not a global optimum.
    """
    if len(history)!=LOOKBACK or any(d["start"]+24*HOUR>target_start-EMBARGO or not available(d["start"],target_start) for d in history):
        raise ValueError("History not eligible under conservative price lag")
    if any(b["start"]<=a["start"] for a,b in zip(history,history[1:])):
        raise ValueError("History not chronological")
    w=weights_for(operator,history,conditional)
    bids=candidates(operator,q).reshape(5,24,4)
    median=np.repeat(np.asarray(q)[:,2]*SHARE/4,4)
    y=np.maximum(0,median+np.array([d["error"] for d in history])).reshape(LOOKBACK,24,4)
    da,over,under=[np.array([d[k] for d in history]).reshape(LOOKBACK,24,4) for k in ("da","over","under")]
    if not all(np.isfinite(a).all() for a in (y,da,over,under)): raise ValueError("Nonfinite scenario")
    # contributions[k,scenario,hour] includes all four settlement periods.
    contributions=np.stack([cash(y,b,da,over,under) for b in bids])
    global_scores=[objective(v.sum(axis=1),w) for v in contributions]
    initial=int(np.argmax(global_scores))
    choice=np.full(24,initial);value=contributions[initial].sum(axis=1)
    score=objective(value,w)
    for _ in range(2):
        changed=False
        for h in range(24):
            old=choice[h];base=value-contributions[old,:,h]
            scores=[objective(base+contributions[k,:,h],w) for k in range(5)]
            k=int(np.argmax(scores))
            if scores[k]>score+1e-8:
                choice[h]=k;value=base+contributions[k,:,h];score=scores[k];changed=True
        if not changed: break
    return bids[choice,np.arange(24)].reshape(96),choice,{"scenario_objective":score,"initial_objective":global_scores[initial],"effective_sample_size":float(1/np.sum(w*w))}

def evaluate(test,bq,hq,actual,da,rebap):
    history=[];results=[];choice_counts={}
    for ix in full_days(test):
        start=test[ix[0]][0];keys=[start+i*Q for i in range(96)]
        if not all(t in actual and t in da and t in rebap for t in keys): continue
        y=np.array([actual[t] for t in keys])
        if not np.allclose(y.reshape(24,4).sum(axis=1),[test[i][2] for i in ix],rtol=.002,atol=1): raise ValueError("Energy reconciliation failed")
        y*=SHARE;p=np.array([da[t] for t in keys]);over,under=np.array([rebap[t] for t in keys]).T
        op=np.array([test[i][3] for i in ix])
        eligible=[d for d in history if d["start"]+24*HOUR<=start-EMBARGO and available(d["start"],start)][-LOOKBACK:]
        if start>=timestamp(NEW_START) and len(eligible)==LOOKBACK:
            row={"date":iso(start)[:10]}
            for key,q in (("conventional",bq[ix]),("hybrid",hq[ix])):
                hs=[{"start":d["start"],"operator":d["operator"],"error":d[key+"_error"],"da":d["da"],"over":d["over"],"under":d["under"]} for d in eligible]
                bid=candidates(op,q);row[key+"_fixed_p10"]=float(cash(y,bid[1],p,over,under))
                row[key+"_whole_day"]=float(cash(y,bid[select(op,q,hs,start)],p,over,under))
                for conditional in (False,True):
                    name=key+("_conditional_hourly" if conditional else "_uniform_hourly")
                    opt,choices,diag=optimize(op,q,hs,start,conditional)
                    row[name]=float(cash(y,opt,p,over,under))
                    choice_counts.setdefault(name,np.zeros(5,dtype=int))
                    choice_counts[name]+=np.bincount(choices,minlength=5)
            results.append(row)
        history.append({"start":start,"operator":op,"da":p,"over":over,"under":under,
            "conventional_error":y-np.repeat(bq[ix,2]*SHARE/4,4),"hybrid_error":y-np.repeat(hq[ix,2]*SHARE/4,4)})
    if len(results)<85:raise ValueError("Insufficient Q1 days")
    strategies={}
    for k in results[0]:
        if k=="date":continue
        v=np.array([r[k] for r in results])
        strategies[k]={"total_cash_flow_eur":float(v.sum()),"daily_lower_tail_mean_10pct_eur":lower_tail(v)}
    return {"days":len(results),"strategies":strategies,"hourly_policy_counts":{k:v.tolist() for k,v in choice_counts.items()},"daily_cash_flow":results}

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices(MONTHS)
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end);da,du=quarter_series(4169,"DE-LU",start,end)
    w,wu=weather_archive(windows=WINDOWS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,NEW_END)
    manifest=train_export(rows,Path("wind-model"))
    x=np.array([r[1]+[r[3]] for r in test]);op=x[:,-1];qs=[]
    for f in FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);qs.append(np.maximum(0,op+m.predict(x)))
    hq=np.sort(np.column_stack(qs),axis=1)
    bq=np.maximum(0,op[:,None]+np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9]))
    result=evaluate(test,bq,hq,actual,da,rebap)
    result.update({"status":"post_holdout_development_hourly_optimizer","input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),"model_training_sha256":manifest["input_sha256"],
        "rebap_sources":hashes,"actual_sources":au,"day_ahead_sources":du,"weather_sources":wu,
        "limitations":["Q1 already inspected; development diagnostic, not independent validation.","Conditional weighting is a heuristic based on published wind profiles, not a trained price model. Price and error paths paired, 45-day month-end availability assumption; original vintages unverified.","Hourly nominations constant within each quarter-hour block; no asset data, fees, PPA or market impact. No global optimum or forward risk calibration claim."]})
    Path("hourly-policy-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("HOURLY_POLICY="+json.dumps({k:v for k,v in result.items() if k not in ("daily_cash_flow","rebap_sources","actual_sources","day_ahead_sources","weather_sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
