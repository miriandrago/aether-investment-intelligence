"""Weather-to-risk research: fixed-lead archive, temporal holdout, quantile ML.

The weather-only model uses no observed weather, actual generation lags, or
published generation forecast as input. The latter is a retrospective comparator
whose issuance vintage is not independently verified.
"""
import argparse, hashlib, json, math, time, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlencode
import numpy as np
from aether import SMARD, timestamp, iso, get_json

START="2024-10-01"
END="2025-10-01"
TRAIN_END="2025-05-01"
VALID_END="2025-07-01"
HOUR=3600000
LEAD=24
SITES={"north":(53.55,9.99),"east":(52.52,13.405),"central":(51.31,9.49)}
MODEL="icon_eu"
VARIABLES=("wind_speed_100m_previous_day1","wind_speed_10m_previous_day1")
WINDOWS=[("2024-10-01","2024-11-30"),("2024-12-01","2025-01-31"),("2025-02-01","2025-03-31"),("2025-04-01","2025-05-31"),("2025-06-01","2025-07-31"),("2025-08-01","2025-09-30")]

def fetch_archive(url):
    # Slow archive queries can exceed the original 25-second connection timeout.
    for attempt in range(3):
        try:
            request=urllib.request.Request(url,headers={"User-Agent":"Aether-research/0.2","Accept":"application/json"})
            with urllib.request.urlopen(request,timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429,500,502,503,504) or attempt==2:
                raise ValueError(f"Archive HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            if attempt==2: raise
        print(f"Weather archive retry {attempt+1}/2",flush=True)
        time.sleep(3*(attempt+1))

def weather_archive(fetch=fetch_archive,windows=WINDOWS,lead_hours=24):
    if lead_hours not in (24,48,72): raise ValueError("Supported leads: 24, 48, 72 hours")
    variables=tuple(f"wind_speed_{height}m_previous_day{lead_hours//24}" for height in (100,10))
    out={name:{} for name in SITES}; urls=[]
    for name,(lat,lon) in SITES.items():
        for start,end in windows:
            url="https://previous-runs-api.open-meteo.com/v1/forecast?"+urlencode({
                "latitude":lat,"longitude":lon,"start_date":start,"end_date":end,
                "hourly":",".join(variables),"models":MODEL,"timezone":"GMT","wind_speed_unit":"ms"})
            print(f"Weather archive: {name} {start} to {end}",flush=True)
            raw=fetch(url)
            if raw.get("utc_offset_seconds")!=0: raise ValueError("Unexpected weather timezone")
            h=raw["hourly"]; units=raw["hourly_units"]
            if any(units.get(k)!="m/s" for k in variables): raise ValueError("Unexpected wind units")
            if any(len(h[k])!=len(h["time"]) for k in variables): raise ValueError("Mismatched weather arrays")
            for i,t in enumerate(h["time"]):
                ms=timestamp(t)
                vals=[h[k][i] for k in variables]
                if not all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in vals): continue
                if ms in out[name]: raise ValueError("Duplicate weather timestamp")
                out[name][ms]=vals
            urls.append(url)
    return out,urls

def joined_rows(weather,actual,baseline):
    keys=set(actual)&set(baseline)
    for name in SITES: keys &= set(weather[name])
    rows=[]
    for t in sorted(keys):
        if t%HOUR or actual[t]<0 or baseline[t]<0: continue
        hour=datetime.fromtimestamp(t/1000,timezone.utc).hour
        # Three proxy points, not fleet-weighted; UTC hour encodes daily effects.
        x=[v for name in SITES for v in weather[name][t]]
        x += [math.sin(2*math.pi*hour/24),math.cos(2*math.pi*hour/24)]
        if all(math.isfinite(v) for v in x+[actual[t],baseline[t]]):
            rows.append((t,x,actual[t],baseline[t]))
    return rows

def split(rows,lead_hours=24,test_start=VALID_END,test_end=END):
    if lead_hours not in (24,48,72): raise ValueError('Unsupported lead')
    embargo=max(48,lead_hours+24)*HOUR
    a,b,c=timestamp(TRAIN_END),timestamp(VALID_END),timestamp(test_end)
    t0=timestamp(test_start)
    if not b<=t0<c: raise ValueError('Test period must follow validation')
    if any(v[0]<=u[0] for u,v in zip(rows,rows[1:])): raise ValueError("Nonchronological or duplicate rows")
    # 48-hour embargo separates partitions; no model is selected on the test.
    parts=[[r for r in rows if lo<=r[0]<hi] for lo,hi in [
        (timestamp(START),a-embargo),(a,b-embargo),(t0,c)]]
    expected=[(a-embargo-timestamp(START))//HOUR,(b-embargo-a)//HOUR,(c-t0)//HOUR]
    for part,n in zip(parts,expected):
        if len(part)<.90*n: raise ValueError(f"Insufficient matched data: {len(part)}/{n}")
    return parts

def scores(y,p,threshold):
    e=y-p
    low=y<threshold; signal=p<threshold
    return {"mae_mwh":float(np.mean(np.abs(e))),"rmse_mwh":float(np.sqrt(np.mean(e**2))),
            "low_generation_recall":float(np.sum(low&signal)/max(1,np.sum(low))),
            "low_generation_precision":float(np.sum(low&signal)/max(1,np.sum(signal))),
            "low_generation_events":int(np.sum(low))}

def risk_cost(y,commitment,short_cost=120.,surplus_cost=30.,share=.001):
    """Illustrative asymmetric deviation costs, not observed settlement prices."""
    d=(commitment-y)*share
    return float(np.sum(np.maximum(d,0)*short_cost+np.maximum(-d,0)*surplus_cost))

def benchmark(rows,lead_hours=24,model_names=('hist_gradient_boosting',),hybrid=False,test_start=VALID_END,test_end=END):
    if hybrid and lead_hours!=24: raise ValueError('Hybrid comparator is limited to the 24-hour pilot; operator vintage unverified')
    from sklearn.ensemble import HistGradientBoostingRegressor
    train,val,test=split(rows,lead_hours,test_start,test_end)
    arrays=lambda r:(np.array([v[1] for v in r]),np.array([v[2] for v in r]),np.array([v[3] for v in r]))
    x,y,_=arrays(train); xv,yv,bv=arrays(val); xt,yt,bt=arrays(test)
    threshold=float(np.quantile(y,.1))
    levels=np.array([.1,.2,.5,.9])
    def make_model(name,q):
        if name=="hist_gradient_boosting":
            return HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=160,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        if name=="lightgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(objective="quantile",alpha=q,n_estimators=160,num_leaves=15,min_child_samples=40,reg_lambda=1.,learning_rate=.05,random_state=42,n_jobs=2,verbosity=-1)
        if name=="xgboost":
            from xgboost import XGBRegressor
            return XGBRegressor(objective="reg:quantileerror",quantile_alpha=q,n_estimators=160,max_depth=4,min_child_weight=20,reg_lambda=1.,learning_rate=.05,random_state=42,n_jobs=2,tree_method="hist")
        raise ValueError("Unknown model")
    def predict_all(models,x):
        return np.sort(np.column_stack([np.maximum(0,models[q].predict(x)) for q in levels]),axis=1)
    def pinball(y,q):
        e=y[:,None]-q
        return float(np.mean(np.maximum(levels*e,(levels-1)*e)))
    candidates={}
    fitted={}
    for name in model_names:
        models={}
        for q in levels:
            m=make_model(name,float(q))
            m.fit(x,y)
            models[q]=m
        qv=predict_all(models,xv)
        candidates[name]={"validation_pinball_loss_mwh":pinball(yv,qv),
                          "validation_median_mae_mwh":float(np.mean(abs(yv-qv[:,2]))),
                          "validation_p20_cost_eur":risk_cost(yv,qv[:,1])}
        fitted[name]=models
    # Select only on validation pinball, then assess the chosen model once on test.
    winner=min(candidates,key=lambda name:candidates[name]["validation_pinball_loss_mwh"])
    qv=predict_all(fitted[winner],xv); qt=predict_all(fitted[winner],xt)
    e=yt[:,None]-qt
    # Baseline residual calibration uses validation data only.
    residual=np.quantile(yv-bv,levels)
    bq=np.maximum(0,bt[:,None]+residual)
    be=yt[:,None]-bq
    def interval(q,error):
        return {"coverage_p10_p90":float(np.mean((yt>=q[:,0])&(yt<=q[:,3]))),
                "mean_pinball_loss_mwh":float(np.mean(np.maximum(levels*error,(levels-1)*error))),
                "mean_interval_width_mwh":float(np.mean(q[:,3]-q[:,0]))}
    result={"selected_model":winner,"selection_metric":"validation_pinball_loss_mwh","candidate_validation":candidates,"counts":{"train":len(train),"validation":len(val),"test":len(test)},
        "validation":{"weather_median_mae":float(np.mean(abs(yv-qv[:,2]))),"operator_raw_mae":float(np.mean(abs(yv-bv)))},
        "weather_ml":{**scores(yt,qt[:,2],threshold),**interval(qt,e)},
        "operator_raw":scores(yt,bt,threshold),
        "operator_calibrated":{**scores(yt,bq[:,2],threshold),**interval(bq,be)},
        "low_generation_threshold_mwh":threshold,
        "economic_scenario":{"weather_p20_cost_eur":risk_cost(yt,qt[:,1]),"operator_p20_cost_eur":risk_cost(yt,bq[:,1]),"operator_raw_cost_eur":risk_cost(yt,bt),
            "shortfall_cost_eur_per_mwh":120,"surplus_cost_eur_per_mwh":30,"national_share":.001,
            "limitation":"Illustrative deviation penalties only. No actual reBAP, contracts, transaction costs or verified operator vintage. Not a trading backtest."},
        "test_example":[{"timestamp":iso(t),"actual_mwh":float(a),"operator_mwh":float(b),"p10":float(q[0]),"p50":float(q[2]),"p90":float(q[3])} for (t,_,a,b),q in zip(test[:24],qt[:24])]}
    if hybrid:
        # Model conditional errors, not the already strong national point forecast.
        # The published forecast is an input with UNVERIFIED issuance vintage.
        def hx(x,b):
            return np.column_stack([x,b])
        hybrid_candidates={}
        hybrid_fitted={}
        for name in model_names:
            models={}
            for q in levels:
                m=make_model(name,float(q))
                m.fit(hx(x,np.array([v[3] for v in train])),y-np.array([v[3] for v in train]))
                models[q]=m
            def residual_predictions(models,x,b):
                return np.sort(np.column_stack([np.maximum(0,b+models[q].predict(hx(x,b))) for q in levels]),axis=1)
            qval=residual_predictions(models,xv,bv)
            hybrid_candidates[name]={"validation_pinball_loss_mwh":pinball(yv,qval),
                                     "validation_median_mae_mwh":float(np.mean(abs(yv-qval[:,2])))}
            hybrid_fitted[name]=models
        chosen=min(hybrid_candidates,key=lambda k:hybrid_candidates[k]["validation_pinball_loss_mwh"])
        hq=residual_predictions(hybrid_fitted[chosen],xt,bt)
        result["hybrid_experimental"]={"selected_model":chosen,"candidate_validation":hybrid_candidates,
            **scores(yt,hq[:,2],threshold),**interval(hq,yt[:,None]-hq),
            "p20_cost_eur":risk_cost(yt,hq[:,1]),
            "daily_cost_differences":[{"date":iso(day)[:10],"baseline_eur":risk_cost(yt[mask],bq[mask,1]),"hybrid_eur":risk_cost(yt[mask],hq[mask,1])} for day in sorted({t//(24*HOUR)*(24*HOUR) for t,_,_,_ in test}) for mask in [np.array([day<=t<day+24*HOUR for t,_,_,_ in test])]],
            "limitations":["Operator forecast vintage unverified; not an operational 24-hour forecast or trading backtest.",
                           ("July–September 2025 results were previously inspected; this is a development comparison requiring a fresh confirmatory holdout." if test_start==VALID_END else "New temporal holdout; no tuning on this period. Source revision and forecast issuance latency remain unverified.")]}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="weather-risk-report.json")
    p.add_argument("--lead",type=int,choices=[24,48,72],default=24)
    p.add_argument("--compare",action="store_true",help="Compare HGB, LightGBM and XGBoost on validation")
    p.add_argument("--hybrid",action="store_true",help="Experimental conditional operator-error calibration")
    args=p.parse_args()
    weather,urls=weather_archive(lead_hours=args.lead)
    print("WEATHER_COUNTS="+json.dumps({k:len(v) for k,v in weather.items()}),flush=True)
    source=SMARD(timestamp(START),timestamp(END))
    rows=joined_rows(weather,source.series("onshore"),source.series("wind_forecast_on"))
    result=benchmark(rows,args.lead,("hist_gradient_boosting","lightgbm","xgboost") if args.compare else ("hist_gradient_boosting",),hybrid=args.hybrid)
    result.update({"status":"public_data_experiment","weather_model":MODEL,"lead_hours":args.lead,"periods":{"train":"Oct 2024–Apr 2025","validation":"May–Jun 2025","test":"Jul–Sep 2025"},
        "weather_urls":urls,"smard_urls":source.sources,"sites":SITES,
        "input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "limitations":[f"Fixed {args.lead}-hour archive offset, not verified release timestamps of individual runs; operator forecast vintage unknown.","Three geographic proxy points, not capacity-weighted national weather or asset-level forecasts.","One-year pilot, not two years. Noncommercial API use; confirm licensing before commercial deployment.","Historical illustrative penalty costs, not actual financial savings."]})
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("WEATHER_RISK="+json.dumps({k:v for k,v in result.items() if k not in ("weather_urls","smard_urls")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__": main()
