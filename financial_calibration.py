"""Pre-specified Q2 financial calibration evaluation.

Q1 generates historical out-of-fold daily cash-flow scores. For each Q2 day,
use only scores whose final price labels pass the conservative availability
rule. Compare calibration of both ML and conventional models on the same days.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from confirmatory_policy import MONTHS,WINDOWS,available
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES
from temporal_risk import crps,full_days
from financial_policy import cash,SHARE
from market_risk import build_rows,partition,empirical,model_quantiles
from joint_tail_risk import joint_paths

NEW_START="2026-04-01"
NEW_END="2026-07-01"
EXTENDED_MONTHS={**MONTHS,
    "202604":"202604_reBAP.CSV?ver=JZemBAHDNygJMAjFe1z0iA%3D%3D",
    "202605":"202605_reBAP.CSV?ver=nMf8_uQ2Ls66_brQIXAhsw%3D%3D",
    "202606":"202606_reBAP.CSV?ver=xUzzjcm_tmp5nMspLP3k3A%3D%3D"}
EXTENDED_WINDOWS=WINDOWS+[("2026-04-01","2026-05-31"),("2026-06-01","2026-06-30")]
ORIGINS=("2026-01-01","2026-02-01","2026-03-01","2026-04-01","2026-05-01","2026-06-01","2026-07-01")
METHODS=("hybrid_bounded","hybrid_extended","conventional_bounded","conventional_extended")
MIN_CAL=20
MAX_CAL=60
SCALE_FLOOR=100.

def summary(values):
    v=np.asarray(values,float)
    if v.ndim!=1 or len(v)<20 or not np.isfinite(v).all():raise ValueError("Invalid cash-flow sample")
    lo,med,hi=np.quantile(v,[.1,.5,.9])
    return float(med),max(float(med-lo),SCALE_FLOOR),max(float(hi-med),SCALE_FLOOR)

def normalized_error(values,real):
    med,lo,hi=summary(values)
    return (real-med)/(lo if real<med else hi)

def calibration_factors(scores,target):
    eligible=[s for t,s in scores if t<target and available(t,target)][-MAX_CAL:]
    if len(eligible)<MIN_CAL:raise ValueError("Insufficient available out-of-fold scores")
    a,b=np.quantile(eligible,[.1,.9])
    # Positive factors preserve ordering. Caps bound extrapolation under small samples.
    return float(np.clip(-a,.25,4)),float(np.clip(b,.25,4)),len(eligible)

def calibrate(values,factors):
    med,_,_=summary(values);lo,hi=factors[:2]
    v=np.asarray(values,float)
    return med+(v-med)*np.where(v<med,lo,hi)

def score(v,real):
    lo,hi=np.quantile(v,[.1,.9])
    return {"crps_eur":crps(v,real),"coverage":float(lo<=real<=hi),
        "below_p10":float(real<lo),"above_p90":float(real>hi),
        "width_eur":float(hi-lo),"interval_score_eur":float(hi-lo+10*max(lo-real,0)+10*max(real-hi,0))}

def run(test,hq,bq,market,da,actual,rebap):
    hist=[]
    for ix in full_days(test):
        start=test[ix[0]][0];keys=[start+j*Q for j in range(96)]
        if not all(k in da and k in actual and k in rebap for k in keys):continue
        y=np.array([actual[k] for k in keys]).reshape(24,4)
        if not np.allclose(y.sum(axis=1),[test[i][2] for i in ix],rtol=.002,atol=1):raise ValueError("Energy mismatch")
        p=np.array([[da[k],rebap[k][0]-da[k],rebap[k][1]-da[k]] for k in keys])
        frac=np.divide(y,y.sum(axis=1,keepdims=True),out=np.full_like(y,.25),where=y.sum(axis=1,keepdims=True)>0)
        hist.append({"start":start,"indices":ix,"error":y.sum(axis=1)-hq[ix,2],
            "conventional_error":y.sum(axis=1)-bq[ix,2],"fractions":frac,"prices":p,"actual":y.ravel()*SHARE})
    past={m:[] for m in METHODS};records=[];folds=[]
    for a,b in zip(ORIGINS,ORIGINS[1:]):
        origin,end=timestamp(a),timestamp(b)
        tr,te=partition(market,origin,end)
        ml=model_quantiles(tr,te,"xgboost");base=empirical(tr,te,True)
        mp={r[0]:i for i,r in enumerate(te)}
        folds.append({"origin":a,"train_quarters":len(tr),"test_quarters":len(te)})
        print("CALIBRATION_FOLD="+json.dumps(folds[-1]),flush=True)
        for d in hist:
            start=d["start"]
            if not origin<=start<end:continue
            keys=[start+j*Q for j in range(96)]
            if not all(k in mp for k in keys):continue
            eligible=[h for h in hist if h["start"]<start and available(h["start"],start)][-60:]
            if len(eligible)<20:continue
            idx=d["indices"];pi=[mp[k] for k in keys]
            p=d["prices"];bid=np.repeat(np.array([test[i][3] for i in idx])*SHARE/4,4)
            real=float(cash(d["actual"],bid,p[:,0],p[:,0]+p[:,1],p[:,0]+p[:,2]))
            conv=[{**h,"error":h["conventional_error"]} for h in eligible]
            paths={"hybrid_bounded":joint_paths(hq[idx],ml[pi],eligible),
                "hybrid_extended":joint_paths(hq[idx],ml[pi],eligible,tail_extension=True),
                "conventional_bounded":joint_paths(bq[idx],base[pi],conv),
                "conventional_extended":joint_paths(bq[idx],base[pi],conv,tail_extension=True)}
            values={k:cash(v[0],bid,*v[1:]) for k,v in paths.items()}
            if start>=timestamp(NEW_START):
                rec={"date":iso(start)[:10],"methods":{}}
                for m,v in values.items():
                    factors=calibration_factors(past[m],start)
                    rec["methods"][m]=score(v,real)
                    rec["methods"][m+"_calibrated"]=score(calibrate(v,factors),real)
                    rec[m+"_factors"]=factors
                records.append(rec)
            for m,v in values.items():past[m].append((start,normalized_error(v,real)))
    if len(records)<85:raise ValueError("Insufficient complete Q2 days")
    methods=records[0]["methods"]
    return {"days":len(records),"first_day":records[0]["date"],"last_day":records[-1]["date"],
        "scores":{k:{metric:float(np.mean([r["methods"][k][metric] for r in records])) for metric in methods[k]} for k in methods},
        "folds":folds,"daily":records}

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices(EXTENDED_MONTHS)
    print("Q2_PRICES="+json.dumps({k:v["quarters"] for k,v in hashes.items()}),flush=True)
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end);da,du=quarter_series(4169,"DE-LU",start,end)
    market=build_rows(da,actual,rebap,start,end)
    w,wu=weather_archive(windows=EXTENDED_WINDOWS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,NEW_END)
    manifest=train_export(rows,Path("wind-model"))
    x=np.array([r[1]+[r[3]] for r in test]);op=x[:,-1];qs=[]
    for f in FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);qs.append(np.maximum(0,op+m.predict(x)))
    hq=np.sort(np.column_stack(qs),axis=1)
    bq=np.maximum(0,op[:,None]+np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9]))
    result=run(test,hq,bq,market,da,actual,rebap)
    result.update({"status":"prespecified_q2_temporal_calibration_evaluation","period":"April–June 2026",
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["Q2 was not evaluated in previous repository experiments; pre-specified comparison, no selecting a winner and relabeling it independent.",
        "Asymmetric empirical scale calibration, not guaranteed conformal coverage. Serial dependence and seasonal drift remain.",
        "Calibration applies to daily cash-flow samples for identical fixed operator nomination only; not a calibrated joint physical distribution or prospective VaR/ES.",
        "Assumed 45-day month-end publication lag and nominal D-1 cutoff; actual vintage and market gate unverified.",
        "Hypothetical national share, no actual asset, fees, PPA or trading. Tail extension is heuristic."]})
    Path("q2-calibration-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Q2_CALIBRATION="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
