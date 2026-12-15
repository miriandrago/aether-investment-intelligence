"""Post-holdout Q3 DA availability/learning ablation, same joint wind/spread paths."""
import hashlib,json
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from confirmatory_policy import available
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES
from temporal_risk import full_days
from financial_policy import cash,SHARE,lower_tail,candidates
from market_risk import build_rows,partition,empirical,model_quantiles
from joint_tail_risk import joint_paths
from financial_calibration import NEW_START,NEW_END,EXTENDED_MONTHS,EXTENDED_WINDOWS,ORIGINS
from joint_contract_risk import contract_distribution
from financial_calibration import score
from q3_frozen import ORIGINS as Q3_ORIGINS,NEW_START as Q3_START
from market_recent import recent_da_rows,da_quantiles,replace_da
CONTRACTS=(0.,10.,20.)
PPA=80.
def run(test,hq,bq,market,da,actual,rebap,origins=Q3_ORIGINS,report_start=Q3_START,recent_rows=None,min_days=85,strong_baseline=False):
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
    records=[];folds=[]
    for a,b in zip(origins,origins[1:]):
        origin,end=timestamp(a),timestamp(b)
        if origin<timestamp(report_start):continue
        tr,te=partition(market,origin,end)
        ml=model_quantiles(tr,te,"xgboost");base=empirical(tr,te,True)
        recent=recent_da_rows(market if recent_rows is None else recent_rows,origin)
        updates={m:replace_da(ml,da_quantiles(recent,te,m)) for m in ("direct","residual","seasonal_residual")}
        from market_risk import metrics as market_metrics
        outcomes=np.array([r[2] for r in te])
        price_scores={m:market_metrics(outcomes,p)["day_ahead_eur_mwh"] for m,p in {"old":ml,"conventional":base,**updates}.items()}
        if strong_baseline:
            recent_base=replace_da(base,da_quantiles(recent,te,"seasonal_residual"))
            price_scores["conventional_recent"]=market_metrics(outcomes,recent_base)["day_ahead_eur_mwh"]
        mp={r[0]:i for i,r in enumerate(te)}
        folds.append({"origin":a,"train_quarters":len(tr),"recent_da_train_quarters":len(recent),"test_quarters":len(te),"da_scores":price_scores})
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
            op=np.array([test[i][3] for i in idx])
            ref=candidates(op,bq[idx])[1]
            realprices=(p[:,0],p[:,0]+p[:,1],p[:,0]+p[:,2])
            paths={"hybrid":joint_paths(hq[idx],ml[pi],eligible,tail_extension=True),
                   "conventional":joint_paths(bq[idx],base[pi],conv,tail_extension=True)}
            paths.update({"recent_"+m:joint_paths(hq[idx],v[pi],eligible,tail_extension=True) for m,v in updates.items()})
            if strong_baseline:paths["conventional_recent"]=joint_paths(bq[idx],recent_base[pi],conv,tail_extension=True)
            rec={"date":iso(start)[:10],"methods":{}}
            for mw in CONTRACTS:
                observed=contract_distribution(tuple(v[None,:] for v in (d["actual"],*realprices)),bid,mw,PPA,24*mw*PPA)
                for m,v in paths.items():
                    predicted=contract_distribution(v,bid,mw,PPA,24*mw*PPA)
                    key=m+"_"+str(int(mw))+"MW"
                    metrics={}
                    for target in ("cash_flow_eur","physical_contract_shortfall_mwh","scheduled_day_ahead_buy_cash_eur","contract_effect_eur"):
                        sc=score(predicted[target],float(observed[target][0]))
                        for k,val in sc.items():metrics[target+"_"+k]=val
                    prob=float(np.mean(predicted["cash_flow_eur"]<predicted["cash_floor"]))
                    event=float(observed["cash_flow_eur"][0]<observed["cash_floor"])
                    metrics["gross_cash_floor_brier"]=(prob-event)**2
                    metrics["gross_cash_floor_event"]=event
                    rec["methods"][key]=metrics
            records.append(rec)
    if len(records)<min_days:raise ValueError("Insufficient complete evaluation days")
    methods=records[0]["methods"]
    return {"days":len(records),"first_day":records[0]["date"],"last_day":records[-1]["date"],
        "contract_mw":CONTRACTS,"ppa_eur_mwh":PPA,
        "scores":{m:{k:float(np.mean([r["methods"][m][k] for r in records])) for k in methods[m]} for m in methods},
        "folds":folds,"daily":records}

def main():
    from xgboost import XGBRegressor
    from q3_frozen import acquire_months,WINDOWS,NEW_END
    months,index_hash=acquire_months()
    print("Q3_DISCOVERED="+json.dumps(months),flush=True)
    rebap,hashes=read_prices({**EXTENDED_MONTHS,**months})
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end);da,du=quarter_series(4169,"DE-LU",start,end)
    market=build_rows(da,actual,rebap,start,end)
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
    result=run(test,hq,bq,market,da,actual,rebap)
    result.update({"status":"post_holdout_q3_recent_da_ablation","period":"July–September 2026",
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],"index_sha256":index_hash,
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["Q3 already inspected. DA labels assumed available before D-1 00 UTC, with 90-day rolling window; final reBAP remains under the original 45-day month-end lag. Historical vintage unverified. All new methods replace only DA quantiles, keeping generation, spread quantiles and rank templates fixed. Compare recent direct, residual and seasonal residual variants; no independent superiority claim.","Fixed operator nominations and hypothetical 0, 10, 20 MW physical baseload contracts at 80 EUR/MWh. Gross cash-flow floor equals fixed PPA revenue, not a profit threshold.","Physical shortfall not equivalent to imbalance; no PPA-specific penalties, collateral, taxes, fees or asset costs. No contract recommendation.","Scenario probabilities not validated, assumed historical data availability and unverified vintages. No live or operational trading claim."]})
    Path("recent-da-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("RECENT_DA="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)

if __name__=="__main__":main()
