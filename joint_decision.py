"""Joint-scenario stochastic nomination experiment on already inspected Q2.

Optimize an hourly candidate vector against jointly simulated prices and
generation. Compare matched conventional scenarios, fixed bids and a
conservative scenario-based abstention gate. No target-day outcome enters
optimization. This is a post-holdout development experiment.
"""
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
RISK_WEIGHT=.25
ALPHA=.1

def objective(gain):
    return (1-RISK_WEIGHT)*float(np.mean(gain))+RISK_WEIGHT*lower_tail(gain,ALPHA)

def optimize(paths,operator,q,reference):
    """Bounded coordinate search; reference is the same conventional P10 bid.

    Objective uses scenario-wise incremental cash flow vs reference.
    Signed surplus and deficit prices retained without convexity assumptions.
    """
    y,da,over,under=[np.asarray(v,float) for v in paths]
    if y.ndim!=2 or y.shape[1]!=96 or len(y)<20 or any(v.shape!=y.shape or not np.isfinite(v).all() for v in (y,da,over,under)) or np.any(y<0):
        raise ValueError("Invalid scenario paths")
    ref=np.asarray(reference,float)
    if ref.shape!=(96,) or not np.isfinite(ref).all() or np.any(ref<0):raise ValueError("Invalid reference bid")
    grid=np.concatenate([ref[None,:],candidates(operator,q)],axis=0).reshape(6,24,4)
    yy,dd,oo,uu=[v.reshape(len(y),24,4) for v in (y,da,over,under)]
    contribution=np.stack([cash(yy,b,dd,oo,uu) for b in grid])
    gains=contribution-contribution[0:1]
    totals=gains.sum(axis=2)
    k=int(np.argmax([objective(v) for v in totals]))
    choice=np.full(24,k);total=totals[k].copy();s=objective(total)
    for _ in range(2):
        changed=False
        for h in range(24):
            base=total-gains[choice[h],:,h]
            scores=[objective(base+gains[i,:,h]) for i in range(6)]
            i=int(np.argmax(scores))
            if scores[i]>s+1e-8:
                choice[h]=i;total=base+gains[i,:,h];s=scores[i];changed=True
        if not changed:break
    chosen=grid[choice,np.arange(24)].reshape(96)
    # Conservative gate: do not change reference if modeled worst decile
    # of incremental daily cash flow is negative. Not a risk guarantee.
    gated=chosen if lower_tail(total,ALPHA)>=0 else ref.copy()
    return chosen,gated,{"objective_eur":s,"scenario_mean_gain_eur":float(total.mean()),"scenario_lower_tail_gain_eur":lower_tail(total,ALPHA),
        "changed_hours":int(np.sum(np.any(chosen.reshape(24,4)!=ref.reshape(24,4),axis=1))),"gate_pass":bool(lower_tail(total,ALPHA)>=0)}

def run(test,hq,bq,market,da,actual,rebap,origins=ORIGINS,report_start=NEW_START):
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
            op=np.array([test[i][3] for i in idx])
            ref=candidates(op,bq[idx])[1]
            realprices=(p[:,0],p[:,0]+p[:,1],p[:,0]+p[:,2])
            paths={"hybrid":joint_paths(hq[idx],ml[pi],eligible,tail_extension=True),
                   "conventional":joint_paths(bq[idx],base[pi],conv,tail_extension=True)}
            rec={"date":iso(start)[:10],"raw":real,
                 "conventional_fixed_p10":float(cash(d["actual"],ref,*realprices)),
                 "hybrid_fixed_p10":float(cash(d["actual"],candidates(op,hq[idx])[1],*realprices))}
            from financial_calibration import score
            rec["forecast_scores"]={m:score(cash(v[0],bid,*v[1:]),real) for m,v in paths.items()}
            for m,q in (("hybrid",hq[idx]),("conventional",bq[idx])):
                chosen,gated,diag=optimize(paths[m],op,q,ref)
                rec[m+"_optimized"]=float(cash(d["actual"],chosen,*realprices))
                rec[m+"_gated"]=float(cash(d["actual"],gated,*realprices))
                rec[m+"_diagnostic"]=diag
            records.append(rec)
    if len(records)<85:raise ValueError("Insufficient complete evaluation days")
    methods=[k for k in records[0] if k not in ("date","forecast_scores") and not k.endswith("_diagnostic")]
    base=np.array([r["conventional_fixed_p10"] for r in records])
    summary={}
    for k in methods:
        v=np.array([r[k] for r in records]);delta=v-base
        summary[k]={"cash_flow_eur":float(v.sum()),"worst_decile_daily_cash_flow_eur":lower_tail(v),
            "incremental_cash_flow_eur":float(delta.sum()),"worst_decile_daily_increment_eur":lower_tail(delta),
            "fraction_days_below_reference":float(np.mean(delta< -1e-8))}
    return {"days":len(records),"first_day":records[0]["date"],"last_day":records[-1]["date"],"strategies":summary,
        "gate_pass_days":{m:sum(r[m+"_diagnostic"]["gate_pass"] for r in records) for m in ("hybrid","conventional")},
        "changed_hours":{m:sum(r[m+"_diagnostic"]["changed_hours"] for r in records) for m in ("hybrid","conventional")},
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
    result.update({"status":"post_holdout_q2_joint_decision_development","period":"April–June 2026",
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["Q2 already inspected; post-holdout development experiment, not independent confirmation.",
        "Fixed 75/25 mean and worst-decile incremental cash-flow objective against conventional P10. Discrete hourly coordinate search, not global optimum.",
        "Gate uses simulated downside, not a guarantee of realized gain; scenario tails heuristic. No calibrated forward VaR or ES.",
        "Assumed final price availability and nominal D-1 cutoff; true vintage and auction gate unverified.",
        "Hypothetical national share, no asset data, fees, PPA or trading execution."]})
    Path("joint-decision-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("JOINT_DECISION="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
