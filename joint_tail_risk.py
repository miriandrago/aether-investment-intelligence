"""Joint wind/price scenarios via historical rank coupling (development only).

Eligible historical days provide multivariate rank templates. Current
conditional quantiles provide marginal shapes. Compare against independently
permuted day ranks and statistical price forecasts, using identical marginals
for the dependence ablation. No target observations enter scenario generation.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,HOUR,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from confirmatory_policy import MONTHS,WINDOWS,NEW_END,available
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES
from temporal_risk import crps,full_days
from financial_policy import cash,lower_tail,SHARE
from market_risk import DAY,MONTH_STARTS,build_rows,partition,empirical,model_quantiles

def rank_uniform(x):
    x=np.asarray(x,float)
    if x.ndim<2 or len(x)<20 or not np.isfinite(x).all():
        raise ValueError("Require >=20 finite historical trajectories")
    # Stable tie handling with mean ranks, so constant series are not assigned
    # spurious ordering. Quantile grid is centered within each rank.
    flat=x.reshape(len(x),-1);out=np.empty_like(flat)
    for j in range(flat.shape[1]):
        v=flat[:,j];order=np.argsort(v,kind="stable");s=v[order];i=0
        while i<len(s):
            k=i+1
            while k<len(s) and s[k]==s[i]: k+=1
            out[order[i:k],j]=(i+k)/(2*len(s))
            i=k
    return out.reshape(x.shape)

def inverse_three(q,u,tail_extension=False):
    q=np.asarray(q,float);u=np.asarray(u,float)
    if q.shape!=u.shape[1:]+(3,) or not np.isfinite(q).all() or not np.isfinite(u).all() or np.any(np.diff(q,axis=-1)<0) or np.any((u<0)|(u>1)):
        raise ValueError("Invalid marginal quantiles or ranks")
    # Piecewise-linear inverse CDF, flat tails beyond P10/P90.
    # Explicitly bounded tails: unsuitable for extrapolating extreme risk.
    low=np.clip((u-.1)/.4,0,1)
    high=np.clip((u-.5)/.4,0,1)
    result=np.where(u<=.5,q[...,0]+low*(q[...,1]-q[...,0]),q[...,1]+high*(q[...,2]-q[...,1]))
    if tail_extension:
        # Fixed exponential tails continuous at P10/P90; heuristic scales
        # from adjacent quantile gaps, not a fitted extreme-value model.
        eps=1e-6
        result=np.where(u<.1,q[...,0]+(q[...,1]-q[...,0])/np.log(5)*np.log(np.maximum(u,eps)/.1),result)
        result=np.where(u>.9,q[...,2]-(q[...,2]-q[...,1])/np.log(5)*np.log(np.maximum(1-u,eps)/.1),result)
    return result

def joint_paths(gq,pq,history,independent=False,tail_extension=False):
    """history contains observed generation error, within-hour fractions, prices.
    Same generation template supplies both hourly rank and quarter-hour shape.
    Independent ablation shuffles price-day ranks jointly, preserving all
    price-price and within-day dependencies while breaking generation-price links.
    """
    e=np.array([d["error"] for d in history]);p=np.array([d["prices"] for d in history])
    fractions=np.array([d["fractions"] for d in history])
    if e.shape!=(len(history),24) or p.shape!=(len(history),96,3) or fractions.shape!=(len(history),24,4) or not np.isfinite(fractions).all() or np.any(fractions<0) or not np.allclose(fractions.sum(axis=2),1):
        raise ValueError("Invalid historical template")
    ug=rank_uniform(e);up=rank_uniform(p)
    if independent: up=up[np.random.default_rng(42).permutation(len(up))]
    gen=np.maximum(0,inverse_three(np.asarray(gq)[:,[0,2,3]],ug,tail_extension))
    prices=inverse_three(pq,up,tail_extension)
    actual=(gen[:,:,None]*fractions).reshape(len(history),96)*SHARE
    da=prices[:,:,0];over=da+prices[:,:,1];under=da+prices[:,:,2]
    return actual,da,over,under

def financial_scores(paths,bid,actual_prices,actual_gen):
    y,da,over,under=paths
    values=cash(y,bid,da,over,under)
    real=float(cash(actual_gen,bid,*actual_prices))
    lo,hi=np.quantile(values,[.1,.9])
    return {"cash_flow_crps_eur":crps(values,real),"coverage":float(lo<=real<=hi),
        "below_p10":float(real<lo),"above_p90":float(real>hi),
        "interval_score_eur":float(hi-lo+10*max(lo-real,0)+10*max(real-hi,0)),
        "width_eur":float(hi-lo),"median_absolute_error_eur":float(abs(np.median(values)-real))}

def run(test,hq,bq,market_rows,da,actual,rebap):
    hmap={r[0]:i for i,r in enumerate(test)};market_map={r[0]:r for r in market_rows}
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
    records=[]
    for a,b in zip(MONTH_STARTS,MONTH_STARTS[1:]):
        origin,end=timestamp(a),timestamp(b)
        tr,te=partition(market_rows,origin,end)
        ml=model_quantiles(tr,te,"xgboost");base=empirical(tr,te,True)
        mp={r[0]:i for i,r in enumerate(te)}
        for d in hist:
            start=d["start"]
            if not origin<=start<end:continue
            keys=[start+j*Q for j in range(96)]
            if not all(k in mp for k in keys):continue
            eligible=[h for h in hist if h["start"]<start and available(h["start"],start)][-60:]
            if len(eligible)<20:continue
            idx=d["indices"];pi=[mp[k] for k in keys]
            price=d["prices"];realprices=(price[:,0],price[:,0]+price[:,1],price[:,0]+price[:,2])
            # Evaluate identical fixed operator nomination in every model:
            # this isolates distribution quality, not strategy selection.
            bid=np.repeat(np.array([test[i][3] for i in idx])*SHARE/4,4)
            conv=[{**h,"error":h["conventional_error"]} for h in eligible]
            methods={"hybrid_coupled":joint_paths(hq[idx],ml[pi],eligible),
                     "hybrid_independent":joint_paths(hq[idx],ml[pi],eligible,True),
                     "conventional_coupled":joint_paths(bq[idx],base[pi],conv),
                     "hybrid_extended_tails":joint_paths(hq[idx],ml[pi],eligible,tail_extension=True),
                     "conventional_extended_tails":joint_paths(bq[idx],base[pi],conv,tail_extension=True)}
            rec={"date":iso(start)[:10],"templates":len(eligible)}
            for k,v in methods.items():rec[k]=financial_scores(v,bid,realprices,d["actual"])
            records.append(rec)
    if len(records)<80:raise ValueError("Insufficient common complete days")
    methods=("hybrid_coupled","hybrid_independent","conventional_coupled","hybrid_extended_tails","conventional_extended_tails")
    return {"days":len(records),"min_templates":min(r["templates"] for r in records),"max_templates":max(r["templates"] for r in records),
        "scores":{k:{m:float(np.mean([r[k][m] for r in records])) for m in records[0][k]} for k in methods},"daily":records}

def main():
    from xgboost import XGBRegressor
    rebap,hashes=read_prices(MONTHS)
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
    result.update({"status":"post_holdout_tail_extension_diagnostic","period":"Q1 2026","training_sha256":manifest["input_sha256"],
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["Previously inspected period; no independent confirmation.","Empirical rank templates of historical raw prices and generation residuals, not out-of-fold price residuals; seasonal changes and dependence drift untested.","Original bounded tails are compared with continuous exponential extensions beyond P10/P90; fixed heuristic, not fitted or calibrated extreme-value model. No validated VaR or ES.","45-day assumed final reBAP publication lag and nominal D-1 feature cutoff; vintage and market gate not verified.","Synthetic national share; identical operator nomination to isolate distribution quality. No fee, contract, trading or financial superiority claim."]})
    Path("joint-tail-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("JOINT_TAIL="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
