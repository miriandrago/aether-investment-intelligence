"""Market Intelligence pilot: quarter-hour DA and signed reBAP spread quantiles.

Monthly expanding-origin refits. No target-day price, production, or final
reBAP as a feature. Historical final labels subject to conservative month-end
availability. The already inspected Q1 is development, not a fresh holdout.
"""
import hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from aether import timestamp,iso
from german_settlement import Q,quarter_series,read_prices
from confirmatory_policy import MONTHS,available
DAY=96*Q
LEVELS=np.array([.1,.5,.9])
TARGETS=("day_ahead_eur_mwh","surplus_spread_eur_mwh","shortfall_spread_eur_mwh")
MONTH_STARTS=("2026-01-01","2026-02-01","2026-03-01","2026-04-01")

def market_features(day_start,d2_da,d7_da,d2_wind,d7_wind):
    """96 quarter-hour features from complete D-2 and D-7 profiles only."""
    if day_start%DAY:raise ValueError("Require UTC midnight")
    arrays=[np.asarray(v,dtype=float) for v in (d2_da,d7_da,d2_wind,d7_wind)]
    if any(v.shape!=(96,) or not np.isfinite(v).all() for v in arrays):
        raise ValueError("Require four finite 96-quarter profiles")
    p2,p7,w2,w7=arrays
    if np.any(w2<0) or np.any(w7<0):raise ValueError("Negative historical generation")
    dt=datetime.fromtimestamp(day_start/1000,timezone.utc)
    out=[]
    for slot in range(96):
        out.append([math.sin(2*math.pi*slot/96),math.cos(2*math.pi*slot/96),
           math.sin(2*math.pi*dt.weekday()/7),math.cos(2*math.pi*dt.weekday()/7),
           float(dt.weekday()>=5),float(p2[slot]),float(p7[slot]),float(w2[slot]),float(w7[slot]),
           float(p2.mean()),float(p2.std()),float(w2.mean()),float(w2.std())])
    return out

def build_rows(da,wind,rebap,start,end):
    """Features: calendar + observed DA/wind histories ending before cutoff."""
    rows=[]
    for t in range(start,end,Q):
        day=t//DAY*DAY
        # Complete D-2 and D-7 profiles; D-2 ends before D-1 00 UTC.
        lags=[t-2*DAY,t-7*DAY]
        past=[day-2*DAY+j*Q for j in range(96)]
        if t not in da or t not in rebap or not all(k in da and k in wind for k in lags+past): continue
        dt=datetime.fromtimestamp(t/1000,timezone.utc)
        slot=(t-day)//Q
        old_da=np.array([da[k] for k in past]); old_wind=np.array([wind[k] for k in past])
        x=[math.sin(2*math.pi*slot/96),math.cos(2*math.pi*slot/96),
           math.sin(2*math.pi*dt.weekday()/7),math.cos(2*math.pi*dt.weekday()/7),
           float(dt.weekday()>=5),da[lags[0]],da[lags[1]],wind[lags[0]],wind[lags[1]],
           float(old_da.mean()),float(old_da.std()),float(old_wind.mean()),float(old_wind.std())]
        over,under=rebap[t]
        y=[da[t],over-da[t],under-da[t]]
        if not np.isfinite(x+y).all(): raise ValueError("Nonfinite market data")
        rows.append((t,x,y))
    return rows

def partition(rows,origin,end):
    # Model is fixed for the month. Only labels deemed available before the
    # nominal decision cutoff for its first delivery day are eligible.
    train=[r for r in rows if r[0]<origin and available(r[0]//DAY*DAY,origin)]
    test=[r for r in rows if origin<=r[0]<end]
    if len(train)<20*96 or len(test)<.90*((end-origin)//Q):
        raise ValueError(f"Insufficient market data {len(train)} / {len(test)}")
    return train,test

def empirical(train,test,lagged=False):
    a=np.array([r[2] for r in train]);x=np.array([r[1] for r in train])
    if lagged: a[:,0]-=x[:,5]
    slots=np.array([(r[0]%DAY)//Q for r in train])
    # Quarter-of-day seasonal empirical comparator; DA residual variant adds D-2.
    table={s:np.quantile(a[slots==s],LEVELS,axis=0).T if np.sum(slots==s)>=12 else np.quantile(a,LEVELS,axis=0).T for s in range(96)}
    pred=np.array([table[(r[0]%DAY)//Q].copy() for r in test])
    if lagged: pred[:,0,:]+=np.array([r[1][5] for r in test])[:,None]
    return pred

def model_quantiles(train,test,name):
    x=np.array([r[1] for r in train]);y=np.array([r[2] for r in train]);xt=np.array([r[1] for r in test])
    pred=np.empty((len(test),3,3))
    for j in range(3):
        for i,q in enumerate(LEVELS):
            if name=="xgboost":
                from xgboost import XGBRegressor
                m=XGBRegressor(objective="reg:quantileerror",quantile_alpha=float(q),n_estimators=100,max_depth=3,min_child_weight=30,learning_rate=.05,reg_lambda=2.,random_state=42,n_jobs=2,tree_method="hist")
            elif name=="lightgbm":
                from lightgbm import LGBMRegressor
                m=LGBMRegressor(objective="quantile",alpha=float(q),n_estimators=100,num_leaves=12,min_child_samples=100,learning_rate=.05,reg_lambda=2.,random_state=42,n_jobs=2,verbosity=-1)
            else: raise ValueError("Unknown model")
            m.fit(x,y[:,j]);pred[:,j,i]=m.predict(xt)
    if not np.isfinite(pred).all():raise ValueError("Nonfinite price predictions")
    return np.sort(pred,axis=2)

def metrics(y,q):
    y=np.asarray(y);q=np.asarray(q)
    if q.shape!=(len(y),3,3) or y.shape!=(len(y),3) or not np.isfinite(q).all(): raise ValueError("Invalid predictions")
    e=y[:,:,None]-q
    loss=np.maximum(LEVELS*e,(LEVELS-1)*e)
    return {k:{"mean_pinball_eur_mwh":float(loss[:,j,:].mean()),"median_mae_eur_mwh":float(abs(e[:,j,1]).mean()),
        "coverage_p10_p90":float(((y[:,j]>=q[:,j,0])&(y[:,j]<=q[:,j,2])).mean()),
        "mean_width_eur_mwh":float((q[:,j,2]-q[:,j,0]).mean()),
        "upper_tail_pinball_eur_mwh":float(loss[:,j,2].mean())} for j,k in enumerate(TARGETS)}

def evaluate(rows):
    pred={k:[] for k in ("seasonal","lagged_seasonal","xgboost","lightgbm")};actual=[];times=[];folds=[]
    for a,b in zip(MONTH_STARTS,MONTH_STARTS[1:]):
        train,test=partition(rows,timestamp(a),timestamp(b))
        folds.append({"origin":a,"train_n":len(train),"test_n":len(test),"last_training_delivery":iso(train[-1][0])})
        print("MARKET_FOLD="+json.dumps(folds[-1]),flush=True)
        actual.extend(r[2] for r in test);times.extend(r[0] for r in test)
        pred["seasonal"].append(empirical(train,test));pred["lagged_seasonal"].append(empirical(train,test,True))
        for name in ("xgboost","lightgbm"): pred[name].append(model_quantiles(train,test,name))
    y=np.array(actual);q={k:np.concatenate(v) for k,v in pred.items()}
    result={"folds":folds,"test_quarters":len(y),"scores":{k:metrics(y,v) for k,v in q.items()}}
    # Keep out-of-fold predictions for future dependence modeling; not a new
    # holdout if reused to develop a decision policy.
    np.savez_compressed("market-predictions.npz",timestamps=np.array(times),actual=y,**q)
    return result

def main():
    rebap,hashes=read_prices(MONTHS)
    start,end=timestamp("2025-10-01"),timestamp("2026-04-01")
    # Start at first 15-minute DA regime, avoid synthetic pre-transition lags.
    da,du=quarter_series(4169,"DE-LU",start,end)
    wind,wu=quarter_series(4067,"DE",start,end)
    rows=build_rows(da,wind,rebap,start,end)
    result=evaluate(rows)
    result.update({"status":"market_price_development_benchmark","period":"Q1 2026","feature_cutoff":"nominal D-1 00 UTC; latest feature D-2 23:45 UTC",
        "availability":"45 days after local delivery month end for final reBAP training labels; monthly model refits",
        "input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "sources":{"rebap":hashes,"day_ahead":du,"wind":wu},
        "limitations":["Q1 has already been inspected for settlement; new price task is a development benchmark, not untouched validation.",
        "SMARD historical values may have been revised; exact original availability not verified. Nominal cutoff not verified auction gate.",
        "Only lagged DA/wind observations and calendar; no current target-day prices or final reBAP features.",
        "Separate marginal quantiles for DA and signed spreads; do not add quantiles as if joint scenarios. No bidding or financial superiority claimed.",
        "Training history short and seasonal; model hyperparameters fixed, no model winner selected on Q1 for a claimed independent result."]})
    Path("market-risk-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("MARKET_RISK="+json.dumps({k:v for k,v in result.items() if k!="sources"},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
