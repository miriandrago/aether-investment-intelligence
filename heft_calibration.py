"""Development-only UK recalibration and stronger weather-based comparator.

The February–May holdout has already been inspected. No confirmatory claim.
"""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire,RECORD
from heft_wind import load,revenue,metrics,LEVELS,CAPACITY_MW,TRAIN_END,VALID_START,TEST_START,END

POLICY_START=pd.Timestamp("2024-02-10",tz="UTC")

def interval_adjustment(y,lo,hi,alpha=.2):
    y,lo,hi=map(lambda v:np.asarray(v,dtype=float),(y,lo,hi))
    if y.ndim!=1 or y.shape!=lo.shape or y.shape!=hi.shape or len(y)<20 or not 0<alpha<1:
        raise ValueError("Invalid calibration sample")
    if not np.isfinite(np.column_stack([y,lo,hi])).all() or np.any(lo>hi):
        raise ValueError("Nonfinite or crossed interval")
    s=np.maximum(lo-y,y-hi)
    rank=int(np.ceil((len(s)+1)*(1-alpha)))
    if rank>len(s): raise ValueError("Insufficient observations for target coverage")
    return max(0.,float(np.partition(s,rank-1)[rank-1]))

def expand_interval(q,delta):
    q=np.asarray(q,dtype=float).copy()
    if delta<0 or not np.isfinite(delta): raise ValueError("Invalid adjustment")
    q[:,0]=np.maximum(0,q[:,0]-delta)
    q[:,-1]=np.minimum(CAPACITY_MW,q[:,-1]+delta)
    return q

def evaluate(df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression
    train=df[df.dtm<TRAIN_END]
    cal=df[(df.dtm>=VALID_START)&(df.dtm<POLICY_START)]
    policy=df[(df.dtm>=POLICY_START)&(df.dtm<TEST_START)]
    test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
    for part,n in ((train,3000),(cal,400),(policy,400),(test,3500)):
        if len(part)<n: raise ValueError("Insufficient complete matched periods")
    cols=[f"x{i}" for i in range(6)]
    y=lambda d:d.Wind_MW.to_numpy()
    clip=lambda a:np.sort(np.clip(a,0,CAPACITY_MW),axis=1)
    models=[]
    for q in LEVELS:
        m=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        m.fit(train[cols],y(train))
        models.append(m)
    hgb=lambda d:clip(np.column_stack([m.predict(d[cols]) for m in models]))
    # Monotonic empirical power curve from the mean 100 m wind forecast.
    curve=IsotonicRegression(y_min=0,y_max=CAPACITY_MW,out_of_bounds="clip")
    curve.fit(train.x1,y(train))
    resid=np.quantile(y(cal)-curve.predict(cal.x1),LEVELS)
    iso=lambda d:clip(curve.predict(d.x1)[:,None]+resid)
    qcal=hgb(cal)
    delta=interval_adjustment(y(cal),qcal[:,0],qcal[:,-1])
    # Separate interval calibration from quantile bidding; the expansion is not
    # interpreted as new marginal quantiles or used to retune the policy.
    q=hgb(test); expanded=expand_interval(q,delta)
    def summarize(q):
        return {**metrics(y(test),q),"mean_interval_width_mw":float(np.mean(q[:,-1]-q[:,0]))}
    def settle(d,b): return revenue(y(d),b,d.DA_Price,d.SS_Price)
    def strategy(fn):
        pv=fn(policy); pt=fn(test)
        selected=max(range(len(LEVELS)),key=lambda j:float(settle(policy,pv[:,j]).sum()))
        bid=pt[:,selected]; cash=settle(test,bid)
        return {"selected_quantile":LEVELS[selected],"total_revenue_gbp":float(cash.sum()),
            "mean_abs_imbalance_mwh":float(np.mean(abs(y(test)-bid)*.5))}
    return {"status":"development_recalibration","source":RECORD,
            "counts":{"train":len(train),"calibration":len(cal),"policy_selection":len(policy),"test":len(test)},
            "hgb_raw":summarize(q),
            "hgb_expanded_interval":{"coverage":float(np.mean((y(test)>=expanded[:,0])&(y(test)<=expanded[:,-1]))),
                "mean_interval_width_mw":float(np.mean(expanded[:,-1]-expanded[:,0])),
                "expansion_mw":delta,"target_coverage":.8},
            "isotonic_power_curve":summarize(iso(test)),
            "strategies":{"hgb":strategy(hgb),"isotonic_power_curve":strategy(iso)},
            "limitations":["Previously inspected Feb–May 2024 period; developmental, not independent confirmation.",
                "Temporal residual expansion inspired by conformalized quantile regression; serial dependence and distribution shift preclude a guaranteed 80% coverage claim.",
                "Interval expansion is not used for bidding; no causal financial improvement attributed to interval calibration.",
                "Empirical monotonic power curve is a stronger weather-informed baseline than climatology, not a commercial operational forecast.",
                "Actual historical GB prices and competition-inspired penalty; simulated revenue only. Forecast delivery latency unverified."]}
def main():
    df=load(acquire(Path("heft-data")))
    r=evaluate(df)
    r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path("heft-calibration-report.json").write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print("HEFT_CALIBRATION="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
